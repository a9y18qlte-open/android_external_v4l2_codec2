// Copyright 2026 The LineageOS Project
// SPDX-License-Identifier: Apache-2.0

#define ATRACE_TAG ATRACE_TAG_VIDEO
#define LOG_TAG "GlFormatConverter"

#include <v4l2_codec2/common/GlFormatConverter.h>

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <drm/drm_fourcc.h>
#include <inttypes.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <tuple>
#include <vector>

#include <C2AllocatorGralloc.h>
#include <ui/GraphicBuffer.h>
#include <ui/GraphicBufferMapper.h>
#include <utils/Log.h>
#include <utils/Trace.h>

namespace android {

namespace {

constexpr size_t kMaxSources = 12;
constexpr size_t kMaxTargets = 8;
constexpr int kFenceTimeoutMs = 1000;
constexpr GLuint64 kFenceTimeoutNs = 1'000'000'000;

constexpr char kVertexShader[] = R"(#version 300 es
void main() {
    float x = float((gl_VertexID & 1) << 2) - 1.0;
    float y = float((gl_VertexID & 2) << 1) - 1.0;
    gl_Position = vec4(x, y, 0.0, 1.0);
})";

constexpr char kLumaShader[] = R"(#version 300 es
precision highp float;
uniform sampler2D src;
uniform vec3 yCoeff;
uniform float yOffset;
out vec4 color;
void main() {
    vec3 rgb = texelFetch(src, ivec2(gl_FragCoord.xy), 0).rgb * 255.0;
    float y = floor((dot(rgb, yCoeff) + 128.0) / 256.0) + yOffset;
    color = vec4(clamp(y, 0.0, 255.0) / 255.0, 0.0, 0.0, 1.0);
})";

constexpr char kChromaShader[] = R"(#version 300 es
precision highp float;
uniform sampler2D src;
uniform vec2 srcSize;
uniform vec2 maxCoord;
uniform vec3 uCoeff;
uniform vec3 vCoeff;
uniform float uvOffset;
out vec4 color;
void main() {
    vec2 pos = min(gl_FragCoord.xy * 2.0, maxCoord) / srcSize;
    vec3 rgb = texture(src, pos).rgb * 255.0;
    // Omit rounding bias to match libyuv::ABGRToNV12 truncation toward -inf.
    float u = floor(dot(rgb, uCoeff) / 256.0) + uvOffset;
    float v = floor(dot(rgb, vCoeff) / 256.0) + uvOffset;
    color = vec4(clamp(u, 0.0, 255.0) / 255.0, clamp(v, 0.0, 255.0) / 255.0, 0.0, 1.0);
})";

struct ColorCoeffs {
    std::array<float, 3> y;
    float yOffset;
    std::array<float, 3> u;
    std::array<float, 3> v;
    float uvOffset;
};

ColorCoeffs getCoeffs(GlFormatConverter::ColorSpace cs) {
    switch (cs) {
    case GlFormatConverter::ColorSpace::BT709_LIMITED:
        return {{47.0f, 157.0f, 16.0f}, 16.0f, {-26.0f, -87.0f, 112.0f}, {112.0f, -102.0f, -10.0f},
                128.0f};
    case GlFormatConverter::ColorSpace::BT601_FULL:
        return {{77.0f, 150.0f, 29.0f}, 0.0f, {-43.0f, -84.0f, 127.0f}, {127.0f, -106.0f, -21.0f},
                128.0f};
    case GlFormatConverter::ColorSpace::BT709_FULL:
        return {{54.0f, 183.0f, 18.0f}, 0.0f, {-29.0f, -99.0f, 127.0f}, {127.0f, -116.0f, -12.0f},
                128.0f};
    case GlFormatConverter::ColorSpace::BT601_LIMITED:
    default:
        return {{66.0f, 129.0f, 25.0f}, 16.0f, {-38.0f, -74.0f, 112.0f}, {112.0f, -94.0f, -18.0f},
                128.0f};
    }
}

bool isRgbaFourcc(uint32_t fourcc) {
    return fourcc == DRM_FORMAT_ABGR8888 || fourcc == DRM_FORMAT_XBGR8888;
}

bool queryBuffer(const C2Handle* c2Handle, uint32_t* outFourcc, uint64_t* outModifier,
                 std::vector<ui::PlaneLayout>* outLayouts) {
    uint32_t width = 0, height = 0, format = 0, stride = 0, generation = 0, igbpSlot = 0;
    uint64_t usage = 0, igbpId = 0;
    _UnwrapNativeCodec2GrallocMetadata(c2Handle, &width, &height, &format, &usage, &stride,
                                       &generation, &igbpId, &igbpSlot);
    native_handle_t* handle = UnwrapNativeCodec2GrallocHandle(c2Handle);
    if (!handle) return false;
    sp<GraphicBuffer> buf = new GraphicBuffer(handle, GraphicBuffer::CLONE_HANDLE, width, height,
                                              format, 1, usage, stride);
    native_handle_delete(handle);
    if (buf->initCheck() != OK) return false;

    GraphicBufferMapper& mapper = GraphicBufferMapper::get();
    return mapper.getPixelFormatFourCC(buf->handle, outFourcc) == OK &&
           mapper.getPixelFormatModifier(buf->handle, outModifier) == OK &&
           mapper.getPlaneLayouts(buf->handle, outLayouts) == OK;
}

}  // namespace

class GlFormatConverter::Impl {
public:
    ~Impl() {
        if (mContext == EGL_NO_CONTEXT) return;
        for (auto& [key, src] : mSources) destroySource(&src);
        for (auto& [key, dst] : mTargets) destroyTarget(&dst);
        if (mYProgram) glDeleteProgram(mYProgram);
        if (mUVProgram) glDeleteProgram(mUVProgram);
        eglMakeCurrent(mDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(mDisplay, mContext);
        eglReleaseThread();
    }

    bool initialize() {
        mDisplay = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if (mDisplay == EGL_NO_DISPLAY || !eglInitialize(mDisplay, nullptr, nullptr)) {
            ALOGE("Failed to initialize EGL: 0x%x", eglGetError());
            return false;
        }
        const char* extensions = eglQueryString(mDisplay, EGL_EXTENSIONS);
        if (!extensions || !strstr(extensions, "EGL_KHR_surfaceless_context")) {
            ALOGE("EGL_KHR_surfaceless_context unavailable");
            return false;
        }
        mCreateImage = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(
                eglGetProcAddress("eglCreateImageKHR"));
        mDestroyImage = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(
                eglGetProcAddress("eglDestroyImageKHR"));
        mImageTargetTex = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
                eglGetProcAddress("glEGLImageTargetTexture2DOES"));
        if (!mCreateImage || !mDestroyImage || !mImageTargetTex) {
            ALOGE("EGL image import functions unavailable");
            return false;
        }
        if (strstr(extensions, "EGL_ANDROID_native_fence_sync")) {
            mCreateSync = reinterpret_cast<PFNEGLCREATESYNCKHRPROC>(
                    eglGetProcAddress("eglCreateSyncKHR"));
            mDestroySync = reinterpret_cast<PFNEGLDESTROYSYNCKHRPROC>(
                    eglGetProcAddress("eglDestroySyncKHR"));
            mDupFence = reinterpret_cast<PFNEGLDUPNATIVEFENCEFDANDROIDPROC>(
                    eglGetProcAddress("eglDupNativeFenceFDANDROID"));
        }

        const EGLint configAttrs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE,
                                      EGL_OPENGL_ES3_BIT_KHR, EGL_NONE};
        const EGLint ctxAttrs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
        EGLConfig config = nullptr;
        EGLint numConfigs = 0;
        eglBindAPI(EGL_OPENGL_ES_API);
        if (!eglChooseConfig(mDisplay, configAttrs, &config, 1, &numConfigs) || numConfigs < 1) {
            ALOGE("No usable EGL ES3 config: 0x%x", eglGetError());
            return false;
        }
        mContext = eglCreateContext(mDisplay, config, EGL_NO_CONTEXT, ctxAttrs);
        if (mContext == EGL_NO_CONTEXT ||
            !eglMakeCurrent(mDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, mContext)) {
            ALOGE("Failed to create/bind EGL context: 0x%x", eglGetError());
            return false;
        }

        mYProgram = buildProgram(kLumaShader);
        mUVProgram = buildProgram(kChromaShader);
        if (!mYProgram || !mUVProgram) return false;

        mYLocSrc = glGetUniformLocation(mYProgram, "src");
        mYLocCoeff = glGetUniformLocation(mYProgram, "yCoeff");
        mYLocOffset = glGetUniformLocation(mYProgram, "yOffset");
        mUVLocSrc = glGetUniformLocation(mUVProgram, "src");
        mUVLocSrcSize = glGetUniformLocation(mUVProgram, "srcSize");
        mUVLocMaxCoord = glGetUniformLocation(mUVProgram, "maxCoord");
        mUVLocUCoeff = glGetUniformLocation(mUVProgram, "uCoeff");
        mUVLocVCoeff = glGetUniformLocation(mUVProgram, "vCoeff");
        mUVLocOffset = glGetUniformLocation(mUVProgram, "uvOffset");

        glDisable(GL_DITHER);
        glDisable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);

        ALOGI("Initialized GLES RGBA->NV12 converter (%s, %s, native_fence=%d)",
              reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
              reinterpret_cast<const char*>(glGetString(GL_VERSION)),
              mDupFence != nullptr ? 1 : 0);
        return checkGlError("initialize");
    }

    bool convert(const C2ConstGraphicBlock& inputBlock, C2GraphicBlock* outputBlock,
                 const ui::Size& visibleSize, const ui::Size& codedSize, ColorSpace colorSpace) {
        ATRACE_CALL();
        const C2Handle* inHandle = inputBlock.handle();
        const C2Handle* outHandle = outputBlock->handle();
        if (!inHandle || !outHandle || inHandle->numFds < 1 || outHandle->numFds < 1 ||
            inHandle->data[0] < 0 || outHandle->data[0] < 0) {
            return false;
        }

        uint32_t inW = 0, inH = 0, inFmt = 0, inStridePx = 0, inGen = 0, inSlot = 0;
        uint64_t inUsage = 0, inIgbp = 0;
        _UnwrapNativeCodec2GrallocMetadata(inHandle, &inW, &inH, &inFmt, &inUsage, &inStridePx,
                                           &inGen, &inIgbp, &inSlot);
        if (static_cast<int>(inW) < visibleSize.width ||
            static_cast<int>(inH) < visibleSize.height) {
            return false;
        }

        uint32_t outW = 0, outH = 0, outFmt = 0, outStridePx = 0, outGen = 0, outSlot = 0;
        uint64_t outUsage = 0, outIgbp = 0;
        _UnwrapNativeCodec2GrallocMetadata(outHandle, &outW, &outH, &outFmt, &outUsage,
                                           &outStridePx, &outGen, &outIgbp, &outSlot);
        if (static_cast<int>(outW) < visibleSize.width ||
            static_cast<int>(outH) < visibleSize.height) {
            return false;
        }

        const Source* src = getSource(inHandle, static_cast<int>(inW), static_cast<int>(inH),
                                      inFmt, inStridePx);
        const Target* dst = getTarget(outHandle, codedSize.width, codedSize.height);
        if (!src || !dst) return false;

        const ColorCoeffs c = getCoeffs(colorSpace);
        const int vw = visibleSize.width;
        const int vh = visibleSize.height;
        const int cw = (vw + 1) / 2;
        const int ch = (vh + 1) / 2;
        const GLenum attachment = GL_COLOR_ATTACHMENT0;

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, src->texture);

        // Pass 1: Y plane (R8).
        glBindFramebuffer(GL_FRAMEBUFFER, dst->fbos[0]);
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &attachment);
        glViewport(0, 0, vw, vh);
        glUseProgram(mYProgram);
        glUniform1i(mYLocSrc, 0);
        glUniform3fv(mYLocCoeff, 1, c.y.data());
        glUniform1f(mYLocOffset, c.yOffset);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        // Pass 2: UV plane (GR88).
        glBindFramebuffer(GL_FRAMEBUFFER, dst->fbos[1]);
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &attachment);
        glViewport(0, 0, cw, ch);
        glUseProgram(mUVProgram);
        glUniform1i(mUVLocSrc, 0);
        glUniform2f(mUVLocSrcSize, static_cast<float>(inW), static_cast<float>(inH));
        glUniform2f(mUVLocMaxCoord, static_cast<float>(vw) - 0.5f, static_cast<float>(vh) - 0.5f);
        glUniform3fv(mUVLocUCoeff, 1, c.u.data());
        glUniform3fv(mUVLocVCoeff, 1, c.v.data());
        glUniform1f(mUVLocOffset, c.uvOffset);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        if (!waitGpu()) return false;
        return checkGlError("convert");
    }

private:
    using SourceKey = std::tuple<dev_t, ino_t, int, int, uint32_t, uint32_t>;
    using TargetKey = std::tuple<dev_t, ino_t, int, int>;

    struct Source {
        EGLImageKHR image = EGL_NO_IMAGE_KHR;
        GLuint texture = 0;
    };

    struct Target {
        std::array<EGLImageKHR, 2> images = {EGL_NO_IMAGE_KHR, EGL_NO_IMAGE_KHR};
        std::array<GLuint, 2> textures = {0, 0};
        std::array<GLuint, 2> fbos = {0, 0};
    };

    static bool checkGlError(const char* where) {
        GLenum err = glGetError();
        if (err != GL_NO_ERROR) {
            ALOGE("%s: GL error 0x%x", where, err);
            return false;
        }
        return true;
    }

    static GLuint buildProgram(const char* fragSrc) {
        GLuint prog = glCreateProgram();
        for (const auto& [type, src] :
             {std::pair(GL_VERTEX_SHADER, kVertexShader), std::pair(GL_FRAGMENT_SHADER, fragSrc)}) {
            GLuint shader = glCreateShader(type);
            const char* text = src;
            glShaderSource(shader, 1, &text, nullptr);
            glCompileShader(shader);
            GLint compiled = GL_FALSE;
            glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
            if (compiled != GL_TRUE) {
                char log[512] = {};
                glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
                ALOGE("Shader compile failed: %s", log);
                glDeleteShader(shader);
                glDeleteProgram(prog);
                return 0;
            }
            glAttachShader(prog, shader);
            glDeleteShader(shader);
        }
        glLinkProgram(prog);
        GLint linked = GL_FALSE;
        glGetProgramiv(prog, GL_LINK_STATUS, &linked);
        if (linked != GL_TRUE) {
            char log[512] = {};
            glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
            ALOGE("Program link failed: %s", log);
            glDeleteProgram(prog);
            return 0;
        }
        return prog;
    }

    EGLImageKHR importPlane(int fd, int width, int height, uint32_t fourcc, int offset, int pitch,
                            uint64_t modifier) {
        std::vector<EGLint> attrs = {
                EGL_WIDTH, width, EGL_HEIGHT, height, EGL_LINUX_DRM_FOURCC_EXT,
                static_cast<EGLint>(fourcc), EGL_DMA_BUF_PLANE0_FD_EXT, fd,
                EGL_DMA_BUF_PLANE0_OFFSET_EXT, offset, EGL_DMA_BUF_PLANE0_PITCH_EXT, pitch};
        const size_t noModSize = attrs.size();
        if (modifier != DRM_FORMAT_MOD_INVALID && (mUseModifiers || modifier != DRM_FORMAT_MOD_LINEAR)) {
            attrs.insert(attrs.end(), {EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
                                       static_cast<EGLint>(modifier & 0xffffffffu),
                                       EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
                                       static_cast<EGLint>(modifier >> 32)});
        }
        attrs.push_back(EGL_NONE);
        EGLImageKHR img = mCreateImage(mDisplay, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr,
                                       attrs.data());
        if (img == EGL_NO_IMAGE_KHR && modifier == DRM_FORMAT_MOD_LINEAR && mUseModifiers) {
            attrs.resize(noModSize);
            attrs.push_back(EGL_NONE);
            img = mCreateImage(mDisplay, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr,
                               attrs.data());
            if (img != EGL_NO_IMAGE_KHR) mUseModifiers = false;
        }
        if (img == EGL_NO_IMAGE_KHR) {
            ALOGW("eglCreateImageKHR failed for fourcc=0x%x %dx%d pitch=%d mod=0x%" PRIx64
                  ": 0x%x",
                  fourcc, width, height, pitch, modifier, eglGetError());
        }
        return img;
    }

    const Source* getSource(const C2Handle* handle, int width, int height, uint32_t format,
                            uint32_t stridePx) {
        const int fd = handle->data[0];
        struct stat st = {};
        if (fstat(fd, &st) != 0) return nullptr;
        const SourceKey key = {st.st_dev, st.st_ino, width, height, format, stridePx};
        for (const auto& entry : mSources) {
            if (entry.first == key) return &entry.second;
        }

        uint32_t fourcc = 0;
        uint64_t modifier = 0;
        std::vector<ui::PlaneLayout> layouts;
        if (!queryBuffer(handle, &fourcc, &modifier, &layouts) || !isRgbaFourcc(fourcc) ||
            layouts.empty()) {
            return nullptr;
        }
        const int offset = static_cast<int>(layouts[0].offsetInBytes);
        const int pitch =
                static_cast<int>(layouts[0].strideInBytes > 0 ? layouts[0].strideInBytes
                                                              : stridePx * 4);

        Source src;
        src.image = importPlane(fd, width, height, fourcc, offset, pitch, modifier);
        if (src.image == EGL_NO_IMAGE_KHR) return nullptr;
        glGenTextures(1, &src.texture);
        glBindTexture(GL_TEXTURE_2D, src.texture);
        mImageTargetTex(GL_TEXTURE_2D, src.image);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        if (!checkGlError("import source")) {
            destroySource(&src);
            return nullptr;
        }
        if (mSources.size() >= kMaxSources) {
            destroySource(&mSources.front().second);
            mSources.pop_front();
        }
        mSources.emplace_back(key, src);
        return &mSources.back().second;
    }

    const Target* getTarget(const C2Handle* handle, int codedW, int codedH) {
        const int fd = handle->data[0];
        struct stat st = {};
        if (fstat(fd, &st) != 0) return nullptr;
        const TargetKey key = {st.st_dev, st.st_ino, codedW, codedH};
        for (const auto& entry : mTargets) {
            if (entry.first == key) return &entry.second;
        }

        uint32_t fourcc = 0;
        uint64_t modifier = 0;
        std::vector<ui::PlaneLayout> layouts;
        if (!queryBuffer(handle, &fourcc, &modifier, &layouts) || fourcc != DRM_FORMAT_NV12 ||
            modifier != DRM_FORMAT_MOD_LINEAR || layouts.size() < 2) {
            ALOGW("Unsupported output buffer fourcc=0x%x mod=0x%" PRIx64 " planes=%zu", fourcc,
                  modifier, layouts.size());
            return nullptr;
        }
        const int yOffset = static_cast<int>(layouts[0].offsetInBytes);
        const int yStride = static_cast<int>(layouts[0].strideInBytes);
        const int uvOffset = static_cast<int>(layouts[1].offsetInBytes);
        const int uvStride = static_cast<int>(layouts[1].strideInBytes);

        Target dst;
        glGenTextures(2, dst.textures.data());
        glGenFramebuffers(2, dst.fbos.data());
        for (int p = 0; p < 2; ++p) {
            const int pw = p == 0 ? codedW : (codedW + 1) / 2;
            const int ph = p == 0 ? codedH : (codedH + 1) / 2;
            const uint32_t planeFourcc = p == 0 ? DRM_FORMAT_R8 : DRM_FORMAT_GR88;
            const int offset = p == 0 ? yOffset : uvOffset;
            const int pitch = p == 0 ? yStride : uvStride;
            dst.images[p] =
                    importPlane(fd, pw, ph, planeFourcc, offset, pitch, DRM_FORMAT_MOD_LINEAR);
            if (dst.images[p] == EGL_NO_IMAGE_KHR) {
                destroyTarget(&dst);
                return nullptr;
            }
            glBindTexture(GL_TEXTURE_2D, dst.textures[p]);
            mImageTargetTex(GL_TEXTURE_2D, dst.images[p]);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glBindFramebuffer(GL_FRAMEBUFFER, dst.fbos[p]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                                   dst.textures[p], 0);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
                ALOGW("Incomplete FBO for NV12 plane %d %dx%d", p, pw, ph);
                destroyTarget(&dst);
                return nullptr;
            }
        }
        if (!checkGlError("import target")) {
            destroyTarget(&dst);
            return nullptr;
        }
        if (mTargets.size() >= kMaxTargets) {
            destroyTarget(&mTargets.front().second);
            mTargets.pop_front();
        }
        mTargets.emplace_back(key, dst);
        return &mTargets.back().second;
    }

    bool waitGpu() {
        if (mCreateSync && mDestroySync && mDupFence) {
            EGLSyncKHR sync = mCreateSync(mDisplay, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
            if (sync != EGL_NO_SYNC_KHR) {
                glFlush();
                int fd = mDupFence(mDisplay, sync);
                mDestroySync(mDisplay, sync);
                if (fd >= 0) {
                    struct pollfd pfd = {.fd = fd, .events = POLLIN};
                    int ret = poll(&pfd, 1, kFenceTimeoutMs);
                    close(fd);
                    if (ret > 0 && (pfd.revents & POLLIN)) return true;
                    ALOGE("Native fence wait failed: ret=%d revents=0x%x", ret, pfd.revents);
                    return false;
                }
            }
        }
        GLsync sync = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!sync) return false;
        GLenum status = glClientWaitSync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, kFenceTimeoutNs);
        glDeleteSync(sync);
        if (status == GL_TIMEOUT_EXPIRED || status == GL_WAIT_FAILED) {
            ALOGE("glClientWaitSync failed: 0x%x", status);
            return false;
        }
        return true;
    }

    void destroySource(Source* src) {
        if (src->texture) glDeleteTextures(1, &src->texture);
        if (src->image != EGL_NO_IMAGE_KHR) mDestroyImage(mDisplay, src->image);
        *src = {};
    }

    void destroyTarget(Target* dst) {
        glDeleteFramebuffers(2, dst->fbos.data());
        glDeleteTextures(2, dst->textures.data());
        for (EGLImageKHR img : dst->images) {
            if (img != EGL_NO_IMAGE_KHR) mDestroyImage(mDisplay, img);
        }
        *dst = {};
    }

    EGLDisplay mDisplay = EGL_NO_DISPLAY;
    EGLContext mContext = EGL_NO_CONTEXT;
    bool mUseModifiers = true;

    PFNEGLCREATEIMAGEKHRPROC mCreateImage = nullptr;
    PFNEGLDESTROYIMAGEKHRPROC mDestroyImage = nullptr;
    PFNGLEGLIMAGETARGETTEXTURE2DOESPROC mImageTargetTex = nullptr;
    PFNEGLCREATESYNCKHRPROC mCreateSync = nullptr;
    PFNEGLDESTROYSYNCKHRPROC mDestroySync = nullptr;
    PFNEGLDUPNATIVEFENCEFDANDROIDPROC mDupFence = nullptr;

    GLuint mYProgram = 0;
    GLuint mUVProgram = 0;
    GLint mYLocSrc = -1;
    GLint mYLocCoeff = -1;
    GLint mYLocOffset = -1;
    GLint mUVLocSrc = -1;
    GLint mUVLocSrcSize = -1;
    GLint mUVLocMaxCoord = -1;
    GLint mUVLocUCoeff = -1;
    GLint mUVLocVCoeff = -1;
    GLint mUVLocOffset = -1;

    std::deque<std::pair<SourceKey, Source>> mSources;
    std::deque<std::pair<TargetKey, Target>> mTargets;
};

// static
std::unique_ptr<GlFormatConverter> GlFormatConverter::create() {
    auto impl = std::make_unique<Impl>();
    if (!impl->initialize()) return nullptr;
    return std::unique_ptr<GlFormatConverter>(new GlFormatConverter(std::move(impl)));
}

GlFormatConverter::GlFormatConverter(std::unique_ptr<Impl> impl) : mImpl(std::move(impl)) {}

GlFormatConverter::~GlFormatConverter() = default;

bool GlFormatConverter::convert(const C2ConstGraphicBlock& inputBlock, C2GraphicBlock* outputBlock,
                                const ui::Size& visibleSize, const ui::Size& codedSize,
                                ColorSpace colorSpace) {
    return mImpl->convert(inputBlock, outputBlock, visibleSize, codedSize, colorSpace);
}

}  // namespace android
