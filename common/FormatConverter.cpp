// Copyright 2019 The Chromium Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//#define LOG_NDEBUG 0
#define ATRACE_TAG ATRACE_TAG_VIDEO
#define LOG_TAG "FormatConverter"

#include <v4l2_codec2/common/FormatConverter.h>

#include <inttypes.h>
#include <pthread.h>

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <C2AllocatorGralloc.h>
#include <C2PlatformSupport.h>
#include <android/hardware/graphics/common/1.0/types.h>
#include <cutils/properties.h>
#include <inttypes.h>
#include <libyuv.h>
#include <ui/GraphicBuffer.h>
#include <utils/Log.h>
#include <utils/Trace.h>

#include <v4l2_codec2/common/VideoTypes.h>  // for HalPixelFormat

using android::hardware::graphics::common::V1_0::BufferUsage;

namespace android {

namespace {
// Smaller frames are converted on the calling thread only.
constexpr int kMinSlicedArea = 640 * 480;
// The number of threads that convert a frame, including the calling one.
constexpr size_t kConvertThreads = 3;
// More slices than threads, so that a thread on a fast core does more of the work.
constexpr int kSlicesPerFrame = 8;

// The constant expression of mapping the pixel format conversion pair (src, dst) to a unique
// integer.
constexpr int convertMap(VideoPixelFormat src, VideoPixelFormat dst) {
    return static_cast<int>(src) * (static_cast<int>(VideoPixelFormat::UNKNOWN) + 1) +
           static_cast<int>(dst);
}

// The helper function to copy a plane pixel by pixel. It assumes bytesPerPixel is 1.
void copyPlaneByPixel(const uint8_t* src, int srcStride, int srcColInc, uint8_t* dst, int dstStride,
                      int dstColInc, int width, int height) {
    for (int row = 0; row < height; row++) {
        const uint8_t* srcRow = src;
        uint8_t* dstRow = dst;
        for (int col = 0; col < width; col++) {
            memcpy(dstRow, srcRow, 1);
            srcRow += srcColInc;
            dstRow += dstColInc;
        }
        src += srcStride;
        dst += dstStride;
    }
}

}  // namespace

class FormatConverter::SliceThreads {
public:
    // The new threads inherit the priority of the calling thread.
    explicit SliceThreads(size_t count) {
        for (size_t i = 0; i < count; i++) {
            mThreads.emplace_back([this] { threadLoop(); });
            pthread_setname_np(mThreads.back().native_handle(), "FormatConverter");
        }
    }

    ~SliceThreads() {
        {
            std::lock_guard<std::mutex> lock(mLock);
            mExit = true;
        }
        mWorkCondition.notify_all();
        for (auto& thread : mThreads) thread.join();
    }

    // Call |convert| for the slices 0 to |count| - 1, returns when all of them are done.
    void run(int count, const std::function<void(int)>& convert) {
        std::unique_lock<std::mutex> lock(mLock);
        mConvert = &convert;
        mNextSlice = 0;
        mSliceCount = count;
        mUnfinished = count;
        mWorkCondition.notify_all();
        convertSlices(lock);
        mDoneCondition.wait(lock, [this] { return mUnfinished == 0; });
    }

private:
    void threadLoop() {
        std::unique_lock<std::mutex> lock(mLock);
        while (true) {
            mWorkCondition.wait(lock, [this] { return mExit || mNextSlice < mSliceCount; });
            if (mExit) return;
            convertSlices(lock);
        }
    }

    void convertSlices(std::unique_lock<std::mutex>& lock) {
        while (mNextSlice < mSliceCount) {
            const int slice = mNextSlice++;
            const auto& convert = *mConvert;
            lock.unlock();
            convert(slice);
            lock.lock();
            if (--mUnfinished == 0) mDoneCondition.notify_one();
        }
    }

    std::vector<std::thread> mThreads;
    std::mutex mLock;
    std::condition_variable mWorkCondition;
    std::condition_variable mDoneCondition;
    const std::function<void(int)>* mConvert = nullptr;
    int mNextSlice = 0;
    int mSliceCount = 0;
    int mUnfinished = 0;
    bool mExit = false;
};

FormatConverter::FormatConverter() = default;

FormatConverter::~FormatConverter() = default;

ImplDefinedToRGBXMap::ImplDefinedToRGBXMap(sp<GraphicBuffer> buf, uint8_t* addr, int rowInc)
      : mBuffer(std::move(buf)), mAddr(addr), mRowInc(rowInc) {}

ImplDefinedToRGBXMap::~ImplDefinedToRGBXMap() {
    mBuffer->unlock();
}

// static
std::unique_ptr<ImplDefinedToRGBXMap> ImplDefinedToRGBXMap::create(
        const C2ConstGraphicBlock& block) {
    uint32_t width, height, format, stride, igbpSlot, generation;
    uint64_t usage, igbpId;
    android::_UnwrapNativeCodec2GrallocMetadata(block.handle(), &width, &height, &format, &usage,
                                                &stride, &generation, &igbpId, &igbpSlot);

    if (format != HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED) {
        ALOGE("The original format (=%u) is not IMPLEMENTATION_DEFINED", format);
        return nullptr;
    }

    native_handle_t* grallocHandle = android::UnwrapNativeCodec2GrallocHandle(block.handle());
    sp<GraphicBuffer> buf = new GraphicBuffer(grallocHandle, GraphicBuffer::CLONE_HANDLE, width,
                                              height, format, 1, usage, stride);
    native_handle_delete(grallocHandle);

    void* pointer = nullptr;
    int32_t status = buf->lock(GRALLOC_USAGE_SW_READ_OFTEN, &pointer);
    if (status != OK) {
        ALOGE("Failed to lock buffer as IMPLEMENTATION_DEFINED format");
        return nullptr;
    }

    uint8_t* addr = reinterpret_cast<uint8_t*>(pointer);
    int rowInc = static_cast<int>(stride * 4);  // RGBX 4-byte data per pixel
    ALOGD("Parsed input format IMPLEMENTATION_DEFINED to RGBX_8888");
    return std::unique_ptr<ImplDefinedToRGBXMap>(
            new ImplDefinedToRGBXMap(std::move(buf), addr, rowInc));
}

// static
std::unique_ptr<FormatConverter> FormatConverter::create(VideoPixelFormat outFormat,
                                                         const ui::Size& visibleSize,
                                                         uint32_t inputCount,
                                                         const ui::Size& codedSize) {
    if (outFormat != VideoPixelFormat::I420 && outFormat != VideoPixelFormat::NV12) {
        ALOGE("Unsupported output format: %d", static_cast<int32_t>(outFormat));
        return nullptr;
    }

    std::unique_ptr<FormatConverter> converter(new FormatConverter);
    if (converter->initialize(outFormat, visibleSize, inputCount, codedSize) != C2_OK) {
        ALOGE("Failed to initialize FormatConverter");
        return nullptr;
    }
    return converter;
}

c2_status_t FormatConverter::initialize(VideoPixelFormat outFormat, const ui::Size& visibleSize,
                                        uint32_t inputCount, const ui::Size& codedSize) {
    ALOGV("initialize(out_format=%s, visible_size=%dx%d, input_count=%u, coded_size=%dx%d)",
          videoPixelFormatToString(outFormat).c_str(), visibleSize.width, visibleSize.height,
          inputCount, codedSize.width, codedSize.height);

    mOutFormat = outFormat;
    mVisibleSize = visibleSize;
    mCodedSize = codedSize;
    mDisableGl = property_get_bool("persist.vendor.v4l2_codec2.disable_gpu_convert", false);

    // Allocate graphic blocks for format conversion.
    uint32_t requested_buffer_count = std::max(1u, inputCount);
    c2_status_t status = allocateBuffers(requested_buffer_count);
    if (status != C2_OK) {
        ALOGE("Failed to allocate buffers (error: %d)", status);
        return status;
    }

    return C2_OK;
}

c2_status_t FormatConverter::allocateBuffers(uint32_t count) {
    ALOGV("Allocating %u buffers (format: %s, visible size: %dx%d, coded size: %dx%d)", count,
          videoPixelFormatToString(mOutFormat).c_str(), mVisibleSize.width, mVisibleSize.height,
          mCodedSize.width, mCodedSize.height);

    HalPixelFormat halFormat;
    if (mOutFormat == VideoPixelFormat::I420) {
        // Android HAL format doesn't have I420, we use YV12 instead and swap U/V while converting.
        halFormat = HalPixelFormat::YV12;
    } else if (mOutFormat == VideoPixelFormat::P010) {
        halFormat = HalPixelFormat::YCBCR_P010;
    } else {
        halFormat = HalPixelFormat::YCBCR_420_888;  // Will allocate NV12 in minigbm.
    }

    std::shared_ptr<C2BlockPool> pool;
    c2_status_t status = GetCodec2BlockPool(C2BlockPool::BASIC_GRAPHIC, nullptr, &pool);
    if (status != C2_OK) {
        ALOGE("Failed to get basic graphic block pool (error: %d)", status);
        return C2_NO_MEMORY;
    }

    for (uint32_t i = 0; i < count; i++) {
        std::shared_ptr<C2GraphicBlock> block;
        status = pool->fetchGraphicBlock(mCodedSize.width, mCodedSize.height,
                                         static_cast<uint32_t>(halFormat),
                                         {(C2MemoryUsage::CPU_READ | C2MemoryUsage::CPU_WRITE),
                                          static_cast<uint64_t>(BufferUsage::VIDEO_ENCODER)},
                                         &block);
        if (status != C2_OK) {
            ALOGE("Failed to fetch graphic block (error: %d)", status);
            return C2_NO_MEMORY;
        }
        mGraphicBlocks.emplace_back(new BlockEntry(std::move(block)));
        mAvailableQueue.push(mGraphicBlocks.back().get());
    }

    return C2_OK;
}

void FormatConverter::convertABGRToNV12(const uint8_t* src, int srcStride, uint8_t* dstY,
                                        int dstStrideY, uint8_t* dstUV, int dstStrideUV) {
    const int width = mVisibleSize.width;
    const int height = mVisibleSize.height;
    if (width * height < kMinSlicedArea) {
        libyuv::ABGRToNV12(src, srcStride, dstY, dstStrideY, dstUV, dstStrideUV, width, height);
        return;
    }

    // Two rows share a row of chroma, so each slice starts at an even one.
    const int sliceHeight = ((height + kSlicesPerFrame - 1) / kSlicesPerFrame + 1) & ~1;
    const int sliceCount = (height + sliceHeight - 1) / sliceHeight;
    if (!mSliceThreads) mSliceThreads = std::make_unique<SliceThreads>(kConvertThreads - 1);
    mSliceThreads->run(sliceCount, [=](int slice) {
        const int row = slice * sliceHeight;
        libyuv::ABGRToNV12(src + static_cast<ptrdiff_t>(row) * srcStride, srcStride,
                           dstY + static_cast<ptrdiff_t>(row) * dstStrideY, dstStrideY,
                           dstUV + static_cast<ptrdiff_t>(row / 2) * dstStrideUV, dstStrideUV,
                           width, std::min(sliceHeight, height - row));
    });
}

c2_status_t FormatConverter::convertBlock(uint64_t frameIndex,
                                          const C2ConstGraphicBlock& inputBlock,
                                          C2ConstGraphicBlock* convertedBlock) {
    ATRACE_CALL();
    if (mOutFormat == VideoPixelFormat::NV12 && !mDisableGl && isReady()) {
        uint32_t width = 0, height = 0, format = 0, stride = 0, generation = 0, igbpSlot = 0;
        uint64_t usage = 0, igbpId = 0;
        android::_UnwrapNativeCodec2GrallocMetadata(inputBlock.handle(), &width, &height, &format,
                                                    &usage, &stride, &generation, &igbpId,
                                                    &igbpSlot);
        const bool maybeRgba = format == HAL_PIXEL_FORMAT_RGBA_8888 ||
                               format == HAL_PIXEL_FORMAT_RGBX_8888 ||
                               format == HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED;
        if (maybeRgba) {
            if (!mGlConverter) {
                mGlConverter = GlFormatConverter::create();
                if (!mGlConverter) {
                    ALOGW("GLES converter unavailable, using CPU");
                    mDisableGl = true;
                }
            }
            if (mGlConverter) {
                BlockEntry* entry = mAvailableQueue.front();
                if (mGlConverter->convert(inputBlock, entry->mBlock.get(), mVisibleSize,
                                          mCodedSize)) {
                    entry->mAssociatedFrameIndex = frameIndex;
                    mAvailableQueue.pop();
                    *convertedBlock = entry->mBlock->share(
                            C2Rect(mVisibleSize.width, mVisibleSize.height), C2Fence());
                    return C2_OK;
                }
                if (!mLoggedGlFallback) {
                    ALOGW("GLES conversion fell back to CPU (fmt=%u)", format);
                    mLoggedGlFallback = true;
                }
            }
        }
    }

    const C2GraphicView& inputView = inputBlock.map().get();
    C2PlanarLayout inputLayout = inputView.layout();

    // Determine the input buffer pixel format.
    VideoPixelFormat inputFormat = VideoPixelFormat::UNKNOWN;
    std::unique_ptr<ImplDefinedToRGBXMap> idMap;
    if (inputLayout.type == C2PlanarLayout::TYPE_YUV) {
        if (inputLayout.rootPlanes == 3) {
            inputFormat = VideoPixelFormat::YV12;
        } else if (inputLayout.rootPlanes == 2) {
            const uint8_t* const* data = inputView.data();
            inputFormat = (data[C2PlanarLayout::PLANE_V] > data[C2PlanarLayout::PLANE_U])
                                  ? VideoPixelFormat::NV12
                                  : VideoPixelFormat::NV21;
        }
    } else if (inputLayout.type == C2PlanarLayout::TYPE_RGB) {
        inputFormat = VideoPixelFormat::ABGR;
    } else if (static_cast<uint32_t>(inputLayout.type) == 0u) {
        // The above layout() cannot fill layout information and sets it to 0 instead if the input
        // format is IMPLEMENTATION_DEFINED and its backed format is RGB. We fill the layout by
        // using ImplDefinedToRGBXMap in this case.
        idMap = ImplDefinedToRGBXMap::create(inputBlock);
        if (!idMap) {
            ALOGE("Unable to parse RGBX_8888 from IMPLEMENTATION_DEFINED");
            return C2_CORRUPTED;
        }
        // There is only RGBA_8888 specified in C2AllocationGralloc::map(), no BGRA_8888. Maybe
        // BGRA_8888 is not used now?
        inputFormat = VideoPixelFormat::ABGR;
        inputLayout.type = C2PlanarLayout::TYPE_RGB;
    } else {
        ALOGE("Failed to determine input pixel format: %u", inputLayout.type);
        return C2_CORRUPTED;
    }

    if (inputFormat == mOutFormat) {
        ALOGV("Zero-Copy is applied");
        mGraphicBlocks.emplace_back(new BlockEntry(frameIndex));
        *convertedBlock = inputBlock;
        return C2_OK;
    }

    if (!isReady()) {
        ALOGV("There is no available block for conversion");
        return C2_NO_MEMORY;
    }

    BlockEntry* entry = mAvailableQueue.front();
    std::shared_ptr<C2GraphicBlock> outputBlock = entry->mBlock;

    C2GraphicView outputView = outputBlock->map().get();
    C2PlanarLayout outputLayout = outputView.layout();
    uint8_t* dstY = outputView.data()[C2PlanarLayout::PLANE_Y];
    uint8_t* dstU = outputView.data()[C2PlanarLayout::PLANE_V];   // only for I420
    uint8_t* dstV = outputView.data()[C2PlanarLayout::PLANE_U];   // only for I420
    uint8_t* dstUV = outputView.data()[C2PlanarLayout::PLANE_U];  // only for NV12
    const int dstStrideY = outputLayout.planes[C2PlanarLayout::PLANE_Y].rowInc;
    const int dstStrideU = outputLayout.planes[C2PlanarLayout::PLANE_V].rowInc;   // only for I420
    const int dstStrideV = outputLayout.planes[C2PlanarLayout::PLANE_U].rowInc;   // only for I420
    const int dstStrideUV = outputLayout.planes[C2PlanarLayout::PLANE_U].rowInc;  // only for NV12

    if (inputLayout.type == C2PlanarLayout::TYPE_YUV) {
        const uint8_t* srcY = inputView.data()[C2PlanarLayout::PLANE_Y];
        const uint8_t* srcU = inputView.data()[C2PlanarLayout::PLANE_U];
        const uint8_t* srcV = inputView.data()[C2PlanarLayout::PLANE_V];
        const int srcStrideY = inputLayout.planes[C2PlanarLayout::PLANE_Y].rowInc;
        const int srcStrideU = inputLayout.planes[C2PlanarLayout::PLANE_U].rowInc;
        const int srcStrideV = inputLayout.planes[C2PlanarLayout::PLANE_V].rowInc;

        switch (convertMap(inputFormat, mOutFormat)) {
        case convertMap(VideoPixelFormat::YV12, VideoPixelFormat::I420):
            libyuv::I420Copy(srcY, srcStrideY, srcU, srcStrideU, srcV, srcStrideV, dstY, dstStrideY,
                             dstU, dstStrideU, dstV, dstStrideV, mVisibleSize.width,
                             mVisibleSize.height);
            break;
        case convertMap(VideoPixelFormat::YV12, VideoPixelFormat::NV12):
            libyuv::I420ToNV12(srcY, srcStrideY, srcU, srcStrideU, srcV, srcStrideV, dstY,
                               dstStrideY, dstUV, dstStrideUV, mVisibleSize.width,
                               mVisibleSize.height);
            break;
        case convertMap(VideoPixelFormat::NV12, VideoPixelFormat::I420):
            libyuv::NV12ToI420(srcY, srcStrideY, srcU, srcStrideU, dstY, dstStrideY, dstU,
                               dstStrideU, dstV, dstStrideV, mVisibleSize.width,
                               mVisibleSize.height);
            break;
        case convertMap(VideoPixelFormat::NV21, VideoPixelFormat::I420):
            libyuv::NV21ToI420(srcY, srcStrideY, srcV, srcStrideV, dstY, dstStrideY, dstU,
                               dstStrideU, dstV, dstStrideV, mVisibleSize.width,
                               mVisibleSize.height);
            break;
        case convertMap(VideoPixelFormat::NV21, VideoPixelFormat::NV12):
            ALOGV("%s(): Converting PIXEL_FORMAT_NV21 -> PIXEL_FORMAT_NV12", __func__);
            libyuv::CopyPlane(srcY, srcStrideY, dstY, dstStrideY, mVisibleSize.width,
                              mVisibleSize.height);
            copyPlaneByPixel(srcU, srcStrideU, 2, dstUV, dstStrideUV, 2, mVisibleSize.width / 2,
                             mVisibleSize.height / 2);
            copyPlaneByPixel(srcV, srcStrideV, 2, dstUV + 1, dstStrideUV, 2, mVisibleSize.width / 2,
                             mVisibleSize.height / 2);
            break;
        default:
            ALOGE("Unsupported pixel format conversion from %s to %s",
                  videoPixelFormatToString(inputFormat).c_str(),
                  videoPixelFormatToString(mOutFormat).c_str());
            return C2_CORRUPTED;
        }
    } else if (inputLayout.type == C2PlanarLayout::TYPE_RGB) {
        const uint8_t* srcRGB = (idMap) ? idMap->addr() : inputView.data()[C2PlanarLayout::PLANE_R];
        const int srcStrideRGB =
                (idMap) ? idMap->rowInc() : inputLayout.planes[C2PlanarLayout::PLANE_R].rowInc;

        switch (convertMap(inputFormat, mOutFormat)) {
        case convertMap(VideoPixelFormat::ABGR, VideoPixelFormat::I420):
            libyuv::ABGRToI420(srcRGB, srcStrideRGB, dstY, dstStrideY, dstU, dstStrideU, dstV,
                               dstStrideV, mVisibleSize.width, mVisibleSize.height);
            break;
        case convertMap(VideoPixelFormat::ABGR, VideoPixelFormat::NV12):
            convertABGRToNV12(srcRGB, srcStrideRGB, dstY, dstStrideY, dstUV, dstStrideUV);
            break;
        default:
            ALOGE("Unsupported pixel format conversion from %s to %s",
                  videoPixelFormatToString(inputFormat).c_str(),
                  videoPixelFormatToString(mOutFormat).c_str());
            return C2_CORRUPTED;
        }
    } else {
        ALOGE("Unsupported input layout type");
        return C2_CORRUPTED;
    }

    ALOGV("convertBlock(frame_index=%" PRIu64 ", format=%s)", frameIndex,
          videoPixelFormatToString(inputFormat).c_str());
    entry->mAssociatedFrameIndex = frameIndex;
    mAvailableQueue.pop();

    *convertedBlock =
            outputBlock->share(C2Rect(mVisibleSize.width, mVisibleSize.height), C2Fence());
    return C2_OK;
}

c2_status_t FormatConverter::returnBlock(uint64_t frameIndex) {
    ALOGV("returnBlock(frame_index=%" PRIu64 ")", frameIndex);

    auto iter = std::find_if(mGraphicBlocks.begin(), mGraphicBlocks.end(),
                             [frameIndex](const std::unique_ptr<BlockEntry>& be) {
                                 return be->mAssociatedFrameIndex == frameIndex;
                             });
    if (iter == mGraphicBlocks.end()) {
        ALOGE("Failed to find graphic block by converted/zero-copied frame index: %" PRIu64 "",
              frameIndex);
        return C2_BAD_INDEX;
    }

    if ((*iter)->mBlock) {
        // Returned block is format converted.
        (*iter)->mAssociatedFrameIndex = kNoFrameAssociated;
        mAvailableQueue.push(iter->get());
    } else {
        // Returned block is zero-copied.
        mGraphicBlocks.erase(iter);
    }
    return C2_OK;
}

}  // namespace android
