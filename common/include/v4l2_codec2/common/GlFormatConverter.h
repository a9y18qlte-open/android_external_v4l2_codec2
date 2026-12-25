// Copyright 2026 The LineageOS Project
// SPDX-License-Identifier: Apache-2.0

#ifndef ANDROID_V4L2_CODEC2_COMMON_GL_FORMAT_CONVERTER_H
#define ANDROID_V4L2_CODEC2_COMMON_GL_FORMAT_CONVERTER_H

#include <memory>

#include <C2Buffer.h>
#include <ui/Size.h>

namespace android {

// Converts linear/tiled RGBA/RGBX dma-buf graphic blocks into linear NV12
// graphic blocks using OpenGL ES 3.0 on a surfaceless EGL context, avoiding
// CPU mapping and cache sync on both input and output buffers.
// Must be created, used, and destroyed on a single thread.
class GlFormatConverter {
public:
    enum class ColorSpace {
        BT601_LIMITED,
        BT709_LIMITED,
        BT601_FULL,
        BT709_FULL,
    };

    // Returns nullptr if EGL/GLES3 or required extensions are unavailable.
    static std::unique_ptr<GlFormatConverter> create();
    ~GlFormatConverter();

    GlFormatConverter(const GlFormatConverter&) = delete;
    GlFormatConverter& operator=(const GlFormatConverter&) = delete;

    // Renders |visibleSize| pixels of |inputBlock| (RGBA/RGBX) into |outputBlock|
    // (linear NV12) and waits on a GPU sync fence before returning. Returns false
    // if either buffer cannot be imported or rendering fails; the caller should
    // fall back to CPU conversion.
    bool convert(const C2ConstGraphicBlock& inputBlock, C2GraphicBlock* outputBlock,
                 const ui::Size& visibleSize, const ui::Size& codedSize,
                 ColorSpace colorSpace = ColorSpace::BT601_LIMITED);

private:
    class Impl;

    explicit GlFormatConverter(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> mImpl;
};

}  // namespace android

#endif  // ANDROID_V4L2_CODEC2_COMMON_GL_FORMAT_CONVERTER_H
