#pragma once
#include <dxgiformat.h>
#include <cstdint>
#include <algorithm>

namespace renderer {
    
    struct textureDesc {
        uint32_t width = 0;
        uint32_t height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
        float clearColor[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        bool isDepthStencil = false;
        bool allowUAV = false;
        uint16_t mipLevels = 1;

        /// Allocate out of a D3D12_HEAP_FLAG_SHARED heap and export a shared
        /// handle, so CUDA can import the resource and write it directly.
        ///
        /// Only meaningful for a PERSISTENT target. A transient one is recycled
        /// by description, and handing a pooled texture whose memory CUDA still
        /// holds a mapping of to the next pass that asks for that size is a use
        /// after free with a two-frame fuse on it. The canvas is persistent for
        /// this reason and not only because it outlives a frame.
        bool shared = false;

        bool operator==(const textureDesc& other) const {
            return width == other.width &&
                   height == other.height &&
                   format == other.format &&
                   isDepthStencil == other.isDepthStencil &&
                   mipLevels == other.mipLevels &&
                   clearColor[0] == other.clearColor[0] &&
                   clearColor[1] == other.clearColor[1] &&
                   clearColor[2] == other.clearColor[2] &&
                   clearColor[3] == other.clearColor[3] &&
                   allowUAV == other.allowUAV &&
                   shared == other.shared;
        }

        static textureDesc renderTarget(uint32_t w, uint32_t h, DXGI_FORMAT fmt, float r=0, float g=0, float b=0, float a=1) {
            textureDesc desc;
            desc.width = w; desc.height = h; desc.format = fmt;
            desc.clearColor[0] = r; desc.clearColor[1] = g; desc.clearColor[2] = b; desc.clearColor[3] = a;
            desc.isDepthStencil = false;
            desc.mipLevels = 1;
            return desc;
        }
    };
}