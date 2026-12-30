#pragma once
#include "rhi/device/graphicsDevice.h"
#include "rhi/device/d3d12CommandList.h"
#include "rhi/resources/gpuTexture.h"
#include <string>

namespace renderer {
    // Explicit validation captures only. The normal presentation path has
    // neither a readback allocation nor a capture fence.
    class FrameCapture {
    public:
        void record(rhi::graphicsDevice&, rhi::d3d12CommandList&, rhi::gpuResource&,
                    D3D12_RESOURCE_STATES restore);
        void save(rhi::graphicsDevice&, const std::string& path,bool review=false);
        // Worker-safe after the caller has checked this capture's queue fence.
        void savePngAfterFence(const std::string& path, unsigned maxWidth);
        // Requires completion of this command list (the paired PNG save flushes it).
        void saveShadowStats(const std::string& path, unsigned side, unsigned count);
        void saveDepthAfterFlush(const std::string& path);
    private:
        rhi::gpuBuffer capture;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
        UINT64 bytes = 0;
    };
}
