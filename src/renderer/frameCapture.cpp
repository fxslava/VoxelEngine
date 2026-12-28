#include "renderer/frameCapture.h"
#include <stdexcept>
#include <fstream>
#pragma warning(push)
#pragma warning(disable: 4996)
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#pragma warning(pop)

namespace renderer {
    void FrameCapture::record(rhi::graphicsDevice& device, rhi::d3d12CommandList& mainList,
                              rhi::gpuResource& texture, D3D12_RESOURCE_STATES restore) {
        auto* target = &texture;
        auto desc = target->getNative()->GetDesc();
        device.getNativeDevice()->GetCopyableFootprints(&desc,0,1,0,&layout,nullptr,nullptr,&bytes);
        if (!capture.create(device.getAllocator(),bytes,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST))
            throw std::runtime_error("Cannot allocate screenshot readback");
        mainList.transitionBarrier(target,D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = target->getNative();
        dst.pResource = capture.getNative();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = layout;
        mainList.getGraphicsCommandList()->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
        mainList.transitionBarrier(target,restore);
    }

    void FrameCapture::saveDepthAfterFlush(const std::string& path) {
        const auto& f = layout.Footprint;
        if (f.Format != DXGI_FORMAT_R32_TYPELESS && f.Format != DXGI_FORMAT_D32_FLOAT &&
            f.Format != DXGI_FORMAT_R32_FLOAT)
            throw std::runtime_error("Expected D32 depth capture");
        std::ofstream out(path, std::ios::binary);
        const auto* data = static_cast<const char*>(capture.mapForRead(bytes));
        if (!data) throw std::runtime_error("Depth readback failed");
        // Preserve D32 bits exactly, excluding the adapter's row padding.
        for (UINT y = 0; y < f.Height; ++y)
            out.write(data + layout.Offset + size_t(y) * f.RowPitch, f.Width * sizeof(float));
        capture.unmapAfterRead();
        out.close();
        if (!out) throw std::runtime_error("Depth write failed");
    }

    void FrameCapture::save(rhi::graphicsDevice& device, const std::string& path) {
        device.flush();
        const auto* data = capture.mapForRead(bytes);
        if (!data) throw std::runtime_error("Screenshot readback failed");
        const auto& f = layout.Footprint;
        const int written = stbi_write_png(path.c_str(), f.Width, f.Height, 4, data, f.RowPitch);
        capture.unmapAfterRead();
        if (!written) throw std::runtime_error("Screenshot write failed");
    }
}
