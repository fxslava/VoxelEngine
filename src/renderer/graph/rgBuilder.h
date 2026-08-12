#pragma once
#include "renderer/graph/rgHandle.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/memory/textureDesc.h"
#include "rhi/memory/bufferDesc.h"
#include <string>
#include <dxgiformat.h>

namespace renderer {
    using namespace rhi;

    class rgBuilder {
    public:
        virtual ~rgBuilder() = default;

        virtual rgResourceHandle createPersistentTexture(const std::string& name, const textureDesc& desc) = 0;
        virtual rgResourceHandle createTexture(const std::string& name, const textureDesc& desc) = 0;
        virtual rgResourceHandle createBuffer(const std::string& name, const bufferDesc& desc) = 0;
        virtual rgResourceHandle importResource(const std::string& name, gpuResource* resource, D3D12_RESOURCE_STATES initialState) = 0;
        virtual rgResourceHandle getTexture(const std::string& name) = 0;
        virtual rgResourceHandle getBuffer(const std::string& name) = 0;

        virtual void read(rgResourceHandle handle) = 0;
        virtual void writeRenderTarget(rgResourceHandle handle, bool clear = true) = 0;
        virtual void readDepthStencil(rgResourceHandle handle) = 0;
        virtual void writeDepthStencil(rgResourceHandle handle, bool clear = true) = 0;
        virtual void writeCopyDest(rgResourceHandle handle) = 0;
        virtual void readCopySrc(rgResourceHandle handle) = 0;
        virtual void setPresentState(rgResourceHandle handle) = 0;

        /// Leaves @p handle in PIXEL_SHADER_RESOURCE when the graph is done with
        /// it. The counterpart to setPresentState() for a graph whose final image
        /// is sampled rather than presented -- the editor's viewport hands its
        /// target straight to ImGui::Image(), which binds it with no barrier of
        /// its own and would read a resource still in RENDER_TARGET.
        virtual void setShaderResourceState(rgResourceHandle handle) = 0;

        virtual void readCompute(rgResourceHandle handle) = 0;
        virtual void writeCompute(rgResourceHandle handle) = 0;
        virtual void readIndirect(rgResourceHandle handle) = 0;
    };

}