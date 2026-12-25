#pragma once
#include "assets/materialLibrary.h"
#include "core/iRenderer.h"
#include "scene/components.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/device/d3d12CommandList.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/resources/gpuTexture.h"
#include "rhi/memory/stagingManager.h"
#include "rhi/pipeline/pipelineManager.h"
#include "renderer/graph/renderGraph.h"

#include "rhi/memory/renderTargetManager.h"
#include "rhi/memory/textureDesc.h"

#include "renderer/vertex.h"
#include "renderer/passes/iRenderPipeline.h"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <DirectXMath.h>
#include <vector>
#include <memory>

namespace renderer {
    static constexpr DXGI_FORMAT SWAPCHAIN_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

    class dx12Renderer : public core::iRenderer {
    private:
        graphicsDevice device;
        stagingManager stager;
        d3d12CommandList mainList;

        poolDescriptorAllocator rtvHeap;
        std::vector<gpuTexture> renderTargets;

        renderGraph frameGraph;
        renderTargetManager rtManager;
        rhi::PipelineManager pipelineManager;
        std::unique_ptr<iRenderPipeline> activePipeline;

        core::MaterialLibrary materialLibrary;

        dynamicBufferManager dynamicBuffers;

        D3D12_VIEWPORT viewport;
        D3D12_RECT scissorRect;

        DirectX::XMMATRIX prevViewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX prevProjMatrix = DirectX::XMMatrixIdentity();
        uint64_t absoluteFrameCount = 0;

        GridSettings gridSettings;

        std::string capturePath;
        void initImGui(HWND hwnd);

    public:
        void initialize(HWND hwnd, const rhi::graphicsSettings& settings) override;
        void initializePipelines(core::AssetManager* assetManager, compute::render::VoxelRenderManager* vManager) override;
        void destroy() override;

        rhi::graphicsDevice* getDevice() { return &device; }
        rhi::stagingManager* getStager() { return &stager; }

        void captureNextFrame(const std::string& path) { capturePath = path; }
        void beginFrame() override;
        bool render(entt::registry& registry, uint64_t waitSimValue = 0, uint64_t signalSimValue = 0) override;
        void resize(int width, int height) override;
        void setRenderResolution(int width, int height) override;

        bool isDeviceLost() override { return false; }

        rhi::PipelineManager* getPipelineManager() { return &pipelineManager; }
        renderTargetManager* getRtManager() { return &rtManager; }

        void setGridSettings(const GridSettings& settings) { gridSettings = settings; }
        const GridSettings& getGridSettings() const { return gridSettings; }
    };
}
