#pragma once
#include "core/iRenderer.h"
#include "rhi/device/graphicsDevice.h" 
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/device/d3d12CommandList.h"
#include "rhi/pipeline/shaderSystem.h"
#include "rhi/pipeline/psoSystem.h"
#include "rhi/pipeline/rootSignatureBuilder.h"
#include "rhi/pipeline/shaderReflector.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/resources/gpuTexture.h" 
#include "rhi/memory/stagingManager.h" 
#include "renderer/graph/renderGraph.h"

// Transient resource management
#include "renderer/memory/renderTargetManager.h" 
#include "renderer/memory/textureDesc.h"

// High-level abstractions
#include "core/camera.h"
#include "core/transform.h"
#include "renderer/mesh/staticMesh.h"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <DirectXMath.h>
#include <vector>

namespace renderer {

    // Global format configuration to prevent magic numbers
    static constexpr DXGI_FORMAT SWAPCHAIN_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
    static constexpr DXGI_FORMAT GBUFFER_ALBEDO_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
    static constexpr DXGI_FORMAT GBUFFER_NORMAL_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

    class dx12Renderer : public core::iRenderer {
    private:
        graphicsDevice device;
        stagingManager stager; 
        d3d12CommandList mainList;
        
        // High-level rendering architecture
        renderGraph frameGraph;
        renderTargetManager rtManager; 
        
        // --- SwapChain (Presentation) ---
        poolDescriptorAllocator rtvHeap;
        std::vector<descriptorHandle> rtvHandles;
        std::vector<gpuResource> renderTargets;

        // ------------------------------------------------------------------------
        // TODO: [TECH DEBT] SCENE MANAGEMENT
        // The Renderer should NOT own game logic objects like Camera, Transforms, 
        // or specific Meshes. These should be moved to a higher-level `Scene` 
        // or `World` class. The renderer should only receive a list of abstract 
        // `DrawCall` or `RenderPacket` objects each frame.
        // ------------------------------------------------------------------------
        core::camera mainCamera;
        core::transform cubeTransform;
        cubeMesh myCube; 

        gpuTexture checkerTexture;
        dynamicBufferManager dynamicBuffers;
        
        D3D12_VIEWPORT viewport;
        D3D12_RECT scissorRect;

        shaderCache shaderManager;
        
        Microsoft::WRL::ComPtr<ID3D12RootSignature> globalRootSignature;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> geometryPSO;      // [NEW] Classic IA pipeline
        Microsoft::WRL::ComPtr<ID3D12PipelineState> bindlessPSO;      // [NEW] Bindless pulling pipeline
        Microsoft::WRL::ComPtr<ID3D12PipelineState> computeTessPSO; 

        bindlessIndex checkerIndex; // [NEW] Store texture index globally for rendering

        void createGlobalRootSignature();
        void createPipeline();
        void initAssets(); 
        void initImGui(HWND hwnd);

    public:
        void initialize(HWND hwnd, int width, int height) override;
        void destroy() override;

        void populateDefaultScene(entt::registry& registry) override;
        bool render(entt::registry& registry) override;
        void resize(int width, int height) override;

        bool isDeviceLost() override { return false; }
    };
}