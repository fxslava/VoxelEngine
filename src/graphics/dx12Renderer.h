#pragma once
#include "core/iRenderer.h"
#include "graphics/graphicsDevice.h" 
#include "graphics/poolDescriptorAllocator.h"
#include "graphics/d3d12CommandList.h"
#include "graphics/shaderSystem.h"
#include "graphics/psoSystem.h"
#include "graphics/rootSignatureBuilder.h"
#include "graphics/shaderReflector.h"
#include "graphics/dynamicBufferManager.h"
#include "graphics/gpuResource.h"
#include "graphics/gpuTexture.h" 
#include "graphics/stagingManager.h" 
#include "graphics/renderGraph/renderGraph.h"

// Transient resource management
#include "graphics/renderTargetManager.h" 
#include "graphics/textureDesc.h"

// [NEW] High-level abstractions
#include "core/camera.h"
#include "core/transform.h"
#include "graphics/staticMesh.h"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <DirectXMath.h>
#include <vector>

namespace graphics {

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
        Microsoft::WRL::ComPtr<ID3D12PipelineState> geometryPSO; 

        void createGlobalRootSignature();
        void createPipeline();
        void initAssets(); // Renamed from createGeometry to reflect broader scope
        void initImGui(HWND hwnd);

    public:
        void initialize(HWND hwnd, int width, int height) override;
        bool render() override;
        void resize(int width, int height) override;
        void destroy() override;
    };
}