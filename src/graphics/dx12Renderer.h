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

#include "graphics/renderTargetManager.h" 
#include "graphics/textureDesc.h"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <DirectXMath.h>
#include <vector>

namespace graphics {
    struct vertex {
        float position[3];
        float color[4];
        float uv[2];
        float normal[3];
    };

    class dx12Renderer : public core::iRenderer {
    private:
        graphicsDevice device;
        stagingManager stager; 
        d3d12CommandList mainList;
        renderGraph frameGraph;
        
        renderTargetManager rtManager;
        
        // --- SwapChain (Presentation) ---
        poolDescriptorAllocator rtvHeap;
        std::vector<descriptorHandle> rtvHandles;
        std::vector<gpuResource> renderTargets;
        
        // --- G-Buffer Resources ---
        descriptorHandle gAlbedoRtv;
        descriptorHandle gNormalRtv;
        descriptorHandle gAlbedoSrv;
        descriptorHandle gNormalSrv;

        gpuResource* cachedAlbedo = nullptr;
        gpuResource* cachedNormal = nullptr;

        gpuTexture checkerTexture;
        dynamicBufferManager dynamicBuffers;
        float rotationAngle = 0.0f;
        
        D3D12_VIEWPORT viewport;
        D3D12_RECT scissorRect;

        shaderCache shaderManager;
        
        Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSignature;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> geometryPSO; 

        gpuBuffer vertexBuffer;
        D3D12_VERTEX_BUFFER_VIEW vertexBufferView;

        gpuBuffer indexBuffer;
        D3D12_INDEX_BUFFER_VIEW indexBufferView;

        void createPipeline();
        void createGeometry();
        void initImGui(HWND hwnd);

    public:
        void initialize(HWND hwnd, int width, int height) override;
        bool render() override;
        void resize(int width, int height) override;
        void destroy() override;
    };
}