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
#include "graphics/stagingManager.h" // <--- Include the new Staging Manager

#include <d3d12.h>
#include <dxgi1_6.h>
#include <DirectXMath.h>
#include <vector>

namespace graphics {
    struct vertex {
        float position[3];
        float color[4];
        float uv[2];
    };

    class dx12Renderer : public core::iRenderer {
    private:
        graphicsDevice device;
        stagingManager stager; // <--- Add the Staging Manager instance
        
        d3d12CommandList mainList;
        
        poolDescriptorAllocator rtvHeap;
        std::vector<descriptorHandle> rtvHandles;
        std::vector<gpuResource> renderTargets;
        gpuTexture checkerTexture;

        dynamicBufferManager dynamicBuffers;
        float rotationAngle = 0.0f;
        
        D3D12_VIEWPORT viewport;
        D3D12_RECT scissorRect;

        shaderCache shaderManager;
        Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSignature;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pipelineState;

        gpuBuffer vertexBuffer;
        D3D12_VERTEX_BUFFER_VIEW vertexBufferView;

        gpuBuffer indexBuffer;
        D3D12_INDEX_BUFFER_VIEW indexBufferView;

        void createPipeline();
        void createGeometry();

    public:
        void initialize(HWND hwnd, int width, int height) override;
        bool render() override;
        void resize(int width, int height) override;
        void destroy() override;
    };
}