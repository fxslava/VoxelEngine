#pragma once
#include "core/iRenderer.h"
#include "graphics/poolDescriptorAllocator.h"
#include "graphics/d3d12CommandQueue.h"
#include "graphics/d3d12CommandList.h"
#include "graphics/shaderSystem.h"
#include "graphics/psoSystem.h"
#include "graphics/rootSignatureBuilder.h"
#include "graphics/shaderReflector.h"
#include "graphics/dynamicBufferManager.h"
#include "graphics/gpuResource.h"
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl.h>
#include <DirectXMath.h>

namespace graphics {
    struct vertex {
        float position[3];
        float color[4];
    };

    class dx12Renderer : public core::iRenderer {
    private:
        static const UINT frameCount = 2;
        
        Microsoft::WRL::ComPtr<IDXGIFactory4> dxgiFactory;
        Microsoft::WRL::ComPtr<ID3D12Device> d3dDevice;
        Microsoft::WRL::ComPtr<IDXGISwapChain3> swapChain;
        
        d3d12CommandQueue mainQueue;
        d3d12CommandList mainList;
        
        poolDescriptorAllocator rtvHeap;
        descriptorHandle rtvHandles[frameCount];
        
        gpuResource renderTargets[frameCount];

        dynamicBufferManager dynamicBuffers;
        float rotationAngle = 0.0f;
        
        UINT frameIndex = 0;
        D3D12_VIEWPORT viewport;
        D3D12_RECT scissorRect;

        shaderCache shaderManager;
        Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSignature;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> pipelineState;

        gpuBuffer vertexBuffer;
        D3D12_VERTEX_BUFFER_VIEW vertexBufferView;

        void createPipeline();
        void createGeometry();

    public:
        void initialize(HWND hwnd, int width, int height) override;
        void render() override;
        void destroy() override;
    };
}