#pragma once
#include "graphics/graphicsSettings.h"
#include "graphics/d3d12CommandQueue.h"
#include "graphics/poolDescriptorAllocator.h"
#include "graphics/gpuResource.h"
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl.h>

namespace graphics {
    class graphicsDevice {
    private:
        graphicsSettings settings;
        
        Microsoft::WRL::ComPtr<IDXGIFactory4> dxgiFactory;
        Microsoft::WRL::ComPtr<ID3D12Device> d3dDevice;
        Microsoft::WRL::ComPtr<IDXGISwapChain3> swapChain;
        
        d3d12CommandQueue directQueue;
        uint32_t currentFrameIndex{ 0 };

        // Depth Stencil Buffer objects
        poolDescriptorAllocator dsvHeap;
        descriptorHandle dsvHandle;
        gpuResource depthBuffer;

        void createDepthBuffer();

    public:
        bool initialize(HWND hwnd, const graphicsSettings& initialSettings);
        void destroy();

        void present();
        void flush();
        
        ID3D12Device* getNativeDevice() const;
        IDXGISwapChain3* getSwapChain() const;
        d3d12CommandQueue* getMainQueue();
        uint32_t getFrameIndex() const;
        const graphicsSettings& getSettings() const;

        // Depth Stencil Getters
        const descriptorHandle& getDsvHandle() const;
        DXGI_FORMAT getDepthFormat() const;
    };
}