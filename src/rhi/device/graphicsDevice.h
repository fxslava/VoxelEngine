#pragma once
#include "core/graphicsSettings.h"
#include "rhi/device/d3d12CommandQueue.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/resources/gpuTexture.h"
#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl.h>
#include "rhi/device/displayManager.h"

#if defined(USE_PROFILING)
#include "../external/renderdoc/renderdoc_app.h"
#endif

namespace rhi {
    class graphicsDevice {
    private:
        graphicsSettings settings;
        bool integrated = false;
        bool tearingSupported = false;
        bool allowTearing = false;
        UINT syncInterval() const { return settings.vsync ? 1u : 0u; }
        UINT presentFlags() const { return tearingActive() ? DXGI_PRESENT_ALLOW_TEARING : 0u; }
        void logPresentation(const char* reason) const;

        Microsoft::WRL::ComPtr<IDXGIFactory4> dxgiFactory;
        Microsoft::WRL::ComPtr<ID3D12Device> d3dDevice;
        Microsoft::WRL::ComPtr<IDXGISwapChain3> swapChain;
        Microsoft::WRL::ComPtr<D3D12MA::Allocator> allocator;
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> depthAllocation;
        Microsoft::WRL::ComPtr<ID3D12Fence> simFence;
        HANDLE simFenceHandle = nullptr;

        d3d12CommandQueue directQueue;
        std::vector<uint64_t> frameFences;
        uint32_t currentFrameIndex{ 0 };

        bindlessRegistry globalRegistry;
        poolDescriptorAllocator dsvHeap;
        gpuTexture depthBuffer;

#if defined(USE_PROFILING)
        RENDERDOC_API_1_1_2* rdoc_api = nullptr;
#endif

        DisplayManager displayManager;

        void createDepthBuffer();

    public:
        bool initialize(HWND hwnd, const graphicsSettings& initialSettings);
        void destroy();

        HANDLE getSimFenceHandle() const { return simFenceHandle; }
        ID3D12Fence* getSimFence() const { return simFence.Get(); }

        bool present();
        void flush();
        void resize(int width, int height);
        void setRenderResolution(int rWidth, int rHeight);

        void setVsync(bool state);
        bool tearingActive() const { return allowTearing && !settings.vsync; }

        ID3D12Device* getNativeDevice() const;
        IDXGISwapChain3* getSwapChain() const;
        d3d12CommandQueue* getMainQueue();
        uint32_t getFrameIndex() const;
        const graphicsSettings& getSettings() const;
        bool integratedProfile() const { return integrated; }

        gpuTexture* getDepthTexture() { return &depthBuffer; }
        DXGI_FORMAT getDepthFormat() const;

        D3D12MA::Allocator* getAllocator() const;
        bindlessRegistry* getRegistry() { return &globalRegistry; }
        const DisplayManager& getDisplayManager() const { return displayManager; }

        void startCapture();
        void endCapture();
    };
}
