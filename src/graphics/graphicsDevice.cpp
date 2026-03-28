#include "graphics/graphicsDevice.h"
#include <stdexcept>

namespace graphics {

    void graphicsDevice::createDepthBuffer() {
         if (!depthBuffer.createDepth(allocator.Get(), settings.width, settings.height, DXGI_FORMAT_D32_FLOAT)) {
             throw std::runtime_error("Failed to create depth texture.");
         }
         depthBuffer.setName(L"Main_DepthStencil_Texture");

         D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc = {};
         dsvDesc.Format = DXGI_FORMAT_D32_FLOAT;
         dsvDesc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
         dsvDesc.Flags = D3D12_DSV_FLAG_NONE;

         if (dsvHandle.cpuHandle.ptr != 0) {
             dsvHeap.free(dsvHandle);
         }
    
         dsvHandle = dsvHeap.allocate();
         d3dDevice->CreateDepthStencilView(depthBuffer.getNative(), &dsvDesc, dsvHandle.cpuHandle);
     }

    bool graphicsDevice::initialize(HWND hwnd, const graphicsSettings& initialSettings) {
        settings = initialSettings;

#if defined(_DEBUG)
        Microsoft::WRL::ComPtr<ID3D12Debug> debugController;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController)))) {
            debugController->EnableDebugLayer();
        }
#endif

#if defined(USE_PROFILING)
        if (HMODULE mod = GetModuleHandleA("renderdoc.dll")) {
            pRENDERDOC_GetAPI RENDERDOC_GetAPI = 
                (pRENDERDOC_GetAPI)GetProcAddress(mod, "RENDERDOC_GetAPI");
            
            if (RENDERDOC_GetAPI) {
                int ret = RENDERDOC_GetAPI(eRENDERDOC_API_Version_1_1_2, (void**)&rdoc_api);
                if (ret != 1) rdoc_api = nullptr;
            }
        }
#endif

        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&dxgiFactory)))) return false;

        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(dxgiFactory->EnumAdapters1(0, &adapter))) return false;

        if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3dDevice)))) return false;

        D3D12MA::ALLOCATOR_DESC allocatorDesc = {};
        allocatorDesc.pDevice = d3dDevice.Get();
        allocatorDesc.pAdapter = adapter.Get();

        if (FAILED(D3D12MA::CreateAllocator(&allocatorDesc, &allocator))) {
            throw std::runtime_error("Failed to initialize D3D12MA.");
        }

        if (!dsvHeap.initialize(d3dDevice.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false)) {
            throw std::runtime_error("Failed to initialize DSV heap.");
        }

        if (!srvHeap.initialize(d3dDevice.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 10000, true)) {
            throw std::runtime_error("Failed to initialize global SRV heap.");
        }

        if (!directQueue.initialize(d3dDevice.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT)) return false;

        DXGI_SWAP_CHAIN_DESC1 swapChainDesc = {};
        swapChainDesc.BufferCount = settings.frameCount;
        swapChainDesc.Width = settings.width;
        swapChainDesc.Height = settings.height;
        swapChainDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        swapChainDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        swapChainDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        swapChainDesc.SampleDesc.Count = 1;
        swapChainDesc.Flags = settings.fullscreen ? DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH : 0;

        Microsoft::WRL::ComPtr<IDXGISwapChain1> tempSwapChain;
        HRESULT hr = dxgiFactory->CreateSwapChainForHwnd(
            directQueue.getNativeQueue(), hwnd, &swapChainDesc, nullptr, nullptr, &tempSwapChain);

        if (FAILED(hr)) return false;

        tempSwapChain.As(&swapChain);
        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
        dxgiFactory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

        createDepthBuffer();

        return true;
    }

    bool graphicsDevice::present() {
        UINT syncInterval = settings.vsync ? 1 : 0;
        HRESULT hr = swapChain->Present(syncInterval, 0);

        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
            return false;
        }

        flush(); 
        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
        return true;
    }

    void graphicsDevice::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        settings.width = width;
        settings.height = height;

        depthBuffer.attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
        if (dsvHandle.cpuHandle.ptr != 0) {
            dsvHeap.free(dsvHandle);
            dsvHandle = {};
        }

        DXGI_SWAP_CHAIN_DESC swapChainDesc = {};
        swapChain->GetDesc(&swapChainDesc);
        
        HRESULT hr = swapChain->ResizeBuffers(
            settings.frameCount, width, height, 
            swapChainDesc.BufferDesc.Format, swapChainDesc.Flags);

        if (FAILED(hr)) {
            throw std::runtime_error("Failed to resize SwapChain buffers.");
        }

        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
        createDepthBuffer();
    }

    void graphicsDevice::flush() {
        directQueue.flush();
    }

    void graphicsDevice::destroy() {
        flush();
        if (dsvHandle.cpuHandle.ptr != 0) {
            dsvHeap.free(dsvHandle);
        }
        allocator.Reset(); 
    }

    ID3D12Device* graphicsDevice::getNativeDevice() const { return d3dDevice.Get(); }
    IDXGISwapChain3* graphicsDevice::getSwapChain() const { return swapChain.Get(); }
    d3d12CommandQueue* graphicsDevice::getMainQueue() { return &directQueue; }
    uint32_t graphicsDevice::getFrameIndex() const { return currentFrameIndex; }
    const graphicsSettings& graphicsDevice::getSettings() const { return settings; }
    const descriptorHandle& graphicsDevice::getDsvHandle() const { return dsvHandle; }
    DXGI_FORMAT graphicsDevice::getDepthFormat() const { return DXGI_FORMAT_D32_FLOAT; }
    
    D3D12MA::Allocator* graphicsDevice::getAllocator() const { return allocator.Get(); }

    void graphicsDevice::startCapture() {
#if defined(USE_PROFILING)
        if (rdoc_api) {
            rdoc_api->StartFrameCapture(nullptr, nullptr); 
        }
#endif
    }

    void graphicsDevice::endCapture() {
#if defined(USE_PROFILING)
        if (rdoc_api) {
            rdoc_api->EndFrameCapture(nullptr, nullptr);
        }
#endif
    }
}