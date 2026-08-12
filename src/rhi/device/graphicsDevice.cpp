#include "rhi/device/graphicsDevice.h"
#include "rhi/dxHelper.h"
#include <stdexcept>

namespace rhi {

    void graphicsDevice::createDepthBuffer() {
         depthBuffer.destroy();

         // [NEW] Use the new method that creates and stores the DSV inside the texture itself
         //
         // The registry goes in too, so the buffer carries an SRV as well as its
         // DSV: the debug view pass samples it to visualise depth, and this is
         // the only depth buffer either pipeline has -- the editor resizes this
         // very texture through setRenderResolution() rather than owning one of
         // its own. destroy() above releases the previous SRV, so recreating it
         // on every resize does not leak descriptors.
         if (!depthBuffer.createDepthWithViews(
             d3dDevice.Get(),
             allocator.Get(),
             &dsvHeap, // Pass the heap; the texture takes its descriptor from it
             settings.renderWidth, settings.renderHeight, DXGI_FORMAT_D32_FLOAT,
             &globalRegistry)) {

             throw std::runtime_error("Failed to create depth texture.");
         }
         depthBuffer.setName("Main_DepthStencil_Texture");
     }

    bool graphicsDevice::initialize(HWND hwnd, const graphicsSettings& initialSettings) {
        settings = initialSettings;

#if defined(USE_PROFILING)
        if (HMODULE mod = GetModuleHandleA("renderdoc.dll")) {
            pRENDERDOC_GetAPI RENDERDOC_GetAPI = 
                (pRENDERDOC_GetAPI)GetProcAddress(mod, "RENDERDOC_GetAPI");
            if (RENDERDOC_GetAPI) {
                RENDERDOC_GetAPI(eRENDERDOC_API_Version_1_1_2, (void**)&rdoc_api);
            }
        }
#endif

#if defined(_DEBUG)
        Microsoft::WRL::ComPtr<ID3D12Debug> debugController;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController)))) {
            debugController->EnableDebugLayer();
        }
#endif

        DX_CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&dxgiFactory)));

        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        DX_CHECK(dxgiFactory->EnumAdapters1(0, &adapter));

        // ==========================================
        // [NEW] Graphics settings validation
        // ==========================================
        displayManager.queryDisplayModes(adapter.Get());
        settings = displayManager.validate(initialSettings); // settings are now guaranteed safe
        
        // If the validator changed the resolution (e.g. the user entered nonsense),
        // resize the actual Windows window to match the corrected settings
        if (settings.width != initialSettings.width || settings.height != initialSettings.height) {
            SetWindowPos(hwnd, nullptr, 0, 0, settings.width, settings.height, SWP_NOMOVE | SWP_NOZORDER);
        }
        // ==========================================

        DX_CHECK(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3dDevice)));

#if defined(_DEBUG)
        Microsoft::WRL::ComPtr<ID3D12InfoQueue> infoQueue;
        if (SUCCEEDED(d3dDevice.As(&infoQueue))) {
            infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, TRUE);
            infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, TRUE);
        }
#endif

        D3D12MA::ALLOCATOR_DESC allocatorDesc = {};
        allocatorDesc.pDevice = d3dDevice.Get();
        allocatorDesc.pAdapter = adapter.Get();
        DX_CHECK(D3D12MA::CreateAllocator(&allocatorDesc, &allocator));

        if (!dsvHeap.initialize(d3dDevice.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false)) return false;
        
        globalRegistry.initialize(d3dDevice.Get());

        if (!directQueue.initialize(d3dDevice.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT)) return false;

        DXGI_SWAP_CHAIN_DESC1 swapChainDesc = {};
        swapChainDesc.BufferCount = settings.frameCount;
        swapChainDesc.Width = settings.width;
        swapChainDesc.Height = settings.height;
        swapChainDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        swapChainDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        swapChainDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        swapChainDesc.SampleDesc.Count = 1;

        // [NEW] Fullscreen mode descriptor (used to pass the refresh rate)
        DXGI_SWAP_CHAIN_FULLSCREEN_DESC fsDesc = {};
        fsDesc.Windowed = TRUE; // We always start windowed (fullscreen is via Alt+Enter)
        fsDesc.RefreshRate.Numerator = settings.refreshRateNumerator;
        fsDesc.RefreshRate.Denominator = settings.refreshRateDenominator;
        fsDesc.ScanlineOrdering = DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED;
        fsDesc.Scaling = DXGI_MODE_SCALING_UNSPECIFIED;

        Microsoft::WRL::ComPtr<IDXGISwapChain1> tempSwapChain;
        DX_CHECK(dxgiFactory->CreateSwapChainForHwnd(
            directQueue.getNativeQueue(), hwnd, &swapChainDesc, &fsDesc, nullptr, &tempSwapChain));

        tempSwapChain.As(&swapChain);

        // Create the fence for CUDA synchronization
        if (FAILED(d3dDevice->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&simFence)))) {
            return false;
        }

        // Get the NT handle for passing to the other API (CUDA)
        if (FAILED(d3dDevice->CreateSharedHandle(
            simFence.Get(), nullptr, GENERIC_ALL, nullptr, &simFenceHandle))) {
            return false;
        }

        // ==========================================
        // [NEW] Disable DXGI's built-in Alt+Enter
        // ==========================================
        DX_CHECK(dxgiFactory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));

        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();

        createDepthBuffer();
        return true;
    }

    bool graphicsDevice::present() {
        UINT syncInterval = settings.vsync ? 1 : 0;
        HRESULT hr = swapChain->Present(syncInterval, 0);

        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) return false;

        flush(); 
        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
        return true;
    }

    void graphicsDevice::resize(int width, int height) {
        if (width == 0 || height == 0) return;
        
        // [NEW] Protection against spurious triggers
        if (settings.width == width && settings.height == height) return;

        settings.width = width;
        settings.height = height;

        flush();

        DX_CHECK(swapChain->ResizeBuffers(settings.frameCount, width, height, DXGI_FORMAT_R8G8B8A8_UNORM, 0));

        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
    }

    void graphicsDevice::setRenderResolution(int rWidth, int rHeight) {
        settings.renderWidth = rWidth;
        settings.renderHeight = rHeight;
        createDepthBuffer();
    }

    void graphicsDevice::flush() { directQueue.flush(); }
    
    void graphicsDevice::destroy() {
        flush();
       
        allocator.Reset(); 
    }

    ID3D12Device* graphicsDevice::getNativeDevice() const { return d3dDevice.Get(); }
    IDXGISwapChain3* graphicsDevice::getSwapChain() const { return swapChain.Get(); }
    d3d12CommandQueue* graphicsDevice::getMainQueue() { return &directQueue; }
    uint32_t graphicsDevice::getFrameIndex() const { return currentFrameIndex; }
    const graphicsSettings& graphicsDevice::getSettings() const { return settings; }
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