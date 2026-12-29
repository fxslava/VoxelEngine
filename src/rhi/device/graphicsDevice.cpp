#include "core/vgTrace.h"
#include "core/graphicsOptions.h"
#include "core/profiler.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/dxHelper.h"
#include <stdexcept>
#include <cstdlib>
#include <string_view>

namespace rhi {
    void graphicsDevice::createDepthBuffer() {
         depthBuffer.destroy();

         if (!depthBuffer.createDepthWithViews(
             d3dDevice.Get(),
             allocator.Get(),
             &dsvHeap,
             settings.renderWidth, settings.renderHeight, DXGI_FORMAT_D32_FLOAT,
             &globalRegistry)) {
             throw std::runtime_error("Failed to create depth texture.");
         }
         depthBuffer.setName("Main_DepthStencil_Texture");
     }

    bool graphicsDevice::initialize(HWND hwnd, const graphicsSettings& initialSettings) {
        settings = initialSettings;
        frameFences.resize(settings.frameCount);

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
        DXGI_ADAPTER_DESC1 desc{};
        DX_CHECK(adapter->GetDesc1(&desc));
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
            throw std::runtime_error("ISOLITH requires a hardware D3D12 adapter. WARP is unsupported.");

        displayManager.queryDisplayModes(adapter.Get());
        settings = displayManager.validate(initialSettings);
        const auto startupVsync = core::graphicsOption("ISOLITH_VSYNC", 2, 0, 1);
        if (startupVsync != 2) settings.vsync = startupVsync != 0;

        if (settings.width != initialSettings.width || settings.height != initialSettings.height) {
            SetWindowPos(hwnd, nullptr, 0, 0, settings.width, settings.height, SWP_NOMOVE | SWP_NOZORDER);
        }

        DX_CHECK(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3dDevice)));

        D3D12_FEATURE_DATA_ARCHITECTURE arch{};
        DX_CHECK(d3dDevice->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch)));
        const char* value = std::getenv("ISOLITH_PROFILE");
        const std::string_view profile = value && *value ? value : "auto";
        if (profile != "auto" && profile != "integrated" && profile != "authored")
            throw std::invalid_argument("ISOLITH_PROFILE must be auto, integrated or authored");
        integrated = profile == "integrated" || (profile == "auto" && arch.UMA);
        LOG_INFO("[DX12] {} vendor={:04x} device={:04x} UMA={} coherent={} profile={}",
                 core::wstringToString(desc.Description), desc.VendorId, desc.DeviceId,
                 arch.UMA, arch.CacheCoherentUMA, integrated ? "integrated" : "authored");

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
        // This creation flag is fixed for the swap chain's lifetime, including
        // ResizeBuffers. Enable it even when the editor starts synchronized so
        // a live switch to interval zero can use it without rebuilding the chain.
        Microsoft::WRL::ComPtr<IDXGIFactory5> factory;
        BOOL supported = FALSE;
        tearingSupported = SUCCEEDED(dxgiFactory.As(&factory)) &&
            SUCCEEDED(factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                                                    &supported, sizeof(supported))) && supported;
        allowTearing = core::graphicsOption("ISOLITH_TEARING", 1, 0, 1) && tearingSupported;
        if (allowTearing) swapChainDesc.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;

        DXGI_SWAP_CHAIN_FULLSCREEN_DESC fsDesc = {};
        fsDesc.Windowed = TRUE;
        fsDesc.RefreshRate.Numerator = settings.refreshRateNumerator;
        fsDesc.RefreshRate.Denominator = settings.refreshRateDenominator;
        fsDesc.ScanlineOrdering = DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED;
        fsDesc.Scaling = DXGI_MODE_SCALING_UNSPECIFIED;

        Microsoft::WRL::ComPtr<IDXGISwapChain1> tempSwapChain;
        DX_CHECK(dxgiFactory->CreateSwapChainForHwnd(
            directQueue.getNativeQueue(), hwnd, &swapChainDesc, &fsDesc, nullptr, &tempSwapChain));

        DX_CHECK(tempSwapChain.As(&swapChain));
        logPresentation(startupVsync == 2 ? "startup" : "ISOLITH_VSYNC");

        if (FAILED(d3dDevice->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&simFence)))) {
            return false;
        }

        if (FAILED(d3dDevice->CreateSharedHandle(
            simFence.Get(), nullptr, GENERIC_ALL, nullptr, &simFenceHandle))) {
            return false;
        }

        DX_CHECK(dxgiFactory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));

        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();

        createDepthBuffer();
        return true;
    }

    void graphicsDevice::logPresentation(const char* reason) const {
        LOG_INFO("[DX12] Present interval {} allowTearing {} buffers {} vsync={} "
                 "syncInterval={} presentFlags={:#x} tearingSupported={} swapChainTearing={} "
                 "frameLimiter=none source={}",
                 syncInterval(), tearingActive(), settings.frameCount, settings.vsync,
                 syncInterval(), presentFlags(), tearingSupported, allowTearing, reason);
    }

    void graphicsDevice::setVsync(bool state) {
        if (state == settings.vsync) return;
        settings.vsync = state;
        logPresentation("runtime");
    }

    bool graphicsDevice::present() {
        vgtrace::mark("Swap present",currentFrameIndex);
        HRESULT hr = swapChain->Present(syncInterval(), presentFlags());

        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) return false;

        if (settings.pipelineFrames) {
            frameFences[currentFrameIndex] = directQueue.signal();
            currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
            vgtrace::Scope ring("Graphics ring wait",frameFences[currentFrameIndex]);
#if defined(ENGINE_PROFILING)
            static const bool profileRing = core::graphicsOption("ISOLITH_GEO_DISTANCE", 0, 0, 1) != 0;
            if (profileRing) {
                PROFILE_CPU_LANE(core::ProfileLane::Render, "Graphics ring wait");
                directQueue.waitForFence(frameFences[currentFrameIndex]);
            } else
#endif
            directQueue.waitForFence(frameFences[currentFrameIndex]);
        } else {
            flush();
            currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
        }
        return SUCCEEDED(hr);
    }

    void graphicsDevice::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        if (settings.width == width && settings.height == height) return;

        settings.width = width;
        settings.height = height;

        flush();

        DX_CHECK(swapChain->ResizeBuffers(settings.frameCount, width, height, DXGI_FORMAT_R8G8B8A8_UNORM,
                                          allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0));
        logPresentation("resize");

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
