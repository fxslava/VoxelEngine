#include "core/vgTrace.h"
#include "core/graphicsOptions.h"
#include "core/profiler.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/dxHelper.h"
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace rhi {
    namespace presentationProbe {
        void watch(d3d12CommandQueue* queue) noexcept;
        void snapshot(uint64_t& issued, uint64_t& completed) noexcept;

        static long long counter() noexcept {
            LARGE_INTEGER value{};
            QueryPerformanceCounter(&value);
            return value.QuadPart;
        }

        // DXGI queries and file output stay on the window thread. Nested
        // events retain their parent sequence even if they finish first.
        struct Trace {
            FILE* file{};
            graphicsDevice* device{};
            HWND hwnd{};
            UINT creationFlags{};
            bool supported{};
            long long frequency{};
            uint64_t sequence{}, active{}, presents{};
        };
        static thread_local Trace trace;

        static void openTrace(graphicsDevice* device, HWND hwnd) {
            const auto* path = _wgetenv(L"ISOLITH_PRESENT_TRACE");
            if (!path || !*path) return;
            if (_wfopen_s(&trace.file, path, L"wb") || !trace.file) {
                LOG_WARN("[DX12] Cannot open ISOLITH_PRESENT_TRACE");
                return;
            }
            LARGE_INTEGER frequency{};
            QueryPerformanceFrequency(&frequency);
            trace.frequency = frequency.QuadPart;
            trace.device = device;
            trace.hwnd = hwnd;
            watch(device->getMainQueue());
            std::fputs("event,seq,parent_seq,present_number,profiler_frame,pid,tid,utc_filetime_100ns,qpc_hz,"
                       "hwnd,client_ok,client_w,client_h,maximized,minimized,swap_w,swap_h,scene_w,scene_h,"
                       "next_swap_w,next_swap_h,next_scene_w,next_scene_h,buffer,next_buffer,"
                       "vsync,tearing_supported,creation_flags,resize_flags,interval,present_flags,pipeline_frames,"
                       "qpc_begin,qpc_call_begin,qpc_call_end,qpc_wait_begin,qpc_wait_end,qpc_end,"
                       "submitted_before,completed_before,submitted_after_call,completed_after_call,"
                       "frame_signal,wait_target,submitted_after,completed_after,hr,device_reason,"
                       "qpc_query_begin,qpc_query_end,last_hr,last_count,stats_hr,stats_count,"
                       "stats_refresh,stats_sync_refresh,stats_sync_qpc,stats_sync_gpu\n", trace.file);
            std::fflush(trace.file);
        }

        struct Event {
            const char* name;
            graphicsDevice& device;
            const bool enabled, isPresent;
            uint64_t sequence{}, parent{}, ordinal{}, frame{}, wall{};
            uint64_t issued{}, complete{}, callIssued{}, callComplete{}, signal{}, target{};
            long long begin{}, callBegin{}, callEnd{}, waitBegin{}, waitEnd{};
            UINT buffer{}, interval{}, flags{}, resizeFlags{};
            graphicsSettings before{};
            RECT client{};
            BOOL clientOk{}, zoomed{}, iconic{};
            HRESULT hr = E_PENDING;

            Event(const char* type, graphicsDevice& owner, UINT sync, UINT options, bool present = false) noexcept
                : name(type), device(owner), enabled(trace.file && trace.device == &owner), isPresent(present),
                  interval(sync), flags(options) {
                if (!enabled) return;
                parent = trace.active;
                sequence = trace.active = ++trace.sequence;
                ordinal = present ? ++trace.presents : trace.presents;
                frame = vgtrace::frame;
                buffer = device.getFrameIndex();
                before = device.getSettings();
                clientOk = GetClientRect(trace.hwnd, &client);
                zoomed = IsZoomed(trace.hwnd);
                iconic = IsIconic(trace.hwnd);
                snapshot(issued, complete);
                FILETIME time{};
                GetSystemTimePreciseAsFileTime(&time);
                wall = (uint64_t(time.dwHighDateTime) << 32) | time.dwLowDateTime;
                begin = counter();
            }

            void startCall() noexcept {
                if (enabled) callBegin = counter();
            }
            void endCall(HRESULT result) noexcept {
                if (!enabled) return;
                callEnd = counter();
                hr = result;
                snapshot(callIssued, callComplete);
            }
            ~Event() noexcept {
                if (!enabled) return;
                const auto end = counter();
                uint64_t finalIssued{}, finalComplete{};
                snapshot(finalIssued, finalComplete);
                const auto after = device.getSettings();
                const auto next = device.getFrameIndex();
                const auto queryBegin = counter();
                const HRESULT reason = device.getNativeDevice()->GetDeviceRemovedReason();
                UINT count{};
                DXGI_FRAME_STATISTICS stats{};
                HRESULT lastHr = E_PENDING, statsHr = E_PENDING;
                if (isPresent && !parent && SUCCEEDED(reason) && device.getSwapChain()) {
                    lastHr = device.getSwapChain()->GetLastPresentCount(&count);
                    statsHr = device.getSwapChain()->GetFrameStatistics(&stats);
                }
                const auto queryEnd = counter();
                FILE* out = trace.file;
                std::fprintf(out, "%s,%llu,%llu,%llu,%llu,%lu,%lu,%llu,%lld,0x%llx,"
                             "%d,%ld,%ld,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%u,%u,"
                             "%d,%d,0x%x,0x%x,%u,0x%x,%d,%lld,%lld,%lld,%lld,%lld,%lld,"
                             "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,0x%08lx,0x%08lx,"
                             "%lld,%lld,0x%08lx,%u,0x%08lx,%u,%u,%u,%lld,%lld\n",
                             name, sequence, parent, ordinal, frame, GetCurrentProcessId(), GetCurrentThreadId(),
                             wall, trace.frequency, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(trace.hwnd)),
                             clientOk != 0, client.right, client.bottom, zoomed != 0, iconic != 0,
                             before.width, before.height, before.renderWidth, before.renderHeight,
                             after.width, after.height, after.renderWidth, after.renderHeight, buffer, next,
                             before.vsync, trace.supported, trace.creationFlags, resizeFlags, interval, flags, before.pipelineFrames,
                             begin, callBegin, callEnd, waitBegin, waitEnd, end,
                             issued, complete, callIssued, callComplete, signal, target, finalIssued, finalComplete,
                             static_cast<unsigned long>(hr), static_cast<unsigned long>(reason), queryBegin, queryEnd,
                             static_cast<unsigned long>(lastHr), count, static_cast<unsigned long>(statsHr),
                             stats.PresentCount, stats.PresentRefreshCount, stats.SyncRefreshCount,
                             stats.SyncQPCTime.QuadPart, stats.SyncGPUTime.QuadPart);
                if (hr != S_OK || reason != S_OK || !waitEnd || !(ordinal % 16)) std::fflush(out);
                trace.active = parent;
            }
        };
    }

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

        presentationProbe::openTrace(this, hwnd);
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
        if (presentationProbe::trace.device == this) {
            presentationProbe::trace.creationFlags = swapChainDesc.Flags;
            presentationProbe::trace.supported = tearingSupported;
        }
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

        if (presentationProbe::trace.device == this) {
            presentationProbe::Event creation("created", *this, syncInterval(), presentFlags());
            creation.hr = S_OK;
        }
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
        presentationProbe::Event event("present", *this, syncInterval(), presentFlags(), true);
        event.startCall();
        HRESULT hr = swapChain->Present(syncInterval(), presentFlags());
        event.endCall(hr);

        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) return false;

        if (settings.pipelineFrames) {
            frameFences[currentFrameIndex] = directQueue.signal();
            if (event.enabled) event.signal = frameFences[currentFrameIndex];
            currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
            vgtrace::Scope ring("Graphics ring wait",frameFences[currentFrameIndex]);
            if (event.enabled) {
                event.target = frameFences[currentFrameIndex];
                event.waitBegin = presentationProbe::counter();
            }
#if defined(ENGINE_PROFILING)
            static const bool profileRing = core::graphicsOption("ISOLITH_GEO_DISTANCE", 0, 0, 1) != 0;
            if (profileRing) {
                PROFILE_CPU_LANE(core::ProfileLane::Render, "Graphics ring wait");
                directQueue.waitForFence(frameFences[currentFrameIndex]);
            } else
#endif
            directQueue.waitForFence(frameFences[currentFrameIndex]);
            if (event.enabled) event.waitEnd = presentationProbe::counter();
        } else {
            if (event.enabled) event.waitBegin = presentationProbe::counter();
            flush();
            if (event.enabled) event.waitEnd = presentationProbe::counter();
            currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
        }
        return SUCCEEDED(hr);
    }

    void graphicsDevice::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        if (settings.width == width && settings.height == height) return;

        presentationProbe::Event event("resize", *this, syncInterval(), presentFlags());
        settings.width = width;
        settings.height = height;

        flush();

        event.resizeFlags = allowTearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
        event.startCall();
        const HRESULT result = swapChain->ResizeBuffers(settings.frameCount, width, height, DXGI_FORMAT_R8G8B8A8_UNORM,
                                                        event.resizeFlags);
        event.endCall(result);
        DX_CHECK(result);
        logPresentation("resize");

        currentFrameIndex = swapChain->GetCurrentBackBufferIndex();
    }

    void graphicsDevice::setRenderResolution(int rWidth, int rHeight) {
        presentationProbe::Event event("resolution", *this, syncInterval(), presentFlags());
        settings.renderWidth = rWidth;
        settings.renderHeight = rHeight;
        event.startCall();
        createDepthBuffer();
        event.endCall(S_OK);
    }

    void graphicsDevice::flush() {
        presentationProbe::Event event("flush", *this, syncInterval(), presentFlags());
        event.startCall();
        directQueue.flush();
        event.endCall(S_OK);
    }

    void graphicsDevice::destroy() {
        flush();

        if (presentationProbe::trace.device == this) {
            presentationProbe::watch(nullptr);
            std::fclose(presentationProbe::trace.file);
            presentationProbe::trace = {};
        }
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
