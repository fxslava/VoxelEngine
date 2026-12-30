#include "editor/contentDirectory.h"
#include "renderer/dx12Renderer.h"
#include "dxcompute/renderPacket.h"
#include "core/window.h"
#include "core/logger.h"
#include "editor/headlessRoute.h"
#include <d3d12sdklayers.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <filesystem>
#include <memory>
#include "dxcompute/virtualGeometry.h"
#include "dxcompute/density.h"
#include "assets/assetManager.h"
#include <imgui.h>
#include <chrono>
#include <thread>
#include <future>

#include "editor/nativeEntry.h"

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;
namespace dxcompute {
    void importMountain(rhi::graphicsDevice&, const fs::path&);
}

struct Options {
    fs::path scene = "assets/scenes/Mountain.scene";
    fs::path capture;
    unsigned width = 1280, height = 720;
    unsigned frames = 0;
    DirectX::XMFLOAT3 fixedEye{};
    float pitch = 0.6f, pivot = 1000;
    bool fixed = false;
    bool debug = false, importOnly = false, headless = false;
};

Options parse(int argc, wchar_t** argv) {
    Options opts;
    bool customSize = false;
    for (int i=1; i<argc; ++i) {
        const std::wstring arg = argv[i];
        auto next = [&]() {
            if (++i >= argc) throw std::invalid_argument("Missing option value");
            return argv[i];
        };
        if (arg == L"--scene") opts.scene = next();
        else if (arg == L"--no-splash") continue;
        else if (arg == L"--headless") opts.headless = true;
        else if (arg == L"--headless-camera") {
            opts.fixedEye = {std::stof(next()),std::stof(next()),std::stof(next())};
            opts.headless = opts.fixed = true;
        }
        else if (arg == L"--headless-pitch") opts.pitch = std::stof(next());
        else if (arg == L"--headless-pivot") opts.pivot = std::stof(next());
        else if (arg == L"--debug-layer") opts.debug = true;
        else if (arg == L"--import-mountain") opts.importOnly = true;
        else if (arg == L"--capture-dir") opts.capture = next();
        else if (arg == L"--exit-after-frame") {
            opts.frames = std::stoul(next());
            opts.headless = true;
        } else if (arg == L"--headless-size") {
            opts.width = std::stoul(next());
            opts.height = std::stoul(next());
            customSize = opts.headless = true;
        } else throw std::invalid_argument("Unknown DX12 option " + core::wstringToString(arg));
    }
    if (opts.headless && !customSize) { opts.width = 1920; opts.height = 1080; }
    if (!opts.width || opts.width>8192 || !opts.height || opts.height>8192)
        throw std::invalid_argument("Invalid viewport");
    if (fs::exists(opts.scene)) opts.scene = fs::absolute(opts.scene);
    if (!opts.capture.empty()) opts.capture = fs::absolute(opts.capture);
    return opts;
}

bool report(ID3D12InfoQueue* info) {
    if (!info) return true;
    bool ok = true;
    for (UINT64 i=0; i<info->GetNumStoredMessages(); ++i) {
        SIZE_T bytes = 0;
        info->GetMessage(i, nullptr, &bytes);
        std::vector<char> buf(bytes);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        DX_CHECK(info->GetMessage(i,msg,&bytes));
        if (msg->Severity <= D3D12_MESSAGE_SEVERITY_WARNING)
            LOG_WARN("D3D12 #{} {}", unsigned(msg->ID), msg->pDescription);
        if (msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR) ok = false;
    }
    info->ClearStoredMessages();
    return ok;
}

void run(core::window& window, renderer::dx12Renderer& renderer, const Options& opts, ID3D12InfoQueue* info) {
    auto& device = *renderer.getDevice();
    core::AssetManager assets;
    assets.initialize(&device,renderer.getStager(),0);
    dxcompute::VirtualGeometryManager geometry;
    const auto sceneName = opts.scene.string();
    auto load = std::async(std::launch::async,[&] { geometry.initialize(device,opts.scene); });
    bool keepRunning = true;
    while (load.wait_for(std::chrono::milliseconds(8)) != std::future_status::ready)
        keepRunning = window.processMessages() && keepRunning;
    load.get();
    if (!keepRunning) return;
    renderer.initializePipelines(&assets,&geometry.packet);
    if (fs::equivalent(opts.scene,"assets/scenes/Mountain.scene")) {
        // The imported layer uses the matching surface material. Texture
        // samples never affect residency, positions or the MC case index.
        const auto color = assets.loadTextureAsync("file://assets/Mountain_Albedo.png");
        const auto normal = assets.loadTextureAsync("file://assets/Mountain_Norm.png");
        auto pending = [](const auto& h) {
            return h->state == core::AssetState::LoadingCPU || h->state == core::AssetState::UploadingGPU;
        };
        bool open = true;
        while (pending(color) || pending(normal)) {
            open = window.processMessages() && open;
            assets.update();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!open) return;
        if (color->state == core::AssetState::Ready && normal->state == core::AssetState::Ready) {
            geometry.packet.albedo = color->textureIndex;
            geometry.packet.normal = normal->textureIndex;
        } else LOG_WARN("Mountain surface textures unavailable");
    }
    auto grid = renderer.getGridSettings();
    grid.enabled = false;
    renderer.setGridSettings(grid);
    entt::registry registry;
    auto& camera = registry.emplace<core::CameraComponent>(registry.create());
    camera.isMain = camera.isActive = true;
    editor::EditorCamera eye;
    editor::route::apply(eye,fs::equivalent(opts.scene,"assets/scenes/Mountain.scene") ? 900 : 0);
    eye.setViewportSize(opts.width,opts.height);
    eye.setFlySpeed(55);
    auto last = std::chrono::steady_clock::now();
    for (unsigned frame = 1; window.processMessages() && (!opts.frames || frame <= opts.frames); ++frame) {
        renderer.beginFrame();
        auto now = std::chrono::steady_clock::now();
        if (opts.fixed) eye.setPose(opts.fixedEye,0,opts.pitch,opts.pivot);
        else if (opts.headless) editor::route::apply(eye,frame);
        else if (GetForegroundWindow() == window.getHandle()) {
            auto& io = ImGui::GetIO();
            if (io.MouseDown[1]) eye.look(io.MouseDelta.x,io.MouseDelta.y);
            if (io.MouseWheel) eye.adjustSpeed(io.MouseWheel);
            auto key = [](int vk) { return (GetAsyncKeyState(vk)&0x8000) ? 1.f : 0.f; };
            eye.fly(key('D')-key('A'),key('E')-key('Q'),key('W')-key('S'),
                    std::min(0.1f,std::chrono::duration<float>(now-last).count()), key(VK_SHIFT)!=0);
        }
        last = now;
        auto pos = eye.getPosition();
        auto target = eye.getPivot();
        camera.cam.setPosition(pos.x,pos.y,pos.z);
        camera.cam.lookAt(target.x,target.y,target.z);
        camera.cam.setPerspective(eye.getFovY(),float(opts.width)/opts.height,eye.getNearPlane(),eye.getFarPlane());
        uint64_t signal = geometry.tick(pos, sceneName);
        if (!opts.capture.empty() && (frame == 240 || frame == 540 || frame == opts.frames)) {
            fs::create_directories(opts.capture);
            renderer.captureNextFrame((opts.capture / ("frame-" + std::to_string(frame) + ".png")).string());
        }
        if (!renderer.render(registry,0,signal)) throw std::runtime_error("Present failed");
        if (!report(info)) throw std::runtime_error("D3D12 validation failed");
    }
    geometry.finish();
    assets.destroy();
}

void enableDiagnostics(bool layer, bool validate) {
    if (layer) {
        ComPtr<ID3D12Debug> debug;
        DX_CHECK(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)));
        debug->EnableDebugLayer();
        LOG_INFO("D3D12 debug layer enabled");
        if (validate) {
            ComPtr<ID3D12Debug1> gpu;
            DX_CHECK(debug.As(&gpu));
            gpu->SetEnableGPUBasedValidation(TRUE);
            LOG_INFO("D3D12 GPU-based validation enabled");
        }
    }
    ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred)))) {
        dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        ComPtr<ID3D12DeviceRemovedExtendedDataSettings1> contexts;
        if (SUCCEEDED(dred.As(&contexts)))
            contexts->SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        LOG_INFO("DRED breadcrumbs and page faults enabled, contexts={}",bool(contexts));
    } else LOG_WARN("DRED unavailable");
}

namespace {
int runSession(int argc, wchar_t** argv) {
    editor::selectContentDirectory();
    core::Logger::init();
    ComPtr<ID3D12InfoQueue> info;
    try {
        // A scene name must never select the legacy read-only viewer.
        bool mountain = false, debugRequested = false, gpuValidation = false;
        const char* setting = std::getenv("ISOLITH_DRED");
        bool dred = setting && std::string_view(setting)=="1";
        for (int i = 1; i < argc; ++i) {
            const std::wstring_view arg = argv[i];
            if (arg == L"--import-mountain") mountain = true;
            if (arg == L"--debug-layer") debugRequested = true;
            if (arg == L"--gpu-validation") gpuValidation = debugRequested = true;
            if (arg == L"--dred") dred = true;
        }
        if (!mountain) {
            // engine.log is replaced at next launch. Keep a bounded, flushed
            // error history even when diagnostics were not requested.
            auto history = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
                "logs/dx12-errors.log", 2*1024*1024, 3);
            history->set_level(spdlog::level::err);
            history->set_pattern("[%Y-%m-%d %T] [pid %P] %v");
            core::Logger::getCoreLogger()->sinks().push_back(history);
            if (debugRequested || dred) {
                auto trace = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
                    "logs/dx12-session.log", 8*1024*1024, 2);
                trace->set_pattern("[%Y-%m-%d %T.%e] [pid %P thread %t] %v");
                core::Logger::getCoreLogger()->sinks().push_back(trace);
                core::Logger::getCoreLogger()->flush_on(spdlog::level::info);
                dxcompute::traceDensityDispatches = true;
                enableDiagnostics(debugRequested,gpuValidation);
            }
            // ComPtr overloads operator&. Its proxy would also wrap the null
            // branch and dereference it when converting back to ComPtr*.
            const int result = editor::runNativeEditor(debugRequested ? std::addressof(info) : nullptr);
            if (!report(info.Get())) return 2;
            LOG_INFO("DX12 editor finished with status {}", result);
            return result;
        }
        auto opts = parse(argc,argv);
        auto root = fs::path(core::getAssetFullPath(L"")).parent_path();
        if (!fs::is_regular_file(root / "config/isolith.version")) {
            while (!fs::exists(root / "assets/scenes/Mountain.scene") && root != root.root_path())
                root = root.parent_path();
            if (root != root.root_path()) fs::current_path(root);
        }
        if (opts.debug) enableDiagnostics(true,false);
        core::window window(opts.width, opts.height);
        if (!window.initialize("ISOLITH Editor  |  DX12 Compute")) throw std::runtime_error("Window setup failed");
        renderer::dx12Renderer renderer;
        rhi::graphicsSettings settings;
        settings.width = settings.renderWidth = opts.width;
        settings.height = settings.renderHeight = opts.height;
        settings.vsync = !opts.headless;
        settings.pipelineFrames = true;
        renderer.initialize(window.getHandle(),settings);
        auto* dev = renderer.getDevice();
        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter1> adapter;
        DXGI_ADAPTER_DESC1 desc{};
        DX_CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        DX_CHECK(factory->EnumAdapterByLuid(dev->getNativeDevice()->GetAdapterLuid(),IID_PPV_ARGS(&adapter)));
        DX_CHECK(adapter->GetDesc1(&desc));
        LOG_INFO("DX12 Compute | {} | viewport {} x {}",core::wstringToString(desc.Description),opts.width,opts.height);
        if (opts.debug) DX_CHECK(dev->getNativeDevice()->QueryInterface(IID_PPV_ARGS(&info)));
        window.setRenderer(&renderer);
        bool keepRunning = true;
        if (opts.importOnly || fs::equivalent(opts.scene,"assets/scenes/Mountain.scene")) {
            auto bake = std::async(std::launch::async,[&] { dxcompute::importMountain(*dev, "assets"); });
            while (bake.wait_for(std::chrono::milliseconds(8)) != std::future_status::ready)
                keepRunning = window.processMessages() && keepRunning;
            bake.get();
        }
        if (keepRunning && !opts.importOnly) run(window,renderer,opts,info.Get());
        renderer.destroy();
        if (!report(info.Get())) return 2;
        LOG_INFO("DX12 session finished");
        return 0;
    } catch (const std::exception& e) {
        LOG_ERROR("DX12 session failed: {}",e.what());
        report(info.Get());
        throw;
    }
}
}

int wmain(int argc, wchar_t** argv) {
    bool interactive = true;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view arg = argv[i];
        if (arg.find(L"--headless") == 0 || arg.find(L"--exercise-") == 0 ||
            arg == L"--exit-after-frame" || arg == L"--import-mountain" ||
            arg == L"--save-scene" || arg == L"--capture-dir" || arg == L"--profile-dump" ||
            arg == L"--voxelize-layer")
            interactive = false;
    }

    int status = 1;
    std::wstring message = L"The editor could not complete the DX12 session.";
    try {
        status = runSession(argc, argv);
    } catch (const std::exception& e) {
        message = core::stringToWstring(e.what());
        std::fprintf(stderr, "%s\n", e.what());
    }
    if (status && interactive) {
        if (core::Logger::getCoreLogger())
            message += L"\n\nSee " + (fs::current_path() / "logs/engine.log").wstring();
        MessageBoxW(nullptr, message.c_str(), L"ISOLITH Editor", MB_OK | MB_ICONERROR);
    }
    return status;
}
