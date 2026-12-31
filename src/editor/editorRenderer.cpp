#include "core/vgTrace.h"
#include "compute/svo/wave41Trace.h"
#include "editor/editorRenderer.h"
#include "editor/input/sectionReplay.h"
#ifdef VOXEL_DX12_ONLY
#include "editor/materialPreviewPass.h"
#ifdef ISOLITH_GRAPH_RUNTIME
#include "graph/Render.h"
#endif
#endif
#include "editor/input/cinematicPresets.h"
#include "editor/input/shortcutReplay.h"
#include "editor/input/splineReplay.h"
#include "renderer/frameCapture.h"
#include "core/graphicsOptions.h"

#include "renderer/passes/hybridPipeline.h"

#include "assets/systemAssetFactory.h"
#include "core/logger.h"
#include "core/lightingSettings.h"
#include "renderer/vertex.h"
#include "rhi/dxHelper.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <imgui_impl_dx12.h>
#include <imgui_impl_win32.h>

#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace {
#ifdef VOXEL_DX12_ONLY
    editor::materialPreview::PreviewPass previewPass;
#endif
    constexpr DXGI_FORMAT kSwapChainFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

    constexpr DXGI_FORMAT kSceneFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

    constexpr DXGI_FORMAT kSceneDepthFormat = DXGI_FORMAT_D32_FLOAT;

    constexpr float kUiClearColor[4] = { 0.055f, 0.055f, 0.063f, 1.0f };

    std::mutex g_imguiSrvMutex;
    std::unordered_map<SIZE_T, rhi::bindlessIndex> g_imguiSrvDescriptors;

    void imguiSrvAlloc(ImGui_ImplDX12_InitInfo* info,
                       D3D12_CPU_DESCRIPTOR_HANDLE* outCpuHandle,
                       D3D12_GPU_DESCRIPTOR_HANDLE* outGpuHandle) {
        auto* registry = static_cast<rhi::bindlessRegistry*>(info->UserData);
        const rhi::bindlessIndex index = registry->allocate();

        *outCpuHandle = registry->getCpuHandle(index);
        *outGpuHandle = registry->getGpuHandle(index);

        std::lock_guard<std::mutex> lock(g_imguiSrvMutex);
        g_imguiSrvDescriptors[outCpuHandle->ptr] = index;
    }

    void imguiSrvFree(ImGui_ImplDX12_InitInfo* info,
                      D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle,
                      D3D12_GPU_DESCRIPTOR_HANDLE ) {
        auto* registry = static_cast<rhi::bindlessRegistry*>(info->UserData);

        std::lock_guard<std::mutex> lock(g_imguiSrvMutex);
        auto it = g_imguiSrvDescriptors.find(cpuHandle.ptr);
        if (it == g_imguiSrvDescriptors.end()) return;

        registry->free(it->second);
        g_imguiSrvDescriptors.erase(it);
    }
}

namespace editor {
    void EditorRenderer::initialize(HWND hwnd, const rhi::graphicsSettings& settings) {
        editorWindow = hwnd;
        pendingResize = true;
        DX_CHECK(device.initialize(hwnd, settings) ? S_OK : E_FAIL);
        lighting::preview = lighting::LightingPreview::fromEnvironment(device.integratedProfile());

        const uint32_t frameCount = settings.frameCount;

        constexpr uint32_t kRtvsPerGraphFrame = 36; // Includes AO, exposure tiles and both bloom chains
        const uint32_t rtvCount = frameCount + 1 + ThumbnailCache::kMaxTargets
                                + renderer::renderTargetManager::suggestedRtvBudget(kRtvsPerGraphFrame);
        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, rtvCount, false);

        dsvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 16, false);

        backBuffers.resize(frameCount);
        attachBackBuffers();

        frameLists.resize(frameCount);
        for (uint32_t i=0; i<frameCount; ++i) {
            if (!frameLists[i].initialize(device.getNativeDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT, 1))
                throw std::runtime_error("Cannot initialize editor frame list");
            const auto name = L"Editor frame slot " + std::to_wstring(i);
            frameLists[i].getGraphicsCommandList()->SetName(name.c_str());
        }
        device.getMainQueue()->getNativeQueue()->SetName(L"Editor graphics");

        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024) ? S_OK : E_FAIL);

        pipelineManager.initialize(device.getNativeDevice(), &assetSource);
        initThumbnailPipeline();

        rtManager.initialize(device.getNativeDevice(), device.getAllocator(),
                             device.getMainQueue(), &rtvHeap, device.getRegistry());
        frameGraph.initialize(&rtManager);

        // The optional timeline adds pass setup, per-cascade and probe subranges.
        const bool details = vgtrace::stream() || core::graphicsOption("ISOLITH_GRASS_PROFILE",0,0,1);
        gpuProfiler.initialize(device.getNativeDevice(), device.getMainQueue(), details ? 192 : 48, frameCount);
        frameGraph.setGpuProfiler(&gpuProfiler);

        DX_CHECK(staging.initialize(&device, &pipelineManager, 64ull * 1024 * 1024) ? S_OK : E_FAIL);

        assets.initialize(&device, &staging, 0);

        core::SystemAssetFactory::buildFallbacks(&device, &staging, &assets);
        if (const auto fallback = assets.getAsset("sys://textures/fallback")) {
            assets.setFallbackTextureIndex(fallback->textureIndex.load());
        }

        materials.initialize(&assets);

        thumbnails.initialize(&device, &rtvHeap, &dsvHeap, &dynamicBuffers,
                              &assets, &materials,
                              thumbnailPso.Get(), pipelineManager.getGlobalRootSignature());

        initImGui(hwnd);

        if (!resizeSceneTarget(core::sceneDimension(settings.renderWidth),
                               core::sceneDimension(settings.renderHeight)))
            throw std::runtime_error("Editor viewport initialization failed");

        device.flush();
    }

    void EditorRenderer::initializePipelines(core::AssetManager* ,
                                             compute::render::VoxelRenderManager* vManager) {
        voxelRenderer = vManager;

        activePipeline = std::make_unique<renderer::HybridPipeline>(renderer::OutputTarget::Offscreen);
        activePipeline->buildPipeline(vManager);
        activePipeline->initialize(&device, pipelineManager.getGlobalRootSignature(), &pipelineManager);

        device.flush();

        LOG_INFO("[Editor] Deferred pipeline built{}.",
                 vManager ? " with the voxel pass" : " without voxels (no CUDA)");
    }

    void EditorRenderer::initThumbnailPipeline() {
        const std::wstring path = core::getAssetFullPath(L"shaders/editor_mesh.hlsl");

        const std::vector<D3D12_INPUT_ELEMENT_DESC> inputLayout = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TANGENT",  0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        thumbnailPso = pipelineManager.getGraphicsPSO("EditorThumbnailMeshPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            inputLayout,
            { kSceneFormat },
            kSceneDepthFormat,
            rhi::RenderStateDesc::Opaque()
        );
    }

    void EditorRenderer::initImGui(HWND hwnd) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();

        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;

        io.ConfigDockingWithShift = false;

#ifdef VOXEL_DX12_ONLY
        io.IniFilename = "editorLayoutDx12.ini";
#else
        io.IniFilename = "editorLayout.ini";
#endif

        if (!ImGui_ImplWin32_Init(hwnd)) throw std::runtime_error("ImGui_ImplWin32_Init failed");

        ImGui_ImplDX12_InitInfo initInfo;
        initInfo.Device               = device.getNativeDevice();
        initInfo.CommandQueue         = device.getMainQueue()->getNativeQueue();
        initInfo.NumFramesInFlight    = static_cast<int>(device.getSettings().frameCount);
        initInfo.RTVFormat            = kSwapChainFormat;
        initInfo.DSVFormat            = DXGI_FORMAT_UNKNOWN;
        initInfo.UserData             = device.getRegistry();
        initInfo.SrvDescriptorHeap    = device.getRegistry()->getHeap();
        initInfo.SrvDescriptorAllocFn = &imguiSrvAlloc;
        initInfo.SrvDescriptorFreeFn  = &imguiSrvFree;

        if (!ImGui_ImplDX12_Init(&initInfo)) {
            throw std::runtime_error("ImGui_ImplDX12_Init failed");
        }

        imguiInitialized = true;
    }

    void EditorRenderer::attachBackBuffers() {
        for (uint32_t i = 0; i < backBuffers.size(); ++i) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            DX_CHECK(device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer)));

            backBuffers[i].attachExternalRenderTarget(
                device.getNativeDevice(), backBuffer, &rtvHeap, kSwapChainFormat);
        }
    }

    bool EditorRenderer::resizeSceneTarget(uint32_t width, uint32_t height) {
        if (width == 0 || height == 0) return false;
        if (sceneTarget.isValid() && sceneTarget.getWidth() == width && sceneTarget.getHeight() == height) {
            return true;
        }

        if (width > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
            height > D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION) return false;

        // ImGui has submitted the last image referencing this SRV. Wait
        // before recycling any descriptor, and stop if removal ended the wait.
        device.flush();
        DX_CHECK(device.getNativeDevice()->GetDeviceRemovedReason());
#ifdef VOXEL_DX12_ONLY
        if (voxelRenderer) voxelRenderer->resetFeedback();
#endif
        frameGraph.clear();
        sceneTarget.destroy();
        rtManager.retireAllTransients();

        device.setRenderResolution(static_cast<int>(width), static_cast<int>(height));

        D3D12_CLEAR_VALUE clearValue = {};
        clearValue.Format = kSceneFormat;
        // The graph clears imported render targets with its default texture descriptor.
        const renderer::textureDesc imported{};
        std::memcpy(clearValue.Color, imported.clearColor, sizeof(clearValue.Color));

        const bool created = sceneTarget.createTexture2DWithViews(
            device.getNativeDevice(),
            device.getAllocator(),
            device.getRegistry(),
            &rtvHeap,
            width, height,
            kSceneFormat,
             false,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            &clearValue);

        if (!created) {
            LOG_ERROR("[Editor] Failed to allocate the {}x{} viewport render target.", width, height);
            return false;
        }

        sceneTarget.setName("EditorSceneTarget");

        return true;
    }

    ImTextureID EditorRenderer::getSceneTextureId() {
        if (!sceneTarget.isValid() || !sceneTarget.getSrv().isValid()) return 0;
        return static_cast<ImTextureID>(device.getRegistry()->getGpuHandle(sceneTarget.getSrv()).ptr);
    }

    void EditorRenderer::beginFrame() {
        applyPendingResize();
        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        if (replay) {
            // Deterministic validation input stays inside this editor instance.
            auto& io=ImGui::GetIO();
            io.ClearEventsQueue();
            if (!strokeReplay.route.empty()) {
                strokeReplay.enqueue(io,replayPoint);
                strokeReplay={};
            } else if (splineFrame >= 0) {
                SplineReplay::enqueue(io, splineFrame, replayPoint);
                splineFrame = -1;
            } else if (shortcutFrame >= 0) {
                if (cameraReplay) {
                    io.AddMousePosEvent(replayPoint.x, replayPoint.y);
                    io.AddMouseButtonEvent(0, shortcutFrame == 10);
                    io.AddKeyEvent(ImGuiKey_L, shortcutFrame == 24);
                    io.AddKeyEvent(ImGuiKey_F6, shortcutFrame == 32);
                } else shortcutReplay::enqueue(io, shortcutFrame, replayPoint);
                shortcutFrame = -1;
            } else {
                io.AddKeyEvent(ImGuiKey_9,replayClay);
                io.AddKeyEvent(ImGuiMod_Alt,replayInvert);
                io.AddMousePosEvent(replayPoint.x,replayPoint.y);
                io.AddMouseButtonEvent(0,replayDown);
                io.AddMouseButtonEvent(1,replayRight);
                io.AddKeyEvent(ImGuiKey_D,replayRight);
#ifdef VOXEL_DX12_ONLY
                sectionReplay().enqueueBrush(io);
#endif
            }
            replay=false;
        }
        ImGui::NewFrame();
    }

    void EditorRenderer::renderScene(entt::registry& registry, rhi::gpuResource** sunDepth) {
        if (!sceneTarget.isValid() || !activePipeline) return;

        const uint32_t frameIndex = device.getFrameIndex();
        const uint32_t width  = sceneTarget.getWidth();
        const uint32_t height = sceneTarget.getHeight();

        renderer::RenderContext ctx;
        ctx.captureSunDepth = sunDepth;
        if (sunDepth) ctx.captureOutput = &capturePath;
        ctx.device         = &device;
        ctx.dynamicBuffers = &dynamicBuffers;
        ctx.registry       = &registry;
        ctx.materials      = &materials;

        ctx.viewMatrix = viewMatrix;
        ctx.projMatrix = projMatrix;
        ctx.prevViewMatrix = prevViewMatrix;
        ctx.prevProjMatrix = prevProjMatrix;

        ctx.frameIndex         = frameIndex;
        ctx.absoluteFrameCount = absoluteFrameCount++;

        ctx.renderWidth   = width;
        ctx.renderHeight  = height;
        ctx.displayWidth  = width;
        ctx.displayHeight = height;

        ctx.currentBackBuffer = &sceneTarget;
        ctx.currentRtv        = sceneTarget.getRtv().cpuHandle;
        ctx.grid              = gridSettings;
        ctx.grass             = grassSettings;
        ctx.cursor            = cursorBox;
        ctx.debugBoxes        = debugBoxes;
        ctx.worldPosProbe     = worldPosProbe;
        ctx.viewMode          = viewMode;

        activePipeline->addToGraph(frameGraph, ctx);

        if (!frameGraph.compile()) throw std::runtime_error("Editor render graph compilation failed");
        frameGraph.execute(&frameLists[frameIndex]);

        frameGraph.clear();

        prevViewMatrix = viewMatrix;
        prevProjMatrix = projMatrix;
    }

    struct EditorRenderer::ViewportCapture {
        renderer::FrameCapture readback;
        std::string path;
        unsigned width = 0;
        uint64_t fence = 0;
        std::promise<void> done;
        // Last member, joins the worker before releasing the readback on shutdown.
        std::future<void> encoder;
    };

    std::future<void> EditorRenderer::captureViewport(const std::string& path, unsigned maxWidth) {
        if (viewportCapture) throw std::runtime_error("Viewport capture busy");
        if (!sceneTarget.isValid() || !activePipeline) throw std::runtime_error("No viewport");
        auto request = std::make_shared<ViewportCapture>();
        request->path = path;
        request->width = maxWidth;
        viewportCapture = request;
        return request->done.get_future();
    }

    bool EditorRenderer::render(entt::registry& registry, uint64_t waitValue, uint64_t signalValue) {
        const auto* sceneLighting = registry.ctx().find<LightingSettings>();
        gLightingSettings = sceneLighting ? *sceneLighting : LightingSettings{};
        lighting::preview.apply(gLightingSettings);
        if (gShadowReview.filter >= 0) gLightingSettings.pcf = gShadowReview.filter;
        // A non-composite view bypasses TAA accumulation, bloom and metering.
        if (gShadowReview.view) gLightingSettings.view = 13;
        if (absoluteFrameCount == 0) {
            const auto& s = gLightingSettings;
            LOG_INFO("[Lighting] preview cap={} shadows={}x{} grid={} atlasMiB={} updates={} volume={} AO={}x{} half={} bloom divisor={}",
                     lighting::preview.limited, s.resolution, s.cascades, s.captureGrid, s.probeMemoryMB,
                     s.updateBudget, s.cine.volumeSteps, s.cine.aoSlices, s.cine.aoSteps, s.cine.aoHalf, s.bloomDivisor);
        }
        // Only override the frame snapshot. Re-enabling restores the scene's view and budgets.
        if (!gLightingSettings.enabled) {
            gLightingSettings.shadows = gLightingSettings.gi = false;
            gLightingSettings.view = 1;
        }
        if (waitValue   > 0) waitSimValue   = waitValue;
        if (signalValue > 0) signalSimValue = signalValue;

        PROFILE_CPU_LANE(core::ProfileLane::Render, "EditorRenderer::render");

        // Harvest the blocks whose fences have passed before opening this frame's. Nothing
        // in here waits: a block that is not ready is simply skipped and retried.
        gpuProfiler.collect();
        if (auto* job = viewportCapture.get(); job && job->fence) {
            if (job->encoder.valid()) {
                if (job->encoder.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                    viewportCapture.reset();
            } else if (device.getMainQueue()->isFenceComplete(job->fence)) {
                try {
                    job->encoder = std::async(std::launch::async, [job] {
                        try {
                            job->readback.savePngAfterFence(job->path, job->width);
                            job->done.set_value();
                        } catch (...) { job->done.set_exception(std::current_exception()); }
                    });
                } catch (...) {
                    job->done.set_exception(std::current_exception());
                    viewportCapture.reset();
                }
            }
        }

        {
            PROFILE_CPU_LANE(core::ProfileLane::Render, "ImGui::Render");
            ImGui::Render();
        }

        const uint32_t frameIndex = device.getFrameIndex();
        if (frameIndex >= backBuffers.size()) return false;

        auto& frameList = frameLists[frameIndex];
        frameList.reset(0);
        dynamicBuffers.reset(frameIndex);

        ID3D12GraphicsCommandList* nativeList = frameList.getGraphicsCommandList();
        ID3D12DescriptorHeap* heaps[] = { device.getRegistry()->getHeap() };
        nativeList->SetDescriptorHeaps(1, heaps);

        vgtrace::CommandScope recorded;
        recorded.graphics = true;
        rhi::gpuResource* sunDepth=nullptr;
        gpuProfiler.beginFrame(core::Profiler::get().currentFrame(), nativeList);
#ifdef ISOLITH_GRAPH_RUNTIME
        sg::render(device,pipelineManager,dynamicBuffers,frameList,frameIndex);
#endif

        {
            PROFILE_CPU_LANE(core::ProfileLane::Render, "Thumbnails");
            PROFILE_GPU_D3D12(&gpuProfiler, "Thumbnails", nativeList);
            thumbnails.render(frameList, frameIndex);
        }

        {
            PROFILE_CPU_LANE(core::ProfileLane::Render, "Scene graph");
            PROFILE_GPU_D3D12(&gpuProfiler, "Scene", nativeList);
            renderScene(registry, capturePath.empty() ? nullptr : &sunDepth);
        }

        {
            PROFILE_CPU_LANE(core::ProfileLane::Render, "Editor UI");
            PROFILE_GPU_D3D12(&gpuProfiler, "Editor UI", nativeList);
#ifdef VOXEL_DX12_ONLY
            previewPass.render(device,pipelineManager,dynamicBuffers,frameList,frameIndex);
#endif

            rhi::gpuTexture& backBuffer = backBuffers[frameIndex];
            frameList.transitionBarrier(&backBuffer, D3D12_RESOURCE_STATE_RENDER_TARGET);
            frameList.clearRenderTarget(backBuffer.getRtv(), kUiClearColor);

            D3D12_CPU_DESCRIPTOR_HANDLE rtv = backBuffer.getRtv().cpuHandle;
            nativeList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
            auto* data = ImGui::GetDrawData();
            if (vgtrace::recording && data) {
                uint64_t commands = 0;
                for (int i=0; i<data->CmdListsCount; ++i) commands += data->CmdLists[i]->CmdBuffer.Size;
                vgtrace::mark("ImGui commands",commands);
            }
            {
                rhi::GraphicsDetail gui(nativeList, "ImGui");
                ImGui_ImplDX12_RenderDrawData(data, nativeList);
            }

            frameList.transitionBarrier(&backBuffer, D3D12_RESOURCE_STATE_PRESENT);
        }

        // Before close(), because ResolveQueryData is a command like any other.
        gpuProfiler.endFrame(nativeList);
        if (viewportCapture && !viewportCapture->fence) {
            try {
                viewportCapture->readback.record(device, frameList, sceneTarget,
                                                 D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            } catch (...) {
                viewportCapture->done.set_exception(std::current_exception());
                viewportCapture.reset();
            }
        }
        renderer::FrameCapture capture, uiCapture;
        const bool survey=!capturePath.empty() && core::graphicsOption("ISOLITH_REVIEW_EXPORT",0,0,1);
        std::optional<renderer::FrameCapture> depthCapture, sunCapture;
        if (!capturePath.empty()) {
            capture.record(device, frameList, sceneTarget, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            if(!survey) uiCapture.record(device,frameList,backBuffers[frameIndex],D3D12_RESOURCE_STATE_PRESENT);
            if (core::graphicsOption("ISOLITH_DEPTH_CAPTURE", 0, 0, 1)) {
                auto* depth = device.getDepthTexture();
                if (depth->getWidth() != sceneTarget.getWidth() || depth->getHeight() != sceneTarget.getHeight())
                    throw std::runtime_error("Depth and viewport dimensions disagree");
                depthCapture.emplace().record(device, frameList, *depth, depth->getState());
                if (sunDepth) sunCapture.emplace().record(device,frameList,*sunDepth,sunDepth->getState());
            }
        }

        {
            PROFILE_CPU_LANE(core::ProfileLane::Render, "Queue submission");
            recorded.finish();
            frameList.close();

            if (waitSimValue > 0) {
                vgtrace::mark("Graphics wait queued",waitSimValue);
                DX_CHECK(device.getMainQueue()->getNativeQueue()->Wait(device.getSimFence(), waitSimValue));
            }

            vgtrace::mark("Graphics submit",frameIndex);
            device.getMainQueue()->executeCommandList(&frameList);

            // Takes the fence value the readback is guarded by. Without this the block is
            // resolved on the device and never collected.
            gpuProfiler.markSubmitted();
            if (viewportCapture && !viewportCapture->fence)
                viewportCapture->fence = device.getMainQueue()->signal();

            if (signalSimValue > 0) {
                DX_CHECK(device.getMainQueue()->getNativeQueue()->Signal(device.getSimFence(), signalSimValue));
                vgtrace::mark("Graphics signal queued",signalSimValue);
            }
        }

        rtManager.endFrame();
        if (!capturePath.empty()) {
            capture.save(device,capturePath,survey);
            if (depthCapture) depthCapture->saveDepthAfterFlush(capturePath + ".depth");
            if (sunCapture) sunCapture->saveShadowStats(capturePath+".sun.csv",
                gLightingSettings.resolution,gLightingSettings.cascades);
            if(!survey) uiCapture.save(device, capturePath + ".ui.png");
            capturePath.clear();
        }

        {
            PROFILE_CPU_LANE(core::ProfileLane::Render, "Present");
            compute::svo::tracePage("presentBegin");
            if (!device.present()) {
                deviceLost = true;
                return false;
            }
        }
        compute::svo::tracePage("present");
        return true;
    }

    bool EditorRenderer::renderLoadingFrame() {
        ImGui::Render();

        const uint32_t frameIndex = device.getFrameIndex();
        if (frameIndex >= backBuffers.size()) return false;

        auto& frameList = frameLists[frameIndex];
        frameList.reset(0);
        dynamicBuffers.reset(frameIndex);

        ID3D12GraphicsCommandList* nativeList = frameList.getGraphicsCommandList();
        ID3D12DescriptorHeap* heaps[] = { device.getRegistry()->getHeap() };
        nativeList->SetDescriptorHeaps(1, heaps);

        rhi::gpuTexture& backBuffer = backBuffers[frameIndex];
        frameList.transitionBarrier(&backBuffer, D3D12_RESOURCE_STATE_RENDER_TARGET);
        frameList.clearRenderTarget(backBuffer.getRtv(), kUiClearColor);

        D3D12_CPU_DESCRIPTOR_HANDLE rtv = backBuffer.getRtv().cpuHandle;
        nativeList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), nativeList);

        frameList.transitionBarrier(&backBuffer, D3D12_RESOURCE_STATE_PRESENT);
        frameList.close();

        device.getMainQueue()->executeCommandList(&frameList);

        rtManager.endFrame();

        if (!device.present()) {
            deviceLost = true;
            return false;
        }
        return true;
    }

    void EditorRenderer::resize(int width, int height) {
        // WM_SIZE can run during DXGI calls. Never release a back buffer
        // inside a window callback. The frame boundary also coalesces events.
        if (width > 0 && height > 0) pendingResize = true;
    }

    void EditorRenderer::applyPendingResize() {
        if (!pendingResize || !editorWindow || IsIconic(editorWindow)) return;
        RECT client{};
        if (!GetClientRect(editorWindow, &client) || client.right <= 0 || client.bottom <= 0) return;
        pendingResize = false;
        const int width = client.right, height = client.bottom;
        const auto& current=device.getSettings();
        if (width==current.width && height==current.height) return;

        device.flush();
        DX_CHECK(device.getNativeDevice()->GetDeviceRemovedReason());

        for (auto& backBuffer : backBuffers) {
            backBuffer.destroy();
        }

        device.resize(width, height);
        attachBackBuffers();
    }

    void EditorRenderer::setRenderResolution(int width, int height) {
        if (width <= 0 || height <= 0) return;
        resizeSceneTarget(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    }

    void EditorRenderer::retirePipeline() {
        voxelRenderer = nullptr;
        frameGraph.clear();
        if (activePipeline) {
            activePipeline->destroy();
            activePipeline.reset();
        }
    }

    void EditorRenderer::destroy() {
        device.flush();

        viewportCapture.reset();
        frameGraph.setGpuProfiler(nullptr);
        gpuProfiler.destroy();

        thumbnails.destroy();
#ifdef VOXEL_DX12_ONLY
        previewPass.destroy();
#ifdef ISOLITH_GRAPH_RUNTIME
        sg::shutdown();
#endif
#endif

        assets.destroy();
        staging.destroy();

        retirePipeline();

        rtManager.destroy();

        sceneTarget.destroy();
        for (auto& backBuffer : backBuffers) {
            backBuffer.destroy();
        }
        backBuffers.clear();

        thumbnailPso.Reset();
        pipelineManager.destroy();
        dynamicBuffers.destroy();

        if (imguiInitialized) {
            ImGui_ImplDX12_Shutdown();
            ImGui_ImplWin32_Shutdown();
            ImGui::DestroyContext();
            imguiInitialized = false;
        }

    }
}
