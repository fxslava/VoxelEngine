#include "editor/editorRenderer.h"

#include "renderer/passes/hybridPipeline.h"

#include "assets/systemAssetFactory.h"
#include "core/logger.h"
#include "renderer/vertex.h"
#include "rhi/dxHelper.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <imgui_impl_dx12.h>
#include <imgui_impl_win32.h>

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace {
    // The editor draws UI to the back buffer and nothing else, so the swap chain
    // format is a local decision rather than something shared with the game's
    // render graph.
    constexpr DXGI_FORMAT kSwapChainFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

    // Offscreen scene target. Matches the swap chain so a future blit or
    // pass-through costs nothing, and is a plain UNORM target ImGui can sample.
    constexpr DXGI_FORMAT kSceneFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

    // Depth for the viewport pass. Plain D32 with no stencil: the editor's
    // forward pass tests and writes depth and nothing else reads it.
    constexpr DXGI_FORMAT kSceneDepthFormat = DXGI_FORMAT_D32_FLOAT;

    // Cleared behind the UI. Never visible in a docked layout, but it is what
    // shows through while a panel is being dragged out of the dock.
    constexpr float kUiClearColor[4] = { 0.055f, 0.055f, 0.063f, 1.0f };

    // ImGui's DX12 backend allocates SRV descriptors through callbacks and hands
    // them back as raw handles, while bindlessRegistry frees by index -- so the
    // handle -> index mapping is kept here. Same arrangement as the game
    // renderer: the ImGui context is a global and there is exactly one renderer.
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
                      D3D12_GPU_DESCRIPTOR_HANDLE /*gpuHandle*/) {
        auto* registry = static_cast<rhi::bindlessRegistry*>(info->UserData);

        std::lock_guard<std::mutex> lock(g_imguiSrvMutex);
        auto it = g_imguiSrvDescriptors.find(cpuHandle.ptr);
        if (it == g_imguiSrvDescriptors.end()) return; // not ours / already released

        registry->free(it->second);
        g_imguiSrvDescriptors.erase(it);
    }
}

namespace editor {

    void EditorRenderer::initialize(HWND hwnd, const rhi::graphicsSettings& settings) {
        DX_CHECK(device.initialize(hwnd, settings) ? S_OK : E_FAIL);

        const uint32_t frameCount = settings.frameCount;

        // The back buffers, the Viewport target, one RTV per asset preview, and
        // every transient the render graph acquires: five GBuffer targets,
        // SceneColor, and two persistent TAA histories.
        //
        // The graph's share is a budget rather than slack. Dragging a dock
        // splitter delivers a new viewport size per mouse-move, and each size
        // mints a fresh generation of those eight targets while the previous one
        // is still inside the pool's retention window -- so the heap has to hold
        // several generations at once by design. suggestedRtvBudget() is where
        // that arithmetic lives, next to the retention policy it depends on.
        constexpr uint32_t kRtvsPerGraphFrame = 8;
        const uint32_t rtvCount = frameCount + 1 + ThumbnailCache::kMaxTargets
                                + renderer::renderTargetManager::suggestedRtvBudget(kRtvsPerGraphFrame);
        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, rtvCount, false);

        // Likewise: the graph's depth buffer, the thumbnail cache's shared depth,
        // and room for the pool to hold more than one generation across a resize.
        dsvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 16, false);

        backBuffers.resize(frameCount);
        attachBackBuffers();

        frameList.initialize(device.getNativeDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount);

        // One 256-byte SceneData per visible entity, plus one MaterialData, plus
        // the grid's constants. 1 MiB per frame covers a few thousand draws --
        // far past the point where this forward pass would need instancing
        // anyway, and small enough to be uninteresting.
        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024) ? S_OK : E_FAIL);

        pipelineManager.initialize(device.getNativeDevice(), &assetSource);
        initThumbnailPipeline();

        // The engine's frame architecture. Both are inert until a pipeline is
        // built in initializePipelines(); bringing them up here keeps the
        // ordering identical to dx12Renderer's, which is the point of the
        // exercise -- an editor that initialised these in a different order would
        // be a second frame architecture again, just a better disguised one.
        rtManager.initialize(device.getNativeDevice(), device.getAllocator(),
                             device.getMainQueue(), &rtvHeap, device.getRegistry());
        frameGraph.initialize(&rtManager);

        // The staging manager needs the PipelineManager (it compiles the mip
        // generation shader), so this has to follow the line above. 64 MiB is a
        // quarter of what the game reserves: the editor streams one asset at a
        // time as the user clicks, rather than a whole level at load.
        DX_CHECK(staging.initialize(&device, &pipelineManager, 64ull * 1024 * 1024) ? S_OK : E_FAIL);

        assets.initialize(&device, &staging, 0);

        // Fallbacks first, and the fallback texture index published immediately
        // after: every subsequent loadTextureAsync() hands its handle that index
        // to display until the real pixels land, so a mesh is never drawn
        // sampling descriptor 0.
        core::SystemAssetFactory::buildFallbacks(&device, &staging, &assets);
        if (const auto fallback = assets.getAsset("sys://textures/fallback")) {
            assets.setFallbackTextureIndex(fallback->textureIndex.load());
        }

        // After the fallback index is published: MaterialLibrary::bake() reads it
        // straight off the manager for every slot that has nothing loaded yet.
        materials.initialize(&assets);

        // After initMeshPipeline() and the fallbacks both: previews are drawn
        // with the viewport's own PSO, and a material with no albedo map falls
        // back to the checker the factory above just registered.
        thumbnails.initialize(&device, &rtvHeap, &dsvHeap, &dynamicBuffers,
                              &assets, &materials,
                              thumbnailPso.Get(), pipelineManager.getGlobalRootSignature());

        initImGui(hwnd);

        // Give the Viewport something valid to sample on frame one. The panel
        // corrects this to its real content size as soon as it has been laid out.
        resizeSceneTarget(static_cast<uint32_t>(settings.renderWidth),
                          static_cast<uint32_t>(settings.renderHeight));

        device.flush();
    }

    // ==========================================================================
    // PIPELINE
    //
    // Called after initialize() and after the voxel renderer exists but before
    // its DX12 half is brought up -- the same order core::Engine uses, and for
    // the same reason: IndirectVoxelPass captures the manager pointer when it is
    // constructed, while the buffers behind it are created afterwards.
    //
    // `assetManager` is ignored: the editor owns its own AssetManager and its own
    // MaterialLibrary, both already bound. The parameter exists because
    // core::iRenderer declares it for the runtime's benefit.
    // ==========================================================================
    void EditorRenderer::initializePipelines(core::AssetManager* /*assetManager*/,
                                             compute::render::VoxelRenderManager* vManager) {
        voxelRenderer = vManager;

        // The engine's composition, told where to put the image. There is no
        // editor-side pipeline type any more: the list of passes was identical
        // to HybridPipeline's in every entry but this one, and keeping a second
        // copy of it meant a pass could be added to the game and not to the
        // viewport. See the note in hybridPipeline.h.
        activePipeline = std::make_unique<renderer::HybridPipeline>(renderer::OutputTarget::Offscreen);
        activePipeline->buildPipeline(vManager);
        activePipeline->initialize(&device, pipelineManager.getGlobalRootSignature(), &pipelineManager);

        device.flush();

        LOG_INFO("[Editor] Deferred pipeline built{}.",
                 vManager ? " with the voxel pass" : " without voxels (no CUDA)");
    }

    // ==========================================================================
    // THUMBNAIL PIPELINE
    //
    // The asset browser's preview renderer, and the only PSO this class still
    // builds. It is not part of the viewport: ThumbnailCache draws each preview
    // into its own small target, once, outside the frame graph.
    //
    // The viewport's grid and meshes used to be drawn with PSOs built here too.
    // They are gone -- GridPass and GeometryPass draw them now, which is what
    // makes the viewport and the game agree by construction rather than by two
    // shaders being kept in step by hand.
    // ==========================================================================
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

        // Panels dragged over a dock target should preview where they will land
        // rather than snapping only on release.
        io.ConfigDockingWithShift = false;

        // The layout is the user's document: keep it out of the game's imgui.ini
        // so the two applications cannot overwrite each other's docking state.
        io.IniFilename = "editorLayout.ini";

        if (!ImGui_ImplWin32_Init(hwnd)) throw std::runtime_error("ImGui_ImplWin32_Init failed");

        // The backend allocates its own SRV descriptors via the callbacks above.
        // UserData carries the registry so they can stay free functions.
        ImGui_ImplDX12_InitInfo initInfo; // ctor zero-fills every field
        initInfo.Device               = device.getNativeDevice();
        initInfo.CommandQueue         = device.getMainQueue()->getNativeQueue();
        initInfo.NumFramesInFlight    = static_cast<int>(device.getSettings().frameCount);
        initInfo.RTVFormat            = kSwapChainFormat;
        initInfo.DSVFormat            = DXGI_FORMAT_UNKNOWN; // UI draws with no depth
        initInfo.UserData             = device.getRegistry();
        initInfo.SrvDescriptorHeap    = device.getRegistry()->getHeap();
        initInfo.SrvDescriptorAllocFn = &imguiSrvAlloc;
        initInfo.SrvDescriptorFreeFn  = &imguiSrvFree;

        if (!ImGui_ImplDX12_Init(&initInfo)) {
            throw std::runtime_error("ImGui_ImplDX12_Init failed");
        }

        // Device objects (the font atlas among them) are deliberately left to the
        // backend's lazy path in ImGui_ImplDX12_NewFrame(). Building them here
        // would bake the atlas before EditorUI has had a chance to install the
        // editor font, and the theme would then be stuck with ProggyClean.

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

    // ==========================================================================
    // OFFSCREEN SCENE TARGET
    //
    // Driven by the Viewport panel's content region, not by the window size, so
    // the 3D image is always rendered at exactly the resolution it is displayed
    // at. The GPU flush is the price of freeing a descriptor the previous frame
    // may still reference; resizes only happen while the user drags a splitter,
    // so it never costs anything in steady state.
    // ==========================================================================
    bool EditorRenderer::resizeSceneTarget(uint32_t width, uint32_t height) {
        if (width == 0 || height == 0) return false;
        if (sceneTarget.isValid() && sceneTarget.getWidth() == width && sceneTarget.getHeight() == height) {
            return true;
        }

        device.flush();
        sceneTarget.destroy();

        // The graph is cleared so nothing holds a handle to a target that is
        // about to be the wrong size.
        //
        // NOTE THE ABSENCE OF rtManager.clearAll() HERE. It would be the obvious
        // call and it is catastrophic: VoxelRenderManager allocates its indirect
        // args, instance buffers and smooth-mesh pools as PERSISTENT entries in
        // this same pool, and those are the buffers it has shared with CUDA. A
        // clearAll() frees them while CUDA still has them mapped and while the
        // voxel pass still imports them by pointer, and the next frame builds
        // barriers against freed memory.
        //
        // retireAllTransients() is the call that is correct here, and leaving it
        // out is what made a splitter drag fatal. acquire() matches pooled
        // targets by description, so the moment the viewport changes size the
        // whole previous generation -- five GBuffer targets and SceneColor --
        // stops matching and is replaced. Left in the pool they are dead weight
        // holding six RTVs each, and a drag delivers one of these per mouse-move:
        // the heap ran dry in well under a second of dragging, and the throw came
        // out of the middle of a render pass.
        //
        // The GPU is idle at this point (the flush above), so the retirement
        // queue drains on the spot rather than a few frames from now.
        frameGraph.clear();
        rtManager.retireAllTransients();

        // THE DEPTH BUFFER IS NOT ONE OF THOSE TRANSIENTS.
        //
        // GeometryPass imports "MainDepth" from graphicsDevice, which sizes it
        // from graphicsSettings::renderWidth/Height and rebuilds it only here.
        // Resizing the colour target without this leaves a GBuffer at the new
        // size sharing a depth buffer at the old one, and D3D12 kills the device
        // the moment they are bound together -- on the frame after the resize,
        // which is what makes it look like a graph bug rather than a size
        // mismatch.
        device.setRenderResolution(static_cast<int>(width), static_cast<int>(height));

        D3D12_CLEAR_VALUE clearValue = {};
        clearValue.Format = kSceneFormat;
        std::memcpy(clearValue.Color, kSceneClearColor, sizeof(clearValue.Color));

        const bool created = sceneTarget.createTexture2DWithViews(
            device.getNativeDevice(),
            device.getAllocator(),
            device.getRegistry(),
            &rtvHeap,
            width, height,
            kSceneFormat,
            /*createUAV*/ false,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            &clearValue);

        if (!created) {
            LOG_ERROR("[Editor] Failed to allocate the {}x{} viewport render target.", width, height);
            return false;
        }

        sceneTarget.setName("EditorSceneTarget");

        // No depth buffer is allocated here any more. The graph's GeometryPass
        // declares its own and rtManager provides it, exactly as in the game --
        // the editor holding a second one would be a depth buffer nothing wrote.
        return true;
    }

    ImTextureID EditorRenderer::getSceneTextureId() {
        if (!sceneTarget.isValid() || !sceneTarget.getSrv().isValid()) return 0;
        return static_cast<ImTextureID>(device.getRegistry()->getGpuHandle(sceneTarget.getSrv()).ptr);
    }

    void EditorRenderer::beginFrame() {
        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
    }

    // ==========================================================================
    // SCENE
    //
    // The engine's deferred pipeline, executed into the offscreen target.
    //
    // Everything specific to the editor is in the RenderContext below and nowhere
    // else -- the passes are the runtime's and do not know which application is
    // driving them:
    //
    //   * currentBackBuffer is the Viewport's target rather than a swap chain
    //     image. OutputPass was given an Offscreen mode so the name stops being a
    //     lie at the one point it mattered: it now leaves the target in
    //     PIXEL_SHADER_RESOURCE and skips the UI and Present sub-passes, because
    //     the editor draws its own UI to its own back buffer further down.
    //   * render* and display* are BOTH the target's size. In the game they
    //     differ (internal resolution vs. window); here the Viewport panel is the
    //     display, and the tonemap pass sizes its viewport from the display pair.
    //   * prev* are the matrices the previous frame was drawn with, which is what
    //     TAA reprojects through.
    // ==========================================================================
    void EditorRenderer::renderScene(entt::registry& registry) {
        if (!sceneTarget.isValid() || !activePipeline) return;

        const uint32_t frameIndex = device.getFrameIndex();
        const uint32_t width  = sceneTarget.getWidth();
        const uint32_t height = sceneTarget.getHeight();

        renderer::RenderContext ctx;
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
        ctx.viewMode          = viewMode;

        activePipeline->addToGraph(frameGraph, ctx);

        // ⚠️ A DROPPED FRAME IS THE FALLBACK, AND clear() STILL RUNS. compile()
        // returns false only when a transient could not be allocated even after
        // the pool gave back everything it was holding -- i.e. VRAM is gone.
        // Executing anyway would record passes against resources that do not
        // exist; skipping clear() would leave this frame's pass declarations
        // stacked under the next one's. The viewport keeps showing the previous
        // frame's texture, which is the correct thing for it to show.
        if (frameGraph.compile()) {
            frameGraph.execute(&frameList);
        }

        // Returns this frame's transients to the pool. Retiring them is NOT done
        // here: the command list they were just recorded into has not been closed
        // yet, let alone submitted, so there is no fence value that could make
        // destroying them safe. That happens in render(), after the submit.
        frameGraph.clear();

        prevViewMatrix = viewMatrix;
        prevProjMatrix = projMatrix;
    }

    bool EditorRenderer::render(entt::registry& registry, uint64_t waitValue, uint64_t signalValue) {
        // The caller may drive the fence through render()'s parameters (the
        // iRenderer contract) or through setSimFenceValues(); EditorApp uses the
        // latter, because it publishes them before the frame is composed.
        if (waitValue   > 0) waitSimValue   = waitValue;
        if (signalValue > 0) signalSimValue = signalValue;

        ImGui::Render();

        const uint32_t frameIndex = device.getFrameIndex();
        if (frameIndex >= backBuffers.size()) return false;

        frameList.reset(frameIndex);
        dynamicBuffers.reset(frameIndex);

        ID3D12GraphicsCommandList* nativeList = frameList.getGraphicsCommandList();
        ID3D12DescriptorHeap* heaps[] = { device.getRegistry()->getHeap() };
        nativeList->SetDescriptorHeaps(1, heaps);

        // Before the scene, and well before the UI that samples the results:
        // each preview target ends this call back in PIXEL_SHADER_RESOURCE, so
        // ImGui_ImplDX12_RenderDrawData below can bind it with no barrier of its
        // own. Putting it after renderScene() would work equally well; putting
        // it after the UI draw would not.
        thumbnails.render(frameList, frameIndex);

        renderScene(registry);

        // --- swap chain: UI only ---------------------------------------------
        rhi::gpuTexture& backBuffer = backBuffers[frameIndex];
        frameList.transitionBarrier(&backBuffer, D3D12_RESOURCE_STATE_RENDER_TARGET);
        frameList.clearRenderTarget(backBuffer.getRtv(), kUiClearColor);

        D3D12_CPU_DESCRIPTOR_HANDLE rtv = backBuffer.getRtv().cpuHandle;
        nativeList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
        ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), nativeList);

        frameList.transitionBarrier(&backBuffer, D3D12_RESOURCE_STATE_PRESENT);
        frameList.close();

        // CUDA writes the voxel extraction buffers this frame's IndirectVoxelPass
        // reads, so the queue has to wait for it before executing and release it
        // afterwards. Without this the draw races the extraction and the voxel
        // surface tears or flickers -- intermittently, and worse the faster the
        // machine is.
        if (waitSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Wait(device.getSimFence(), waitSimValue);
        }

        device.getMainQueue()->executeCommandList(&frameList);

        if (signalSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Signal(device.getSimFence(), signalSimValue);
        }

        // After the submit, for the reason spelled out in renderScene(): the
        // fence endFrame() takes has to be one the GPU reaches only once it is
        // done with the command list that referenced these targets.
        rtManager.endFrame();

        // graphicsDevice::present() flushes the queue before returning, so by the
        // time this call is done the frame is fully retired and the caller may
        // reallocate the scene target.
        if (!device.present()) {
            deviceLost = true;
            return false;
        }
        return true;
    }

    void EditorRenderer::resize(int width, int height) {
        if (width <= 0 || height <= 0) return;

        device.flush();

        for (auto& backBuffer : backBuffers) {
            backBuffer.destroy();
        }

        device.resize(width, height);
        attachBackBuffers();
    }

    void EditorRenderer::setRenderResolution(int width, int height) {
        // In the editor the 3D resolution is the Viewport panel's size, not a
        // display mode, so this arrives through resizeSceneTarget() instead.
        if (width <= 0 || height <= 0) return;
        resizeSceneTarget(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    }

    void EditorRenderer::destroy() {
        device.flush();

        // Order matters: every gpuTexture has to return its D3D12MA allocation
        // before graphicsDevice::destroy() releases the allocator, and ImGui's
        // shutdown calls back into the bindless registry to free its SRVs.
        //
        // The asset cache goes first of all. Its handles own textures and vertex
        // buffers carrying both an allocation and a bindless descriptor, and it
        // is the only thing here whose contents were created after the device
        // was already live.
        // Before the asset cache: a preview target holds an RTV from rtvHeap and
        // a bindless SRV, and the cache's shared depth holds a DSV. All three
        // outlive nothing.
        thumbnails.destroy();

        assets.destroy();
        staging.destroy();

        // The graph before the targets it names, and the pipeline before the
        // PipelineManager that owns the PSOs its passes hold. Each pass also
        // holds a raw ID3D12RootSignature* borrowed from that manager, so an
        // activePipeline still alive at pipelineManager.destroy() would be
        // holding a dangling one.
        frameGraph.clear();
        if (activePipeline) {
            activePipeline->destroy();
            activePipeline.reset();
        }

        // After the graph: every transient it handed out -- GBuffer, SceneColor,
        // TAA history, depth -- holds an RTV from rtvHeap and a bindless SRV, and
        // both outlive nothing.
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

        // graphicsDevice is left to its own destructor deliberately. Its
        // destroy() releases the D3D12MA allocator while the device's internal
        // depth buffer still holds an allocation from it; the member teardown
        // order (depthBuffer before allocator) gets that right for free.
    }
}
