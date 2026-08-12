#include "editor/editorRenderer.h"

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

        // frameCount back buffers, the scene target, one RTV per asset preview,
        // and headroom for the offscreen targets the editor will grow (picking).
        // The thumbnail budget is a hard cap for exactly this reason: the RTV
        // heap is a fixed allocation, and a cache that grew without one would
        // exhaust it rather than degrade.
        const uint32_t rtvCount = frameCount + 8 + ThumbnailCache::kMaxTargets;
        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, rtvCount, false);
        dsvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 8, false);

        backBuffers.resize(frameCount);
        attachBackBuffers();

        frameList.initialize(device.getNativeDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount);

        // One 256-byte SceneData per visible entity, plus one MaterialData, plus
        // the grid's constants. 1 MiB per frame covers a few thousand draws --
        // far past the point where this forward pass would need instancing
        // anyway, and small enough to be uninteresting.
        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024) ? S_OK : E_FAIL);

        pipelineManager.initialize(device.getNativeDevice(), &assetSource);
        initGridPipeline();
        initMeshPipeline();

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
                              meshPso.Get(), pipelineManager.getGlobalRootSignature());

        initImGui(hwnd);

        // Give the Viewport something valid to sample on frame one. The panel
        // corrects this to its real content size as soon as it has been laid out.
        resizeSceneTarget(static_cast<uint32_t>(settings.renderWidth),
                          static_cast<uint32_t>(settings.renderHeight));

        device.flush();
    }

    void EditorRenderer::initializePipelines(core::AssetManager* /*assetManager*/,
                                             compute::render::VoxelRenderManager* /*vManager*/) {
        // Nothing yet. The engine's deferred pipeline attaches to the offscreen
        // target in renderScene(); the grid below does not go through it.
    }

    // ==========================================================================
    // GRID PIPELINE
    //
    // The same src/shaders/grid.hlsl the deferred GridPass uses, compiled in its
    // colour-only variant: the editor target carries no depth buffer, so there is
    // nothing to occlude against and nothing to write SV_Depth into. One shader,
    // one GridData layout, two PSOs -- the visuals cannot drift between the game
    // viewport and the editor viewport.
    // ==========================================================================
    void EditorRenderer::initGridPipeline() {
        const std::wstring path = core::getAssetFullPath(L"shaders/grid.hlsl");

        // The depth-writing variant, the same one the deferred GridPass uses.
        // The grid is drawn *after* the meshes and reads their depth, so a model
        // sitting on the floor occludes the lines behind it instead of being
        // painted over -- and its own SV_Depth is what lets it be occluded
        // correctly in turn, since a full-screen triangle has no geometric depth
        // of its own.
        const std::vector<rhi::ShaderMacro> depthVariant = { { L"GRID_WRITE_DEPTH", L"1" } };

        gridPso = pipelineManager.getGraphicsPSO("EditorViewportGridPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", depthVariant },
            {},                        // full-screen triangle from SV_VertexID
            { kSceneFormat },
            kSceneDepthFormat,
            rhi::RenderStateDesc::AlphaBlendDepthRead()
        );
    }

    // ==========================================================================
    // MESH PIPELINE
    //
    // Classic IA against renderer::vertex, so the editor draws the exact buffers
    // AssetManager already produces for the game -- no second vertex format and
    // no repacking on load.
    // ==========================================================================
    void EditorRenderer::initMeshPipeline() {
        const std::wstring path = core::getAssetFullPath(L"shaders/editor_mesh.hlsl");

        const std::vector<D3D12_INPUT_ELEMENT_DESC> inputLayout = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TANGENT",  0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        meshPso = pipelineManager.getGraphicsPSO("EditorViewportMeshPSO",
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
        sceneDepth.destroy();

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

        if (!sceneDepth.createDepthWithViews(device.getNativeDevice(),
                                             device.getAllocator(),
                                             &dsvHeap,
                                             width, height,
                                             kSceneDepthFormat)) {
            LOG_ERROR("[Editor] Failed to allocate the {}x{} viewport depth buffer.", width, height);

            // Drop the colour target too. renderScene() keys off sceneTarget
            // being valid, and drawing into it with no depth attachment bound is
            // a validation error against a PSO that declares one.
            sceneTarget.destroy();
            return false;
        }

        sceneDepth.setName("EditorSceneDepth");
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
    // A single forward pass against the offscreen target -- never against the
    // back buffer. Opaque meshes first, then the grid: the grid blends and reads
    // depth, so anything standing on the floor has to be in the depth buffer
    // before the lines are drawn, or it would be painted over.
    // ==========================================================================
    void EditorRenderer::renderScene(entt::registry& registry) {
        if (!sceneTarget.isValid() || !sceneDepth.isValid()) return;

        const uint32_t frameIndex = device.getFrameIndex();

        frameList.transitionBarrier(&sceneTarget, D3D12_RESOURCE_STATE_RENDER_TARGET);
        frameList.clearRenderTarget(sceneTarget.getRtv(), kSceneClearColor);
        frameList.clearDepthStencil(sceneDepth.getDsv());

        D3D12_CPU_DESCRIPTOR_HANDLE rtv = sceneTarget.getRtv().cpuHandle;
        D3D12_CPU_DESCRIPTOR_HANDLE dsv = sceneDepth.getDsv().cpuHandle;
        frameList.getGraphicsCommandList()->OMSetRenderTargets(1, &rtv, FALSE, &dsv);

        const D3D12_VIEWPORT viewport = {
            0.0f, 0.0f,
            static_cast<float>(sceneTarget.getWidth()), static_cast<float>(sceneTarget.getHeight()),
            0.0f, 1.0f
        };
        const D3D12_RECT scissor = {
            0, 0,
            static_cast<LONG>(sceneTarget.getWidth()), static_cast<LONG>(sceneTarget.getHeight())
        };
        frameList.getGraphicsCommandList()->RSSetViewports(1, &viewport);
        frameList.getGraphicsCommandList()->RSSetScissorRects(1, &scissor);

        frameList.getGraphicsCommandList()->SetGraphicsRootSignature(pipelineManager.getGlobalRootSignature());
        frameList.bindGraphicsBindlessHeaps(device.getRegistry()->getHeap());

        drawMeshes(frameList, frameIndex, registry);
        drawGrid(frameList, frameIndex);

        frameList.transitionBarrier(&sceneTarget, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // ==========================================================================
    // MESHES
    //
    // One draw per entity, each with its own SceneData and MaterialData suballocation.
    // No sorting, no instancing and no culling: an editor viewport shows what the
    // user has authored, which is tens of objects, and every one of those
    // mechanisms would be state the gizmo and the picking path then have to agree
    // with. It is the game's deferred pipeline that has to scale, not this.
    //
    // MaterialData comes from MaterialAssetComponent through MaterialLibrary --
    // authored URIs and factors, resolved to bindless indices once per draw. Not
    // from core::MaterialComponent, whose layout is produced by shader reflection
    // through MaterialManager: that is a whole subsystem the editor would have to
    // stand up to draw a grey helmet, and its byte offsets could not be written
    // into a .scene file even once it had.
    //
    // MeshAssetComponent's four legacy material fields remain the last resort,
    // for an entity that arrived without a MaterialAssetComponent -- a registry
    // populated by the runtime rather than by EditorScene, which promotes them.
    // ==========================================================================
    void EditorRenderer::drawMeshes(rhi::d3d12CommandList& cmdList, uint32_t frameIndex, entt::registry& registry) {
        if (!meshPso) return;

        const auto view = registry.view<core::transform, core::MeshComponent>();
        if (view.begin() == view.end()) return;

        cmdList.setPipelineState(meshPso.Get());
        cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        const DirectX::XMMATRIX viewProj = DirectX::XMMatrixMultiply(viewMatrix, projMatrix);
        const uint32_t fallbackTexture = [this] {
            const auto handle = assets.getAsset("sys://textures/fallback");
            return handle ? handle->textureIndex.load() : 0u;
        }();

        for (const entt::entity entity : view) {
            const auto& mesh = view.get<core::MeshComponent>(entity);

            // An entity whose asset is still streaming carries a MeshComponent
            // with no geometry in it yet. Skipping on indexCount is what makes
            // the pop-in free rather than something the loader has to signal.
            if (mesh.indexCount == 0 || mesh.vbView.BufferLocation == 0) continue;

            const auto& tf = view.get<core::transform>(entity);
            const DirectX::XMMATRIX model = tf.getMatrix();

            renderer::SceneData sceneData = {};
            sceneData.model = DirectX::XMMatrixTranspose(model);
            sceneData.view  = DirectX::XMMatrixTranspose(viewMatrix);
            sceneData.proj  = DirectX::XMMatrixTranspose(projMatrix);
            sceneData.mvp   = DirectX::XMMatrixTranspose(DirectX::XMMatrixMultiply(model, viewProj));
            sceneData.prevMvp = sceneData.mvp;   // no TAA in the editor: no history needed

            const rhi::dynamicAllocation sceneAlloc =
                dynamicBuffers.allocate(frameIndex, sizeof(renderer::SceneData), 256);
            std::memcpy(sceneAlloc.cpuAddress, &sceneData, sizeof(sceneData));
            cmdList.bindGraphicsSceneData(sceneAlloc.gpuAddress);

            renderer::MaterialData materialData = {};

            if (const auto* material = registry.try_get<core::MaterialAssetComponent>(entity)) {
                materialData = materials.bake(*material);
            } else if (const auto* authored = registry.try_get<core::MeshAssetComponent>(entity)) {
                materialData.albedoColor  = authored->baseColor;
                materialData.roughness    = authored->roughness;
                materialData.metallic     = authored->metallic;
                materialData.occlusion    = 1.0f;
                materialData.albedoTexIdx = fallbackTexture;

                if (!authored->albedoUri.empty()) {
                    if (const auto texture = assets.getAsset(authored->albedoUri)) {
                        materialData.albedoTexIdx = texture->textureIndex.load();
                    }
                }
            } else {
                materialData.albedoColor  = { 1.0f, 1.0f, 1.0f, 1.0f };
                materialData.roughness    = 0.75f;
                materialData.occlusion    = 1.0f;
                materialData.albedoTexIdx = fallbackTexture;
            }

            const rhi::dynamicAllocation materialAlloc =
                dynamicBuffers.allocate(frameIndex, sizeof(renderer::MaterialData), 256);
            std::memcpy(materialAlloc.cpuAddress, &materialData, sizeof(materialData));
            cmdList.bindGraphicsMaterialData(materialAlloc.gpuAddress);

            renderer::PushConstants constants = {};
            constants.extraData = (entity == selectedEntity) ? 1u : 0u;
            cmdList.pushGraphicsConstants(constants);

            cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &mesh.vbView);
            cmdList.getGraphicsCommandList()->IASetIndexBuffer(&mesh.ibView);
            cmdList.getGraphicsCommandList()->DrawIndexedInstanced(mesh.indexCount, 1, 0, 0, 0);
        }
    }

    void EditorRenderer::drawGrid(rhi::d3d12CommandList& cmdList, uint32_t frameIndex) {
        if (!gridPso || !gridSettings.enabled) return;

        // The root signature and the bindless heaps are already bound for the
        // whole pass by renderScene().
        cmdList.setPipelineState(gridPso.Get());
        cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        const renderer::GridData gridData = renderer::makeGridData(gridSettings, viewMatrix, projMatrix);

        const rhi::dynamicAllocation allocation =
            dynamicBuffers.allocate(frameIndex, sizeof(renderer::GridData), 256);
        std::memcpy(allocation.cpuAddress, &gridData, sizeof(renderer::GridData));

        // b1 -- the SceneDataCBV slot. grid.hlsl declares GridData there instead
        // of SceneData, which is why it must not include common.hlsli.
        cmdList.bindGraphicsSceneData(allocation.gpuAddress);

        renderer::PushConstants constants = {};
        cmdList.pushGraphicsConstants(constants);

        cmdList.drawInstanced(3, 1, 0, 0);
    }

    bool EditorRenderer::render(entt::registry& registry, uint64_t /*waitSimValue*/, uint64_t /*signalSimValue*/) {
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

        device.getMainQueue()->executeCommandList(&frameList);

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

        sceneDepth.destroy();
        sceneTarget.destroy();
        for (auto& backBuffer : backBuffers) {
            backBuffer.destroy();
        }
        backBuffers.clear();

        gridPso.Reset();
        meshPso.Reset();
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
