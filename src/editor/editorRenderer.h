#pragma once
#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "core/iRenderer.h"
#include "core/renderContracts.h"
#include "editor/editorAssetSource.h"
#include "editor/thumbnailCache.h"
#include "rhi/device/d3d12CommandList.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "renderer/graph/renderGraph.h"
#include "renderer/passes/iRenderPipeline.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/memory/stagingManager.h"
#include "rhi/pipeline/pipelineManager.h"
#include "rhi/resources/gpuTexture.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>
#include <imgui.h>
#include <memory>
#include <vector>

namespace editor {

    // ==========================================================================
    // EDITOR PRESENTATION PATH
    //
    // The editor does not present the same frame the game does, so it does not
    // reuse renderer::dx12Renderer. Two things differ:
    //
    //   * The swap chain carries Dear ImGui draw data and nothing else. There is
    //     no 3D pass on the back buffer at all -- the "Zero Overlap" rule is
    //     structural here, not a convention someone has to remember.
    //   * The 3D scene goes to an offscreen colour target whose SRV lives in the
    //     same shader-visible heap ImGui samples from, so the Viewport panel can
    //     hand its descriptor straight to ImGui::Image().
    //
    // WHAT DRAWS THAT SCENE IS THE ENGINE'S OWN RENDER GRAPH.
    //
    // This class used to own a forward pass -- one RTV, a mesh PSO and a grid
    // PSO. It does not any more. It now owns a renderTargetManager and a
    // renderGraph and runs renderer::HybridPipeline -- the runtime's own
    // deferred pipeline, constructed with OutputTarget::Offscreen so the image
    // lands in the Viewport's target instead of the swap chain. The editor
    // viewport and the game therefore draw the same GBuffer, the same lighting,
    // the same grid and the same voxels, because they are literally the same
    // object: not a second composition that matches, but the one composition.
    //
    // The one PSO still built here is the thumbnail cache's, which renders asset
    // previews into its own small targets. That is not the viewport and never was.
    //
    // It still implements core::iRenderer, purely so core::window can drive
    // resize() through the existing iRenderer* hook.
    // ==========================================================================
    class EditorRenderer final : public core::iRenderer {
    public:
        // Colour the offscreen target is cleared to until a real pipeline draws
        // into it. Also the resource's optimised clear value -- keep the two in
        // step or D3D12 emits a clear-value-mismatch warning every frame.
        static constexpr float kSceneClearColor[4] = { 0.106f, 0.118f, 0.137f, 1.0f };

        // --- core::iRenderer ---------------------------------------------------
        void initialize(HWND hwnd, const rhi::graphicsSettings& settings) override;
        void initializePipelines(core::AssetManager* assetManager,
                                 compute::render::VoxelRenderManager* vManager) override;
        void destroy() override;

        void beginFrame() override;
        bool render(entt::registry& registry, uint64_t waitSimValue = 0, uint64_t signalSimValue = 0) override;

        void resize(int width, int height) override;
        void setRenderResolution(int width, int height) override;
        bool isDeviceLost() override { return deviceLost; }

        // --- editor-specific ---------------------------------------------------
        rhi::graphicsDevice* getDevice() { return &device; }

        // The editor's asset database. Owned here rather than by EditorApp
        // because its lifetime is tied to the device's: every handle it hands out
        // holds a D3D12MA allocation and a bindless descriptor, and both have to
        // be released before graphicsDevice tears down the allocator and the
        // registry they came from.
        core::AssetManager* getAssets() { return &assets; }

        // The .mat cache, owned here for the same reason: every index it resolves
        // is a descriptor in the AssetManager above, so it must not outlive it.
        core::MaterialLibrary* getMaterials() { return &materials; }

        // Asset previews. Owned here because generating one is a render: it needs
        // this class's RTV heap, dynamic buffers and mesh PSO. The Content
        // Browser only ever asks it for an ImTextureID.
        ThumbnailCache* getThumbnails() { return &thumbnails; }

        // Drains the GPU upload queue. Must run outside the recorded frame --
        // AssetManager::update() submits copies and blocks on them.
        void updateAssets() { assets.update(); }

        // Entity drawn with the selection tint. entt::null for "nothing".
        void setSelectedEntity(entt::entity entity) { selectedEntity = entity; }

        // (Re)allocates the offscreen scene target. Flushes the GPU first, so it
        // must not be called between beginFrame() and render() -- the frame in
        // flight is still sampling the old descriptor. EditorApp calls it after
        // present.
        bool resizeSceneTarget(uint32_t width, uint32_t height);

        // Descriptor the Viewport panel feeds to ImGui::Image(). Zero until the
        // target exists; ImGui's DX12 backend binds the value verbatim as a
        // descriptor table, so a null id must never reach a draw command.
        ImTextureID getSceneTextureId();

        uint32_t getSceneWidth() const { return sceneTarget.getWidth(); }
        uint32_t getSceneHeight() const { return sceneTarget.getHeight(); }
        bool hasSceneTarget() const { return sceneTarget.isValid(); }

        // Camera for the viewport, republished by EditorApp every frame. Held as
        // matrices rather than as a camera object so the renderer stays unaware of
        // how the editor chooses to fly.
        void setCamera(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection) {
            viewMatrix = view;
            projMatrix = projection;
        }

        void setGridSettings(const renderer::GridSettings& settings) { gridSettings = settings; }
        const renderer::GridSettings& getGridSettings() const { return gridSettings; }

        // What the viewport should draw. Republished by EditorApp from the
        // Viewport panel's selector every frame, and handed to the graph through
        // RenderContext::viewMode -- the passes decide what it means.
        void setViewMode(renderer::ViewportRenderMode mode) { viewMode = mode; }
        renderer::ViewportRenderMode getViewMode() const { return viewMode; }

        // The transient-target pool the voxel renderer's DX12 half allocates from.
        // Handed out for exactly that: SimulationEngine::initializeSvoRenderer()
        // needs it, and it must be the editor's, not the game's.
        renderer::renderTargetManager* getRtManager() { return &rtManager; }

        // Fence values for the frame about to be recorded. The queue waits on
        // `wait` before executing and signals `signal` after, which is what stops
        // DX12 reading the extraction buffers while CUDA is still writing them.
        void setSimFenceValues(uint64_t wait, uint64_t signal) {
            waitSimValue   = wait;
            signalSimValue = signal;
        }

    private:
        void initImGui(HWND hwnd);

        /// The PSO the ThumbnailCache draws asset previews with. Not part of the
        /// viewport: previews are rendered into the cache's own targets, at its
        /// own format, outside the graph entirely.
        void initThumbnailPipeline();

        void attachBackBuffers();

        /// Builds and executes the frame graph into the offscreen scene target.
        void renderScene(entt::registry& registry);

        rhi::graphicsDevice device;
        rhi::poolDescriptorAllocator rtvHeap;
        rhi::poolDescriptorAllocator dsvHeap;

        // Declared after the descriptor heaps so both are torn down before them:
        // gpuTexture returns its RTV/DSV to the pool from its destructor.
        std::vector<rhi::gpuTexture> backBuffers;
        rhi::gpuTexture sceneTarget;

        rhi::d3d12CommandList frameList;

        EditorAssetSource assetSource;
        rhi::PipelineManager pipelineManager;
        rhi::dynamicBufferManager dynamicBuffers;
        rhi::stagingManager staging;

        // The engine's frame architecture, brought over wholesale. rtManager owns
        // the transient GBuffer, SceneColor and TAA history; frameGraph orders the
        // passes and inserts the barriers between them. Declared after rtvHeap and
        // the device because every target it hands out holds an RTV from that heap
        // and a D3D12MA allocation from that device.
        renderer::renderTargetManager rtManager;
        renderer::renderGraph frameGraph;

        // A HybridPipeline aimed at the offscreen target. Held by the interface
        // so this header does not have to include the composition, which drags
        // in every pass behind it.
        std::unique_ptr<renderer::iRenderPipeline> activePipeline;

        // Handed to the pipeline at build time and never dereferenced here. Null
        // on a machine with no CUDA, which leaves IndirectVoxelPass disabled and
        // everything else drawing normally.
        compute::render::VoxelRenderManager* voxelRenderer = nullptr;

        // Declared after staging and the device: every AssetHandle it owns holds
        // a D3D12MA allocation and bindless descriptors that must be returned
        // before either is destroyed. destroy() makes that explicit, but the
        // member order is the backstop.
        core::AssetManager assets;

        // After `assets`: it holds no GPU resource of its own, only URIs it
        // resolves through the manager, so it must be torn down while that is
        // still alive.
        core::MaterialLibrary materials;

        // After the descriptor heaps and the asset manager: its targets hold RTVs
        // from rtvHeap and bindless SRVs, and it reads geometry through `assets`.
        ThumbnailCache thumbnails;

        // Previews only -- see initThumbnailPipeline().
        Microsoft::WRL::ComPtr<ID3D12PipelineState> thumbnailPso;

        renderer::GridSettings gridSettings;
        renderer::ViewportRenderMode viewMode = renderer::ViewportRenderMode::Lit;
        DirectX::XMMATRIX viewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX projMatrix = DirectX::XMMatrixIdentity();

        // TAA reprojects through these, so they have to be the matrices the
        // PREVIOUS frame was actually drawn with, not the previous values the
        // editor happened to publish.
        DirectX::XMMATRIX prevViewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX prevProjMatrix = DirectX::XMMatrixIdentity();
        uint64_t absoluteFrameCount = 0;

        // Fence values bridging CUDA and DX12, republished each frame by
        // EditorApp. Zero means "no simulation to synchronise with".
        uint64_t waitSimValue   = 0;
        uint64_t signalSimValue = 0;

        entt::entity selectedEntity = entt::null;

        bool imguiInitialized = false;
        bool deviceLost = false;
    };
}
