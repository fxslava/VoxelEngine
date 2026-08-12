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
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/memory/stagingManager.h"
#include "rhi/pipeline/pipelineManager.h"
#include "rhi/resources/gpuTexture.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>
#include <imgui.h>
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
    // It still implements core::iRenderer, purely so core::window can drive
    // resize() through the existing iRenderer* hook. The pipeline-shaped members
    // of that interface are no-ops until the 3D pipeline is wired into
    // renderScene() below.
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

    private:
        void initImGui(HWND hwnd);
        void initGridPipeline();
        void initMeshPipeline();
        void attachBackBuffers();
        void renderScene(entt::registry& registry);
        void drawMeshes(rhi::d3d12CommandList& cmdList, uint32_t frameIndex, entt::registry& registry);
        void drawGrid(rhi::d3d12CommandList& cmdList, uint32_t frameIndex);

        rhi::graphicsDevice device;
        rhi::poolDescriptorAllocator rtvHeap;
        rhi::poolDescriptorAllocator dsvHeap;

        // Declared after the descriptor heaps so both are torn down before them:
        // gpuTexture returns its RTV/DSV to the pool from its destructor.
        std::vector<rhi::gpuTexture> backBuffers;
        rhi::gpuTexture sceneTarget;

        // The viewport's own depth buffer. graphicsDevice already owns one, but
        // it is sized to graphicsSettings::renderWidth/Height -- the *display*
        // resolution -- while this target is sized to whatever the Viewport
        // panel currently measures. Sharing the device's would mean either
        // resizing a buffer the swap chain path depends on, or rendering the
        // scene at the wrong resolution.
        rhi::gpuTexture sceneDepth;

        rhi::d3d12CommandList frameList;

        // Enough of the RHI to compile shaders, push constant buffers and stream
        // assets in. Still notably absent: CUDA, the voxel pipeline and the
        // render graph -- the editor viewport is a forward pass, not the game's
        // deferred one.
        EditorAssetSource assetSource;
        rhi::PipelineManager pipelineManager;
        rhi::dynamicBufferManager dynamicBuffers;
        rhi::stagingManager staging;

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

        Microsoft::WRL::ComPtr<ID3D12PipelineState> gridPso;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> meshPso;

        renderer::GridSettings gridSettings;
        DirectX::XMMATRIX viewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX projMatrix = DirectX::XMMatrixIdentity();

        entt::entity selectedEntity = entt::null;

        bool imguiInitialized = false;
        bool deviceLost = false;
    };
}
