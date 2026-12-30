#pragma once
#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "core/iRenderer.h"
#include "core/renderContracts.h"
#include "core/grassSettings.h"
#include "editor/editorAssetSource.h"
#include "editor/thumbnailCache.h"
#include "rhi/device/d3d12CommandList.h"
#include "rhi/device/gpuTimestampProfiler.h"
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
#include "editor/input/strokeReplay.h"
#include <memory>
#include <future>
#include <vector>

namespace editor {
    class EditorRenderer final : public core::iRenderer {
    public:
        void initialize(HWND hwnd, const rhi::graphicsSettings& settings) override;
        void initializePipelines(core::AssetManager* assetManager,
                                 compute::render::VoxelRenderManager* vManager) override;
        void retirePipeline();
        void destroy() override;

        void beginFrame() override;
        void replayStroke(ImVec2 point, StrokeReplay events) {
            replayMouse(point, events.down());
            strokeReplay=events;
        }
        void replaySplines(ImVec2 point, uint64_t frame) {
            replayMouse(point, false);
            splineFrame = int(frame);
        }
        void replayShortcuts(ImVec2 point, uint64_t frame, bool camera = false) {
            replayMouse(point, false);
            shortcutFrame = int(frame);
            cameraReplay = camera;
        }
        void replayMouse(ImVec2 point, bool down, bool selectClay=false, bool invert=false, bool right=false) {
            replayPoint=point;
            replayDown=down;
            replayClay=selectClay;
            replayInvert=invert;
            replayRight=right;
            replay=true;
        }
        bool render(entt::registry& registry, uint64_t waitSimValue = 0, uint64_t signalSimValue = 0) override;

        bool renderLoadingFrame();
        std::future<void> captureViewport(const std::string& path, unsigned maxWidth);
        void captureNextFrame(const std::string& path) { capturePath = path; }

        void resize(int width, int height) override;
        void setRenderResolution(int width, int height) override;
        bool isDeviceLost() override { return deviceLost; }

        rhi::graphicsDevice* getDevice() { return &device; }

        core::AssetManager* getAssets() { return &assets; }

        core::MaterialLibrary* getMaterials() { return &materials; }

        ThumbnailCache* getThumbnails() { return &thumbnails; }

        void updateAssets() { assets.update(); }

        void setSelectedEntity(entt::entity entity) { selectedEntity = entity; }

        bool resizeSceneTarget(uint32_t width, uint32_t height);

        ImTextureID getSceneTextureId();

        uint32_t getSceneWidth() const { return sceneTarget.getWidth(); }
        uint32_t getSceneHeight() const { return sceneTarget.getHeight(); }
        bool hasSceneTarget() const { return sceneTarget.isValid(); }

        void setCamera(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection) {
            viewMatrix = view;
            projMatrix = projection;
        }

        void setGrassSettings(const renderer::GrassSettings& value) { grassSettings = value; }
        void setGridSettings(const renderer::GridSettings& settings) { gridSettings = settings; }
        void setCursorBox(const renderer::CursorBoxSettings& settings) { cursorBox = settings; }
        void setDebugBoxes(renderer::DebugBoxSettings settings) { debugBoxes = std::move(settings); }

        // Asks the probe pass for one texel of GBuffer_WorldPos. Stays set until replaced:
        // the pass serves each id exactly once and ignores it thereafter, so leaving the
        // last request in place costs nothing and keeps this a plain setter.
        void setWorldPosProbe(const renderer::WorldPosProbeRequest& probe) { worldPosProbe = probe; }
        const renderer::GridSettings& getGridSettings() const { return gridSettings; }

        void setViewMode(renderer::ViewportRenderMode mode) { viewMode = mode; }
        renderer::ViewportRenderMode getViewMode() const { return viewMode; }

        renderer::renderTargetManager* getRtManager() { return &rtManager; }

        void setSimFenceValues(uint64_t wait, uint64_t signal) {
            waitSimValue   = wait;
            signalSimValue = signal;
        }

    private:
        void initImGui(HWND hwnd);

        void initThumbnailPipeline();

        void attachBackBuffers();
        void applyPendingResize();
        HWND editorWindow = nullptr;
        bool pendingResize = true;

        void renderScene(entt::registry& registry, rhi::gpuResource** sunDepth);

        rhi::graphicsDevice device;
        rhi::poolDescriptorAllocator rtvHeap;
        rhi::poolDescriptorAllocator dsvHeap;

        std::vector<rhi::gpuTexture> backBuffers;
        rhi::gpuTexture sceneTarget;

        // Match each recording and its allocator to the acquired buffer's
        // fence. A pipelined frame never resets the preceding frame's list.
        std::vector<rhi::d3d12CommandList> frameLists;

        // The GPU Graphics lane. Owned here because this is what opens and closes the
        // frame's one command list -- a zone has to be recorded into a list that is open,
        // and resolved before it is closed.
        rhi::GpuTimestampProfiler gpuProfiler;

        EditorAssetSource assetSource;
        rhi::PipelineManager pipelineManager;
        rhi::dynamicBufferManager dynamicBuffers;
        rhi::stagingManager staging;

        renderer::renderTargetManager rtManager;
        renderer::renderGraph frameGraph;

        std::unique_ptr<renderer::iRenderPipeline> activePipeline;

        compute::render::VoxelRenderManager* voxelRenderer = nullptr;

        core::AssetManager assets;

        core::MaterialLibrary materials;

        ThumbnailCache thumbnails;

        Microsoft::WRL::ComPtr<ID3D12PipelineState> thumbnailPso;

        renderer::GridSettings gridSettings;
        renderer::GrassSettings grassSettings;
        renderer::CursorBoxSettings cursorBox;
        renderer::DebugBoxSettings debugBoxes;
        renderer::WorldPosProbeRequest worldPosProbe;
        renderer::ViewportRenderMode viewMode = renderer::ViewportRenderMode::Lit;
        DirectX::XMMATRIX viewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX projMatrix = DirectX::XMMatrixIdentity();

        DirectX::XMMATRIX prevViewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX prevProjMatrix = DirectX::XMMatrixIdentity();
        uint64_t absoluteFrameCount = 0;

        uint64_t waitSimValue   = 0;
        uint64_t signalSimValue = 0;

        entt::entity selectedEntity = entt::null;

        bool imguiInitialized = false;
        bool deviceLost = false;
        struct ViewportCapture;
        std::shared_ptr<ViewportCapture> viewportCapture;
        std::string capturePath;
        int shortcutFrame = -1;
        bool cameraReplay = false;
        int splineFrame = -1;
        ImVec2 replayPoint{};
        StrokeReplay strokeReplay;
        bool replay=false, replayDown=false, replayClay=false, replayInvert=false, replayRight=false;
    };
}
