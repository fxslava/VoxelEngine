#pragma once
#include "core/iRenderer.h"
#include "rhi/device/d3d12CommandList.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/resources/gpuTexture.h"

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

    private:
        void initImGui(HWND hwnd);
        void attachBackBuffers();
        void renderScene(entt::registry& registry);

        rhi::graphicsDevice device;
        rhi::poolDescriptorAllocator rtvHeap;

        // Declared after rtvHeap so both are torn down before it: gpuTexture
        // returns its RTV to the pool from its destructor.
        std::vector<rhi::gpuTexture> backBuffers;
        rhi::gpuTexture sceneTarget;

        rhi::d3d12CommandList frameList;

        bool imguiInitialized = false;
        bool deviceLost = false;
    };
}
