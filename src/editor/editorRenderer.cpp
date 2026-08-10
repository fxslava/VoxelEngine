#include "editor/editorRenderer.h"

#include "core/logger.h"
#include "rhi/dxHelper.h"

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

        // frameCount back buffers plus headroom for the scene target (and for the
        // additional offscreen targets the editor will grow: picking, thumbnails).
        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, frameCount + 8, false);

        backBuffers.resize(frameCount);
        attachBackBuffers();

        frameList.initialize(device.getNativeDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount);

        // 64 KiB per frame is generous: the only dynamic allocation the editor
        // makes today is one 256-byte grid constant buffer.
        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 64 * 1024) ? S_OK : E_FAIL);

        pipelineManager.initialize(device.getNativeDevice(), &assetSource);
        initGridPipeline();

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

        gridPso = pipelineManager.getGraphicsPSO("EditorViewportGridPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},                        // full-screen triangle from SV_VertexID
            { kSceneFormat },
            DXGI_FORMAT_UNKNOWN,       // no depth attachment on the editor target
            rhi::RenderStateDesc::AlphaBlendNoDepth()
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

    // Everything the 3D scene will eventually record goes here, against the
    // offscreen target -- never against the back buffer.
    void EditorRenderer::renderScene(entt::registry& /*registry*/) {
        if (!sceneTarget.isValid()) return;

        const uint32_t frameIndex = device.getFrameIndex();

        frameList.transitionBarrier(&sceneTarget, D3D12_RESOURCE_STATE_RENDER_TARGET);
        frameList.clearRenderTarget(sceneTarget.getRtv(), kSceneClearColor);

        D3D12_CPU_DESCRIPTOR_HANDLE rtv = sceneTarget.getRtv().cpuHandle;
        frameList.getGraphicsCommandList()->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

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

        // <- the render graph's passes belong here

        drawGrid(frameList, frameIndex);

        frameList.transitionBarrier(&sceneTarget, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    void EditorRenderer::drawGrid(rhi::d3d12CommandList& cmdList, uint32_t frameIndex) {
        if (!gridPso || !gridSettings.enabled) return;

        cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(pipelineManager.getGlobalRootSignature());
        cmdList.bindGraphicsBindlessHeaps(device.getRegistry()->getHeap());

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
        sceneTarget.destroy();
        for (auto& backBuffer : backBuffers) {
            backBuffer.destroy();
        }
        backBuffers.clear();

        gridPso.Reset();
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
