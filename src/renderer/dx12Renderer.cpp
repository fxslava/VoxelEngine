#include "renderer/dx12Renderer.h"
#include <stdexcept>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>
#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx12.h"
#include "rhi/dxHelper.h"
#include "scene/components.h"
// Needed for the AssetManager -> IAssetSource upcast: iRenderer.h only
// forward-declares AssetManager, so the inheritance must be visible here.
#include "assets/assetManager.h"
#include "core/debugVariable.h"
#include "core/debugRegistry.h"
#include "renderer/passes/hybridPipeline.h"
#include "compute/svo/voxelRenderManager.h"

static core::DebugVariable g_showImgui("r_showImgui", true, "Toggle ImGui visibility");

namespace {
    // ImGui's DX12 backend allocates SRV descriptors through callbacks and hands
    // them back as raw handles, while our bindlessRegistry frees by index -- so we
    // keep the handle -> index mapping here. The ImGui context is itself a global
    // and there is exactly one renderer, so a file-local table is sufficient.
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

namespace renderer {
    void dx12Renderer::initImGui(HWND hwnd) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO(); (void)io;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        ImGui::StyleColorsDark();

        if (!ImGui_ImplWin32_Init(hwnd)) throw std::runtime_error("ImGui_ImplWin32_Init failed");

        // The backend allocates its own SRV descriptors via the callbacks below,
        // rather than us reserving a single one up front. UserData carries the
        // registry so the callbacks stay free functions.
        ImGui_ImplDX12_InitInfo initInfo; // ctor zero-fills every field
        initInfo.Device               = device.getNativeDevice();
        initInfo.CommandQueue         = device.getMainQueue()->getNativeQueue();
        initInfo.NumFramesInFlight    = static_cast<int>(device.getSettings().frameCount);
        initInfo.RTVFormat            = SWAPCHAIN_FORMAT;
        initInfo.DSVFormat            = DXGI_FORMAT_UNKNOWN; // UI draws to the backbuffer with no depth
        initInfo.UserData             = device.getRegistry();
        initInfo.SrvDescriptorHeap    = device.getRegistry()->getHeap();
        initInfo.SrvDescriptorAllocFn = &imguiSrvAlloc;
        initInfo.SrvDescriptorFreeFn  = &imguiSrvFree;

        if (!ImGui_ImplDX12_Init(&initInfo)) {
            throw std::runtime_error("ImGui_ImplDX12_Init failed");
        }

        unsigned char* pixels;
        int width, height;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
        if (!ImGui_ImplDX12_CreateDeviceObjects()) throw std::runtime_error("ImGui failed to create DX12 device objects");
    }

    // 1. Initialization changed (hardcoded settings removed)
    void dx12Renderer::initialize(HWND hwnd, const rhi::graphicsSettings& settings) {
        // Local settings struct removed; use the one passed from outside
        DX_CHECK(device.initialize(hwnd, settings) ? S_OK : E_FAIL);

        uint32_t frameCount = settings.frameCount;
        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024) ? S_OK : E_FAIL);

        // The back buffers plus everything the frame graph can have alive at
        // once. HybridPipeline declares six RTV-bearing transients (five GBuffer
        // targets and SceneColor) and two persistent TAA histories; the pool
        // keeps a couple of generations of those warm so a resolution change
        // does not thrash, so the heap has to be sized for the generations, not
        // for one frame's worth. The previous budget was frameCount + 10, which
        // covered exactly one generation and left a resize with nowhere to go.
        constexpr uint32_t kRtvsPerFrame = 8;
        const uint32_t rtvCount = frameCount + renderTargetManager::suggestedRtvBudget(kRtvsPerFrame);
        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, rtvCount, false);
        renderTargets.resize(frameCount);

        for (uint32_t i = 0; i < frameCount; i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            DX_CHECK(device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer)));

            renderTargets[i].attachExternalRenderTarget(
                device.getNativeDevice(), backBuffer, &rtvHeap, SWAPCHAIN_FORMAT);
        }

        mainList.initialize(device.getNativeDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount);

        viewport = { 0.0f, 0.0f, static_cast<float>(settings.width), static_cast<float>(settings.height), 0.0f, 1.0f };
        scissorRect = { 0, 0, static_cast<LONG>(settings.width), static_cast<LONG>(settings.height) };

        initImGui(hwnd);

        // The pool is handed the pieces it actually uses rather than the whole
        // device: the allocator it creates resources from, and the queue whose
        // fence tells it when a retired resource has stopped being read.
        rtManager.initialize(device.getNativeDevice(), device.getAllocator(),
                             device.getMainQueue(), &rtvHeap, device.getRegistry());
        frameGraph.initialize(&rtManager);

        device.flush();
    }

    void dx12Renderer::initializePipelines(core::AssetManager* assetManager, compute::render::VoxelRenderManager* vManager) {
        pipelineManager.initialize(device.getNativeDevice(), assetManager);

        // The library only ever reads through this pointer, so handing it the
        // same manager the pipelines were built against is all the wiring it
        // needs. A null manager leaves it inert and the geometry pass falls back
        // to the reflected MaterialComponent.
        materialLibrary.initialize(assetManager);

        stager.initialize(&device, &pipelineManager);

        activePipeline = std::make_unique<HybridPipeline>();
        activePipeline->buildPipeline(vManager);
        activePipeline->initialize(&device, pipelineManager.getGlobalRootSignature(), &pipelineManager);

        device.flush();
    }

    void dx12Renderer::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        device.flush();

        frameGraph.clear();

        // Every transient is sized to the old back buffer, so none of them will
        // ever be matched again. Retiring them here rather than waiting for the
        // retention window keeps a window drag -- which delivers one of these per
        // mouse-move -- from stacking a generation per event.
        rtManager.retireAllTransients();

        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            renderTargets[i].destroy();
        }

        device.resize(width, height);

        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            DX_CHECK(device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer)));
            
            renderTargets[i].attachExternalRenderTarget(
                device.getNativeDevice(), backBuffer, &rtvHeap, SWAPCHAIN_FORMAT);
        }

        viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
        scissorRect = { 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
    }

    void dx12Renderer::setRenderResolution(int width, int height) {
        if (width == 0 || height == 0) return;

        device.flush();
        device.setRenderResolution(width, height);
        frameGraph.clear();

        // NOT clearAll(). That drops persistent entries too, and the persistent
        // entries in this pool include VoxelRenderManager's indirect args,
        // instance buffers and smooth-mesh pools -- buffers CUDA has mapped and
        // the voxel pass imports by pointer. Freeing those here left the next
        // frame building barriers against released memory.
        //
        // The transients are all that need to go: they are sized to the old
        // render resolution and will never be matched again. The persistent
        // targets that *are* resolution-dependent (the TAA histories) are
        // rebuilt in place by getPersistentTarget() when their description stops
        // matching, which is the next time the graph asks for them.
        rtManager.retireAllTransients();
    }

    void dx12Renderer::beginFrame() {
        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
    }

    bool dx12Renderer::render(entt::registry& registry, uint64_t waitSimValue, uint64_t signalSimValue) {
        bool isCaptureRequested = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (isCaptureRequested) device.startCapture();

        // 1. Frame start
        ImGui::Render();

        uint32_t frameIndex = device.getFrameIndex();
        dynamicBuffers.reset(frameIndex);

        // 2. Find the active camera
        DirectX::XMMATRIX viewMat = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX projMat = DirectX::XMMatrixIdentity();
        auto camView = registry.view<core::CameraComponent>();
        for (auto entity : camView) {
            auto& camComp = camView.get<core::CameraComponent>(entity);
            if (camComp.isMain) {
                viewMat = camComp.cam.getViewMatrix();
                projMat = camComp.cam.getProjectionMatrix();
                break;
            }
        }

        // 3. Build the context
        RenderContext ctx;
        ctx.device = &device;
        ctx.dynamicBuffers = &dynamicBuffers;
        ctx.registry = &registry;
        ctx.materials = &materialLibrary;
        
        // Current matrices
        ctx.viewMatrix = viewMat;
        ctx.projMatrix = projMat;
        
        // [NEW] Previous frame's matrices
        ctx.prevViewMatrix = this->prevViewMatrix;
        ctx.prevProjMatrix = this->prevProjMatrix;
        
        ctx.frameIndex = frameIndex;
        ctx.absoluteFrameCount = this->absoluteFrameCount++; // Use the class member
        ctx.renderWidth = device.getSettings().renderWidth;
        ctx.renderHeight = device.getSettings().renderHeight;
        ctx.displayWidth = device.getSettings().width;
        ctx.displayHeight = device.getSettings().height;
        ctx.currentBackBuffer = &renderTargets[frameIndex];
        ctx.currentRtv = renderTargets[frameIndex].getRtv().cpuHandle;
        ctx.grid = gridSettings;

        // Reset the graph and the CommandList
        mainList.reset(frameIndex);
        
        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getRegistry()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        if (activePipeline) {
            activePipeline->addToGraph(frameGraph, ctx);
        }

        // See EditorRenderer's copy of this: false means a transient could not be
        // allocated, and the frame is dropped rather than recorded against
        // resources that do not exist. The command list is still closed and
        // submitted -- it holds the descriptor-heap binding and, on the frames
        // that got this far, the barriers the swap chain needs.
        if (frameGraph.compile()) {
            frameGraph.execute(&mainList);
        }
        mainList.close();

        // [NEW] 1. Make DX12 wait for the CUDA simulation to finish
        if (waitSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Wait(device.getSimFence(), waitSimValue);
        }

        // 2. Submit the graphics commands to the GPU
        device.getMainQueue()->executeCommandList(&mainList);
        
        // [NEW] 3. Signal that DX12 finished rendering the frame
        if (signalSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Signal(device.getSimFence(), signalSimValue);
        }
        
        frameGraph.clear();

        // After executeCommandList(), and that is load-bearing: endFrame() takes
        // a fence value to retire against, and a value taken before submission
        // would not cover the command list that still references the resources
        // being retired.
        rtManager.endFrame();

        this->prevViewMatrix = viewMat;
        this->prevProjMatrix = projMat;

        bool presentResult = device.present();
        if (isCaptureRequested) device.endCapture();
        return presentResult;
    }

    void dx12Renderer::destroy() {
        device.flush(); 

        if (activePipeline) {
            activePipeline->destroy();
            activePipeline.reset();
        }

        pipelineManager.destroy();
        
        ImGui_ImplDX12_Shutdown();
        ImGui_ImplWin32_Shutdown();
        ImGui::DestroyContext();
        
        stager.destroy();
        dynamicBuffers.destroy();
        
        rtManager.destroy();
    }
}