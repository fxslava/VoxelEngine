#include "renderer/dx12Renderer.h"
#include <stdexcept>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>
#ifdef VOXEL_DX12_ONLY
#pragma warning(push)
#pragma warning(disable: 4996)
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#pragma warning(pop)
#endif
#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx12.h"
#include "rhi/dxHelper.h"
#include "scene/components.h"

#include "assets/assetManager.h"
#include "core/debugVariable.h"
#include "core/debugRegistry.h"
#include "renderer/passes/hybridPipeline.h"


static core::DebugVariable g_showImgui("r_showImgui", true, "Toggle ImGui visibility");

namespace {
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

namespace renderer {
    void dx12Renderer::initImGui(HWND hwnd) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO(); (void)io;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        ImGui::StyleColorsDark();

        if (!ImGui_ImplWin32_Init(hwnd)) throw std::runtime_error("ImGui_ImplWin32_Init failed");

        ImGui_ImplDX12_InitInfo initInfo;
        initInfo.Device               = device.getNativeDevice();
        initInfo.CommandQueue         = device.getMainQueue()->getNativeQueue();
        initInfo.NumFramesInFlight    = static_cast<int>(device.getSettings().frameCount);
        initInfo.RTVFormat            = SWAPCHAIN_FORMAT;
        initInfo.DSVFormat            = DXGI_FORMAT_UNKNOWN;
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

    void dx12Renderer::initialize(HWND hwnd, const rhi::graphicsSettings& settings) {
        DX_CHECK(device.initialize(hwnd, settings) ? S_OK : E_FAIL);

        uint32_t frameCount = settings.frameCount;
        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024) ? S_OK : E_FAIL);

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

        rtManager.initialize(device.getNativeDevice(), device.getAllocator(),
                             device.getMainQueue(), &rtvHeap, device.getRegistry());
        frameGraph.initialize(&rtManager);

        device.flush();
    }

    void dx12Renderer::initializePipelines(core::AssetManager* assetManager, compute::render::VoxelRenderManager* vManager) {
        pipelineManager.initialize(device.getNativeDevice(), assetManager);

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

        ImGui::Render();

        uint32_t frameIndex = device.getFrameIndex();
        dynamicBuffers.reset(frameIndex);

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

        RenderContext ctx;
        ctx.device = &device;
        ctx.dynamicBuffers = &dynamicBuffers;
        ctx.registry = &registry;
        ctx.materials = &materialLibrary;

        ctx.viewMatrix = viewMat;
        ctx.projMatrix = projMat;

        ctx.prevViewMatrix = this->prevViewMatrix;
        ctx.prevProjMatrix = this->prevProjMatrix;

        ctx.frameIndex = frameIndex;
        ctx.absoluteFrameCount = this->absoluteFrameCount++;
        ctx.renderWidth = device.getSettings().renderWidth;
        ctx.renderHeight = device.getSettings().renderHeight;
        ctx.displayWidth = device.getSettings().width;
        ctx.displayHeight = device.getSettings().height;
        ctx.currentBackBuffer = &renderTargets[frameIndex];
        ctx.currentRtv = renderTargets[frameIndex].getRtv().cpuHandle;
        ctx.grid = gridSettings;

        mainList.reset(frameIndex);

        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getRegistry()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        if (activePipeline) {
            activePipeline->addToGraph(frameGraph, ctx);
        }

        if (frameGraph.compile()) {
            frameGraph.execute(&mainList);
        }
#ifdef VOXEL_DX12_ONLY
        else throw std::runtime_error("Render graph compilation failed");
#endif
#ifdef VOXEL_DX12_ONLY
        rhi::gpuBuffer capture;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
        UINT64 bytes = 0;
        if (!capturePath.empty()) {
            auto* target = ctx.currentBackBuffer;
            auto desc = target->getNative()->GetDesc();
            device.getNativeDevice()->GetCopyableFootprints(&desc,0,1,0,&layout,nullptr,nullptr,&bytes);
            if (!capture.create(device.getAllocator(),bytes,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST))
                throw std::runtime_error("Cannot allocate screenshot readback");
            mainList.transitionBarrier(target,D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
            src.pResource = target->getNative();
            dst.pResource = capture.getNative();
            dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst.PlacedFootprint = layout;
            mainList.getGraphicsCommandList()->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
            mainList.transitionBarrier(target,D3D12_RESOURCE_STATE_PRESENT);
        }
#endif
        mainList.close();

        if (waitSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Wait(device.getSimFence(), waitSimValue);
        }

        device.getMainQueue()->executeCommandList(&mainList);

        if (signalSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Signal(device.getSimFence(), signalSimValue);
        }

        frameGraph.clear();

        rtManager.endFrame();

        this->prevViewMatrix = viewMat;
        this->prevProjMatrix = projMat;

#ifdef VOXEL_DX12_ONLY
        if (!capturePath.empty()) {
            device.flush();
            const auto* data = capture.mapForRead(bytes);
            if (!data || !stbi_write_png(capturePath.c_str(),ctx.displayWidth,ctx.displayHeight,4,data,layout.Footprint.RowPitch))
                throw std::runtime_error("Screenshot write failed");
            capture.unmapAfterRead();
            capturePath.clear();
        }
#endif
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
