#include "renderer/dx12Renderer.h"
#include <stdexcept>
#include <string>
#include <vector>
#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx12.h"
#include "core/dxHelper.h"
#include "scene/components.h"
#include "core/debugVariable.h"
#include "core/debugRegistry.h"
#include "renderer/passes/hybridPipeline.h"
#include "compute/svo/voxelRenderManager.h"

static core::DebugVariable g_showImgui("r_showImgui", true, "Toggle ImGui visibility");

namespace renderer {
    void dx12Renderer::initImGui(HWND hwnd) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO(); (void)io;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        ImGui::StyleColorsDark();

        if (!ImGui_ImplWin32_Init(hwnd)) throw std::runtime_error("ImGui_ImplWin32_Init failed");

        bindlessIndex imguiIndex = device.getRegistry()->allocate();
        D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle = device.getRegistry()->getCpuHandle(imguiIndex);
        D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle = device.getRegistry()->getGpuHandle(imguiIndex);

        if (!ImGui_ImplDX12_Init(
            device.getNativeDevice(), device.getSettings().frameCount, 
            SWAPCHAIN_FORMAT, device.getRegistry()->getHeap(), 
            cpuHandle, gpuHandle
        )) {
            throw std::runtime_error("ImGui_ImplDX12_Init failed");
        }

        unsigned char* pixels;
        int width, height;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
        if (!ImGui_ImplDX12_CreateDeviceObjects()) throw std::runtime_error("ImGui failed to create DX12 device objects");
    }

    // 1. Изменяем инициализацию (убираем хардкод settings)
    void dx12Renderer::initialize(HWND hwnd, const rhi::graphicsSettings& settings) {
        // Убрали локальную структуру settings, используем переданную снаружи
        DX_CHECK(device.initialize(hwnd, settings) ? S_OK : E_FAIL);

        uint32_t frameCount = settings.frameCount;
        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024) ? S_OK : E_FAIL);

        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, frameCount + 10, false);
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

        rtManager.initialize(&device, &rtvHeap, device.getRegistry());
        frameGraph.initialize(&device, &rtManager);

        device.flush();
    }

    void dx12Renderer::initializePipelines(core::AssetManager* assetManager, compute::render::VoxelRenderManager* vManager) {
        pipelineManager.initialize(device.getNativeDevice(), assetManager);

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
        rtManager.garbageCollect(0, 0);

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
        rtManager.clearAll();
    }

    void dx12Renderer::beginFrame() {
        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
    }

    bool dx12Renderer::render(entt::registry& registry, uint64_t waitSimValue, uint64_t signalSimValue) {
        bool isCaptureRequested = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (isCaptureRequested) device.startCapture();

        // 1. Начало кадра
        ImGui::Render();

        uint32_t frameIndex = device.getFrameIndex();
        dynamicBuffers.reset(frameIndex);

        // 2. Ищем активную камеру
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

        // 3. Формируем контекст
        RenderContext ctx;
        ctx.device = &device;
        ctx.dynamicBuffers = &dynamicBuffers;
        ctx.registry = &registry;
        
        // Текущие матрицы
        ctx.viewMatrix = viewMat;
        ctx.projMatrix = projMat;
        
        // [NEW] Матрицы из прошлого кадра
        ctx.prevViewMatrix = this->prevViewMatrix;
        ctx.prevProjMatrix = this->prevProjMatrix;
        
        ctx.frameIndex = frameIndex;
        ctx.absoluteFrameCount = this->absoluteFrameCount++; // Используем поле класса
        ctx.renderWidth = device.getSettings().renderWidth;
        ctx.renderHeight = device.getSettings().renderHeight;
        ctx.displayWidth = device.getSettings().width;
        ctx.displayHeight = device.getSettings().height;
        ctx.currentBackBuffer = &renderTargets[frameIndex];
        ctx.currentRtv = renderTargets[frameIndex].getRtv().cpuHandle;

        // Сбрасываем граф и CommandList
        mainList.reset(frameIndex);
        
        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getRegistry()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        if (activePipeline) {
            activePipeline->addToGraph(frameGraph, ctx);
        }

        frameGraph.compile();
        frameGraph.execute(&mainList);
        mainList.close();

        // [NEW] 1. Заставляем DX12 подождать завершения CUDA-симуляции
        if (waitSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Wait(device.getSimFence(), waitSimValue);
        }

        // 2. Отправляем графические команды на GPU
        device.getMainQueue()->executeCommandList(&mainList);
        
        // [NEW] 3. Сигнализируем, что DX12 закончил отрисовку кадра
        if (signalSimValue > 0) {
            device.getMainQueue()->getNativeQueue()->Signal(device.getSimFence(), signalSimValue);
        }
        
        frameGraph.clear();
        rtManager.garbageCollect(frameIndex);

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