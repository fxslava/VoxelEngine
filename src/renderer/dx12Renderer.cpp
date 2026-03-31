#include "renderer/dx12Renderer.h"
#include <stdexcept>
#include <string>
#include <vector>
#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx12.h"
#include "core/dxHelper.h"
#include "core/components.h"
#include "core/debugVariable.h"
#include "core/debugRegistry.h"
#include "renderer/passes/hybridPipeline.h"

static core::DebugVariable g_showImgui("r_showImgui", true, "Toggle ImGui visibility");

namespace renderer {

    void dx12Renderer::createGlobalRootSignature() {
        globalRootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            
            // Root Parameter 0: b0
            .addConstants(16, 0, 0, D3D12_SHADER_VISIBILITY_ALL) 
            
            // Root Parameter 1: b1
            .addConstantBufferView(1, 0, D3D12_SHADER_VISIBILITY_ALL) 
            
            // Root Parameter 2: t0, space0 (Textures)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 0) 
            .endDescriptorTable()
            
            // Root Parameter 3: t0, space1 (Vertex Buffers)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 1) 
            .endDescriptorTable()
            
            // Root Parameter 4: t0, space2 (Index Buffers)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 2) 
            .endDescriptorTable()
            
            // Root Parameter 5: u0, space0 (UAVs for Compute)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UINT_MAX, 0, 0) 
            .endDescriptorTable()
            
            .addStaticSampler(D3D12_STATIC_SAMPLER_DESC{
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                0.0f, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL
            })
            .build(device.getNativeDevice());
    }

    void dx12Renderer::initAssets() {
        // Generate abstract mesh (Allocates SRVs internally now)
        myCube.generate(&device, &stager);

        const uint32_t texWidth = 256;
        const uint32_t texHeight = 256;
        std::vector<uint8_t> textureData(texWidth * texHeight * 4);
        
        for (uint32_t y = 0; y < texHeight; y++) {
            for (uint32_t x = 0; x < texWidth; x++) {
                bool isWhite = ((x / 32) % 2) == ((y / 32) % 2);
                uint8_t color = isWhite ? 255 : 50;
                size_t idx = (y * texWidth + x) * 4;
                textureData[idx + 0] = color;
                textureData[idx + 1] = color;
                textureData[idx + 2] = color;
                textureData[idx + 3] = 255;  
            }
        }

        checkerTexture.createTexture2D(device.getAllocator(), texWidth, texHeight, DXGI_FORMAT_R8G8B8A8_UNORM);
        stager.uploadTexture(&checkerTexture, textureData.data(), texWidth, texHeight, 4);
        stager.submitAndWait();
        
        // Allocate texture in Bindless Registry
        checkerIndex = device.getRegistry()->allocate();
        device.getRegistry()->createSrvTexture2D(device.getNativeDevice(), checkerTexture.getNative(), checkerTexture.getFormat(), checkerIndex);
    }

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

    void dx12Renderer::initialize(HWND hwnd, int width, int height) {
        graphicsSettings settings;
        settings.width = width;
        settings.height = height;
        settings.vsync = true;
        settings.frameCount = 2; 

        DX_CHECK(device.initialize(hwnd, settings) ? S_OK : E_FAIL);
        stager.initialize(&device);

        uint32_t frameCount = settings.frameCount;
        DX_CHECK(dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024) ? S_OK : E_FAIL);

        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, frameCount + 10, false);
        rtvHandles.resize(frameCount);
        renderTargets.resize(frameCount);

        for (uint32_t i = 0; i < frameCount; i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            DX_CHECK(device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer)));
            renderTargets[i].attach(backBuffer, D3D12_RESOURCE_STATE_PRESENT);
            rtvHandles[i] = rtvHeap.allocate();
            device.getNativeDevice()->CreateRenderTargetView(renderTargets[i].getNative(), nullptr, rtvHandles[i].cpuHandle);
        }

        mainList.initialize(device.getNativeDevice(), D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount);

        viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
        scissorRect = { 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };

        createGlobalRootSignature();
        initAssets(); 
        initImGui(hwnd);

        rtManager.initialize(&device, &rtvHeap, device.getRegistry());
        frameGraph.initialize(&device, &rtManager);

        device.flush(); 

        // Инициализируем пайплайн
        activePipeline = std::make_unique<HybridPipeline>();
        activePipeline->buildPipeline();
        activePipeline->initialize(&device, globalRootSignature.Get(), &shaderManager);
    }

    void dx12Renderer::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        device.flush();

        frameGraph.clear(); 
        rtManager.garbageCollect(0, 0);

        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            renderTargets[i].attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
            if (rtvHandles[i].isValid()) {
                rtvHeap.free(rtvHandles[i]);
                rtvHandles[i] = {};
            }
        }

        device.resize(width, height);

        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            DX_CHECK(device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer)));
            
            renderTargets[i].attach(backBuffer, D3D12_RESOURCE_STATE_PRESENT);
            rtvHandles[i] = rtvHeap.allocate();
            device.getNativeDevice()->CreateRenderTargetView(
                renderTargets[i].getNative(), nullptr, rtvHandles[i].cpuHandle);
        }

        viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
        scissorRect = { 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
    }

    uint32_t dx12Renderer::createDefaultTexture() {
        return checkerIndex.index;
    }

    core::MeshComponent dx12Renderer::createDefaultCube() {
        return core::MeshComponent{
            myCube.getVertexBufferSrvIndex(),
            myCube.getIndexBufferSrvIndex(),
            myCube.getIndexCount(),
            &myCube
        };
    }

    bool dx12Renderer::render(entt::registry& registry) {
        bool isCaptureRequested = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (isCaptureRequested) device.startCapture();

        // 1. Начало кадра
        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        if (g_showImgui.asBool()) core::DebugRegistry::get().renderImGui(); // Убедись, что переменная доступна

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
        ctx.viewMatrix = viewMat;
        ctx.projMatrix = projMat;
        ctx.frameIndex = frameIndex;
        ctx.screenWidth = viewport.Width;
        ctx.screenHeight = viewport.Height;
        ctx.currentBackBuffer = &renderTargets[frameIndex];
        ctx.currentRtv = rtvHandles[frameIndex].cpuHandle;

        // Сбрасываем граф и CommandList
        mainList.reset(frameIndex);
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);
        
        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getRegistry()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        // 4. ПАЙПЛАЙН, СДЕЛАЙ ВСЁ САМ!
        if (activePipeline) {
            activePipeline->addToGraph(frameGraph, ctx);
        }

        // 5. Исполнение Графа
        frameGraph.compile();
        frameGraph.execute(&mainList);
        
        mainList.close();
        device.getMainQueue()->executeCommandList(&mainList);
        
        frameGraph.clear();
        rtManager.garbageCollect(frameIndex);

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
        
        myCube.destroy(); 
        checkerTexture.attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
        
        ImGui_ImplDX12_Shutdown();
        ImGui_ImplWin32_Shutdown();
        ImGui::DestroyContext();
        
        stager.destroy();
        dynamicBuffers.destroy();
        
        rtManager.destroy();
        
        for (size_t i = 0; i < rtvHandles.size(); i++) {
            rtvHeap.free(rtvHandles[i]);
        }
    }
}