#include "graphics/dx12Renderer.h"
#include <stdexcept>
#include <string>
#include <vector>
#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx12.h"
#include "core/dxHelper.h"
#include "core/debugVariable.h"
#include "core/debugRegistry.h"

static core::DebugVariable g_viewMode("r_viewMode", 
    core::EnumData{ 0, { "Albedo", "Normals", "Depth (WIP)", "Final Lighting (WIP)" } }, 
    "Select render target to display"
);
static core::DebugVariable g_rotationSpeed("r_rotSpeed", 0.01f, "Speed of cube rotation");
static core::DebugVariable g_enableRotation("r_enableRotation", true, "Toggle cube animation");
static core::DebugVariable g_showImgui("r_showImgui", true, "Toggle ImGui visibility");

namespace graphics {
    
    static std::wstring getAssetFullPath(const std::wstring& assetName) {
        wchar_t path[MAX_PATH];
        GetModuleFileNameW(nullptr, path, MAX_PATH);
        std::wstring exePath(path);
        size_t lastSlash = exePath.find_last_of(L"\\/");
        return exePath.substr(0, lastSlash + 1) + assetName;
    }

    void dx12Renderer::createGlobalRootSignature() {
        globalRootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            .addConstants(16, 0, 0, D3D12_SHADER_VISIBILITY_ALL) // b0: Root Constants
            .addConstantBufferView(1, 0, D3D12_SHADER_VISIBILITY_ALL) // b1: Scene Data
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 0) // t0: Bindless SRVs
            .endDescriptorTable()
            .addStaticSampler(D3D12_STATIC_SAMPLER_DESC{
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                0.0f, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL
            })
            .build(device.getNativeDevice());
    }

    void dx12Renderer::createPipeline() {
        std::wstring shaderPath = getAssetFullPath(L"shaders/shaders.hlsl"); 
        ID3DBlob* vsBlob = shaderManager.getOrCompile("BaseVS", shaderPath, "VSMain", "vs_5_1");
        ID3DBlob* psBlob = shaderManager.getOrCompile("BasePS", shaderPath, "PSMain", "ps_5_1");

        // ------------------------------------------------------------------------
        // TODO: [TECH DEBT] INPUT LAYOUT ABSTRACTION
        // Input layout is hardcoded here. It should be queried dynamically from 
        // the `staticMesh` or shader reflection to support different vertex formats 
        // (e.g., skinned meshes, terrain patches).
        // ------------------------------------------------------------------------
        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<DXGI_FORMAT> geometryRtvFormats = { GBUFFER_ALBEDO_FORMAT, GBUFFER_NORMAL_FORMAT };
        
        geometryPSO = graphicsPsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setVertexShader(vsBlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputElementDescs)
            .setRenderTargetFormats(geometryRtvFormats)
            .setDepthStencilFormat(device.getDepthFormat())
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device.getNativeDevice()); 
    }

    void dx12Renderer::initAssets() {
        // Generate abstract mesh
        myCube.generate(&device, &stager);

        // ------------------------------------------------------------------------
        // TODO: [TECH DEBT] ASSET MANAGEMENT & BINDLESS REGISTRY
        // Texture generation and SRV allocation shouldn't be here. We need a 
        // `MaterialSystem` or `TextureLoader` that loads assets, allocates them 
        // in the global SRV heap, and returns an integer `BindlessIndex`.
        // ------------------------------------------------------------------------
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
        
        // [UPDATED] Use Bindless Registry to allocate the SRV
        bindlessIndex checkerIndex = device.getRegistry()->allocate();
        device.getRegistry()->createSrvTexture2D(device.getNativeDevice(), checkerTexture.getNative(), checkerTexture.getFormat(), checkerIndex);
        
        // TODO: Store 'checkerIndex' in a material instance so the shader knows which texture to sample.
    }

    void dx12Renderer::initImGui(HWND hwnd) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO(); (void)io;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        ImGui::StyleColorsDark();

        if (!ImGui_ImplWin32_Init(hwnd)) throw std::runtime_error("ImGui_ImplWin32_Init failed");

        // [UPDATED] Allocate ImGui font texture using the Bindless Registry
        bindlessIndex imguiIndex = device.getRegistry()->allocate();

        // ImGui needs the raw CPU/GPU handles for this specific index
        D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle = device.getRegistry()->getHeap()->GetCPUDescriptorHandleForHeapStart();
        cpuHandle.ptr += imguiIndex.index * device.getNativeDevice()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        
        D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle = device.getRegistry()->getHeap()->GetGPUDescriptorHandleForHeapStart();
        gpuHandle.ptr += imguiIndex.index * device.getNativeDevice()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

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
        
        // Initial Scene Setup
        mainCamera.setPosition(0.0f, 1.5f, -3.0f);
        mainCamera.lookAt(0.0f, 0.0f, 0.0f);
        mainCamera.setPerspective(DirectX::XM_PIDIV4, static_cast<float>(width) / height, 0.1f, 100.0f);
        cubeTransform.position = {0.0f, 0.0f, 0.0f};

        createGlobalRootSignature();
        createPipeline();
        initAssets(); 
        initImGui(hwnd);

        rtManager.initialize(&device, &rtvHeap, device.getRegistry());
        frameGraph.initialize(&device, &rtManager);

        device.flush(); 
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

        // Update Camera aspect ratio to prevent stretching
        mainCamera.setAspectRatio(static_cast<float>(width) / height);
    }

    bool dx12Renderer::render() {
        bool isCaptureRequested = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (isCaptureRequested) device.startCapture();

        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        if (g_showImgui.asBool()) core::DebugRegistry::get().renderImGui();

        uint32_t frameIndex = device.getFrameIndex();
        dynamicBuffers.reset(frameIndex);

        // ------------------------------------------------------------------------
        // TODO: [TECH DEBT] UPDATE LOOP SEPARATION
        // Game logic updates (like rotation) should happen in `Engine::Update()`, 
        // not inside the `Renderer::render()` loop.
        // ------------------------------------------------------------------------
        if (g_enableRotation.asBool()) {
            cubeTransform.rotation.y += g_rotationSpeed.asFloat();
            cubeTransform.rotation.x += g_rotationSpeed.asFloat() * 0.5f;
        }

        // Prepare matrices using the high-level classes
        DirectX::XMMATRIX model = cubeTransform.getMatrix();
        DirectX::XMMATRIX view = mainCamera.getViewMatrix();
        DirectX::XMMATRIX proj = mainCamera.getProjectionMatrix();
        
        struct SceneData {
            DirectX::XMMATRIX model;
            DirectX::XMMATRIX view;
            DirectX::XMMATRIX proj;
            DirectX::XMMATRIX mvp;
        } sceneData;

        sceneData.model = DirectX::XMMatrixTranspose(model);
        sceneData.view  = DirectX::XMMatrixTranspose(view);
        sceneData.proj  = DirectX::XMMatrixTranspose(proj);
        sceneData.mvp   = DirectX::XMMatrixTranspose(model * view * proj);

        dynamicAllocation cbvAlloc = dynamicBuffers.allocate(frameIndex, sizeof(SceneData));
        memcpy(cbvAlloc.cpuAddress, &sceneData, sizeof(SceneData));

        mainList.reset(frameIndex);
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);
        
        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getRegistry()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        // ==========================================
        // PASS 1: G-BUFFER GEOMETRY
        // ==========================================
        struct GeomData { rgResourceHandle albedo, normal; };
        frameGraph.addPass<GeomData>("Geometry_Pass",
            [&](rgBuilder& builder, GeomData& data) {
                textureDesc albedoDesc = textureDesc::renderTarget(viewport.Width, viewport.Height, GBUFFER_ALBEDO_FORMAT, 0.1f, 0.1f, 0.1f, 1.0f);
                textureDesc normalDesc = textureDesc::renderTarget(viewport.Width, viewport.Height, GBUFFER_NORMAL_FORMAT, 0.0f, 0.0f, 0.0f, 1.0f);

                data.albedo = builder.createTexture("GBuffer_Albedo", albedoDesc);
                data.normal = builder.createTexture("GBuffer_Normal", normalDesc);
                
                builder.writeRenderTarget(data.albedo);
                builder.writeRenderTarget(data.normal);
            },
            [=](const GeomData& data, rgExecutionContext& ctx, d3d12CommandList& cmdList) {
                
                cmdList.setPipelineState(geometryPSO.Get());
                cmdList.setGraphicsRootSignature(globalRootSignature.Get());

                // Bindless Data
                cmdList.getGraphicsCommandList()->SetGraphicsRoot32BitConstant(0, 0, 0); 
                cmdList.setGraphicsRootConstantBufferView(1, cbvAlloc.gpuAddress);
                cmdList.getGraphicsCommandList()->SetGraphicsRootDescriptorTable(2, device.getRegistry()->getHeap()->GetGPUDescriptorHandleForHeapStart());

                D3D12_CPU_DESCRIPTOR_HANDLE rtvAlbedo = ctx.getRtv(data.albedo);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvNormal = ctx.getRtv(data.normal);
                
                D3D12_CPU_DESCRIPTOR_HANDLE nativeRTVs[] = { rtvAlbedo, rtvNormal };
                descriptorHandle dsvHandle = device.getDsvHandle();
                
                cmdList.getGraphicsCommandList()->OMSetRenderTargets(2, nativeRTVs, FALSE, &dsvHandle.cpuHandle);

                const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
                const float clearNormal[] = { 0.0f, 0.0f, 0.0f, 1.0f };
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvAlbedo, clearColor, 0, nullptr);
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvNormal, clearNormal, 0, nullptr);
                cmdList.clearDepthStencil(dsvHandle, 1.0f, 0);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                
                // Draw using the abstract mesh interface
                myCube.draw(&cmdList);
            }
        );

        // ==========================================
        // PASS 2: DEBUG COPY 
        // ==========================================
        struct CopyData { rgResourceHandle src, dst; };
        frameGraph.addPass<CopyData>("Debug_Copy_Pass",
            [&](rgBuilder& builder, CopyData& data) {
                std::string srcName = (g_viewMode.asEnum() == 1) ? "GBuffer_Normal" : "GBuffer_Albedo";
                data.src = builder.getTexture(srcName);
                data.dst = builder.importResource("BackBuffer", &renderTargets[frameIndex], D3D12_RESOURCE_STATE_PRESENT);
                
                builder.readCopySrc(data.src);
                builder.writeCopyDest(data.dst);
            },
            [=](const CopyData& data, rgExecutionContext& ctx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->CopyResource(ctx.getResource(data.dst)->getNative(), ctx.getResource(data.src)->getNative());
            }
        );

        // ==========================================
        // PASS 3: IMGUI UI
        // ==========================================
        struct UIData { rgResourceHandle target; };
        frameGraph.addPass<UIData>("UI_Pass",
            [&](rgBuilder& builder, UIData& data) {
                data.target = builder.getTexture("BackBuffer");
                builder.writeRenderTarget(data.target);
            },
            [=](const UIData& data, rgExecutionContext& ctx, d3d12CommandList& cmdList) {
                D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtvHandles[frameIndex].cpuHandle;
                cmdList.getGraphicsCommandList()->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
                
                ImGui::Render();
                ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cmdList.getGraphicsCommandList());
            }
        );

        // ==========================================
        // PASS 4: PREPARE PRESENT
        // ==========================================
        struct PresentData { rgResourceHandle target; };
        frameGraph.addPass<PresentData>("Present_Pass",
            [&](rgBuilder& builder, PresentData& data) {
                data.target = builder.getTexture("BackBuffer");
                builder.setPresentState(data.target);
            },
            [](const PresentData&, rgExecutionContext&, d3d12CommandList&) {}
        );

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
        
        myCube.destroy(); // Clean up static mesh buffers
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