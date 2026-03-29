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

    void dx12Renderer::createPipeline() {
        std::wstring shaderPath = getAssetFullPath(L"shaders/shaders.hlsl"); 
        ID3DBlob* vsBlob = shaderManager.getOrCompile("BaseVS", shaderPath, "VSMain", "vs_5_1");
        ID3DBlob* psBlob = shaderManager.getOrCompile("BasePS", shaderPath, "PSMain", "ps_5_1");

        shaderReflector reflector;
        if (reflector.reflect(vsBlob)) {}

        rootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            .addConstantBufferView(0, 0, D3D12_SHADER_VISIBILITY_VERTEX)
            .addConstants(1, 1, 0, D3D12_SHADER_VISIBILITY_PIXEL)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_PIXEL)
            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 0)
            .endDescriptorTable()
            .addStaticSampler(D3D12_STATIC_SAMPLER_DESC{
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                0.0f, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_PIXEL
            })
            .build(device.getNativeDevice());

        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<DXGI_FORMAT> geometryRtvFormats = { 
            DXGI_FORMAT_R8G8B8A8_UNORM,       
            DXGI_FORMAT_R8G8B8A8_UNORM    
        };
        
        geometryPSO = graphicsPsoBuilder()
            .setRootSignature(rootSignature.Get())
            .setVertexShader(vsBlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputElementDescs)
            .setRenderTargetFormats(geometryRtvFormats)
            .setDepthStencilFormat(device.getDepthFormat())
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device.getNativeDevice()); 
    }

    void dx12Renderer::createGeometry() {
        vertex cubeVertices[] = {
            // Front face (Normal: 0, 0, -1)
            { { -0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,0,-1 } },
            { { -0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,0,-1 } },
            { {  0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,0,-1 } },
            { {  0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,0,-1 } },
            // Back face (Normal: 0, 0, 1)
            { {  0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,0,1 } },
            { {  0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,0,1 } },
            { { -0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,0,1 } },
            { { -0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,0,1 } },
            // Left face (Normal: -1, 0, 0)
            { { -0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 0,1 }, { -1,0,0 } },
            { { -0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 0,0 }, { -1,0,0 } },
            { { -0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 1,0 }, { -1,0,0 } },
            { { -0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 1,1 }, { -1,0,0 } },
            // Right face (Normal: 1, 0, 0)
            { {  0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 0,1 }, { 1,0,0 } },
            { {  0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 0,0 }, { 1,0,0 } },
            { {  0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 1,0 }, { 1,0,0 } },
            { {  0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 1,1 }, { 1,0,0 } },
            // Top face (Normal: 0, 1, 0)
            { { -0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,1,0 } },
            { { -0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,1,0 } },
            { {  0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,1,0 } },
            { {  0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,1,0 } },
            // Bottom face (Normal: 0, -1, 0)
            { { -0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,-1,0 } },
            { { -0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,-1,0 } },
            { {  0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,-1,0 } },
            { {  0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,-1,0 } }
        };

        uint16_t cubeIndices[] = {
            0, 1, 2, 0, 2, 3,       
            4, 5, 6, 4, 6, 7,       
            8, 9, 10, 8, 10, 11,    
            12, 13, 14, 12, 14, 15, 
            16, 17, 18, 16, 18, 19, 
            20, 21, 22, 20, 22, 23  
        };

        const size_t vBufferSize = sizeof(cubeVertices);
        const size_t iBufferSize = sizeof(cubeIndices);

        vertexBuffer.create(device.getAllocator(), vBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        indexBuffer.create(device.getAllocator(), iBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

        stager.uploadBuffer(&vertexBuffer, cubeVertices, vBufferSize);
        stager.uploadBuffer(&indexBuffer, cubeIndices, iBufferSize);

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

        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvDesc.Format = checkerTexture.getFormat();
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MipLevels = 1;
        
        descriptorHandle checkerSrvHandle = device.getSrvHeap()->allocate();
        device.getNativeDevice()->CreateShaderResourceView(checkerTexture.getNative(), &srvDesc, checkerSrvHandle.cpuHandle);

        vertexBufferView.BufferLocation = vertexBuffer.getGpuAddress();
        vertexBufferView.StrideInBytes = sizeof(vertex);
        vertexBufferView.SizeInBytes = static_cast<UINT>(vBufferSize);

        indexBufferView.BufferLocation = indexBuffer.getGpuAddress();
        indexBufferView.Format = DXGI_FORMAT_R16_UINT;
        indexBufferView.SizeInBytes = static_cast<UINT>(iBufferSize);
    }

    void dx12Renderer::createGBuffer(int width, int height) {
        if (gAlbedoRtv.isValid()) rtvHeap.free(gAlbedoRtv);
        if (gNormalRtv.isValid()) rtvHeap.free(gNormalRtv);

        D3D12_CLEAR_VALUE albedoClear = {};
        albedoClear.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        albedoClear.Color[0] = 0.1f;
        albedoClear.Color[1] = 0.1f;
        albedoClear.Color[2] = 0.1f;
        albedoClear.Color[3] = 1.0f;

        gAlbedo.createTexture2D(device.getAllocator(), width, height, DXGI_FORMAT_R8G8B8A8_UNORM, 
            D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, &albedoClear);
        gAlbedo.setName(L"GBuffer_Albedo");

        D3D12_CLEAR_VALUE normalClear = {};
        normalClear.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        normalClear.Color[0] = 0.0f;
        normalClear.Color[1] = 0.0f;
        normalClear.Color[2] = 0.0f;
        normalClear.Color[3] = 1.0f;

        gNormal.createTexture2D(device.getAllocator(), width, height, DXGI_FORMAT_R8G8B8A8_UNORM, 
            D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, &normalClear);
        gNormal.setName(L"GBuffer_Normal");

        D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
        rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;

        rtvDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        gAlbedoRtv = rtvHeap.allocate();
        device.getNativeDevice()->CreateRenderTargetView(gAlbedo.getNative(), &rtvDesc, gAlbedoRtv.cpuHandle);

        rtvDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        gNormalRtv = rtvHeap.allocate();
        device.getNativeDevice()->CreateRenderTargetView(gNormal.getNative(), &rtvDesc, gNormalRtv.cpuHandle);

        if (!gAlbedoSrv.isValid()) gAlbedoSrv = device.getSrvHeap()->allocate();
        if (!gNormalSrv.isValid()) gNormalSrv = device.getSrvHeap()->allocate();

        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MipLevels = 1;

        srvDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        device.getNativeDevice()->CreateShaderResourceView(gAlbedo.getNative(), &srvDesc, gAlbedoSrv.cpuHandle);

        srvDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        device.getNativeDevice()->CreateShaderResourceView(gNormal.getNative(), &srvDesc, gNormalSrv.cpuHandle);
    }

    void dx12Renderer::initImGui(HWND hwnd) {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        
        ImGuiIO& io = ImGui::GetIO(); (void)io;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        
        ImGui::StyleColorsDark();

        if (!ImGui_ImplWin32_Init(hwnd)) {
            throw std::runtime_error("ImGui_ImplWin32_Init failed");
        }

        descriptorHandle imguiSrv = device.getSrvHeap()->allocate();

        if (!ImGui_ImplDX12_Init(
            device.getNativeDevice(), 
            device.getSettings().frameCount, 
            DXGI_FORMAT_R8G8B8A8_UNORM, 
            device.getSrvHeap()->getHeap(), 
            imguiSrv.cpuHandle, 
            imguiSrv.gpuHandle
        )) {
            throw std::runtime_error("ImGui_ImplDX12_Init failed");
        }

        unsigned char* pixels;
        int width, height;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

        if (!ImGui_ImplDX12_CreateDeviceObjects()) {
            throw std::runtime_error("ImGui failed to create DX12 device objects");
        }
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

        rtvHeap.initialize(device.getNativeDevice(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, frameCount + 2, false);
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
        
        createPipeline();
        createGeometry(); 
        createGBuffer(width, height);
        initImGui(hwnd);

        frameGraph.initialize(&device);

        device.flush(); 
    }

    void dx12Renderer::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        device.flush();

        frameGraph = renderGraph();
        frameGraph.initialize(&device);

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

        createGBuffer(width, height);
    }

    bool dx12Renderer::render() {
        bool isCaptureRequested = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (isCaptureRequested) {
            device.startCapture();
        }

        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        if (g_showImgui.asBool()) {
            core::DebugRegistry::get().renderImGui();
        }

        uint32_t frameIndex = device.getFrameIndex();
        dynamicBuffers.reset(frameIndex);

        if (g_enableRotation.asBool()) {
            rotationAngle += g_rotationSpeed.asFloat();
        }

        DirectX::XMMATRIX model = DirectX::XMMatrixRotationY(rotationAngle) * DirectX::XMMatrixRotationX(rotationAngle * 0.5f);
        DirectX::XMMATRIX view = DirectX::XMMatrixLookAtLH({0, 1.5f, -3}, {0,0,0}, {0,1,0});
        DirectX::XMMATRIX proj = DirectX::XMMatrixPerspectiveFovLH(DirectX::XM_PIDIV4, viewport.Width/viewport.Height, 0.1f, 100.0f);
        
        struct SceneData {
            DirectX::XMMATRIX model;
            DirectX::XMMATRIX view;
            DirectX::XMMATRIX proj;
            DirectX::XMMATRIX mvp;
        } sceneData;

        sceneData.model = DirectX::XMMatrixTranspose(model);
        sceneData.view = DirectX::XMMatrixTranspose(view);
        sceneData.proj = DirectX::XMMatrixTranspose(proj);
        sceneData.mvp = DirectX::XMMatrixTranspose(model * view * proj);

        dynamicAllocation cbvAlloc = dynamicBuffers.allocate(frameIndex, sizeof(SceneData));
        memcpy(cbvAlloc.cpuAddress, &sceneData, sizeof(SceneData));

        mainList.reset(frameIndex);
        
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);
        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getSrvHeap()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        frameGraph.clear();

        // ==========================================
        // PASS 1: G-BUFFER GEOMETRY
        // ==========================================
        struct GeomData { rgResourceHandle albedo, normal; };
        frameGraph.addPass<GeomData>("Geometry_Pass",
            [&](rgBuilder& builder, GeomData& data) {
                data.albedo = builder.importResource("GBuffer_Albedo", &gAlbedo, gAlbedo.getState());
                data.normal = builder.importResource("GBuffer_Normal", &gNormal, gNormal.getState());
                
                builder.writeRenderTarget(data.albedo);
                builder.writeRenderTarget(data.normal);
            },
            [=](const GeomData& data, rgExecutionContext& ctx, d3d12CommandList& cmdList) {
                cmdList.setPipelineState(geometryPSO.Get());
                cmdList.setGraphicsRootSignature(rootSignature.Get());
                
                cmdList.setGraphicsRootConstantBufferView(0, cbvAlloc.gpuAddress);
                cmdList.getGraphicsCommandList()->SetGraphicsRoot32BitConstant(1, 0, 0);
                cmdList.getGraphicsCommandList()->SetGraphicsRootDescriptorTable(2, device.getSrvHeap()->getHeap()->GetGPUDescriptorHandleForHeapStart());

                D3D12_CPU_DESCRIPTOR_HANDLE nativeRTVs[] = { gAlbedoRtv.cpuHandle, gNormalRtv.cpuHandle };
                descriptorHandle dsvHandle = device.getDsvHandle();
                cmdList.getGraphicsCommandList()->OMSetRenderTargets(2, nativeRTVs, FALSE, &dsvHandle.cpuHandle);

                const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
                const float clearNormal[] = { 0.0f, 0.0f, 0.0f, 1.0f };
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(gAlbedoRtv.cpuHandle, clearColor, 0, nullptr);
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(gNormalRtv.cpuHandle, clearNormal, 0, nullptr);
                cmdList.clearDepthStencil(dsvHandle, 1.0f, 0);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmdList.setVertexBuffers(0, 1, &vertexBufferView);
                cmdList.setIndexBuffer(&indexBufferView);
                cmdList.drawIndexedInstanced(36, 1, 0, 0, 0);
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
                gpuResource* srcRes = ctx.getResource(data.src);
                gpuResource* dstRes = ctx.getResource(data.dst);
                cmdList.getGraphicsCommandList()->CopyResource(dstRes->getNative(), srcRes->getNative());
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
        bool presentResult = device.present();

        if (isCaptureRequested) {
            device.endCapture();
        }

        return presentResult;
    }

    void dx12Renderer::destroy() {
        device.flush(); 
        
        ImGui_ImplDX12_Shutdown();
        ImGui_ImplWin32_Shutdown();
        ImGui::DestroyContext();

        if (gAlbedoRtv.isValid()) rtvHeap.free(gAlbedoRtv);
        if (gNormalRtv.isValid()) rtvHeap.free(gNormalRtv);
        
        stager.destroy();
        dynamicBuffers.destroy();
        for (size_t i = 0; i < rtvHandles.size(); i++) {
            rtvHeap.free(rtvHandles[i]);
        }
    }
}