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

static core::DebugVariable g_viewMode("r_viewMode", 
    core::EnumData{ 0, { "Albedo", "Normals", "Depth (WIP)", "Final Lighting (WIP)" } }, 
    "Select render target to display"
);
static core::DebugVariable g_rotationSpeed("r_rotSpeed", 0.01f, "Speed of cube rotation");
static core::DebugVariable g_enableRotation("r_enableRotation", true, "Toggle cube animation");
static core::DebugVariable g_showImgui("r_showImgui", true, "Toggle ImGui visibility");

// Draw Mode selector for Hybrid pipeline
static core::DebugVariable g_drawMode("r_drawMode", 
    core::EnumData{ 0, { "Classic IA Cube", "Compute Tessellated (Bindless)" } }, 
    "Select which cube to draw"
);

namespace renderer {
    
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

    void dx12Renderer::createPipeline() {
        std::wstring shaderPath = getAssetFullPath(L"shaders/shaders.hlsl"); 
        
        // Compile Vertex Shaders
        ID3DBlob* vsIABlob = shaderManager.getOrCompile("BaseVS_IA", shaderPath, "VSMain_IA", "vs_5_1");
        ID3DBlob* vsBindlessBlob = shaderManager.getOrCompile("BaseVS_Bindless", shaderPath, "VSMain_Bindless", "vs_5_1");
        
        // Compile Pixel Shader
        ID3DBlob* psBlob = shaderManager.getOrCompile("BasePS", shaderPath, "PSMain", "ps_5_1");

        // Compile Compute Shader for Tessellation
        std::wstring computePath = getAssetFullPath(L"shaders/compute_tess.hlsl"); 
        ID3DBlob* csBlob = shaderManager.getOrCompile("TessCS", computePath, "CSMain", "cs_5_1");

        // Input layout only required for the Classic IA Pipeline
        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<DXGI_FORMAT> geometryRtvFormats = { GBUFFER_ALBEDO_FORMAT, GBUFFER_NORMAL_FORMAT };
        
        // 1. Classic Pipeline (With Input Layout)
        geometryPSO = graphicsPsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setVertexShader(vsIABlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputElementDescs) 
            .setRenderTargetFormats(geometryRtvFormats)
            .setDepthStencilFormat(device.getDepthFormat())
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device.getNativeDevice()); 

        // 2. Bindless Pipeline (No Input Layout required)
        bindlessPSO = graphicsPsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setVertexShader(vsBindlessBlob)
            .setPixelShader(psBlob)
            .setInputLayout({}) // Clean empty input layout!
            .setRenderTargetFormats(geometryRtvFormats)
            .setDepthStencilFormat(device.getDepthFormat())
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device.getNativeDevice());

        // 3. Compute Pipeline
        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = globalRootSignature.Get();
        computeDesc.CS = { csBlob->GetBufferPointer(), csBlob->GetBufferSize() };
        DX_CHECK(device.getNativeDevice()->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&computeTessPSO)));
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

    void dx12Renderer::populateDefaultScene(entt::registry& registry) {
        auto camEntity = registry.create();
        core::CameraComponent camComp;
        camComp.cam = mainCamera;
        camComp.isMain = true;
        registry.emplace<core::CameraComponent>(camEntity, camComp);

        auto cubeEntity = registry.create();
        registry.emplace<core::transform>(cubeEntity, cubeTransform);
        registry.emplace<core::MaterialComponent>(cubeEntity, core::MaterialComponent{checkerIndex.index});
        registry.emplace<core::MeshComponent>(cubeEntity, core::MeshComponent{
            myCube.getVertexBufferSrvIndex(),
            myCube.getIndexBufferSrvIndex(),
            myCube.getIndexCount(),
            &myCube
        });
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
        mainCamera.setAspectRatio(static_cast<float>(width) / height);
    }

    bool dx12Renderer::render(entt::registry& registry) {
        bool isCaptureRequested = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (isCaptureRequested) device.startCapture();

        ImGui_ImplDX12_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        if (g_showImgui.asBool()) core::DebugRegistry::get().renderImGui();

        uint32_t frameIndex = device.getFrameIndex();
        dynamicBuffers.reset(frameIndex);

        core::camera* activeCam = &mainCamera;
        auto camView = registry.view<core::CameraComponent>();
        for (auto entity : camView) {
            if (camView.get<core::CameraComponent>(entity).isMain) {
                activeCam = &camView.get<core::CameraComponent>(entity).cam;
                break;
            }
        }

        if (g_enableRotation.asBool()) {
            auto tfView = registry.view<core::transform>();
            for (auto entity : tfView) {
                auto& tf = tfView.get<core::transform>(entity);
                tf.rotation.y += g_rotationSpeed.asFloat();
                tf.rotation.x += g_rotationSpeed.asFloat() * 0.5f;
            }
        }

        mainList.reset(frameIndex);
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);
        
        // Bind the global Bindless Descriptor Heap
        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getRegistry()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        // ==========================================
        // PASS 1: COMPUTE TESSELLATION
        // ==========================================
        struct ComputeData { rgResourceHandle tessellatedVerts; };
        
        frameGraph.addPass<ComputeData>("Compute_Tessellation",
            [&](rgBuilder& builder, ComputeData& data) {
                // 12 triangles * 4 new triangles * 3 vertices = 144 vertices (32 bytes each)
                data.tessellatedVerts = builder.createBuffer("TessellatedCube", bufferDesc::structured(144, sizeof(vertex)));
                builder.writeCompute(data.tessellatedVerts); 
            },
            [=, &registry](const ComputeData& data, rgExecutionContext& ctx, d3d12CommandList& cmdList) {
                bindlessIndex uavIdx = ctx.getUav(data.tessellatedVerts);

                cmdList.setPipelineState(computeTessPSO.Get());
                cmdList.setComputeRootSignature(globalRootSignature.Get());

                auto globalHeapStart = device.getRegistry()->getHeap()->GetGPUDescriptorHandleForHeapStart();
                cmdList.setComputeRootDescriptorTable(2, globalHeapStart); // t0
                cmdList.setComputeRootDescriptorTable(3, globalHeapStart); // t1
                cmdList.setComputeRootDescriptorTable(4, globalHeapStart); // t2
                cmdList.setComputeRootDescriptorTable(5, globalHeapStart); // u0

                struct ComputeParams {
                    uint32_t vIdx = 0;
                    uint32_t iIdx = 0;
                    uint32_t uIdx = 0;
                    uint32_t pad = 0;
                } params;

                auto meshView = registry.view<core::MeshComponent>();
                for(auto entity : meshView) {
                    auto& mesh = meshView.get<core::MeshComponent>(entity);
                    params.vIdx = mesh.vbSrvIndex;
                    params.iIdx = mesh.ibSrvIndex;
                    break; 
                }
                
                params.uIdx = uavIdx.index;
                cmdList.setComputeRoot32BitConstants(0, 4, &params, 0);
                cmdList.dispatch(1, 1, 1); 
            }
        );

        // ==========================================
        // PASS 2: G-BUFFER GEOMETRY
        // ==========================================
        struct GeomData { 
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle tessellatedVerts; 
        };
        
        frameGraph.addPass<GeomData>("Geometry_Pass",
            [&](rgBuilder& builder, GeomData& data) {
                textureDesc albedoDesc = textureDesc::renderTarget(viewport.Width, viewport.Height, GBUFFER_ALBEDO_FORMAT, 0.1f, 0.1f, 0.1f, 1.0f);
                textureDesc normalDesc = textureDesc::renderTarget(viewport.Width, viewport.Height, GBUFFER_NORMAL_FORMAT, 0.0f, 0.0f, 0.0f, 1.0f);

                data.albedo = builder.createTexture("GBuffer_Albedo", albedoDesc);
                data.normal = builder.createTexture("GBuffer_Normal", normalDesc);
                
                builder.writeRenderTarget(data.albedo);
                builder.writeRenderTarget(data.normal);
                
                data.tessellatedVerts = builder.getBuffer("TessellatedCube");
                builder.readCompute(data.tessellatedVerts); 
            },
            [=, &registry](const GeomData& data, rgExecutionContext& ctx, d3d12CommandList& cmdList) {
                
                cmdList.setGraphicsRootSignature(globalRootSignature.Get());

                auto globalHeapStart = device.getRegistry()->getHeap()->GetGPUDescriptorHandleForHeapStart();
                cmdList.setGraphicsRootDescriptorTable(2, globalHeapStart);
                cmdList.setGraphicsRootDescriptorTable(3, globalHeapStart);
                cmdList.setGraphicsRootDescriptorTable(4, globalHeapStart);
                cmdList.setGraphicsRootDescriptorTable(5, globalHeapStart);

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

                int drawMode = g_drawMode.asEnum();
                if (drawMode == 0) {
                    cmdList.setPipelineState(geometryPSO.Get());
                } else {
                    cmdList.setPipelineState(bindlessPSO.Get());
                }

                auto view = registry.view<core::transform, core::MeshComponent, core::MaterialComponent>();
                
                struct RootConstants {
                    uint32_t vbIdx; uint32_t texIdx; uint32_t chunkId; uint32_t materialId;
                } constants;

                for (auto entity : view) {
                    auto& tf = view.get<core::transform>(entity);
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    auto& mat = view.get<core::MaterialComponent>(entity);

                    DirectX::XMMATRIX model = tf.getMatrix();
                    DirectX::XMMATRIX viewMat = activeCam->getViewMatrix();
                    DirectX::XMMATRIX projMat = activeCam->getProjectionMatrix();
                    
                    struct SceneData { DirectX::XMMATRIX model, view, proj, mvp; } sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(model);
                    sceneData.view  = DirectX::XMMatrixTranspose(viewMat);
                    sceneData.proj  = DirectX::XMMatrixTranspose(projMat);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(model * viewMat * projMat);

                    // CBV Alloc
                    dynamicAllocation cbvAlloc = dynamicBuffers.allocate(frameIndex, sizeof(SceneData));
                    memcpy(cbvAlloc.cpuAddress, &sceneData, sizeof(SceneData));
                    cmdList.setGraphicsRootConstantBufferView(1, cbvAlloc.gpuAddress);

                    int drawMode = g_drawMode.asEnum();
                    constants.vbIdx = (drawMode == 1) ? ctx.getSrv(data.tessellatedVerts).index : 0;
                    constants.texIdx = mat.textureIndex;
                    constants.chunkId = 0; constants.materialId = 0;
                    cmdList.setGraphicsRoot32BitConstants(0, 4, &constants, 0);

                    if (drawMode == 0) {
                        ((renderer::cubeMesh*)mesh.meshPtr)->draw(&cmdList);
                    } else {
                        cmdList.drawInstanced(144, 1, 0, 0);
                    }
                }
            }
        );

        // ==========================================
        // PASS 3: DEBUG COPY 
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
        // PASS 4: IMGUI UI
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
        // PASS 5: PREPARE PRESENT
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