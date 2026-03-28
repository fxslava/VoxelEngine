#include "graphics/dx12Renderer.h"
#include <stdexcept>
#include <string>
#include <vector>

namespace graphics {
    
    // Helper function to resolve absolute paths for shaders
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

        // Setup Bindless Root Signature
        rootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            // Slot 0: Root CBV for MVP matrix (register b0)
            .addConstantBufferView(0, 0, D3D12_SHADER_VISIBILITY_VERTEX)
            // Slot 1: Root Constants for Texture Index (register b1)
            .addConstants(1, 1, 0, D3D12_SHADER_VISIBILITY_PIXEL)
            // Slot 2: Descriptor Table for unbounded texture array (register t0)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_PIXEL)
            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 0)
            .endDescriptorTable()
            // Static sampler for texture filtering (register s0)
            .addStaticSampler(D3D12_STATIC_SAMPLER_DESC{
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                0.0f, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_PIXEL
            })
            .build(device.getNativeDevice());

        // Input layout with TEXCOORD mapping
        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<DXGI_FORMAT> rtvFormats = { DXGI_FORMAT_R8G8B8A8_UNORM };
        
        // Build the Graphics Pipeline State Object (PSO)
        pipelineState = graphicsPsoBuilder()
            .setRootSignature(rootSignature.Get())
            .setVertexShader(vsBlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputElementDescs)
            .setRenderTargetFormats(rtvFormats)
            .setDepthStencilFormat(device.getDepthFormat())
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device.getNativeDevice()); 
    }

    void dx12Renderer::createGeometry() {
        // 24 vertices for a properly UV-mapped cube without texture stretching
        vertex cubeVertices[] = {
            // Front face (Z = -0.5)
            { { -0.5f, -0.5f, -0.5f }, { 1.0f, 1.0f, 1.0f, 1.0f }, { 0.0f, 1.0f } },
            { { -0.5f,  0.5f, -0.5f }, { 1.0f, 1.0f, 1.0f, 1.0f }, { 0.0f, 0.0f } },
            { {  0.5f,  0.5f, -0.5f }, { 1.0f, 1.0f, 1.0f, 1.0f }, { 1.0f, 0.0f } },
            { {  0.5f, -0.5f, -0.5f }, { 1.0f, 1.0f, 1.0f, 1.0f }, { 1.0f, 1.0f } },
            // Back face (Z = 0.5)
            { {  0.5f, -0.5f,  0.5f }, { 0.8f, 0.8f, 0.8f, 1.0f }, { 0.0f, 1.0f } },
            { {  0.5f,  0.5f,  0.5f }, { 0.8f, 0.8f, 0.8f, 1.0f }, { 0.0f, 0.0f } },
            { { -0.5f,  0.5f,  0.5f }, { 0.8f, 0.8f, 0.8f, 1.0f }, { 1.0f, 0.0f } },
            { { -0.5f, -0.5f,  0.5f }, { 0.8f, 0.8f, 0.8f, 1.0f }, { 1.0f, 1.0f } },
            // Left face (X = -0.5)
            { { -0.5f, -0.5f,  0.5f }, { 0.6f, 0.6f, 0.6f, 1.0f }, { 0.0f, 1.0f } },
            { { -0.5f,  0.5f,  0.5f }, { 0.6f, 0.6f, 0.6f, 1.0f }, { 0.0f, 0.0f } },
            { { -0.5f,  0.5f, -0.5f }, { 0.6f, 0.6f, 0.6f, 1.0f }, { 1.0f, 0.0f } },
            { { -0.5f, -0.5f, -0.5f }, { 0.6f, 0.6f, 0.6f, 1.0f }, { 1.0f, 1.0f } },
            // Right face (X = 0.5)
            { {  0.5f, -0.5f, -0.5f }, { 0.5f, 0.5f, 0.5f, 1.0f }, { 0.0f, 1.0f } },
            { {  0.5f,  0.5f, -0.5f }, { 0.5f, 0.5f, 0.5f, 1.0f }, { 0.0f, 0.0f } },
            { {  0.5f,  0.5f,  0.5f }, { 0.5f, 0.5f, 0.5f, 1.0f }, { 1.0f, 0.0f } },
            { {  0.5f, -0.5f,  0.5f }, { 0.5f, 0.5f, 0.5f, 1.0f }, { 1.0f, 1.0f } },
            // Top face (Y = 0.5)
            { { -0.5f,  0.5f, -0.5f }, { 0.9f, 0.9f, 0.9f, 1.0f }, { 0.0f, 1.0f } },
            { { -0.5f,  0.5f,  0.5f }, { 0.9f, 0.9f, 0.9f, 1.0f }, { 0.0f, 0.0f } },
            { {  0.5f,  0.5f,  0.5f }, { 0.9f, 0.9f, 0.9f, 1.0f }, { 1.0f, 0.0f } },
            { {  0.5f,  0.5f, -0.5f }, { 0.9f, 0.9f, 0.9f, 1.0f }, { 1.0f, 1.0f } },
            // Bottom face (Y = -0.5)
            { { -0.5f, -0.5f,  0.5f }, { 0.4f, 0.4f, 0.4f, 1.0f }, { 0.0f, 1.0f } },
            { { -0.5f, -0.5f, -0.5f }, { 0.4f, 0.4f, 0.4f, 1.0f }, { 0.0f, 0.0f } },
            { {  0.5f, -0.5f, -0.5f }, { 0.4f, 0.4f, 0.4f, 1.0f }, { 1.0f, 0.0f } },
            { {  0.5f, -0.5f,  0.5f }, { 0.4f, 0.4f, 0.4f, 1.0f }, { 1.0f, 1.0f } }
        };

        uint16_t cubeIndices[] = {
            0, 1, 2, 0, 2, 3,       // Front
            4, 5, 6, 4, 6, 7,       // Back
            8, 9, 10, 8, 10, 11,    // Left
            12, 13, 14, 12, 14, 15, // Right
            16, 17, 18, 16, 18, 19, // Top
            20, 21, 22, 20, 22, 23  // Bottom
        };

        const size_t vBufferSize = sizeof(cubeVertices);
        const size_t iBufferSize = sizeof(cubeIndices);

        // Create geometry buffers in DEFAULT heap (fast VRAM)
        vertexBuffer.create(device.getAllocator(), vBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        indexBuffer.create(device.getAllocator(), iBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

        // Upload geometry via staging manager
        stager.uploadBuffer(&vertexBuffer, cubeVertices, vBufferSize);
        stager.uploadBuffer(&indexBuffer, cubeIndices, iBufferSize);

        // Generate procedural Checkerboard Texture
        const uint32_t texWidth = 256;
        const uint32_t texHeight = 256;
        std::vector<uint8_t> textureData(texWidth * texHeight * 4);
        
        for (uint32_t y = 0; y < texHeight; y++) {
            for (uint32_t x = 0; x < texWidth; x++) {
                bool isWhite = ((x / 32) % 2) == ((y / 32) % 2);
                uint8_t color = isWhite ? 255 : 50;
                size_t idx = (y * texWidth + x) * 4;
                textureData[idx + 0] = color; // R
                textureData[idx + 1] = color; // G
                textureData[idx + 2] = color; // B
                textureData[idx + 3] = 255;   // A
            }
        }

        // Create texture resource
        checkerTexture.createTexture2D(device.getAllocator(), texWidth, texHeight, DXGI_FORMAT_R8G8B8A8_UNORM);
        
        // Upload texture data
        stager.uploadTexture(&checkerTexture, textureData.data(), texWidth, texHeight, 4);

        // Block CPU until all copy commands finish on the GPU
        stager.submitAndWait();

        // Create SRV descriptor in the global bindless heap
        D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvDesc.Format = checkerTexture.getFormat();
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MipLevels = 1;
        
        // Allocate index 0 from the global SRV pool
        descriptorHandle checkerSrvHandle = device.getSrvHeap()->allocate();
        device.getNativeDevice()->CreateShaderResourceView(checkerTexture.getNative(), &srvDesc, checkerSrvHandle.cpuHandle);

        // Setup views for the pipeline
        vertexBufferView.BufferLocation = vertexBuffer.getGpuAddress();
        vertexBufferView.StrideInBytes = sizeof(vertex);
        vertexBufferView.SizeInBytes = static_cast<UINT>(vBufferSize);

        indexBufferView.BufferLocation = indexBuffer.getGpuAddress();
        indexBufferView.Format = DXGI_FORMAT_R16_UINT;
        indexBufferView.SizeInBytes = static_cast<UINT>(iBufferSize);
    }

    void dx12Renderer::initialize(HWND hwnd, int width, int height) {
        graphicsSettings settings;
        settings.width = width;
        settings.height = height;
        settings.vsync = true;
        settings.frameCount = 2; 

        if (!device.initialize(hwnd, settings)) throw std::runtime_error("Device initialization failed");
        if (!stager.initialize(&device)) throw std::runtime_error("Stager initialization failed");

        ID3D12Device* nativeDevice = device.getNativeDevice();
        uint32_t frameCount = settings.frameCount;

        // Initialize dynamic buffers with the central D3D12MA Allocator
        if (!dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024)) {
            throw std::runtime_error("DynamicBuffer initialization failed");
        }

        // Setup SwapChain resources
        rtvHandles.resize(frameCount);
        renderTargets.resize(frameCount);
        rtvHeap.initialize(nativeDevice, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, frameCount, false);

        for (uint32_t i = 0; i < frameCount; i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer));
            renderTargets[i].attach(backBuffer, D3D12_RESOURCE_STATE_PRESENT);
            rtvHandles[i] = rtvHeap.allocate();
            nativeDevice->CreateRenderTargetView(renderTargets[i].getNative(), nullptr, rtvHandles[i].cpuHandle);
        }

        mainList.initialize(nativeDevice, D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount);
        viewport = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
        scissorRect = { 0, 0, (LONG)width, (LONG)height };

        createPipeline();
        createGeometry(); 
        
        // Final sync to ensure everything is uploaded before the first frame
        device.flush(); 
    }

    void dx12Renderer::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        // Ensure GPU is not using resources before releasing them
        device.flush();

        // Release old render targets
        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            renderTargets[i].attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
            if (rtvHandles[i].isValid()) {
                rtvHeap.free(rtvHandles[i]);
                rtvHandles[i] = {};
            }
        }

        device.resize(width, height);

        // Recreate render targets for the new size
        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer));
            
            renderTargets[i].attach(backBuffer, D3D12_RESOURCE_STATE_PRESENT);
            rtvHandles[i] = rtvHeap.allocate();
            device.getNativeDevice()->CreateRenderTargetView(
                renderTargets[i].getNative(), nullptr, rtvHandles[i].cpuHandle);
        }

        viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
        scissorRect = { 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };
    }

    bool dx12Renderer::render() {
        bool isCaptureRequested = (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (isCaptureRequested) {
            device.startCapture();
        }

        uint32_t frameIndex = device.getFrameIndex();
        
        // Reset dynamic memory for the current frame
        dynamicBuffers.reset(frameIndex);

        // Update MVP Matrix
        rotationAngle += 0.01f;
        DirectX::XMMATRIX model = DirectX::XMMatrixRotationY(rotationAngle) * DirectX::XMMatrixRotationX(rotationAngle * 0.5f);
        DirectX::XMVECTOR eyePos = DirectX::XMVectorSet(0.0f, 1.5f, -3.0f, 1.0f);
        DirectX::XMVECTOR focusPoint = DirectX::XMVectorSet(0.0f, 0.0f, 0.0f, 1.0f);
        DirectX::XMVECTOR upDir = DirectX::XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
        DirectX::XMMATRIX view = DirectX::XMMatrixLookAtLH(eyePos, focusPoint, upDir);
        float aspectRatio = static_cast<float>(viewport.Width) / static_cast<float>(viewport.Height);
        DirectX::XMMATRIX proj = DirectX::XMMatrixPerspectiveFovLH(DirectX::XM_PIDIV4, aspectRatio, 0.1f, 100.0f);

        DirectX::XMMATRIX mvp = model * view * proj;
        DirectX::XMMATRIX transposedMvp = DirectX::XMMatrixTranspose(mvp);

        // Allocate and write MVP matrix to dynamic memory
        dynamicAllocation cbvAlloc = dynamicBuffers.allocate(frameIndex, sizeof(DirectX::XMMATRIX));
        memcpy(cbvAlloc.cpuAddress, &transposedMvp, sizeof(DirectX::XMMATRIX));

        mainList.reset(frameIndex);
        
        mainList.setPipelineState(pipelineState.Get());
        mainList.setGraphicsRootSignature(rootSignature.Get());
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);

        // BINDLESS SETUP: Bind the global SRV descriptor heap
        ID3D12DescriptorHeap* descriptorHeaps[] = { device.getSrvHeap()->getHeap() };
        mainList.getGraphicsCommandList()->SetDescriptorHeaps(1, descriptorHeaps);

        // Bind Root Parameters
        // 0: MVP Matrix (CBV)
        mainList.setGraphicsRootConstantBufferView(0, cbvAlloc.gpuAddress);
        // 1: Texture Index (Root Constant)
        mainList.getGraphicsCommandList()->SetGraphicsRoot32BitConstant(1, 0, 0);
        // 2: Unbounded Descriptor Table (Points to start of SRV Heap)
        mainList.getGraphicsCommandList()->SetGraphicsRootDescriptorTable(2, device.getSrvHeap()->getHeap()->GetGPUDescriptorHandleForHeapStart());

        // Transition Back Buffer to RENDER_TARGET state
        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_RENDER_TARGET);

        descriptorHandle dsvHandle = device.getDsvHandle();

        mainList.beginEvent(50, 100, 200, "Clear Passes");
        const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
        mainList.clearRenderTarget(rtvHandles[frameIndex], clearColor);
        mainList.clearDepthStencil(dsvHandle, 1.0f, 0);
        mainList.endEvent();

        mainList.beginEvent(50, 200, 50, "Render Geometry");

        // Bind render targets and issue draw call
        mainList.setRenderTarget(rtvHandles[frameIndex], &dsvHandle);
        mainList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        
        mainList.setVertexBuffers(0, 1, &vertexBufferView);
        mainList.setIndexBuffer(&indexBufferView);
        
        mainList.setMarker(255, 255, 0, "Draw Cube");
        mainList.drawIndexedInstanced(36, 1, 0, 0, 0);

        mainList.endEvent();

        // Transition Back Buffer to PRESENT state
        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_PRESENT);
        mainList.close();
        
        // Execute and Present
        device.getMainQueue()->executeCommandList(&mainList);
        bool presentResult = device.present();

        if (isCaptureRequested) {
            device.endCapture();
        }

        return presentResult;
    }

    void dx12Renderer::destroy() {
        device.flush(); 
        stager.destroy();
        dynamicBuffers.destroy();
        for (size_t i = 0; i < rtvHandles.size(); i++) {
            rtvHeap.free(rtvHandles[i]);
        }
    }
}