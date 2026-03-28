#include "graphics/dx12Renderer.h"
#include <stdexcept>
#include <string>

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
        ID3DBlob* vsBlob = shaderManager.getOrCompile("BaseVS", shaderPath, "VSMain", "vs_5_0");
        ID3DBlob* psBlob = shaderManager.getOrCompile("BasePS", shaderPath, "PSMain", "ps_5_0");

        shaderReflector reflector;
        if (reflector.reflect(vsBlob)) {}

        rootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            .addConstantBufferView(0, 0, D3D12_SHADER_VISIBILITY_VERTEX)
            .build(device.getNativeDevice()); 

        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<DXGI_FORMAT> rtvFormats = { DXGI_FORMAT_R8G8B8A8_UNORM };
        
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
        vertex cubeVertices[] = {
            { { -0.5f, -0.5f, -0.5f }, { 1.0f, 0.0f, 0.0f, 1.0f } },
            { { -0.5f,  0.5f, -0.5f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
            { {  0.5f,  0.5f, -0.5f }, { 0.0f, 0.0f, 1.0f, 1.0f } },
            { {  0.5f, -0.5f, -0.5f }, { 1.0f, 1.0f, 0.0f, 1.0f } },
            { { -0.5f, -0.5f,  0.5f }, { 0.0f, 1.0f, 1.0f, 1.0f } },
            { { -0.5f,  0.5f,  0.5f }, { 1.0f, 0.0f, 1.0f, 1.0f } },
            { {  0.5f,  0.5f,  0.5f }, { 1.0f, 1.0f, 1.0f, 1.0f } },
            { {  0.5f, -0.5f,  0.5f }, { 0.0f, 0.0f, 0.0f, 1.0f } } 
        };

        uint16_t cubeIndices[] = {
            0, 1, 2, 0, 2, 3,
            4, 6, 5, 4, 7, 6,
            4, 5, 1, 4, 1, 0,
            3, 2, 6, 3, 6, 7,
            1, 5, 6, 1, 6, 2,
            4, 0, 3, 4, 3, 7 
        };

        const size_t vBufferSize = sizeof(cubeVertices);
        const size_t iBufferSize = sizeof(cubeIndices);

        // 1. Create buffers in fast DEFAULT memory (VRAM).
        // Initial state is COMMON. The GPU will implicitly promote it to COPY_DEST during the staging copy,
        // and then to VERTEX_AND_CONSTANT_BUFFER during the first draw call.
        if (!vertexBuffer.create(device.getAllocator(), vBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) {
            throw std::runtime_error("Failed to create vertex buffer.");
        }
        vertexBuffer.setName(L"Cube_VertexBuffer");

        if (!indexBuffer.create(device.getAllocator(), iBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) {
            throw std::runtime_error("Failed to create index buffer.");
        }
        indexBuffer.setName(L"Cube_IndexBuffer");

        // 2. Upload geometry data using the Staging Manager. 
        // This copies data into a CPU-visible UPLOAD pool and records a GPU copy command.
        stager.uploadBuffer(&vertexBuffer, cubeVertices, vBufferSize);
        stager.uploadBuffer(&indexBuffer, cubeIndices, iBufferSize);

        // 3. Submit the copy commands to the GPU and block the CPU until finished.
        stager.submitAndWait();

        // 4. Setup the views for the pipeline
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

        if (!device.initialize(hwnd, settings)) throw std::runtime_error("Device failed");
        if (!stager.initialize(&device)) throw std::runtime_error("Stager failed");

        ID3D12Device* nativeDevice = device.getNativeDevice();
        uint32_t frameCount = settings.frameCount;

        // UPDATED: Initialize dynamic buffers with the central D3D12MA Allocator
        if (!dynamicBuffers.initialize(device.getAllocator(), frameCount, 1024 * 1024)) {
            throw std::runtime_error("DynamicBuffer failed");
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
        createGeometry(); // Internal submitAndWait + flush inside
        
        device.flush(); // Final insurance
    }

    void dx12Renderer::resize(int width, int height) {
        if (width == 0 || height == 0) return;

        device.flush();

        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            renderTargets[i].attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
        }

        device.resize(width, height);

        for (uint32_t i = 0; i < renderTargets.size(); i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer));
            
            renderTargets[i].attach(backBuffer, D3D12_RESOURCE_STATE_PRESENT);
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
        dynamicBuffers.reset(frameIndex);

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

        dynamicAllocation cbvAlloc = dynamicBuffers.allocate(frameIndex, sizeof(DirectX::XMMATRIX));
        memcpy(cbvAlloc.cpuAddress, &transposedMvp, sizeof(DirectX::XMMATRIX));

        mainList.reset(frameIndex);
        
        mainList.setPipelineState(pipelineState.Get());
        mainList.setGraphicsRootSignature(rootSignature.Get());
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);

        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_RENDER_TARGET);

        descriptorHandle dsvHandle = device.getDsvHandle();

        mainList.beginEvent(50, 100, 200, "Clear Passes");
        
        const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
        mainList.clearRenderTarget(rtvHandles[frameIndex], clearColor);
        mainList.clearDepthStencil(dsvHandle, 1.0f, 0);
        
        mainList.endEvent();

        mainList.beginEvent(50, 200, 50, "Render Geometry");

        mainList.setRenderTarget(rtvHandles[frameIndex], &dsvHandle);
        mainList.setGraphicsRootConstantBufferView(0, cbvAlloc.gpuAddress);
        mainList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        
        mainList.setVertexBuffers(0, 1, &vertexBufferView);
        mainList.setIndexBuffer(&indexBufferView);
        
        mainList.setMarker(255, 255, 0, "Draw Cube");
        mainList.drawIndexedInstanced(36, 1, 0, 0, 0);

        mainList.endEvent();

        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_PRESENT);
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
        stager.destroy();
        dynamicBuffers.destroy();
        for (size_t i = 0; i < rtvHandles.size(); i++) {
            rtvHeap.free(rtvHandles[i]);
        }
    }
}