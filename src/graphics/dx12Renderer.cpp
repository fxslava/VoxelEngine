#include "graphics/dx12Renderer.h"
#include <stdexcept>
#include <string>

namespace graphics {
    
    // =========================================
    // Bulletproof asset path resolution
    // =========================================
    static std::wstring getAssetFullPath(const std::wstring& assetName) {
        wchar_t path[MAX_PATH];
        GetModuleFileNameW(nullptr, path, MAX_PATH);
        std::wstring exePath(path);
        size_t lastSlash = exePath.find_last_of(L"\\/");
        return exePath.substr(0, lastSlash + 1) + assetName;
    }

    void dx12Renderer::createPipeline() {
        // 1. Compile Shaders using absolute path based on executable location
        std::wstring shaderPath = getAssetFullPath(L"shaders/shaders.hlsl"); 
        ID3DBlob* vsBlob = shaderManager.getOrCompile("BaseVS", shaderPath, "VSMain", "vs_5_0");
        ID3DBlob* psBlob = shaderManager.getOrCompile("BasePS", shaderPath, "PSMain", "ps_5_0");

        // Example of using Reflector for validation/logging
        shaderReflector reflector;
        if (reflector.reflect(vsBlob)) {
            // Can validate bindings here if needed
        }

        // 2. Build Root Signature
        // Explicitly allow input layout for vertex buffers and expect a CBV at register b0
        rootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            .addConstantBufferView(0, 0, D3D12_SHADER_VISIBILITY_VERTEX)
            .build(d3dDevice.Get());

        // 3. Define Vertex Layout
        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        // 4. Build PSO using our builder
        std::vector<DXGI_FORMAT> rtvFormats = { DXGI_FORMAT_R8G8B8A8_UNORM };
        
        pipelineState = graphicsPsoBuilder()
            .setRootSignature(rootSignature.Get())
            .setVertexShader(vsBlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputElementDescs)
            .setRenderTargetFormats(rtvFormats)
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(d3dDevice.Get());
    }

    void dx12Renderer::createGeometry() {
        // Define the triangle vertices
        vertex triangleVertices[] = {
            { { 0.0f, 0.25f, 0.0f }, { 1.0f, 0.0f, 0.0f, 1.0f } },
            { { 0.25f, -0.25f, 0.0f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
            { { -0.25f, -0.25f, 0.0f }, { 0.0f, 0.0f, 1.0f, 1.0f } }
        };

        const size_t bufferSize = sizeof(triangleVertices);

        // 1. Create the buffer using our smart abstraction
        if (!vertexBuffer.create(d3dDevice.Get(), bufferSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)) {
            throw std::runtime_error("Failed to create vertex buffer.");
        }

        // 2. Map memory, copy vertex data, and unmap
        void* mappedData = vertexBuffer.map();
        memcpy(mappedData, triangleVertices, bufferSize);
        vertexBuffer.unmap();

        // 3. Setup the vertex buffer view
        vertexBufferView.BufferLocation = vertexBuffer.getGpuAddress();
        vertexBufferView.StrideInBytes = sizeof(vertex);
        vertexBufferView.SizeInBytes = static_cast<UINT>(bufferSize);
    }

    void dx12Renderer::initialize(HWND hwnd, int width, int height) {
#if defined(_DEBUG)
        Microsoft::WRL::ComPtr<ID3D12Debug> debugController;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController)))) {
            debugController->EnableDebugLayer();
        }
#endif

        CreateDXGIFactory1(IID_PPV_ARGS(&dxgiFactory));
        D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3dDevice));

        if (!mainQueue.initialize(d3dDevice.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT)) {
            throw std::runtime_error("Failed to initialize command queue.");
        }

        DXGI_SWAP_CHAIN_DESC1 swapChainDesc = {};
        swapChainDesc.BufferCount = frameCount;
        swapChainDesc.Width = width;
        swapChainDesc.Height = height;
        swapChainDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        swapChainDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        swapChainDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        swapChainDesc.SampleDesc.Count = 1;

        Microsoft::WRL::ComPtr<IDXGISwapChain1> tempSwapChain;
        dxgiFactory->CreateSwapChainForHwnd(mainQueue.getNativeQueue(), hwnd, &swapChainDesc, nullptr, nullptr, &tempSwapChain);
        tempSwapChain.As(&swapChain);
        frameIndex = swapChain->GetCurrentBackBufferIndex();

        if (!rtvHeap.initialize(d3dDevice.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, frameCount, false)) {
            throw std::runtime_error("Failed to initialize RTV descriptor pool.");
        }

        for (UINT i = 0; i < frameCount; i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            swapChain->GetBuffer(i, IID_PPV_ARGS(&backBuffer));
            
            // Attach the system resource to our smart wrapper and set initial state
            renderTargets[i].attach(backBuffer, D3D12_RESOURCE_STATE_PRESENT);
            
            rtvHandles[i] = rtvHeap.allocate();
            d3dDevice->CreateRenderTargetView(renderTargets[i].getNative(), nullptr, rtvHandles[i].cpuHandle);
        }

        if (!mainList.initialize(d3dDevice.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount)) {
            throw std::runtime_error("Failed to initialize command list.");
        }

        viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
        scissorRect = { 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };

        if (!dynamicBuffers.initialize(d3dDevice.Get(), frameCount, 1024 * 1024)) {
            throw std::runtime_error("Failed to initialize dynamic buffer manager.");
        }

        createPipeline();
        createGeometry();
        
        mainQueue.flush();
    }

    void dx12Renderer::render() {
        // 1. Reset dynamic memory allocator for the current frame
        dynamicBuffers.reset(frameIndex);

        // 2. Calculate rotation matrix
        rotationAngle += 0.01f;
        DirectX::XMMATRIX rotationMatrix = DirectX::XMMatrixRotationZ(rotationAngle);
        DirectX::XMMATRIX transposedMatrix = DirectX::XMMatrixTranspose(rotationMatrix);

        // 3. Stream data to GPU memory
        dynamicAllocation cbvAlloc = dynamicBuffers.allocate(frameIndex, sizeof(DirectX::XMMATRIX));
        memcpy(cbvAlloc.cpuAddress, &transposedMatrix, sizeof(DirectX::XMMATRIX));

        // 4. Record commands
        mainList.reset(frameIndex);

        mainList.setPipelineState(pipelineState.Get());
        mainList.setGraphicsRootSignature(rootSignature.Get());
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);

        // Smart barrier detects current state and transitions to RENDER_TARGET automatically
        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_RENDER_TARGET);

        const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
        mainList.clearRenderTarget(rtvHandles[frameIndex], clearColor);
        mainList.setRenderTarget(rtvHandles[frameIndex]);

        // Bind the dynamic constant buffer
        mainList.setGraphicsRootConstantBufferView(0, cbvAlloc.gpuAddress);

        // Draw the geometry
        mainList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        mainList.setVertexBuffers(0, 1, &vertexBufferView);
        mainList.drawInstanced(3, 1, 0, 0);

        // Transition back to PRESENT for the swap chain
        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_PRESENT);

        mainList.close();
        mainQueue.executeCommandList(&mainList);

        swapChain->Present(1, 0);

        mainQueue.flush();
        frameIndex = swapChain->GetCurrentBackBufferIndex();
    }

    void dx12Renderer::destroy() {
        mainQueue.flush();
        dynamicBuffers.destroy();
        for (UINT i = 0; i < frameCount; i++) {
            rtvHeap.free(rtvHandles[i]);
        }
    }
}