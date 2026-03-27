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
        vertex triangleVertices[] = {
            { { 0.0f, 0.25f, 0.0f }, { 1.0f, 0.0f, 0.0f, 1.0f } },
            { { 0.25f, -0.25f, 0.0f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
            { { -0.25f, -0.25f, 0.0f }, { 0.0f, 0.0f, 1.0f, 1.0f } }
        };

        const size_t bufferSize = sizeof(triangleVertices);

        if (!vertexBuffer.create(device.getNativeDevice(), bufferSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)) {
            throw std::runtime_error("Failed to create vertex buffer.");
        }

        void* mappedData = vertexBuffer.map();
        memcpy(mappedData, triangleVertices, bufferSize);
        vertexBuffer.unmap();

        vertexBufferView.BufferLocation = vertexBuffer.getGpuAddress();
        vertexBufferView.StrideInBytes = sizeof(vertex);
        vertexBufferView.SizeInBytes = static_cast<UINT>(bufferSize);
    }

    void dx12Renderer::initialize(HWND hwnd, int width, int height) {
        graphicsSettings settings;
        settings.width = width;
        settings.height = height;
        settings.vsync = true;
        settings.frameCount = 2; 
        settings.fullscreen = false;

        if (!device.initialize(hwnd, settings)) {
            throw std::runtime_error("Failed to initialize Graphics Device.");
        }

        ID3D12Device* nativeDevice = device.getNativeDevice();
        uint32_t frameCount = settings.frameCount;

        rtvHandles.resize(frameCount);
        renderTargets.resize(frameCount);

        if (!rtvHeap.initialize(nativeDevice, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, frameCount, false)) {
            throw std::runtime_error("Failed to initialize RTV descriptor pool.");
        }

        for (uint32_t i = 0; i < frameCount; i++) {
            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffer;
            device.getSwapChain()->GetBuffer(i, IID_PPV_ARGS(&backBuffer));
            
            renderTargets[i].attach(backBuffer, D3D12_RESOURCE_STATE_PRESENT);
            rtvHandles[i] = rtvHeap.allocate();
            nativeDevice->CreateRenderTargetView(renderTargets[i].getNative(), nullptr, rtvHandles[i].cpuHandle);
        }

        if (!mainList.initialize(nativeDevice, D3D12_COMMAND_LIST_TYPE_DIRECT, frameCount)) {
            throw std::runtime_error("Failed to initialize command list.");
        }

        if (!dynamicBuffers.initialize(nativeDevice, frameCount, 1024 * 1024)) {
            throw std::runtime_error("Failed to initialize dynamic buffer manager.");
        }

        viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
        scissorRect = { 0, 0, static_cast<LONG>(width), static_cast<LONG>(height) };

        createPipeline();
        createGeometry();
        
        device.flush();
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
        uint32_t frameIndex = device.getFrameIndex();

        dynamicBuffers.reset(frameIndex);

        rotationAngle += 0.01f;
        DirectX::XMMATRIX rotationMatrix = DirectX::XMMatrixRotationZ(rotationAngle);
        DirectX::XMMATRIX transposedMatrix = DirectX::XMMatrixTranspose(rotationMatrix);

        dynamicAllocation cbvAlloc = dynamicBuffers.allocate(frameIndex, sizeof(DirectX::XMMATRIX));
        memcpy(cbvAlloc.cpuAddress, &transposedMatrix, sizeof(DirectX::XMMATRIX));

        mainList.reset(frameIndex);

        mainList.setPipelineState(pipelineState.Get());
        mainList.setGraphicsRootSignature(rootSignature.Get());
        mainList.setViewport(viewport);
        mainList.setScissorRect(scissorRect);

        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_RENDER_TARGET);

        const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
        mainList.clearRenderTarget(rtvHandles[frameIndex], clearColor);
        
        descriptorHandle dsvHandle = device.getDsvHandle();
        mainList.clearDepthStencil(dsvHandle, 1.0f, 0);
        mainList.setRenderTarget(rtvHandles[frameIndex], &dsvHandle);

        mainList.setGraphicsRootConstantBufferView(0, cbvAlloc.gpuAddress);

        mainList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        mainList.setVertexBuffers(0, 1, &vertexBufferView);
        mainList.drawInstanced(3, 1, 0, 0);

        mainList.transitionBarrier(&renderTargets[frameIndex], D3D12_RESOURCE_STATE_PRESENT);

        mainList.close();
        device.getMainQueue()->executeCommandList(&mainList);

        return device.present();
    }

    void dx12Renderer::destroy() {
        device.flush(); 
        dynamicBuffers.destroy();
        for (size_t i = 0; i < rtvHandles.size(); i++) {
            rtvHeap.free(rtvHandles[i]);
        }
    }
}