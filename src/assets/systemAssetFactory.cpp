#include "assets/systemAssetFactory.h"
#include "renderer/vertex.h"
#include <vector>

namespace core {

    void SystemAssetFactory::buildFallbacks(rhi::graphicsDevice* device, rhi::stagingManager* stager, AssetManager* am) {
        // --- 1. CHECKERBOARD TEXTURE (Fallback) ---
        const uint32_t texWidth = 256, texHeight = 256;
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

        auto checkerTex = std::make_unique<rhi::gpuTexture>();

        uint16_t mipLevels = static_cast<uint16_t>(std::floor(std::log2(std::max(texWidth, texHeight)))) + 1;

        checkerTex->createTexture2DWithViews(
            device->getNativeDevice(),
            device->getAllocator(),
            device->getRegistry(),
            nullptr,
            texWidth, texHeight, 
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true, // UAVs are needed for mip generation
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            nullptr,
            mipLevels
        );

        stager->uploadTexture(checkerTex.get(), textureData.data(), texWidth, texHeight, 4);

        // [NEW] Generate mips for the fallback texture
        stager->generateMips(checkerTex.get());
        stager->submitAndWait();
        
        // Remember the SRV index before moving the unique_ptr away
        uint32_t checkerIndex = checkerTex->getSrv().index;

        // --- 2. SYSTEM CUBE (Geometry) ---
        // 5th parameter added: DirectX::XMFLOAT3 tangent
        std::vector<renderer::vertex> vertices = {
            // Front (Normal: 0, 0, -1) -> Tangent: 1, 0, 0
            { DirectX::XMFLOAT3{ -0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            
            // Back (Normal: 0, 0, 1) -> Tangent: -1, 0, 0
            { DirectX::XMFLOAT3{  0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            
            // Left (Normal: -1, 0, 0) -> Tangent: 0, 0, 1
            { DirectX::XMFLOAT3{ -0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            { DirectX::XMFLOAT3{ -0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            
            // Right (Normal: 1, 0, 0) -> Tangent: 0, 0, -1
            { DirectX::XMFLOAT3{  0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            
            // Top (Normal: 0, 1, 0) -> Tangent: 1, 0, 0
            { DirectX::XMFLOAT3{ -0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            
            // Bottom (Normal: 0, -1, 0) -> Tangent: 1, 0, 0
            { DirectX::XMFLOAT3{ -0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 0,-1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 0,-1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 0,-1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 0,-1,0 }, DirectX::XMFLOAT3{ 1,0,0 } }
        };

        std::vector<uint32_t> indices = {
            0,1,2, 0,2,3, 4,5,6, 4,6,7, 8,9,10, 8,10,11,
            12,13,14, 12,14,15, 16,17,18, 16,18,19, 20,21,22, 20,22,23
        };

        auto vb = std::make_unique<rhi::gpuBuffer>();
        auto ib = std::make_unique<rhi::gpuBuffer>();

        size_t vSize = vertices.size() * sizeof(renderer::vertex);
        size_t iSize = indices.size() * sizeof(uint32_t);

        vb->create(device->getAllocator(), vSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        ib->create(device->getAllocator(), iSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

        stager->uploadBuffer(vb.get(), vertices.data(), vSize);
        stager->uploadBuffer(ib.get(), indices.data(), iSize);

        // Register in the bindless heap as a StructuredBuffer
        rhi::bindlessRegistry* reg = device->getRegistry();
        rhi::bindlessIndex vIdx = reg->allocate();
        rhi::bindlessIndex iIdx = reg->allocate();

        reg->createSrvBuffer(device->getNativeDevice(), vb->getNative(), static_cast<uint32_t>(vertices.size()), sizeof(renderer::vertex), vIdx);
        reg->createSrvBuffer(device->getNativeDevice(), ib->getNative(), static_cast<uint32_t>(indices.size()), sizeof(uint32_t), iIdx);

        // Wait for the copy into VRAM to finish
        stager->submitAndWait(); 

        D3D12_VERTEX_BUFFER_VIEW vbView{};
        vbView.BufferLocation = vb->getGpuAddress(); // You'll need to add getGpuAddress() to gpuBuffer if it's missing
        vbView.StrideInBytes = sizeof(renderer::vertex);
        vbView.SizeInBytes = static_cast<UINT>(vSize);

        D3D12_INDEX_BUFFER_VIEW ibView{};
        ibView.BufferLocation = ib->getGpuAddress();
        ibView.Format = DXGI_FORMAT_R32_UINT;
        ibView.SizeInBytes = static_cast<UINT>(iSize);

        // --- 3. FINAL REGISTRATION ---
        // Register the texture
        am->registerProceduralAsset(
            "sys://textures/fallback", 
            std::move(checkerTex), checkerIndex
        );

        // Register the mesh (no texture)
        auto cubeHandle = am->registerProceduralAsset(
            "sys://meshes/cube",
            nullptr, 0, 
            std::move(vb), std::move(ib), 
            vIdx.index, iIdx.index, static_cast<uint32_t>(indices.size())
        );

        // [NEW] Fill in the physical views for the legacy pipeline
        cubeHandle->vbView.BufferLocation = cubeHandle->vertexBuffer->getGpuAddress();
        cubeHandle->vbView.StrideInBytes = sizeof(renderer::vertex);
        cubeHandle->vbView.SizeInBytes = static_cast<UINT>(vSize);

        cubeHandle->ibView.BufferLocation = cubeHandle->indexBuffer->getGpuAddress();
        cubeHandle->ibView.Format = DXGI_FORMAT_R32_UINT;
        cubeHandle->ibView.SizeInBytes = static_cast<UINT>(iSize);
    }
}