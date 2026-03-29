#include "renderer/mesh/staticMesh.h"

namespace renderer {

    void staticMesh::create(graphicsDevice* device, stagingManager* stager, 
                            const std::vector<vertex>& vertices, const std::vector<uint32_t>& indices) {
        
        ownerDevice = device;
        indexCount = static_cast<uint32_t>(indices.size());
        
        const size_t vBufferSize = vertices.size() * sizeof(vertex);
        const size_t iBufferSize = indices.size() * sizeof(uint32_t); // [UPDATED]

        vertexBuffer.create(device->getAllocator(), vBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        indexBuffer.create(device->getAllocator(), iBufferSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

        stager->uploadBuffer(&vertexBuffer, vertices.data(), vBufferSize);
        stager->uploadBuffer(&indexBuffer, indices.data(), iBufferSize);

        vertexBufferView.BufferLocation = vertexBuffer.getGpuAddress();
        vertexBufferView.StrideInBytes = sizeof(vertex);
        vertexBufferView.SizeInBytes = static_cast<UINT>(vBufferSize);

        indexBufferView.BufferLocation = indexBuffer.getGpuAddress();
        indexBufferView.Format = DXGI_FORMAT_R32_UINT;
        indexBufferView.SizeInBytes = static_cast<UINT>(iBufferSize);

        bindlessRegistry* registry = device->getRegistry();
        vSrvIndex = registry->allocate();
        iSrvIndex = registry->allocate();

        registry->createSrvBuffer(device->getNativeDevice(), vertexBuffer.getNative(), static_cast<uint32_t>(vertices.size()), sizeof(vertex), vSrvIndex);
        registry->createSrvBuffer(device->getNativeDevice(), indexBuffer.getNative(), indexCount, sizeof(uint32_t), iSrvIndex);
    }

    void staticMesh::destroy() {
        if (ownerDevice) {
            ownerDevice->getRegistry()->free(vSrvIndex);
            ownerDevice->getRegistry()->free(iSrvIndex);
        }

        vertexBuffer.attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
        indexBuffer.attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
        indexCount = 0;
    }

    void staticMesh::draw(d3d12CommandList* cmdList) const {
        if (indexCount == 0) return;
        cmdList->setVertexBuffers(0, 1, &vertexBufferView);
        cmdList->setIndexBuffer(&indexBufferView);
        cmdList->drawIndexedInstanced(indexCount, 1, 0, 0, 0);
    }

    void cubeMesh::generate(graphicsDevice* device, stagingManager* stager) {
        std::vector<vertex> vertices = {
            // Front face
            { { -0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,0,-1 } },
            { { -0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,0,-1 } },
            { {  0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,0,-1 } },
            { {  0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,0,-1 } },
            // Back face
            { {  0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,0,1 } },
            { {  0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,0,1 } },
            { { -0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,0,1 } },
            { { -0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,0,1 } },
            // Left face
            { { -0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 0,1 }, { -1,0,0 } },
            { { -0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 0,0 }, { -1,0,0 } },
            { { -0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 1,0 }, { -1,0,0 } },
            { { -0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 1,1 }, { -1,0,0 } },
            // Right face
            { {  0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 0,1 }, { 1,0,0 } },
            { {  0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 0,0 }, { 1,0,0 } },
            { {  0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 1,0 }, { 1,0,0 } },
            { {  0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 1,1 }, { 1,0,0 } },
            // Top face
            { { -0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,1,0 } },
            { { -0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,1,0 } },
            { {  0.5f,  0.5f,  0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,1,0 } },
            { {  0.5f,  0.5f, -0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,1,0 } },
            // Bottom face
            { { -0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 0,1 }, { 0,-1,0 } },
            { { -0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 0,0 }, { 0,-1,0 } },
            { {  0.5f, -0.5f, -0.5f }, { 1,1,1,1 }, { 1,0 }, { 0,-1,0 } },
            { {  0.5f, -0.5f,  0.5f }, { 1,1,1,1 }, { 1,1 }, { 0,-1,0 } }
        };

        std::vector<uint32_t> indices = {
            0,  1,  2,  0,  2,  3,  // Front
            4,  5,  6,  4,  6,  7,  // Back
            8,  9,  10, 8,  10, 11, // Left
            12, 13, 14, 12, 14, 15, // Right
            16, 17, 18, 16, 18, 19, // Top
            20, 21, 22, 20, 22, 23  // Bottom
        };

        create(device, stager, vertices, indices);
    }
}