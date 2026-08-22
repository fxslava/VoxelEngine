#include "assets/systemAssetFactory.h"
#include "renderer/vertex.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace core {
    namespace {
        constexpr uint32_t kRings    = 32;
        constexpr uint32_t kSegments = 48;

        renderer::vertex makeVertex(const DirectX::XMFLOAT3& position,
                                    const DirectX::XMFLOAT3& normal,
                                    const DirectX::XMFLOAT2& uv) {
            const DirectX::XMVECTOR n = DirectX::XMLoadFloat3(&normal);
            const DirectX::XMVECTOR up =
                (std::fabs(normal.y) > 0.99f) ? DirectX::XMVectorSet(1, 0, 0, 0)
                                              : DirectX::XMVectorSet(0, 1, 0, 0);

            DirectX::XMFLOAT3 tangent{};
            DirectX::XMStoreFloat3(&tangent,
                                   DirectX::XMVector3Normalize(DirectX::XMVector3Cross(up, n)));

            return renderer::vertex{ position, DirectX::XMFLOAT4{ 1, 1, 1, 1 }, uv, normal, tangent };
        }

        void appendSphere(std::vector<renderer::vertex>& vertices,
                          std::vector<uint32_t>& indices,
                          float radius, const DirectX::XMFLOAT3& offset) {
            const uint32_t base = static_cast<uint32_t>(vertices.size());

            for (uint32_t ring = 0; ring <= kRings; ++ring) {
                const float v     = static_cast<float>(ring) / static_cast<float>(kRings);
                const float phi   = v * 3.14159265f;
                const float y     = std::cos(phi);
                const float ringR = std::sin(phi);

                for (uint32_t seg = 0; seg <= kSegments; ++seg) {
                    const float u     = static_cast<float>(seg) / static_cast<float>(kSegments);
                    const float theta = u * 6.28318531f;

                    const DirectX::XMFLOAT3 normal{ ringR * std::cos(theta), y, ringR * std::sin(theta) };
                    const DirectX::XMFLOAT3 position{ offset.x + normal.x * radius,
                                                      offset.y + normal.y * radius,
                                                      offset.z + normal.z * radius };

                    vertices.push_back(makeVertex(position, normal, { u, v }));
                }
            }

            for (uint32_t ring = 0; ring < kRings; ++ring) {
                for (uint32_t seg = 0; seg < kSegments; ++seg) {
                    const uint32_t a = base + ring * (kSegments + 1) + seg;
                    const uint32_t b = a + kSegments + 1;

                    indices.insert(indices.end(), { a, b, a + 1, a + 1, b, b + 1 });
                }
            }
        }

        void appendCylinder(std::vector<renderer::vertex>& vertices,
                            std::vector<uint32_t>& indices,
                            float radius, float halfHeight) {
            const uint32_t base = static_cast<uint32_t>(vertices.size());

            for (uint32_t seg = 0; seg <= kSegments; ++seg) {
                const float u     = static_cast<float>(seg) / static_cast<float>(kSegments);
                const float theta = u * 6.28318531f;
                const DirectX::XMFLOAT3 normal{ std::cos(theta), 0.0f, std::sin(theta) };

                vertices.push_back(makeVertex({ normal.x * radius, -halfHeight, normal.z * radius },
                                              normal, { u, 1.0f }));
                vertices.push_back(makeVertex({ normal.x * radius,  halfHeight, normal.z * radius },
                                              normal, { u, 0.0f }));
            }

            for (uint32_t seg = 0; seg < kSegments; ++seg) {
                const uint32_t a = base + seg * 2;
                indices.insert(indices.end(), { a, a + 1, a + 2, a + 2, a + 1, a + 3 });
            }

            for (int cap = 0; cap < 2; ++cap) {
                const float y      = (cap == 0) ? halfHeight : -halfHeight;
                const DirectX::XMFLOAT3 normal{ 0.0f, (cap == 0) ? 1.0f : -1.0f, 0.0f };

                const uint32_t centre = static_cast<uint32_t>(vertices.size());
                vertices.push_back(makeVertex({ 0.0f, y, 0.0f }, normal, { 0.5f, 0.5f }));

                for (uint32_t seg = 0; seg <= kSegments; ++seg) {
                    const float theta = static_cast<float>(seg) / static_cast<float>(kSegments) * 6.28318531f;
                    vertices.push_back(makeVertex(
                        { std::cos(theta) * radius, y, std::sin(theta) * radius }, normal,
                        { 0.5f + std::cos(theta) * 0.5f, 0.5f + std::sin(theta) * 0.5f }));
                }

                for (uint32_t seg = 0; seg < kSegments; ++seg) {
                    const uint32_t a = centre + 1 + seg;

                    if (cap == 0) indices.insert(indices.end(), { centre, a, a + 1 });
                    else          indices.insert(indices.end(), { centre, a + 1, a });
                }
            }
        }

        void appendTerrain(std::vector<renderer::vertex>& vertices,
                           std::vector<uint32_t>& indices) {
            constexpr uint32_t kCells = 32;
            const uint32_t base = static_cast<uint32_t>(vertices.size());

            for (uint32_t z = 0; z <= kCells; ++z) {
                for (uint32_t x = 0; x <= kCells; ++x) {
                    const float u = static_cast<float>(x) / static_cast<float>(kCells);
                    const float v = static_cast<float>(z) / static_cast<float>(kCells);

                    const float px = (u - 0.5f);
                    const float pz = (v - 0.5f);
                    const float py = 0.10f * std::sin(px * 7.0f) * std::cos(pz * 5.0f);

                    const float dx = 0.10f * 7.0f * std::cos(px * 7.0f) * std::cos(pz * 5.0f);
                    const float dz = -0.10f * 5.0f * std::sin(px * 7.0f) * std::sin(pz * 5.0f);

                    DirectX::XMFLOAT3 normal{};
                    DirectX::XMStoreFloat3(&normal, DirectX::XMVector3Normalize(
                        DirectX::XMVectorSet(-dx, 1.0f, -dz, 0.0f)));

                    vertices.push_back(makeVertex({ px, py, pz }, normal, { u, v }));
                }
            }

            for (uint32_t z = 0; z < kCells; ++z) {
                for (uint32_t x = 0; x < kCells; ++x) {
                    const uint32_t a = base + z * (kCells + 1) + x;
                    const uint32_t b = a + kCells + 1;

                    indices.insert(indices.end(), { a, b, a + 1, a + 1, b, b + 1 });
                }
            }
        }

        void registerMesh(rhi::graphicsDevice* device, rhi::stagingManager* stager, AssetManager* am,
                          const char* uri,
                          const std::vector<renderer::vertex>& vertices,
                          const std::vector<uint32_t>& indices) {
            auto vb = std::make_unique<rhi::gpuBuffer>();
            auto ib = std::make_unique<rhi::gpuBuffer>();

            const size_t vSize = vertices.size() * sizeof(renderer::vertex);
            const size_t iSize = indices.size() * sizeof(uint32_t);

            vb->create(device->getAllocator(), vSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            ib->create(device->getAllocator(), iSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

            stager->uploadBuffer(vb.get(), vertices.data(), vSize);
            stager->uploadBuffer(ib.get(), indices.data(), iSize);

            rhi::bindlessRegistry* reg = device->getRegistry();
            const rhi::bindlessIndex vIdx = reg->allocate();
            const rhi::bindlessIndex iIdx = reg->allocate();

            reg->createSrvBuffer(device->getNativeDevice(), vb->getNative(),
                                 static_cast<uint32_t>(vertices.size()), sizeof(renderer::vertex), vIdx);
            reg->createSrvBuffer(device->getNativeDevice(), ib->getNative(),
                                 static_cast<uint32_t>(indices.size()), sizeof(uint32_t), iIdx);

            stager->submitAndWait();

            auto handle = am->registerProceduralAsset(
                uri, nullptr, 0, std::move(vb), std::move(ib),
                vIdx.index, iIdx.index, static_cast<uint32_t>(indices.size()));

            handle->vbView.BufferLocation = handle->vertexBuffer->getGpuAddress();
            handle->vbView.StrideInBytes  = sizeof(renderer::vertex);
            handle->vbView.SizeInBytes    = static_cast<UINT>(vSize);

            handle->ibView.BufferLocation = handle->indexBuffer->getGpuAddress();
            handle->ibView.Format         = DXGI_FORMAT_R32_UINT;
            handle->ibView.SizeInBytes    = static_cast<UINT>(iSize);

            DirectX::XMFLOAT3 minimum{  1e30f,  1e30f,  1e30f };
            DirectX::XMFLOAT3 maximum{ -1e30f, -1e30f, -1e30f };

            for (const renderer::vertex& v : vertices) {
                minimum.x = (std::min)(minimum.x, v.position.x);
                minimum.y = (std::min)(minimum.y, v.position.y);
                minimum.z = (std::min)(minimum.z, v.position.z);
                maximum.x = (std::max)(maximum.x, v.position.x);
                maximum.y = (std::max)(maximum.y, v.position.y);
                maximum.z = (std::max)(maximum.z, v.position.z);
            }

            handle->aabbMin = minimum;
            handle->aabbMax = maximum;
        }

    }

    void SystemAssetFactory::buildFallbacks(rhi::graphicsDevice* device, rhi::stagingManager* stager, AssetManager* am) {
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
            true,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            nullptr,
            mipLevels
        );

        stager->uploadTexture(checkerTex.get(), textureData.data(), texWidth, texHeight, 4);

        stager->generateMips(checkerTex.get());
        stager->submitAndWait();

        uint32_t checkerIndex = checkerTex->getSrv().index;

        std::vector<renderer::vertex> vertices = {
            { DirectX::XMFLOAT3{ -0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 0,0,-1 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 0,0,1 }, DirectX::XMFLOAT3{ -1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            { DirectX::XMFLOAT3{ -0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ -1,0,0 }, DirectX::XMFLOAT3{ 0,0,1 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            { DirectX::XMFLOAT3{  0.5f, -0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 1,0,0 }, DirectX::XMFLOAT3{ 0,0,-1 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,1 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{ -0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 0,0 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f,  0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,0 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
            { DirectX::XMFLOAT3{  0.5f,  0.5f, -0.5f }, DirectX::XMFLOAT4{ 1,1,1,1 }, DirectX::XMFLOAT2{ 1,1 }, DirectX::XMFLOAT3{ 0,1,0 }, DirectX::XMFLOAT3{ 1,0,0 } },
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

        rhi::bindlessRegistry* reg = device->getRegistry();
        rhi::bindlessIndex vIdx = reg->allocate();
        rhi::bindlessIndex iIdx = reg->allocate();

        reg->createSrvBuffer(device->getNativeDevice(), vb->getNative(), static_cast<uint32_t>(vertices.size()), sizeof(renderer::vertex), vIdx);
        reg->createSrvBuffer(device->getNativeDevice(), ib->getNative(), static_cast<uint32_t>(indices.size()), sizeof(uint32_t), iIdx);

        stager->submitAndWait();

        D3D12_VERTEX_BUFFER_VIEW vbView{};
        vbView.BufferLocation = vb->getGpuAddress();
        vbView.StrideInBytes = sizeof(renderer::vertex);
        vbView.SizeInBytes = static_cast<UINT>(vSize);

        D3D12_INDEX_BUFFER_VIEW ibView{};
        ibView.BufferLocation = ib->getGpuAddress();
        ibView.Format = DXGI_FORMAT_R32_UINT;
        ibView.SizeInBytes = static_cast<UINT>(iSize);

        am->registerProceduralAsset(
            "sys://textures/fallback",
            std::move(checkerTex), checkerIndex
        );

        auto cubeHandle = am->registerProceduralAsset(
            "sys://meshes/cube",
            nullptr, 0,
            std::move(vb), std::move(ib),
            vIdx.index, iIdx.index, static_cast<uint32_t>(indices.size())
        );

        cubeHandle->vbView.BufferLocation = cubeHandle->vertexBuffer->getGpuAddress();
        cubeHandle->vbView.StrideInBytes = sizeof(renderer::vertex);
        cubeHandle->vbView.SizeInBytes = static_cast<UINT>(vSize);

        cubeHandle->ibView.BufferLocation = cubeHandle->indexBuffer->getGpuAddress();
        cubeHandle->ibView.Format = DXGI_FORMAT_R32_UINT;
        cubeHandle->ibView.SizeInBytes = static_cast<UINT>(iSize);

        {
            std::vector<renderer::vertex> v;
            std::vector<uint32_t> i;

            appendSphere(v, i, 0.5f, { 0.0f, 0.0f, 0.0f });
            registerMesh(device, stager, am, "sys://meshes/sphere", v, i);

            v.clear(); i.clear();
            appendCylinder(v, i, 0.4f, 0.5f);
            registerMesh(device, stager, am, "sys://meshes/cylinder", v, i);

            v.clear(); i.clear();
            appendCylinder(v, i, 0.32f, 0.34f);
            appendSphere(v, i, 0.32f, { 0.0f,  0.34f, 0.0f });
            appendSphere(v, i, 0.32f, { 0.0f, -0.34f, 0.0f });
            registerMesh(device, stager, am, "sys://meshes/capsule", v, i);

            v.clear(); i.clear();
            appendTerrain(v, i);
            registerMesh(device, stager, am, "sys://meshes/terrain", v, i);

            v.clear(); i.clear();
            appendSphere(v, i, 0.36f, { -0.16f, 0.0f, 0.0f });
            appendSphere(v, i, 0.36f, {  0.16f, 0.0f, 0.0f });
            registerMesh(device, stager, am, "sys://meshes/operator", v, i);

            v.clear(); i.clear();
            appendCylinder(v, i, 0.5f, 0.09f);
            registerMesh(device, stager, am, "sys://meshes/layer", v, i);
        }
    }
}
