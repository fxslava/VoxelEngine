#include "assets/systemAssetFactory.h"
#include "renderer/vertex.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace core {

    namespace {

        // ====================================================================
        // THE OUTLINER'S ICON MESHES
        //
        // A CSG primitive has no asset behind it -- a Sphere node is a radius,
        // not a file -- so there is nothing for the thumbnail renderer to draw.
        // These are that nothing made into something: unit-sized stand-ins,
        // built once at startup beside the system cube, so an Outliner row can
        // ask for a preview of "a sphere" through exactly the same path the
        // Content Browser asks for a preview of a glTF.
        //
        // ---- RESOLUTION -----------------------------------------------------
        //
        // These are rendered at ThumbnailCache::kResolution (256 px) and then
        // downsampled into the row, so the tessellation has to hold up at 256,
        // not at the icon's final size -- at 12x16 the silhouette of a sphere
        // was visibly a polygon.
        //
        // 32x48 is where the outline stops reading as faceted at that render
        // size. The cost is nothing worth counting: the whole icon set is a few
        // thousand triangles once, at startup, against meshes that are drawn a
        // handful of times each and then cached as images.
        //
        // Note this is a plain triangle mesh drawn by the viewport's PSO. No
        // voxel grid and no mesher are involved, so scaling the shapes up buys
        // nothing -- ThumbnailCache frames by the measured AABB, which means a
        // shape twice the size is drawn from twice the distance and lands on
        // exactly the same pixels.
        //
        // Every generator writes the same vertex layout the cube does -- the
        // preview PSO is the viewport's, and its input layout is not negotiable.
        // ====================================================================
        constexpr uint32_t kRings    = 32;
        constexpr uint32_t kSegments = 48;

        renderer::vertex makeVertex(const DirectX::XMFLOAT3& position,
                                    const DirectX::XMFLOAT3& normal,
                                    const DirectX::XMFLOAT2& uv) {
            // A tangent perpendicular to the normal, picked off whichever axis
            // the normal is least aligned with. It is never read -- these are
            // drawn with a flat colour and no normal map -- but the layout has a
            // slot for it and a zero tangent is a NaN waiting for the first
            // shader that does read one.
            const DirectX::XMVECTOR n = DirectX::XMLoadFloat3(&normal);
            const DirectX::XMVECTOR up =
                (std::fabs(normal.y) > 0.99f) ? DirectX::XMVectorSet(1, 0, 0, 0)
                                              : DirectX::XMVectorSet(0, 1, 0, 0);

            DirectX::XMFLOAT3 tangent{};
            DirectX::XMStoreFloat3(&tangent,
                                   DirectX::XMVector3Normalize(DirectX::XMVector3Cross(up, n)));

            return renderer::vertex{ position, DirectX::XMFLOAT4{ 1, 1, 1, 1 }, uv, normal, tangent };
        }

        /// A UV sphere of `radius`, centred on `offset`. Appends, so several
        /// shapes can share one mesh -- which is what the operator icon needs.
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

        /// A capped cylinder about the Y axis. `halfHeight` of 0 is legal and
        /// degenerates to a disc, which is what a zero-height cylinder is.
        void appendCylinder(std::vector<renderer::vertex>& vertices,
                            std::vector<uint32_t>& indices,
                            float radius, float halfHeight) {
            const uint32_t base = static_cast<uint32_t>(vertices.size());

            // --- the side ----------------------------------------------------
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

            // --- the two caps -------------------------------------------------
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

                    // Wound opposite ways on the two caps, so both face outward.
                    if (cap == 0) indices.insert(indices.end(), { centre, a, a + 1 });
                    else          indices.insert(indices.end(), { centre, a + 1, a });
                }
            }
        }

        /// A gently undulating grid on the XZ plane. The wave is what makes it
        /// read as GROUND rather than as a quad: a flat plane at eighteen pixels
        /// in a three-quarter view is a parallelogram, which is not a picture of
        /// anything.
        void appendTerrain(std::vector<renderer::vertex>& vertices,
                           std::vector<uint32_t>& indices) {
            // Denser than the shapes need, because this one is READ as a
            // surface rather than as a silhouette: the wave has to be smooth
            // shading, and a coarse grid facets straight through it.
            constexpr uint32_t kCells = 32;
            const uint32_t base = static_cast<uint32_t>(vertices.size());

            for (uint32_t z = 0; z <= kCells; ++z) {
                for (uint32_t x = 0; x <= kCells; ++x) {
                    const float u = static_cast<float>(x) / static_cast<float>(kCells);
                    const float v = static_cast<float>(z) / static_cast<float>(kCells);

                    const float px = (u - 0.5f);
                    const float pz = (v - 0.5f);
                    const float py = 0.10f * std::sin(px * 7.0f) * std::cos(pz * 5.0f);

                    // The analytic normal of that surface, so the shading reads
                    // the undulation rather than a flat sheet.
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

        /// Uploads one procedural mesh and registers it under `uri`. Everything
        /// after the vertex data is identical for every shape, and was written
        /// out once per mesh before there was more than one.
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

            // MEASURED BOUNDS, so ThumbnailCache::boundsOf() frames the shape
            // rather than falling back to a unit cube. A capsule is twice as
            // tall as it is wide and would otherwise be cropped.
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

    } // namespace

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

        // --- 4. THE OUTLINER'S ICON MESHES ---------------------------------
        //
        // One per CSG node kind, so a row can show what it IS rather than a word
        // for it. Built here rather than lazily on first use: they are a few
        // kilobytes between them, and creating a resource lazily would put an
        // allocation that can fail in the middle of a recorded command list.
        {
            std::vector<renderer::vertex> v;
            std::vector<uint32_t> i;

            appendSphere(v, i, 0.5f, { 0.0f, 0.0f, 0.0f });
            registerMesh(device, stager, am, "sys://meshes/sphere", v, i);

            v.clear(); i.clear();
            appendCylinder(v, i, 0.4f, 0.5f);
            registerMesh(device, stager, am, "sys://meshes/cylinder", v, i);

            // A capsule is the cylinder with a hemisphere at each end. Built as
            // three appends into one buffer rather than as a stitched hull: the
            // seam is invisible at icon size and the alternative is a generator
            // that exists to serve eighteen pixels.
            v.clear(); i.clear();
            appendCylinder(v, i, 0.32f, 0.34f);
            appendSphere(v, i, 0.32f, { 0.0f,  0.34f, 0.0f });
            appendSphere(v, i, 0.32f, { 0.0f, -0.34f, 0.0f });
            registerMesh(device, stager, am, "sys://meshes/capsule", v, i);

            v.clear(); i.clear();
            appendTerrain(v, i);
            registerMesh(device, stager, am, "sys://meshes/terrain", v, i);

            // THE OPERATOR ICON: two shapes overlapping. Not a glyph -- an
            // operator is a relationship between two things, and two visibly
            // interpenetrating solids say that at a size where a character
            // would just be a smudge. The same mesh serves every mode; which
            // mode it is stays in the row's right-hand tag, where it can be
            // read as a word.
            v.clear(); i.clear();
            appendSphere(v, i, 0.36f, { -0.16f, 0.0f, 0.0f });
            appendSphere(v, i, 0.36f, {  0.16f, 0.0f, 0.0f });
            registerMesh(device, stager, am, "sys://meshes/operator", v, i);

            // A layer: a slab. Flat, wide and stacked-looking, which is what a
            // compositor is.
            v.clear(); i.clear();
            appendCylinder(v, i, 0.5f, 0.09f);
            registerMesh(device, stager, am, "sys://meshes/layer", v, i);
        }
    }
}