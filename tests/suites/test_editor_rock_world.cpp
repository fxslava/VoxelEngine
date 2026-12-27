#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/autonomousBrushManager.h"
#include "compute/svo/voxelDataProvider.h"
#include "densityPagerFixture.h"
#include "../support/hybrid_reference.h"
#include "../support/profile_reference.h"
#include "compute/streaming/packetContainer.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/voxelGenerationSource.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/terrainFootprint.h"
#include "compute/svo/voxelStreamer.h"
#include "compute/svo/voxelizer.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <DirectXMath.h>
#include <entt/entt.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <thread>
#include <functional>
#include <future>
#include <vector>

using compute::svo::SVO_PAGE_DIM;
using compute::svo::SvoWorldConfig;

namespace {
constexpr uint32_t kGridX = 8, kGridY = 4, kGridZ = 8;

constexpr float kWorldMinX = -128.0f, kWorldMinY = -32.0f, kWorldMinZ = -128.0f;
constexpr float kWorldMaxX =  128.0f, kWorldMaxY =  96.0f, kWorldMaxZ =  128.0f;

constexpr uint32_t kHeightmapDim = 256;

constexpr float kHeightmapBase = 0.35f;

constexpr float kHeightmapRelief = 0.10f;

constexpr float kTerrainHeightMetres = 32.0f;

constexpr uint8_t kIsoValue = 127;

constexpr uint32_t kMaxMcCells = 31 * 31 * 31;

SvoWorldConfig makeWorldConfig() {
    SvoWorldConfig config{};
    config.worldMin = { kWorldMinX, kWorldMinY, kWorldMinZ };
    config.worldMax = { kWorldMaxX, kWorldMaxY, kWorldMaxZ };
    config.gridX = kGridX;
    config.gridY = kGridY;
    config.gridZ = kGridZ;
    return config;
}

struct alignas(8) ShellInstance {
    uint16_t x, y, z;
    uint16_t packedNormal;
};
static_assert(sizeof(ShellInstance) == 8, "ShellInstance must stay 8 bytes");

struct VoxelAddress {
    int32_t  cx, cy, cz;
    uint32_t lx, ly, lz;
    int32_t  gx, gy, gz;
};

VoxelAddress addressOf(const SvoWorldConfig& config, float wx, float wy, float wz) {
    const float voxelSize = config.getVoxelSizeX();

    VoxelAddress address{};
    address.gx = static_cast<int32_t>((wx - config.worldMin.x) / voxelSize);
    address.gy = static_cast<int32_t>((wy - config.worldMin.y) / voxelSize);
    address.gz = static_cast<int32_t>((wz - config.worldMin.z) / voxelSize);

    address.cx = address.gx / static_cast<int32_t>(SVO_PAGE_DIM);
    address.cy = address.gy / static_cast<int32_t>(SVO_PAGE_DIM);
    address.cz = address.gz / static_cast<int32_t>(SVO_PAGE_DIM);

    address.lx = static_cast<uint32_t>(address.gx) % SVO_PAGE_DIM;
    address.ly = static_cast<uint32_t>(address.gy) % SVO_PAGE_DIM;
    address.lz = static_cast<uint32_t>(address.gz) % SVO_PAGE_DIM;
    return address;
}

core::transform makeTransform(float x, float y, float z) {
    core::transform xf;
    xf.position = { x, y, z };
    xf.currentMatrix = xf.getMatrix();
    return xf;
}

}

class EditorRockWorldTest : public ::testing::Test {
protected:
    // With the per-cascade ceilings gone, a fixture that wants page pressure has to
    // ask for a small pool -- there is nothing else left to squeeze.
    virtual uint32_t poolPages() const { return 512; }
    virtual uint32_t coarseReservePages() const { return 4096; }

protected:
    CudaManager* cuda = nullptr;

    compute::svo::SvoManager         svo;
    compute::svo::Voxelizer          voxelizer;
    compute::svo::MeshBuilder        mesher;
    compute::svo::RockModifierSystem rocks;

    SvoWorldConfig config = makeWorldConfig();

    CUarray     heightmapArray = nullptr;
    CUtexObject heightmapTex   = 0;

    entt::registry registry;

    void SetUp() override {
        cuda = new CudaManager();

        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }

        config.coarseReservePages = coarseReservePages();
        ASSERT_TRUE(svo.initialize(cuda, poolPages(), config));
        ASSERT_TRUE(voxelizer.initialize(cuda, &svo,  kGridX * kGridY * kGridZ));
        ASSERT_TRUE(rocks.initialize(cuda, &svo, &voxelizer));

        ASSERT_TRUE(mesher.initialize(cuda, kMaxMcCells));

        if (wantsTerrain()) {
            ASSERT_NO_FATAL_FAILURE(buildTerrain());
        }
    }

    virtual bool wantsTerrain() const { return true; }

    void TearDown() override {
        if (heightmapTex)   { cuTexObjectDestroy(heightmapTex); heightmapTex = 0; }
        if (heightmapArray) { cuArrayDestroy(heightmapArray);   heightmapArray = nullptr; }

        rocks.destroy();
        mesher.destroy();
        voxelizer.destroy();
        svo.destroy();

        if (cuda) {
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
    }

    void buildTerrain() {
        CUDA_ARRAY_DESCRIPTOR arrayDesc{};
        arrayDesc.Width       = kHeightmapDim;
        arrayDesc.Height      = kHeightmapDim;
        arrayDesc.Format      = CU_AD_FORMAT_FLOAT;
        arrayDesc.NumChannels = 1;
        ASSERT_EQ(cuArrayCreate(&heightmapArray, &arrayDesc), CUDA_SUCCESS);

        std::vector<float> heights(kHeightmapDim * kHeightmapDim);
        for (uint32_t v = 0; v < kHeightmapDim; ++v) {
            for (uint32_t u = 0; u < kHeightmapDim; ++u) {
                const float fu = static_cast<float>(u) / kHeightmapDim;
                const float fv = static_cast<float>(v) / kHeightmapDim;
                heights[v * kHeightmapDim + u] =
                    kHeightmapBase + kHeightmapRelief * std::sin(fu * 6.2831853f)
                                                      * std::cos(fv * 6.2831853f);
            }
        }

        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost       = heights.data();
        copy.srcPitch      = kHeightmapDim * sizeof(float);
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.dstArray      = heightmapArray;
        copy.WidthInBytes  = kHeightmapDim * sizeof(float);
        copy.Height        = kHeightmapDim;
        ASSERT_EQ(cuMemcpy2D(&copy), CUDA_SUCCESS);

        CUDA_RESOURCE_DESC resourceDesc{};
        resourceDesc.resType          = CU_RESOURCE_TYPE_ARRAY;
        resourceDesc.res.array.hArray = heightmapArray;

        CUDA_TEXTURE_DESC texDesc{};
        texDesc.filterMode     = CU_TR_FILTER_MODE_LINEAR;
        texDesc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
        texDesc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
        texDesc.flags          = CU_TRSF_NORMALIZED_COORDINATES;

        ASSERT_EQ(cuTexObjectCreate(&heightmapTex, &resourceDesc, &texDesc, nullptr), CUDA_SUCCESS);

        compute::svo::VoxelizeOptions opts{};
        opts.worldMinX = config.worldMin.x;
        opts.worldMinY = config.worldMin.y;
        opts.worldMinZ = config.worldMin.z;
        opts.worldMaxX = config.worldMax.x;
        opts.worldMaxZ = config.worldMax.z;
        opts.worldMaxY = config.worldMin.y + kTerrainHeightMetres;
        opts.heightmapWidth  = kHeightmapDim;
        opts.heightmapHeight = kHeightmapDim;

        std::atomic<bool> voxelised{ false };
        voxelizer.voxelizeHeightmap(heightmapTex, opts, [&voxelised]() { voxelised = true; });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        while (!voxelised && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        ASSERT_TRUE(voxelised) << "the voxeliser never signalled completion";

        ASSERT_TRUE(rocks.isReady()) << "voxelisation finished but no terrain source was recorded";

        ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    }

    // Probes in the standalone fixture stand in for explicit renderer pulls.
    // The streamer fixture has a real demand source and strictly reads its cache.
    bool demandOnProbe = true;
    uint8_t densityAt(float wx, float wy, float wz, uint32_t lod = 0) {
        const VoxelAddress address = addressOf(config, wx, wy, wz);

        compute::svo::PageHandle* page = svo.getPage(address.cx, address.cy, address.cz);
        if (demandOnProbe) {
            const auto stream = cuda->getMainStream();
            if (!page) page = svo.allocPage(address.cx, address.cy, address.cz);
            if (!page) { ADD_FAILURE() << "probe admission failed"; return 0; }
            EXPECT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);
            svo.clearPage(page->pageIndex, 0, stream);
            EXPECT_TRUE(rocks.regenerateChunk(address.cx, address.cy, address.cz, page->pageIndex, stream));
            svo.flipPageTables(stream);
            EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        }
        if (!page) return 0u;

        const uint32_t dim = compute::svo::SVO_LOD_DIM[lod];

        const uint32_t shift = lod;
        const uint32_t lx = (address.lx >> shift);
        const uint32_t ly = (address.ly >> shift);
        const uint32_t lz = (address.lz >> shift);

        const size_t offset = static_cast<size_t>(page->pageIndex) * compute::svo::getLodPageBytes(lod)
                            + static_cast<size_t>(ly) * dim * dim
                            + static_cast<size_t>(lz) * dim
                            + lx;

        uint8_t density = 0u;
        EXPECT_EQ(cuMemcpyDtoH(&density, svo.getVoxelPool(lod) + offset, sizeof(uint8_t)), CUDA_SUCCESS);
        return density;
    }

    bool isSolidAt(float wx, float wy, float wz, uint32_t lod = 0) {
        return densityAt(wx, wy, wz, lod) > kIsoValue;
    }

    uint64_t spawnRock(const DirectX::XMFLOAT3& position, float radius, uint32_t seed) {
        const entt::entity entity = registry.create();

        const uint64_t key = 0x5000ull + static_cast<uint64_t>(entt::to_integral(entity));
        registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ key });

        core::VoxelRockComponent rock;
        rock.radius = radius;
        rock.seed   = seed;

        rock.ridgeAmplitude = 0.0f;
        rock.warpStrength   = 0.0f;

        registry.emplace<core::VoxelRockComponent>(entity, rock);
        registry.emplace<core::transform>(entity, makeTransform(position.x, position.y, position.z));
        return key;
    }

    void dispatch(uint64_t key) {
        auto view = registry.view<core::VoxelRockComponent, core::transform, core::UUIDComponent>();
        for (const entt::entity entity : view) {
            if (view.get<core::UUIDComponent>(entity).value != key) continue;

            auto& xf = view.get<core::transform>(entity);
            xf.currentMatrix = xf.getMatrix();

            const auto before = svo.getTableVersion();
            const auto pages = svo.pagesInUse();
            ASSERT_TRUE(rocks.apply(key, view.get<core::VoxelRockComponent>(entity),
                                    xf, cuda->getMainStream()));

            EXPECT_EQ(svo.getTableVersion(), before);
            EXPECT_EQ(svo.pagesInUse(), pages);
            return;
        }
        FAIL() << "no rock entity carries key " << key;
    }

    entt::entity csgNode  = entt::null;
    entt::entity csgLayer = entt::null;

    void addCsgSphere(const DirectX::XMFLOAT3& position, float radius) {
        const entt::entity node = registry.create();
        registry.emplace<core::UUIDComponent>(node, core::UUIDComponent{ 0x9100ull + static_cast<uint64_t>(entt::to_integral(node)) });
        registry.emplace<core::VoxelNodeComponent>(node, core::VoxelNodeComponent{});
        registry.emplace<core::VoxelPrimitiveComponent>(
            node, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Sphere });

        core::VoxelSphereComponent sphere;
        sphere.radius = radius;
        registry.emplace<core::VoxelSphereComponent>(node, sphere);
        registry.emplace<core::transform>(node, makeTransform(position.x, position.y, position.z));

        const entt::entity layer = registry.create();
        registry.emplace<core::UUIDComponent>(layer, core::UUIDComponent{ 0x9200ull + static_cast<uint64_t>(entt::to_integral(layer)) });
        registry.emplace<core::VoxelNodeComponent>(layer, core::VoxelNodeComponent{});
        registry.emplace<core::transform>(layer, makeTransform(0.0f, 0.0f, 0.0f));

        core::ProceduralLayerComponent wrapper;
        wrapper.blendMode = core::VoxelBlendMode::Union;
        wrapper.content   = registry.get<core::UUIDComponent>(node).value;
        registry.emplace<core::ProceduralLayerComponent>(layer, wrapper);

        csgNode  = node;
        csgLayer = layer;

        refreshTree();
        rocks.applyCsgEdits(cuda->getMainStream());
        ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    }

    void destroyCsgSphere() {
        if (registry.valid(csgNode))  registry.destroy(csgNode);
        if (registry.valid(csgLayer)) registry.destroy(csgLayer);
        csgNode = csgLayer = entt::null;
        refreshTree();
    }

    void refreshTree() {
        compute::svo::CsgTreeContext context;
        context.bandMetres = compute::svo::kDensityBandVoxels * config.getVoxelSizeX();
        rocks.setCsgTree(registry, context);
    }

    void moveRock(uint64_t key, const DirectX::XMFLOAT3& position) {
        auto view = registry.view<core::transform, core::UUIDComponent>();
        for (const entt::entity entity : view) {
            if (view.get<core::UUIDComponent>(entity).value != key) continue;
            view.get<core::transform>(entity).position = position;
            return;
        }
        FAIL() << "no entity carries key " << key;
    }
};

TEST_F(EditorRockWorldTest, RockEntityWritesDensityAtItsWorldPosition) {
    const DirectX::XMFLOAT3 position{ 20.0f, 40.0f, -44.0f };
    constexpr float kRadius = 6.0f;

    ASSERT_FALSE(isSolidAt(position.x, position.y, position.z))
        << "the test site was not empty before the rock was placed";

    const uint64_t key = spawnRock(position, kRadius,  4242u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));

    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z))
        << "the rock's centre is not solid -- the field did not land at the entity's world position";

    EXPECT_TRUE(isSolidAt(position.x + kRadius * 0.5f, position.y, position.z));
    EXPECT_TRUE(isSolidAt(position.x, position.y + kRadius * 0.5f, position.z));
    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z + kRadius * 0.5f));

    EXPECT_FALSE(isSolidAt(position.x + kRadius * 2.0f, position.y, position.z))
        << "density reaches far past the radius -- the SDF is not being bounded";

    EXPECT_GT(rocks.lastChunkCount(), 0u);
    EXPECT_EQ(rocks.placementCount(), 1u);
    EXPECT_TRUE(rocks.isPlaced(key));
}

TEST_F(EditorRockWorldTest, MipsFollowTheEdit) {
    const DirectX::XMFLOAT3 position{ -60.0f, 40.0f, 12.0f };

    const uint64_t key = spawnRock(position,  10.0f,  7u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));

    ASSERT_TRUE(isSolidAt(position.x, position.y, position.z,  0));

    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z,  1))
        << "LOD1 was not regenerated -- the rock will vanish at mid distance";
    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z,  2))
        << "LOD2 was not regenerated -- the rock will vanish at long distance";
}

TEST_F(EditorRockWorldTest, MovingARockClearsWhereItWas) {
    const DirectX::XMFLOAT3 origin{ 8.0f, 40.0f, 8.0f };

    const DirectX::XMFLOAT3 destination{ 72.0f, 40.0f, 8.0f };

    const uint64_t key = spawnRock(origin,  6.0f,  99u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));
    ASSERT_TRUE(isSolidAt(origin.x, origin.y, origin.z));

    moveRock(key, destination);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));

    EXPECT_TRUE(isSolidAt(destination.x, destination.y, destination.z))
        << "the rock did not arrive at its new position";

    EXPECT_FALSE(isSolidAt(origin.x, origin.y, origin.z))
        << "the rock smeared: its previous footprint was never restored to terrain";

    EXPECT_EQ(rocks.placementCount(), 1u);
}

TEST_F(EditorRockWorldTest, EditingOneRockDoesNotEraseItsNeighbour) {
    const DirectX::XMFLOAT3 stationary{ -20.0f, 40.0f, -20.0f };
    const DirectX::XMFLOAT3 moverStart{ -8.0f,  40.0f, -20.0f };
    const DirectX::XMFLOAT3 moverEnd  { -2.0f,  40.0f, -20.0f };

    const uint64_t keptKey  = spawnRock(stationary,  4.0f,  11u);
    const uint64_t moverKey = spawnRock(moverStart,  4.0f,  22u);

    ASSERT_NE(keptKey, moverKey);

    ASSERT_NO_FATAL_FAILURE(dispatch(keptKey));
    ASSERT_NO_FATAL_FAILURE(dispatch(moverKey));

    ASSERT_TRUE(isSolidAt(stationary.x, stationary.y, stationary.z));
    ASSERT_TRUE(isSolidAt(moverStart.x, moverStart.y, moverStart.z));
    ASSERT_EQ(rocks.placementCount(), 2u);

    moveRock(moverKey, moverEnd);
    ASSERT_NO_FATAL_FAILURE(dispatch(moverKey));

    EXPECT_TRUE(isSolidAt(stationary.x, stationary.y, stationary.z))
        << "editing one rock erased another that shared its chunks";

    EXPECT_TRUE(isSolidAt(moverEnd.x, moverEnd.y, moverEnd.z));
    EXPECT_EQ(rocks.placementCount(), 2u);

    ASSERT_TRUE(rocks.remove(moverKey, cuda->getMainStream()));
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_FALSE(isSolidAt(moverEnd.x, moverEnd.y, moverEnd.z))
        << "a deleted rock left its density in the world";
    EXPECT_TRUE(isSolidAt(stationary.x, stationary.y, stationary.z))
        << "deleting one rock erased another";

    EXPECT_EQ(rocks.placementCount(), 1u);
    EXPECT_FALSE(rocks.isPlaced(moverKey));
    EXPECT_TRUE(rocks.isPlaced(keptKey));
}

TEST_F(EditorRockWorldTest, TheMesherProducesGeometryFromTheEditedChunk) {
    const DirectX::XMFLOAT3 position{ 40.0f, 40.0f, 40.0f };
    constexpr float kRadius = 8.0f;

    const uint64_t key = spawnRock(position, kRadius,  1234u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));
    ASSERT_TRUE(isSolidAt(position.x, position.y, position.z));

    const VoxelAddress centre = addressOf(config, position.x, position.y, position.z);

    std::vector<ShellInstance> cells;
    const int32_t base = static_cast<int32_t>(SVO_PAGE_DIM);
    for (int32_t ly = 0; ly < base - 1; ++ly) {
        for (int32_t lz = 0; lz < base - 1; ++lz) {
            for (int32_t lx = 0; lx < base - 1; ++lx) {
                cells.push_back({ static_cast<uint16_t>(centre.cx * base + lx),
                                  static_cast<uint16_t>(centre.cy * base + ly),
                                  static_cast<uint16_t>(centre.cz * base + lz),
                                  0u });
            }
        }
    }

    const uint32_t cellCount = static_cast<uint32_t>(cells.size());
    ASSERT_LE(cellCount, kMaxMcCells);

    CUdeviceptr dCells = 0, dVertices = 0, dIndices = 0;
    ASSERT_EQ(cuMemAlloc(&dCells, cells.size() * sizeof(ShellInstance)), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoD(dCells, cells.data(), cells.size() * sizeof(ShellInstance)), CUDA_SUCCESS);

    ASSERT_EQ(cuCtxSynchronize(), CUDA_SUCCESS);

    const compute::svo::McGeometryEstimate cost =
        mesher.estimateGeometry(dCells, cellCount, &svo,  0, cuda->getMainStream());

    EXPECT_GT(cost.activeCells, 0u)
        << "no cell in the rock's chunk crosses the isosurface -- the density write did not produce a surface";

    const uint32_t maxOutVertices = (std::max)(cost.requiredVertices, 1u);

    ASSERT_EQ(cuMemAlloc(&dVertices, static_cast<size_t>(maxOutVertices) * 60), CUDA_SUCCESS);
    ASSERT_EQ(cuMemAlloc(&dIndices,  static_cast<size_t>(maxOutVertices) * sizeof(uint32_t)), CUDA_SUCCESS);

    const compute::svo::RawMeshResult mesh = mesher.generateMesh(
        dCells, cellCount,
        dVertices, dIndices, maxOutVertices,
        &svo,  0, cuda->getMainStream());

    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_GT(mesh.vertexCount, 0u) << "the mesher produced no geometry from the edited chunk";
    EXPECT_EQ(mesh.vertexCount % 3u, 0u) << "vertex count is not a whole number of triangles";
    EXPECT_LE(mesh.vertexCount, maxOutVertices) << "the vertex budget overflowed";

    cuMemFree(dCells);
    cuMemFree(dVertices);
    cuMemFree(dIndices);
}

class EmptyVoxelWorldTest : public EditorRockWorldTest {
protected:
    bool wantsTerrain() const override { return false; }
};

TEST_F(EmptyVoxelWorldTest, StartsEmptyButAcceptsEdits) {
    EXPECT_FALSE(voxelizer.getTerrainSource().valid)
        << "no heightmap was voxelised, so no terrain source should have been recorded";
    EXPECT_EQ(svo.pageCount(), 0u) << "an empty world must not have allocated any page";

    EXPECT_TRUE(rocks.isReady())
        << "an empty world must accept edits -- restoring to air is a valid base field";

    EXPECT_FALSE(isSolidAt(40.0f, 20.0f, -60.0f));
}

TEST_F(EmptyVoxelWorldTest, RockWritesDensityWithNoTerrainBeneathIt) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    const uint64_t key = spawnRock(centre,  8.0f,  4242);
    dispatch(key);

    EXPECT_TRUE(isSolidAt(centre.x, centre.y, centre.z))
        << "the rock's centre is not solid: the edit was refused, or written elsewhere";

    EXPECT_FALSE(isSolidAt(centre.x + 20.0f, centre.y, centre.z))
        << "density outside the rock's radius: the chunk was filled, not stamped";

    EXPECT_GT(svo.pageCount(), 0u) << "the explicit probe admitted no page";
}

class PagedEditTest : public EmptyVoxelWorldTest {
protected:
    compute::svo::FixtureDensityPager pager;
    compute::svo::VoxelGenerationSource generation;

    virtual uint32_t arenaSlots() const { return 8; }

    uint32_t poolPages() const override { return arenaSlots(); }
    uint32_t coarseReservePages() const override { return 0; }

    void SetUp() override {
        EmptyVoxelWorldTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        compute::svo::DensityArenaConfig cfg;
        cfg.slotCount = arenaSlots();
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg));

        ASSERT_TRUE(generation.initialize(cuda, &svo, &rocks, nullptr));

        compute::svo::VoxelGenerationSource* source = &generation;
        pager.setRegenerator([source](int32_t cx, int32_t cy, int32_t cz,
                                      uint32_t pageIndex, CUstream stream) {
            return source->generate(cx, cy, cz, pageIndex, stream);
        });

        // What SimulationEngine wires to VoxelRenderManager::invalidateCachedChunks().
        // A paged edit writes no density; invalidating is the whole of what it does, so a
        // fixture without this callback exercises an edit that does nothing.
        rocks.setChunksChangedCallback([this](const std::vector<compute::svo::ChunkRef>& chunks) {
            for (const compute::svo::ChunkRef& chunk : chunks) {
                pager.invalidateChunk(chunk.cx, chunk.cy, chunk.cz);
            }
        });

        // Force the chunk through the pull the engine would make of it, so a probe reads
        // what a frame would read rather than whatever happened to be left resident.
        pullChunk = [this](int32_t cx, int32_t cy, int32_t cz) {
            uint32_t page = UINT32_MAX;
            pager.makeResident(cx, cy, cz, page, cuda->getMainStream());
            EXPECT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
        };

    }

    void TearDown() override {
        pager.setRegenerator(nullptr);
        generation.destroy();
        pager.destroy();
        EmptyVoxelWorldTest::TearDown();
    }

    std::function<void(int32_t, int32_t, int32_t)> pullChunk;

    void chunkOf(float wx, float wy, float wz, int32_t& cx, int32_t& cy, int32_t& cz) {
        const VoxelAddress address = addressOf(config, wx, wy, wz);
        cx = address.cx;
        cy = address.cy;
        cz = address.cz;
    }

    uint8_t pagedDensityAt(float wx, float wy, float wz) {
        const VoxelAddress address = addressOf(config, wx, wy, wz);

        const uint32_t macroIdx = static_cast<uint32_t>(address.cy) * kGridX * kGridZ
                                + static_cast<uint32_t>(address.cz) * kGridX
                                + static_cast<uint32_t>(address.cx);
        const uint32_t state = svo.getHostPageTable()[macroIdx];
        if (!compute::svo::svoPageIsResident(state)) return 0u;

        const uint32_t dim = compute::svo::SVO_LOD_DIM[0];
        const size_t offset = static_cast<size_t>(state) * compute::svo::getLodPageBytes(0)
                            + static_cast<size_t>(address.ly) * dim * dim
                            + static_cast<size_t>(address.lz) * dim
                            + address.lx;

        uint8_t density = 0u;
        EXPECT_EQ(cuMemcpyDtoH(&density, svo.getVoxelPool(0) + offset, sizeof(uint8_t)), CUDA_SUCCESS);
        return density;
    }

    bool pagedSolidAt(float wx, float wy, float wz) {
        return pagedDensityAt(wx, wy, wz) > kIsoValue;
    }

    uint8_t densityViaPager(float wx, float wy, float wz) {
        const VoxelAddress address = addressOf(config, wx, wy, wz);

        uint32_t pageIndex = UINT32_MAX;
        const compute::svo::ResidencyStatus st = pager.makeResident(
            address.cx, address.cy, address.cz, pageIndex, cuda->getMainStream());

        if (st == compute::svo::ResidencyStatus::ArenaFull ||
            st == compute::svo::ResidencyStatus::Invalid) {
            ADD_FAILURE() << "chunk (" << address.cx << "," << address.cy << "," << address.cz
                          << ") could not be made resident: " << compute::svo::toString(st);
            return 0u;
        }
        EXPECT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

        const uint32_t dim = compute::svo::SVO_LOD_DIM[0];
        const size_t offset = static_cast<size_t>(pageIndex) * compute::svo::getLodPageBytes(0)
                            + static_cast<size_t>(address.ly) * dim * dim
                            + static_cast<size_t>(address.lz) * dim
                            + address.lx;

        uint8_t density = 0u;
        EXPECT_EQ(cuMemcpyDtoH(&density, svo.getVoxelPool(0) + offset, sizeof(uint8_t)), CUDA_SUCCESS);
        return density;
    }

    bool solidViaPager(float wx, float wy, float wz) {
        return densityViaPager(wx, wy, wz) > kIsoValue;
    }

    static std::vector<DirectX::XMFLOAT3> probesAcross(const DirectX::XMFLOAT3& centre, float radius) {
        const float r = radius * 0.75f;
        return {
            centre,
            { centre.x - r, centre.y, centre.z }, { centre.x + r, centre.y, centre.z },
            { centre.x, centre.y - r, centre.z }, { centre.x, centre.y + r, centre.z },
            { centre.x, centre.y, centre.z - r }, { centre.x, centre.y, centre.z + r },
        };
    }
};

TEST_F(PagedEditTest, ExtendedProfiles) {
    for (auto profile : profile_reference::profiles) {
        profile_reference::configure(registry,profile);
        refreshTree();
        ASSERT_GT(rocks.applyCsgEdits(cuda->getMainStream()),0u);
        profile_reference::verify("CUDA",profile,[&](int page,int x,int y,int z) {
            return densityViaPager(float(page*32+x),float(y),float(z));
        });
    }
}

TEST_F(PagedEditTest, HybridSubtraction) {
    using namespace compute::svo;
    namespace ref = hybrid_reference;
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("IsolithHybrid-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    VoxelDataProvider data;
    ref::seed(data,path);
    pager.setProvider(&data);
    pager.setRegenerator([this](int x,int y,int z,uint32_t slot,CUstream stream) {
        return generation.generate(x,y,z,slot,stream,true);
    });
    pager.setLiveComposer([this](int x,int y,int z,uint32_t slot,CUstream stream) {
        return generation.composeLive(x,y,z,slot,stream);
    });
    const auto stream = cuda->getMainStream();
    for (auto stage : ref::stages) {
        SCOPED_TRACE(ref::names[stage]);
        ref::configure(registry,stage);
        refreshTree();
        // Exercise the real edit callback. A stale page cannot pass by
        // regenerating a new world for each action.
        const auto dirty = rocks.applyCsgEdits(stream);
        if (stage != ref::Before) ASSERT_GT(dirty,0u);
        for (int row : ref::rows) for (int cx : {4,5}) {
            uint32_t slot = UINT32_MAX;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            ResidencyStatus status;
            while ((status = pager.makeResident(cx,1,row,slot,stream)) == ResidencyStatus::Missing) {
                ASSERT_LT(std::chrono::steady_clock::now(),deadline);
                std::this_thread::yield();
            }
            ASSERT_NE(status, ResidencyStatus::ArenaFull);
            ASSERT_NE(status, ResidencyStatus::Invalid);
            ASSERT_LT(slot,arenaSlots());
            ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
            std::array<uint8_t,ref::pageBytes> bytes;
            ASSERT_EQ(cuMemcpyDtoH(bytes.data(),svo.getVoxelPool(0)+size_t(slot)*bytes.size(),
                                   bytes.size()),CUDA_SUCCESS);
            ref::verify("CUDA",stage,row,cx,32,[&](int x,int y,int z) {
                return bytes[x+32*z+1024*y];
            });
        }
        std::printf("Hybrid CUDA %s: 262144 exact samples (height, solid, masked voxel, edit)\n",
                    ref::names[stage]);
    }
    pager.setLiveComposer(nullptr);
    pager.setProvider(nullptr);
    ASSERT_TRUE(data.close());
    std::error_code ec;
    fs::remove_all(path,ec);
    EXPECT_FALSE(ec);
}

TEST_F(PagedEditTest, AnEditLargerThanTheArenaIsAppliedInFull) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 32.0f, 0.0f };
    constexpr float kRadius = 48.0f;

    dispatch(spawnRock(centre, kRadius,  8123));

    ASSERT_GT(rocks.lastChunkCount(), pager.arena().config().slotCount)
        << "this edit fits in the arena, so it does not test what it says it does";

    for (const DirectX::XMFLOAT3& p : probesAcross(centre, kRadius)) {
        EXPECT_TRUE(solidViaPager(p.x, p.y, p.z))
            << "no density at (" << p.x << ", " << p.y << ", " << p.z << "): this part of the "
               "edit was dropped because the arena was full when its chunk came up";
    }

    EXPECT_FALSE(solidViaPager(centre.x + kRadius * 2.0f, centre.y, centre.z))
        << "density far outside the radius: the chunks were filled, not stamped";
}

TEST_F(PagedEditTest, AnEditTakesNoPageAtAll) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };

    const uint64_t grantsBefore = pager.residencyStats().onDemandGrants;

    dispatch(spawnRock(centre, 8.0f, 1234));
    ASSERT_GT(rocks.lastChunkCount(), 0u) << "the edit named no chunks; it proves nothing";

    EXPECT_EQ(pager.residencyStats().onDemandGrants, grantsBefore)
        << "the rock modifier took " << (pager.residencyStats().onDemandGrants - grantsBefore)
        << " page(s) to write an edit into. It is procedural geometry: it updates the AST, "
           "publishes changed keys, and VoxelGenerationSource produces "
           "the density when a puller asks for it.";

    std::vector<uint32_t> resident;
    pager.arena().collectResident(resident);
    for (const uint32_t macroIdx : resident) {
        EXPECT_EQ(pager.arena().pinCount(macroIdx), 0u)
            << "macro " << macroIdx << " is pinned; the edit path holds no pins any more";
    }

    int32_t cx = 0, cy = 0, cz = 0;
    chunkOf(centre.x, centre.y, centre.z, cx, cy, cz);
    const uint32_t macroIdx = static_cast<uint32_t>(cy) * kGridX * kGridZ
                            + static_cast<uint32_t>(cz) * kGridX
                            + static_cast<uint32_t>(cx);
    EXPECT_FALSE(compute::svo::svoPageIsResident(svo.getHostPageTable()[macroIdx]));
    EXPECT_TRUE(resident.empty());

    EXPECT_TRUE(solidViaPager(centre.x, centre.y, centre.z))
        << "and when something finally does ask, the density is not there";
}

TEST_F(PagedEditTest, EditsWorkWithAPoolSmallerThanTheWorld) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(centre,  8.0f,  5150));

    EXPECT_TRUE(solidViaPager(centre.x, centre.y, centre.z))
        << "the rock's centre is not solid once pulled: the edit never reached the AST, or "
           "VoxelGenerationSource is not reading it back";
    EXPECT_FALSE(solidViaPager(centre.x + 20.0f, centre.y, centre.z))
        << "density outside the radius: the chunk was filled, not stamped";
}

TEST_F(PagedEditTest, SmoothUsesOriginalSixNeighborsAcrossThreeSeamsAndFlattenUsesWorldPlane) {
    using namespace compute::svo;
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("VoxelSmooth-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    VoxelDataProvider data;
    ASSERT_TRUE(data.open(path, 8, 8));
    AutonomousBrushManager brush;
    AutonomousBrushConfig options{};
    options.maxScratchChunks = 1;
    options.cascadeCount = 3;
    ASSERT_TRUE(brush.initialize(cuda, &svo, &rocks, &data, options));
    std::vector<uint8_t> bytes(SVO_PAGE_BYTES), parent(bytes), expected(bytes);
    bytes.back() = 248;
    ASSERT_TRUE(data.commitBlocking({0,3,0,3}, bytes.data())); // sample (-1,-1,-1)
    const auto before = pager.pageManager()->residencyStats();
    BrushDab smooth{};
    smooth.op = BrushOp::Smooth;
    smooth.centre = {-1,-1,-1};
    smooth.radius = 1.1f;
    ASSERT_TRUE(brush.applyDab(smooth));
    ASSERT_TRUE(brush.flushPending());

    // All three successors must see the original 248, even after the initial
    // chunk has been committed, evicted from the single GPU slot and persisted.
    for (auto k : {VoxelChunkKey{0,3,0,3}, VoxelChunkKey{0,4,0,3},
                   VoxelChunkKey{0,3,1,3}, VoxelChunkKey{0,3,0,4}}) {
        ASSERT_EQ(data.readBlocking(k, bytes.data()), VoxelRead::Ready);
        const unsigned delta = (k.x - 3) + 32 * (k.z - 3) + 1024 * k.y;
        EXPECT_EQ(bytes[32767 - 31 * delta], delta ? 31 : 62);
        if (!delta) {
            EXPECT_EQ(bytes[32766], 31);
            EXPECT_EQ(bytes[32767 - 32], 31);
            EXPECT_EQ(bytes[32767 - 1024], 31);
        }
        for (uint32_t lod = 1; lod < 3; ++lod) {
            VoxelChunkKey next{lod, k.x / 2, k.y / 2, k.z / 2};
            ASSERT_EQ(data.readBlocking(next, parent.data()), VoxelRead::Ready);
            expected = parent;
            VoxelDataProvider::filterChild(k, bytes.data(), expected.data());
            EXPECT_EQ(parent, expected);
            k = next;
            bytes.swap(parent);
        }
    }
    EXPECT_FALSE(data.contains({0,4,1,4})) << "an untouched diagonal was committed";

    BrushDab plane{};
    plane.op = BrushOp::Flatten;
    plane.centre = {8,8,8};
    plane.radius = 2;
    plane.planeNormal = {0,3,0};
    plane.planeOffset = 8;
    ASSERT_TRUE(brush.applyDab(plane));
    ASSERT_TRUE(brush.flushPending());
    ASSERT_EQ(data.readBlocking({0,4,1,4}, bytes.data()), VoxelRead::Ready);
    const unsigned center = 8 * 1024 + 8 * 32 + 8;
    EXPECT_GT(bytes[center - 1024], 127);
    EXPECT_EQ(bytes[center], 127);
    EXPECT_LT(bytes[center + 1024], 127);
    const auto after = pager.pageManager()->residencyStats();
    EXPECT_EQ(after.requested, before.requested);
    EXPECT_EQ(after.granted, before.granted);
    EXPECT_EQ(after.fundedByEviction, before.fundedByEviction);
    brush.destroy();
    ASSERT_TRUE(data.close());
    std::error_code ec;
    fs::remove_all(path, ec);
    EXPECT_FALSE(ec);
}

TEST_F(PagedEditTest, BrushCommitsWithoutCameraDemandAcrossBoundariesAndReloads) {
    using namespace compute::svo;
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("VoxelBrush-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    VoxelDataProvider data;
    ASSERT_TRUE(data.open(path, 5, 6));
    pager.setProvider(&data);
    AutonomousBrushManager brush;
    AutonomousBrushConfig options{};
    options.maxScratchChunks = 1;
    options.cascadeCount = 3;
    options.maxQueuedDabs = 3;
    ASSERT_TRUE(brush.initialize(cuda, &svo, &rocks, &data, options));
    brush.setChunksChangedCallback([this](const std::vector<ChunkRef>& changed) {
        for (auto c : changed) pager.invalidateChunk(c.cx, c.cy, c.cz);
    });
    const auto before = pager.pageManager()->residencyStats();
    const auto version = svo.getTableVersion();
    BrushDab dab{};
    dab.centre = {0, 16, 16};
    dab.radius = 4;
    ASSERT_TRUE(brush.beginStroke(brush.boxOf(dab)));
    ASSERT_TRUE(brush.applyDab(dab));
    brush.cancelStroke();
    ASSERT_TRUE(brush.flushPending());
    EXPECT_EQ(data.generation(), 0u);

    // One large dab exceeds both GPU budgets. The overlapping pair is ordered
    // while prior writes may still be in the provider's persistence queue.
    BrushDab large{};
    large.centre = {-64, 16, 0};
    large.radius = 24;
    ASSERT_TRUE(brush.applyDab(large));
    ASSERT_TRUE(brush.applyDab(dab));
    auto cut = dab;
    cut.op = BrushOp::Subtract;
    cut.radius = 1;
    ASSERT_TRUE(brush.applyDab(cut));
    EXPECT_FALSE(brush.applyDab(dab)) << "the queue exceeded its budget";
    ASSERT_TRUE(brush.flushPending());
    EXPECT_GT(brush.stats().chunksMutated, arenaSlots());
    EXPECT_EQ(brush.stats().residentChunks, 1u);
    EXPECT_GT(brush.stats().evictions, 0u);
    EXPECT_GT(data.stats().evictions, 0u);
    EXPECT_EQ(data.stats().dirtyChunks, 0u);
    EXPECT_EQ(svo.getTableVersion(), version);
    const auto after = pager.pageManager()->residencyStats();
    EXPECT_EQ(after.requested, before.requested);
    EXPECT_EQ(after.granted, before.granted);
    EXPECT_EQ(after.fundedByEviction, before.fundedByEviction);
    std::vector<uint32_t> resident;
    pager.arena().collectResident(resident);
    EXPECT_TRUE(resident.empty());

    ASSERT_TRUE(data.close());
    ASSERT_TRUE(brush.reset());
    ASSERT_TRUE(data.open(path, 5, 6));
    std::vector<uint8_t> fine(SVO_PAGE_BYTES), parent(SVO_PAGE_BYTES), expected(SVO_PAGE_BYTES);
    for (int32_t cx : {3, 4}) {
        VoxelChunkKey key{0, cx, 1, 4};
        ASSERT_EQ(data.readBlocking(key, fine.data()), VoxelRead::Ready);
        const uint32_t row = 16 * 1024 + 16 * 32;
        EXPECT_GT(fine[row + (cx == 3 ? 30 : 2)], kIsoValue);
        if (cx == 4) EXPECT_LT(fine[row], kIsoValue);
        for (uint32_t level = 1; level < 3; ++level) {
            VoxelChunkKey next{level, key.x >> 1, key.y >> 1, key.z >> 1};
            ASSERT_EQ(data.readBlocking(next, parent.data()), VoxelRead::Ready);
            expected = parent;
            VoxelDataProvider::filterChild(key, fine.data(), expected.data());
            EXPECT_EQ(expected, parent);
            key = next;
            fine.swap(parent);
        }
    }

    ASSERT_EQ(data.readBlocking({0, 4, 1, 4}, fine.data()), VoxelRead::Ready);
    EXPECT_TRUE(solidViaPager(2, 16, 16));
    EXPECT_FALSE(solidViaPager(0, 16, 16));
    const auto admitted = pager.pageManager()->residencyStats().granted;
    ASSERT_TRUE(brush.applyDab(dab));
    ASSERT_TRUE(brush.flushPending());
    EXPECT_EQ(pager.pageManager()->residencyStats().granted, admitted);
    EXPECT_FALSE(pagedSolidAt(0, 16, 16)) << "a commit wrote into render density";
    EXPECT_TRUE(solidViaPager(0, 16, 16)) << "a visible pull did not collect the new version";
    EXPECT_EQ(pager.pageManager()->residencyStats().granted, admitted);
    pager.setProvider(nullptr);
    brush.destroy();
    ASSERT_TRUE(data.close());
    std::error_code ec;
    fs::remove_all(path, ec);
    EXPECT_FALSE(ec);
}

class RegeneratedEditTest : public PagedEditTest {
protected:
    void SetUp() override {
        PagedEditTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        pager.setRegenerator([this](int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t pageIndex, CUstream stream) {
            return rocks.regenerateChunk(cx, cy, cz, pageIndex, stream);
        });
        ASSERT_TRUE(pager.allowsDiscard());
    }

    std::vector<uint8_t> pageOf(int32_t cx, int32_t cy, int32_t cz) {
        if (pullChunk) pullChunk(cx, cy, cz);

        const uint32_t macroIdx = static_cast<uint32_t>(cy) * kGridX * kGridZ
                                + static_cast<uint32_t>(cz) * kGridX
                                + static_cast<uint32_t>(cx);

        const uint32_t state = svo.getHostPageTable()[macroIdx];
        if (!compute::svo::svoPageIsResident(state)) return {};

        std::vector<uint8_t> out(compute::svo::getLodPageBytes(0));
        EXPECT_EQ(cuMemcpyDtoH(out.data(),
                               svo.getVoxelPool(0) + static_cast<size_t>(state) * out.size(),
                               out.size()),
                  CUDA_SUCCESS);
        return out;
    }

    void evict(int32_t keepX, int32_t keepY, int32_t keepZ) {
        uint32_t page = UINT32_MAX;
        int32_t issued = 0;

        for (int32_t i = 0; i < 32 && issued < 16; ++i) {
            const int32_t cx = i % kGridX;
            const int32_t cz = (i * 3 + 1) % kGridZ;
            const int32_t cy = (i * 5 + 2) % kGridY;
            if (cx == keepX && cy == keepY && cz == keepZ) continue;

            pager.makeResident(cx, cy, cz, page, cuda->getMainStream());
            ++issued;
        }
        EXPECT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    }
};

TEST_F(RegeneratedEditTest, ADiscardedChunkIsRebuiltByteForByte) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(centre,  8.0f,  2024));

    int32_t cx = 0, cy = 0, cz = 0;
    chunkOf(centre.x, centre.y, centre.z, cx, cy, cz);

    const std::vector<uint8_t> before = pageOf(cx, cy, cz);
    ASSERT_FALSE(before.empty())
        << "the chunk is not resident even after a pull, so the edit never reached the AST";
    ASSERT_NE(std::count_if(before.begin(), before.end(), [](uint8_t d) { return d > 0; }),
              0)
        << "the reference page is empty -- this would pass against a regenerator that "
           "wrote nothing at all";

    const uint64_t encodesBefore = pager.stats().encodes;

    evict(cx, cy, cz);

    // Simulate camera pressure using a full set of distinct keys. A content
    // invalidation is deliberately insufficient to produce an eviction.
    const uint32_t macro = uint32_t(cy) * kGridX * kGridZ + uint32_t(cz) * kGridX + cx;
    std::vector<compute::svo::PageKey> demand;
    for (uint32_t x = 0; x < kGridX; ++x) demand.push_back(compute::svo::makePageKey(x, 0, 0, 0));
    std::vector<compute::svo::PageOperation> operations;
    pager.pageManager()->planResidency(demand, kGridX, operations);
    ASSERT_FALSE(pager.arena().isResident(macro));
    EXPECT_EQ(pager.stats().encodes, encodesBefore)
        << "procedural density was ENCODED -- the whole point is that it costs no bytes";

    uint32_t page = UINT32_MAX;
    const auto status = pager.makeResident(cx, cy, cz, page, cuda->getMainStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_EQ(status, compute::svo::ResidencyStatus::Regenerated)
        << "the chunk came back as " << compute::svo::toString(status)
        << " rather than through the regenerator";

    const std::vector<uint8_t> after = pageOf(cx, cy, cz);
    ASSERT_EQ(after.size(), before.size());
    EXPECT_EQ(after, before)
        << "the rebuilt chunk differs from the one that was thrown away";
}

TEST_F(RegeneratedEditTest, AnEditWhoseChunksFaultInDuringItStillLandsCorrectly) {
    const DirectX::XMFLOAT3 first{ -60.0f, 20.0f, -60.0f };
    const DirectX::XMFLOAT3 second{ 60.0f, 20.0f, 60.0f };

    dispatch(spawnRock(first,  8.0f,  31));
    evict(-1, -1, -1);

    dispatch(spawnRock(second,  8.0f,  32));

    EXPECT_TRUE(solidViaPager(second.x, second.y, second.z))
        << "the second edit did not land -- its chunk list was rewritten by a fault-in";
    EXPECT_FALSE(solidViaPager(second.x + 20.0f, second.y, second.z))
        << "density outside the radius: something stamped the wrong chunk";
}

TEST_F(RegeneratedEditTest, AnOversizedEditDiscardsRatherThanEncodes) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 32.0f, 0.0f };
    constexpr float kRadius = 48.0f;

    dispatch(spawnRock(centre, kRadius,  8125));

    ASSERT_GT(rocks.lastChunkCount(), pager.arena().config().slotCount)
        << "this edit fits in the arena, so it does not test what it says it does";

    for (const DirectX::XMFLOAT3& p : probesAcross(centre, kRadius)) {
        EXPECT_TRUE(solidViaPager(p.x, p.y, p.z))
            << "no density at (" << p.x << ", " << p.y << ", " << p.z
            << "): a chunk of this edit was lost rather than rebuilt";
    }

    // The edit itself takes no page now, so the pressure has to come from pulling. Sweep
    // the rock widely enough to walk more chunks than the pool holds.
    for (float dz = -kRadius; dz <= kRadius; dz += kRadius * 0.25f) {
        for (float dx = -kRadius; dx <= kRadius; dx += kRadius * 0.25f) {
            solidViaPager(centre.x + dx, centre.y, centre.z + dz);
        }
    }

    EXPECT_GT(pager.stats().discards, 0u)
        << "sweeping an edit eight times the arena's size displaced nothing";
    EXPECT_EQ(pager.stats().encodes, 0u)
        << "procedural density reached the codec -- every byte of this edit is derivable "
           "from the registry, so the save file must not grow by any of it";
    EXPECT_EQ(pager.store()->totalBytes(), 0u);
}

class VoxelizedLayerTest : public RegeneratedEditTest {
protected:
    compute::svo::BitstreamArena       l2;
    compute::svo::CascadeSectorSpace   space;
    compute::svo::SectorBitstreamStore sectors;

    compute::svo::VoxelLayerRegistry layers;
    compute::svo::DensityCompositor  compositor;
    compute::svo::VoxelGenerationSource generation;

    uint32_t arenaSlots() const override { return 64; }

    void SetUp() override {
        RegeneratedEditTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        compute::svo::BitstreamArenaConfig arenaConfig;
        arenaConfig.budgetBytes = 8u * 1024u * 1024u;
        l2.initialize(arenaConfig);

        ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));
        ASSERT_TRUE(sectors.initialize(&l2, &space));
        pager.setSectorStore(&sectors, &space);

        ASSERT_TRUE(compositor.initialize(cuda, &svo, &rocks, &layers));
        rocks.setCompositor(&compositor);

        ASSERT_TRUE(generation.initialize(cuda, &svo, &rocks, &compositor));

        compute::svo::VoxelGenerationSource* source = &generation;
        pager.setRegenerator([source](int32_t cx, int32_t cy, int32_t cz,
                                      uint32_t pageIndex, CUstream stream) {
            return source->generate(cx, cy, cz, pageIndex, stream);
        });

        // What SimulationEngine wires to VoxelRenderManager::invalidateCachedChunks().
        // A paged edit writes no density; invalidating is the whole of what it does, so a
        // fixture without this callback exercises an edit that does nothing.
        rocks.setChunksChangedCallback([this](const std::vector<compute::svo::ChunkRef>& chunks) {
            for (const compute::svo::ChunkRef& chunk : chunks) {
                pager.invalidateChunk(chunk.cx, chunk.cy, chunk.cz);
            }
        });

        // Force the chunk through the pull the engine would make of it, so a probe reads
        // what a frame would read rather than whatever happened to be left resident.
        pullChunk = [this](int32_t cx, int32_t cy, int32_t cz) {
            uint32_t page = UINT32_MAX;
            pager.makeResident(cx, cy, cz, page, cuda->getMainStream());
            EXPECT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
        };
    }

    void TearDown() override {
        rocks.setCompositor(nullptr);
        pager.setRegenerator(nullptr);
        generation.destroy();
        compositor.destroy();
        layers.clear();
        pager.setSectorStore(nullptr, nullptr);
        sectors.shutdown();
        l2.shutdown();
        RegeneratedEditTest::TearDown();
    }

    uint32_t macroOf(int32_t cx, int32_t cy, int32_t cz) const {
        return static_cast<uint32_t>(cy) * kGridX * kGridZ
             + static_cast<uint32_t>(cz) * kGridX
             + static_cast<uint32_t>(cx);
    }
};

TEST_F(VoxelizedLayerTest, DeletingALayerRepaintsAndTheCompositorPutsItBack) {
    const DirectX::XMFLOAT3 layerAt{ 40.0f, 20.0f, -60.0f };
    const DirectX::XMFLOAT3 liveAt { -40.0f, 20.0f, 60.0f };

    addCsgSphere(layerAt,  10.0f);
    const entt::entity layerNode  = csgNode;
    const entt::entity layerLayer = csgLayer;

    addCsgSphere(liveAt,  10.0f);

    ASSERT_TRUE(solidViaPager(layerAt.x, layerAt.y, layerAt.z))
        << "precondition: the first sphere never reached the density pool";
    ASSERT_TRUE(solidViaPager(liveAt.x, liveAt.y, liveAt.z))
        << "precondition: the second sphere never reached the density pool";

    const uint8_t before = densityViaPager(layerAt.x, layerAt.y, layerAt.z);

    int32_t cx = 0, cy = 0, cz = 0;
    chunkOf(layerAt.x, layerAt.y, layerAt.z, cx, cy, cz);
    const uint32_t macroIdx = macroOf(cx, cy, cz);

    compute::svo::VoxelLayerDesc desc;
    desc.uuid  = 0xF00Du;
    desc.name  = "Voxelized Sphere";
    desc.blend = core::VoxelBlendMode::Union;
    desc.minCx = (uint32_t)cx; desc.maxCx = (uint32_t)cx;
    desc.minCy = (uint32_t)cy; desc.maxCy = (uint32_t)cy;
    desc.minCz = (uint32_t)cz; desc.maxCz = (uint32_t)cz;

    auto owned = std::make_unique<compute::svo::VoxelLayer>();
    ASSERT_TRUE(owned->initialize(cuda, desc, kGridX, kGridY, kGridZ));
    compute::svo::VoxelLayer* layer = layers.add(std::move(owned));
    ASSERT_NE(layer, nullptr);

    uint32_t page = UINT32_MAX;
    ASSERT_NE(pager.makeResident(cx, cy, cz, page, cuda->getMainStream()),
              compute::svo::ResidencyStatus::ArenaFull);

    compute::svo::SectorEncodeRequest request;
    request.poolBase    = svo.getVoxelPool(0);
    request.lod         = 0;
    request.sectorIndex = space.cascade(0)->sectorOf(macroIdx);
    request.cls         = compute::svo::BitstreamClass::Voxelized;
    request.pageIndices.push_back(page);
    request.occupancy   = 1ull << space.cascade(0)->slotOf(macroIdx);

    ASSERT_TRUE(pager.encodeSectorNow(request, cuda->getMainStream(), &layer->store()));
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    ASSERT_TRUE(layer->holds(macroIdx)) << "the layer did not take the density";

    registry.destroy(layerNode);
    registry.destroy(layerLayer);
    destroyCsgSphere();

    ASSERT_EQ(rocks.csgTree().nodeCount(), size_t{ 0 })
        << "the tree still holds nodes, so the AST was not actually destroyed";

    rocks.applyCsgEdits(cuda->getMainStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_TRUE(pager.arena().isResident(macroIdx))
        << "dirty content must retain the renderer's allocation";

    EXPECT_TRUE(solidViaPager(layerAt.x, layerAt.y, layerAt.z))
        << "the pull rebuilt the chunk as air. The layer owns its density and "
           "VoxelGenerationSource is supposed to composite it back in -- without that, a "
           "voxelized layer disappears the moment its chunk is invalidated";
    EXPECT_EQ(densityViaPager(layerAt.x, layerAt.y, layerAt.z), before)
        << "the chunk came back DIFFERENT. A composite has to be a pure function of its "
           "inputs, and nothing about this layer's bytes changed";

    EXPECT_FALSE(solidViaPager(liveAt.x, liveAt.y, liveAt.z))
        << "a deleted live layer was left standing in the density field. The repaint is "
           "supposed to take its geometry with it -- if this fails, the compositor is "
           "putting back something that has no layer behind it";

}

TEST_F(VoxelizedLayerTest, BrushBuildsOnLiveAndBakedDensityWithoutTouchingRenderCaches) {
    using namespace compute::svo;
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("VoxelBrushLayers-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    addCsgSphere({8, 16, 16}, 4.0f);
    VoxelLayerDesc desc{};
    desc.uuid = 0xFEED;
    desc.minCx = desc.maxCx = 4;
    desc.minCy = desc.maxCy = 1;
    desc.minCz = desc.maxCz = 4;
    desc.storage = VoxelStorageMode::Raw;
    auto created = std::make_unique<VoxelLayer>();
    ASSERT_TRUE(created->initialize(cuda, desc, kGridX, kGridY, kGridZ));
    auto* layer = layers.add(std::move(created));
    ASSERT_NE(layer, nullptr);
    const auto index = macroOf(4, 1, 4);
    const auto sector = layer->space().sectorOf(index);
    const auto row = 16 * 1024 + 16 * 32;
    std::vector<uint8_t> bytes(SVO_PAGE_BYTES, 0), raw;
    bytes[row + 16] = 255;
    compute::streaming::ContainerChunkView view{};
    view.data = bytes.data();
    view.bytes = bytes.size();
    view.payloadCount = uint16_t(view.bytes / 2);
    view.slot = layer->space().slotOf(index);
    ASSERT_EQ(compute::streaming::buildContainer({view}, raw, compute::VOXEL_FORMAT_RAW),
              compute::streaming::ContainerStatus::Ok);
    ASSERT_TRUE(layer->store().putSector(0, sector, raw.data(), raw.size(), BitstreamClass::Voxelized));
    VoxelDataProvider data;
    ASSERT_TRUE(data.open(path));
    AutonomousBrushManager brush;
    ASSERT_TRUE(brush.initialize(cuda, &svo, &rocks, &data));
    brush.setLayerRegistry(&layers);
    BrushDab dab{};
    dab.centre = {24, 16, 16};
    dab.radius = 3;
    const auto version = svo.getTableVersion();
    const auto hits = layer->pool().stats().hits;
    ASSERT_TRUE(brush.applyDab(dab));
    ASSERT_TRUE(brush.flushPending());
    EXPECT_EQ(layer->pool().stats().hits, hits);
    ASSERT_EQ(data.readBlocking({0, 4, 1, 4}, bytes.data()), VoxelRead::Ready);
    for (auto x : {8, 16, 24}) EXPECT_GT(bytes[row + x], kIsoValue);
    ASSERT_TRUE(layer->saveTo((path / "base.vxl").string()));
    ASSERT_TRUE(data.close());
    ASSERT_TRUE(brush.reset());
    ASSERT_TRUE(data.open(path / "second"));
    ASSERT_TRUE(brush.applyDab(dab));
    ASSERT_TRUE(brush.flushPending());
    std::vector<uint8_t> second(SVO_PAGE_BYTES);
    ASSERT_EQ(data.readBlocking({0, 4, 1, 4}, second.data()), VoxelRead::Ready);
    EXPECT_EQ(bytes, second);
    EXPECT_EQ(svo.getTableVersion(), version);
    EXPECT_EQ(layer->stats().sectorFaults, 0u);
    brush.destroy();
    ASSERT_TRUE(data.close());
    layers.clear();
    std::error_code ec;
    fs::remove_all(path, ec);
    EXPECT_FALSE(ec);
}

TEST_F(EmptyVoxelWorldTest, RemovingARockRestoresTheChunkToAir) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    const uint64_t key = spawnRock(centre,  8.0f,  7);
    dispatch(key);
    ASSERT_TRUE(isSolidAt(centre.x, centre.y, centre.z)) << "precondition: the rock is in the world";

    ASSERT_TRUE(rocks.remove(key, cuda->getMainStream()))
        << "remove() refused -- an empty world has no terrain, which used to be fatal here";
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_FALSE(isSolidAt(centre.x, centre.y, centre.z)) << "the rock survived its own removal";
    EXPECT_EQ(rocks.placementCount(), 0u);
}

TEST_F(EmptyVoxelWorldTest, MovingARockLeavesNothingBehind) {
    const DirectX::XMFLOAT3 from{ -60.0f, 20.0f, -60.0f };
    const DirectX::XMFLOAT3 to  {  60.0f, 20.0f,  60.0f };

    const uint64_t key = spawnRock(from,  8.0f,  11);
    dispatch(key);
    ASSERT_TRUE(isSolidAt(from.x, from.y, from.z));

    moveRock(key, to);
    dispatch(key);

    EXPECT_TRUE(isSolidAt(to.x, to.y, to.z)) << "the rock did not arrive";
    EXPECT_FALSE(isSolidAt(from.x, from.y, from.z))
        << "the rock smeared: the chunk it left was never restored to air";
}

TEST_F(EmptyVoxelWorldTest, ClearAllEmptiesEveryPlacement) {
    const DirectX::XMFLOAT3 a{ -60.0f, 20.0f, -60.0f };
    const DirectX::XMFLOAT3 b{  60.0f, 20.0f,  60.0f };

    dispatch(spawnRock(a, 8.0f, 1));
    dispatch(spawnRock(b, 8.0f, 2));
    ASSERT_EQ(rocks.placementCount(), 2u);

    ASSERT_TRUE(rocks.clearAll(cuda->getMainStream()));
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_EQ(rocks.placementCount(), 0u);
    EXPECT_FALSE(isSolidAt(a.x, a.y, a.z));
    EXPECT_FALSE(isSolidAt(b.x, b.y, b.z));
}

TEST_F(EmptyVoxelWorldTest, EditingAndRemovingWithoutAPagerCannotAcquireOrReleasePages) {
    const DirectX::XMFLOAT3 centre{40.0f, 20.0f, -60.0f};
    const uint64_t key = spawnRock(centre, 8.0f, 99);
    dispatch(key);
    EXPECT_EQ(svo.pagesInUse(), 0u);
    EXPECT_TRUE(isSolidAt(centre.x, centre.y, centre.z));
    const auto version = svo.getTableVersion();
    ASSERT_EQ(svo.pagesInUse(), 1u);
    ASSERT_TRUE(rocks.remove(key, cuda->getMainStream()));
    EXPECT_EQ(svo.getTableVersion(), version);
    EXPECT_EQ(svo.pagesInUse(), 1u);
    demandOnProbe = false;
    EXPECT_TRUE(isSolidAt(centre.x, centre.y, centre.z)) << "author mutated a resident page";
    demandOnProbe = true;
    EXPECT_FALSE(isSolidAt(centre.x, centre.y, centre.z));
}

TEST_F(EmptyVoxelWorldTest, SvoClearAllZeroesEverythingIncludingUnclaimedDensity) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(centre,  8.0f,  5));
    ASSERT_TRUE(isSolidAt(centre.x, centre.y, centre.z));

    demandOnProbe = false;
    rocks.forgetPlacements();
    ASSERT_EQ(rocks.placementCount(), 0u);
    ASSERT_TRUE(isSolidAt(centre.x, centre.y, centre.z))
        << "precondition: the orphaned density is still there";

    svo.clearAll(cuda->getMainStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_EQ(svo.pageCount(), 0u)  << "the page map survived the wipe";
    EXPECT_EQ(svo.pagesInUse(), 0u) << "the pool was not rewound";
    EXPECT_FALSE(isSolidAt(centre.x, centre.y, centre.z))
        << "orphaned density survived the wipe -- this is the ghost geometry case";

    const uint32_t* table = svo.getHostPageTable();
    ASSERT_NE(table, nullptr);
    for (uint32_t i = 0; i < kGridX * kGridY * kGridZ; ++i) {
        ASSERT_EQ(table[i], compute::svo::SVO_PAGE_EMPTY)
            << "page table entry " << i << " was not reset";
    }

    demandOnProbe = true;
    dispatch(spawnRock(centre,  8.0f,  6));
    EXPECT_TRUE(isSolidAt(centre.x, centre.y, centre.z))
        << "the world could not be rebuilt after being cleared";
}

class VoxelStreamerTest : public EmptyVoxelWorldTest {
protected:
    compute::svo::VoxelStreamer streamer;

    void SetUp() override {
        EmptyVoxelWorldTest::SetUp();
        if (::testing::Test::IsSkipped()) return;

        demandOnProbe = false;
        ASSERT_TRUE(streamer.initialize(cuda, &svo, &rocks));

        compute::svo::VoxelStreamingConfig config;
        config.loadRadius          = 64.0f;
        config.evictRadius         = 96.0f;
        config.maxChunkOpsPerTick  = 64;
        config.pageReuseDelayTicks = 1;
        streamer.setConfig(config);
    }

    void TearDown() override {
        streamer.destroy();
        EmptyVoxelWorldTest::TearDown();
    }

    void tick(const DirectX::XMFLOAT3& cameraPos) {
        streamer.update(cameraPos);
        ASSERT_EQ(cuCtxSynchronize(), CUDA_SUCCESS);
    }

};

TEST_F(VoxelStreamerTest, LoadsOnlyWhatIsNearTheCamera) {
    const DirectX::XMFLOAT3 rockAt{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(rockAt,  8.0f,  21));

    tick(DirectX::XMFLOAT3{ -120.0f, -24.0f, 120.0f });
    EXPECT_EQ(streamer.stats().residentChunks, 0u)
        << "chunks were made resident for a camera nowhere near them";

    tick(rockAt);
    EXPECT_GT(streamer.stats().residentChunks, 0u)
        << "the chunk under the camera was never made resident";
    EXPECT_GT(streamer.stats().desiredChunks, 0u);
}

TEST_F(VoxelStreamerTest, PrimingFillsTheNearFieldBeforeReachingOut) {
    const DirectX::XMFLOAT3 camera{ 0.0f, 0.0f, 0.0f };
    const DirectX::XMFLOAT3 near_{ 20.0f, 0.0f, 0.0f };
    const DirectX::XMFLOAT3 far_ { 0.0f, 0.0f, -110.0f };

    dispatch(spawnRock(near_,  8.0f,  71));
    dispatch(spawnRock(far_,   8.0f,  72));

    compute::svo::VoxelStreamingConfig config = streamer.config();
    config.loadRadius           = 160.0f;
    config.evictRadius          = 200.0f;
    config.primingStartRadius   = 40.0f;
    config.primingGrowthPerTick = 40.0f;
    streamer.setConfig(config);

    tick(camera);
    EXPECT_FLOAT_EQ(streamer.stats().activeLoadRadius, 40.0f)
        << "the first tick did not start at the priming radius";
    const uint32_t firstTick = streamer.stats().desiredChunks;
    EXPECT_GT(firstTick, 0u) << "the ramp starved the near field as well as the far one";

    uint32_t ticks = 0;
    while (streamer.stats().activeLoadRadius < config.loadRadius && ticks < 50) {
        tick(camera);
        ++ticks;
    }
    EXPECT_GT(ticks, 1u)
        << "the desired set reached full radius in a single tick -- the ramp is not ramping, "
           "and tick zero is still enumerating the whole load sphere";
    EXPECT_FLOAT_EQ(streamer.stats().activeLoadRadius, config.loadRadius)
        << "the ramp never reached the configured radius, so the far field would never stream";

    EXPECT_GT(streamer.stats().desiredChunks, firstTick)
        << "widening the radius pulled in no further chunks: the far rock is outside the "
           "configured radius and this test is proving nothing";
}

TEST_F(VoxelStreamerTest, WalkingDoesNotRestartThePrimingRamp) {
    dispatch(spawnRock(DirectX::XMFLOAT3{ 20.0f, 0.0f, 0.0f },  8.0f,  73));

    compute::svo::VoxelStreamingConfig config = streamer.config();
    config.loadRadius           = 160.0f;
    config.evictRadius          = 200.0f;
    config.primingStartRadius   = 40.0f;
    config.primingGrowthPerTick = 40.0f;
    streamer.setConfig(config);

    for (uint32_t i = 0; i < 20; ++i) tick(DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });
    ASSERT_FLOAT_EQ(streamer.stats().activeLoadRadius, config.loadRadius);

    tick(DirectX::XMFLOAT3{ 40.0f, 0.0f, 0.0f });
    EXPECT_FLOAT_EQ(streamer.stats().activeLoadRadius, config.loadRadius)
        << "crossing a chunk boundary reset the ramp, so a moving camera would be permanently "
           "stuck at the priming radius";
}

TEST_F(VoxelStreamerTest, TheDesiredSetIsCappedAtTheNearestChunksItMayHold) {
    const DirectX::XMFLOAT3 rocks5[5] = {
        { -100.0f, 0.0f,    0.0f }, { -50.0f, 0.0f,    0.0f },
        {   50.0f, 0.0f,    0.0f }, { 100.0f, 0.0f,    0.0f },
        {    0.0f, 0.0f, -100.0f },
    };
    for (int i = 0; i < 5; ++i) {
        dispatch(spawnRock(rocks5[i],  8.0f,  80 + i));
    }

    compute::svo::VoxelStreamingConfig config = streamer.config();
    config.loadRadius         = 240.0f;
    config.evictRadius        = 280.0f;
    config.primingStartRadius = 240.0f;
    config.maxDesiredChunks   = 0;
    streamer.setConfig(config);

    tick(DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });
    const uint32_t uncapped = streamer.stats().desiredChunks;
    ASSERT_GT(uncapped, 2u) << "the scene does not cover enough chunks for a cap of 2 to bite";
    EXPECT_EQ(streamer.stats().desiredChunksCapped, 0u);

    config.maxDesiredChunks = 2;
    streamer.setConfig(config);
    streamer.reset();
    tick(DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });

    EXPECT_LE(streamer.stats().desiredChunks, 2u)
        << "the cap did not bound the desired set, so the streamer can still ask for more "
           "chunks than the arena is able to hold";
    EXPECT_EQ(streamer.stats().desiredChunksCapped, uncapped - 2u);
}

TEST_F(VoxelStreamerTest, DoesNotMaterialisePagesForEmptySpace) {
    tick(DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });

    EXPECT_EQ(streamer.stats().residentChunks, 0u);
    EXPECT_EQ(svo.pagesInUse(), 0u) << "pages were spent on chunks no placement covers";
}

TEST_F(VoxelStreamerTest, EvictedChunksComeBackIdentical) {
    const DirectX::XMFLOAT3 rockAt{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(rockAt,  8.0f,  33));
    tick(rockAt);

    ASSERT_TRUE(isSolidAt(rockAt.x, rockAt.y, rockAt.z)) << "precondition: the rock is in the world";
    const uint8_t densityBefore = densityAt(rockAt.x, rockAt.y, rockAt.z);

    tick(rockAt);
    ASSERT_GT(streamer.stats().residentChunks, 0u);

    const DirectX::XMFLOAT3 farAway{ -120.0f, -24.0f, 120.0f };
    tick(farAway);
    tick(farAway);

    EXPECT_EQ(streamer.stats().residentChunks, 0u) << "the distant chunk was never evicted";
    EXPECT_FALSE(isSolidAt(rockAt.x, rockAt.y, rockAt.z))
        << "the evicted chunk still reads as solid -- the page was not actually released";
    EXPECT_EQ(svo.pagesInUse(), 0u) << "the evicted page was not returned to the pool";

    tick(rockAt);

    EXPECT_TRUE(isSolidAt(rockAt.x, rockAt.y, rockAt.z))
        << "the rock did not come back: the chunk was not re-stamped from the registry";
    EXPECT_EQ(densityAt(rockAt.x, rockAt.y, rockAt.z), densityBefore)
        << "the rock came back DIFFERENT -- the rebuild is not reproducing the original stamp";
}

TEST_F(VoxelStreamerTest, AnEvictedCsgNodeComesBackIdentical) {
    const DirectX::XMFLOAT3 sphereAt{ 40.0f, 20.0f, -60.0f };
    addCsgSphere(sphereAt,  10.0f);
    tick(sphereAt);

    ASSERT_TRUE(isSolidAt(sphereAt.x, sphereAt.y, sphereAt.z))
        << "precondition: the CSG node never reached the density pool";
    const uint8_t densityBefore = densityAt(sphereAt.x, sphereAt.y, sphereAt.z);

    tick(sphereAt);
    ASSERT_GT(streamer.stats().residentChunks, 0u)
        << "the streamer refused to materialise chunks the tree covers";

    const DirectX::XMFLOAT3 farAway{ -120.0f, -24.0f, 120.0f };
    tick(farAway);
    tick(farAway);

    ASSERT_FALSE(isSolidAt(sphereAt.x, sphereAt.y, sphereAt.z))
        << "the chunk was never actually evicted, so the rebuild is not being tested";

    tick(sphereAt);

    EXPECT_TRUE(isSolidAt(sphereAt.x, sphereAt.y, sphereAt.z))
        << "the node did not come back -- the evaluator was handed a mismatched chunk list "
           "and refused the dispatch";
    EXPECT_EQ(densityAt(sphereAt.x, sphereAt.y, sphereAt.z), densityBefore)
        << "the node came back DIFFERENT -- a program was run over another chunk's page";

    EXPECT_FALSE(isSolidAt(sphereAt.x + 40.0f, sphereAt.y, sphereAt.z))
        << "geometry appeared in a chunk no node covers";
}

TEST_F(VoxelStreamerTest, HysteresisKeepsBoundaryChunksResident) {
    const DirectX::XMFLOAT3 rockAt{ 0.0f, 0.0f, 0.0f };
    dispatch(spawnRock(rockAt,  8.0f,  44));

    tick(rockAt);
    const uint32_t resident = streamer.stats().residentChunks;
    ASSERT_GT(resident, 0u);

    tick(DirectX::XMFLOAT3{ 48.0f, 16.0f, 16.0f });

    EXPECT_EQ(streamer.stats().residentChunks, resident)
        << "a chunk inside the hysteresis band was evicted -- the camera will thrash on the boundary";

    EXPECT_LT(streamer.stats().desiredChunks, resident)
        << "the footprint is still within the load radius, so this did not test hysteresis at all";
}

TEST_F(VoxelStreamerTest, RespectsThePerTickBudget) {
    for (int i = 0; i < 8; ++i) {
        dispatch(spawnRock(DirectX::XMFLOAT3{ -60.0f + i * 16.0f, 0.0f, 0.0f },
                            10.0f,  static_cast<uint32_t>(500 + i)));
    }

    compute::svo::VoxelStreamingConfig tight = streamer.config();
    tight.maxChunkOpsPerTick = 2;
    streamer.setConfig(tight);

    tick(DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });

    EXPECT_LE(streamer.stats().loadedThisTick, 2u)
        << "the streamer served more chunks in one tick than its budget allows";
    EXPECT_GT(streamer.stats().pendingLoads, 0u)
        << "nothing was left queued, so the budget was not actually the limit here";
}

TEST_F(VoxelStreamerTest, ResetForgetsResidencyWithoutTouchingTheWorld) {
    const DirectX::XMFLOAT3 rockAt{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(rockAt,  8.0f,  55));

    tick(rockAt);
    ASSERT_GT(streamer.stats().residentChunks, 0u);

    const uint32_t pagesBefore = svo.pagesInUse();
    streamer.reset();

    EXPECT_EQ(streamer.stats().residentChunks, 0u);
    EXPECT_EQ(svo.pagesInUse(), pagesBefore) << "reset() freed pages -- it must only forget";
    EXPECT_TRUE(isSolidAt(rockAt.x, rockAt.y, rockAt.z)) << "reset() destroyed density";
}

namespace {
compute::svo::SvoWorldConfig canvasTestConfig() {
    compute::svo::SvoWorldConfig config{};
    config.worldMin = { -512.0f, -64.0f, -512.0f };
    config.worldMax = {  512.0f, 192.0f,  512.0f };
    config.gridX = 32; config.gridY = 8; config.gridZ = 32;
    return config;
}

core::VoxelHeightmapComponent quarterWorldLayer() {
    core::VoxelHeightmapComponent layer;
    layer.footprintMin = { -512.0f, -64.0f, -512.0f };
    layer.footprintMax = {    0.0f, 192.0f,    0.0f };
    return layer;
}

}

TEST(TerrainCanvasFootprint, BakeRectCoversOnlyTheAuthoredQuarter) {
    const compute::svo::BakeRect rect =
        compute::svo::collectHeightmapBakeRect(canvasTestConfig(), 1024, quarterWorldLayer());

    ASSERT_FALSE(rect.isEmpty());
    EXPECT_EQ(rect.minX, 0);
    EXPECT_EQ(rect.minZ, 0);
    EXPECT_EQ(rect.maxX, 512) << "the layer spans half the world in X, so half the canvas";
    EXPECT_EQ(rect.maxZ, 512);
    EXPECT_EQ(rect.count(), 512ull * 512ull);
}

TEST(TerrainCanvasFootprint, ASmallLayerClaimsASmallDispatch) {
    core::VoxelHeightmapComponent hill;
    hill.footprintMin = { -100.0f, -64.0f, -100.0f };
    hill.footprintMax = {  100.0f, 192.0f,  100.0f };

    const compute::svo::BakeRect rect =
        compute::svo::collectHeightmapBakeRect(canvasTestConfig(), 8192, hill);

    ASSERT_FALSE(rect.isEmpty());

    EXPECT_EQ(rect.width(),  1600u);
    EXPECT_EQ(rect.height(), 1600u);

    const uint64_t fullCanvas = 8192ull * 8192ull;
    EXPECT_LT(rect.count() * 26ull, fullCanvas)
        << "a 200 m hill must cost far less than a whole-canvas launch";
}

TEST(TerrainCanvasFootprint, BakeRectRoundsOutwardOntoPartialTexels) {
    const compute::svo::SvoWorldConfig config = canvasTestConfig();

    core::VoxelHeightmapComponent sliver;
    sliver.footprintMin = { -0.5f, -64.0f, -0.5f };
    sliver.footprintMax = {  1.5f, 192.0f,  1.5f };

    const compute::svo::BakeRect rect =
        compute::svo::collectHeightmapBakeRect(config, 1024, sliver);

    ASSERT_FALSE(rect.isEmpty());
    EXPECT_EQ(rect.minX, 511) << "the low edge was rounded in, dropping a half-covered texel";
    EXPECT_EQ(rect.maxX, 514) << "the high edge was rounded in, dropping a half-covered texel";
}

TEST(TerrainCanvasFootprint, ALayerOutsideTheWorldClaimsNoTexels) {
    core::VoxelHeightmapComponent elsewhere;
    elsewhere.footprintMin = { 2000.0f, -64.0f, 2000.0f };
    elsewhere.footprintMax = { 3000.0f, 192.0f, 3000.0f };

    const compute::svo::BakeRect rect =
        compute::svo::collectHeightmapBakeRect(canvasTestConfig(), 1024, elsewhere);

    EXPECT_TRUE(rect.isEmpty());
    EXPECT_EQ(rect.count(), 0ull);
}

TEST(TerrainCanvasFootprint, AnEmptyRectIsTheIdentityOfTheDirtyRectUnion) {
    compute::svo::BakeRect accumulated;
    ASSERT_TRUE(accumulated.isEmpty());

    compute::svo::BakeRect hill;
    hill.minX = 100; hill.minZ = 100; hill.maxX = 200; hill.maxZ = 200;

    accumulated.unionWith(compute::svo::BakeRect{});
    accumulated.unionWith(hill);
    accumulated.unionWith(compute::svo::BakeRect{});

    EXPECT_EQ(accumulated.minX, 100);
    EXPECT_EQ(accumulated.maxX, 200);

    compute::svo::BakeRect valley;
    valley.minX = 150; valley.minZ = 50; valley.maxX = 400; valley.maxZ = 120;
    accumulated.unionWith(valley);

    EXPECT_EQ(accumulated.minX, 100);
    EXPECT_EQ(accumulated.minZ,  50);
    EXPECT_EQ(accumulated.maxX, 400);
    EXPECT_EQ(accumulated.maxZ, 200);
}

TEST(TerrainCanvasFootprint, APureHeightfieldPromotesNoChunks) {
    compute::svo::ChunkBounds promotion;

    EXPECT_TRUE(promotion.isEmpty());
    EXPECT_EQ(promotion.count(), 0ull);
    EXPECT_FALSE(promotion.contains(0, 0, 0));
    EXPECT_FALSE(promotion.containsColumn(0, 0));
}

TEST(TerrainCanvasFootprint, AVolumePromotesOnlyTheChunksItOccupies) {
    const compute::svo::SvoWorldConfig config = canvasTestConfig();

    compute::svo::WorldBounds cave;
    cave.min = { 0.0f,  0.0f,  0.0f };
    cave.max = { 31.0f, 31.0f, 31.0f };

    const compute::svo::ChunkBounds promotion =
        compute::svo::collectPromotionBounds(config, cave);

    ASSERT_FALSE(promotion.isEmpty());
    EXPECT_EQ(promotion.count(), 1ull) << "a sub-chunk cave promoted more than one chunk";

    EXPECT_TRUE(promotion.containsColumn(promotion.minCx, promotion.minCz));
    EXPECT_FALSE(promotion.containsColumn(promotion.minCx + 1, promotion.minCz));
}

TEST(TerrainCanvasFootprint, AVolumeOutsideTheWorldPromotesNothing) {
    compute::svo::WorldBounds elsewhere;
    elsewhere.min = { 5000.0f, 5000.0f, 5000.0f };
    elsewhere.max = { 6000.0f, 6000.0f, 6000.0f };

    EXPECT_TRUE(compute::svo::collectPromotionBounds(canvasTestConfig(), elsewhere).isEmpty());
}

TEST(TerrainCanvasCompositing, DISABLED_LayerOrderDecidesTheResultNotEnttIteration) {
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_SubtractiveLayerCutsBelowTheAdditiveOne) {
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_SculptStrokesSurviveAProceduralRecomposite) {
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_APromotedColumnSuppressesItsFallbackTile) {
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_ChunksBorderingAPromotedColumnArePinnedToLod0) {
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}


TEST_F(PagedEditTest, PrivateVirtualTerrainWorkerMatchesEveryCascadeWithoutRenderGrants) {
    using namespace compute::svo;
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("IsolithSampler-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    VoxelDataProvider data;
    ASSERT_TRUE(data.open(path));
    ASSERT_TRUE(data.bindGrid({kGridX,kGridY,kGridZ,kWorldMinX,kWorldMinY,kWorldMinZ,1}));
    AutonomousBrushManager brush;
    ASSERT_TRUE(brush.initialize(cuda, &svo, &rocks, &data));
    const auto version = svo.getTableVersion();
    auto& store = data.terrain();
    {
        auto tx = store.begin();
        ASSERT_TRUE(tx);
        for (unsigned lod = 0; lod < SVO_MAX_LODS; ++lod) {
            TerrainPage tile{};
            tile.desc.layer = 1;
            tile.desc.key.lod = lod;
            tile.desc.bottom = kWorldMinY;
            const float h = kWorldMinY + 12.5f * (1u << lod);
            tile.desc.minimum = tile.desc.maximum = h;
            tile.bytes.resize(4096);
            for (int i = 0; i < 1024; ++i)
                std::memcpy(tile.bytes.data() + i * 4, &h, 4);
            ASSERT_TRUE(tx->put(tile));
        }
        ASSERT_TRUE(tx->commit());
    }
    auto sampler = brush.captureSampler();
    ASSERT_TRUE(sampler);
    std::vector<uint8_t> density(SVO_PAGE_BYTES);
    for (unsigned lod = 0; lod < SVO_MAX_LODS; ++lod) {
        ASSERT_TRUE(std::async(std::launch::async, [&] {
            return sampler({lod,0,0,0}, density.data());
        }).get());
        for (unsigned i = 0; i < density.size(); ++i) {
            const int expected = std::clamp(int(127.5f - 63.5f * (float(i/1024) - 12.5f)), 0, 255);
            ASSERT_NEAR(int(density[i]), expected, 1) << lod << "/" << i;
        }
    }
    EXPECT_EQ(svo.getTableVersion(), version);
    EXPECT_EQ(pager.pageManager()->residencyStats().requested, 0u);
    EXPECT_EQ(pager.terrainStats().deviceBytes, 0u);
    ASSERT_TRUE(store.undo());
    EXPECT_FALSE(sampler({}, density.data()));
    sampler = brush.captureSampler();
    brush.destroy();
    EXPECT_FALSE(sampler({}, density.data()));
    ASSERT_TRUE(data.close());
    std::error_code ec;
    fs::remove_all(path, ec);
    EXPECT_FALSE(ec);
}
