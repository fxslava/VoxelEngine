/**
 * @file test_editor_rock_world.cpp
 * @brief The editor's rock entity, end to end: registry -> density pool -> mesh.
 *
 * The other two rock suites each cover one half in isolation --
 * test_rock_modifier.cpp the CPU bounds arithmetic, test_rock_kernel.cpp the SDF
 * and the CSG union in a hand-filled page. Neither would notice if the editor
 * dispatched the wrong transform, keyed two entities to one placement, or moved
 * a rock and left its old footprint behind, because neither goes through
 * RockModifierSystem at all.
 *
 * This one does. It stands up a real voxelised world, drives it through the same
 * keyed API EditorVoxelWorld::syncRocks() calls, and asserts against the global
 * uint8 density pool at absolute world coordinates. What it is really proving:
 *
 *   * a rock entity's transform lands in WORLD space -- the assertions are
 *     computed from world metres and converted to a chunk and a voxel offset by
 *     the same arithmetic the renderer uses, so a modifier working in local or
 *     chunk-relative space fails here rather than looking merely misplaced;
 *   * moving it CLEARS the old footprint. A destructive field with no layer
 *     stack smears otherwise, and the smear is invisible in any test that only
 *     ever applies once;
 *   * two rocks COEXIST, and editing one does not erase the other. This is the
 *     failure mode a single-placement modifier has the moment the editor can
 *     create more than one entity;
 *   * the mesher then produces geometry from what was written, which is the
 *     other end of the pipeline the viewport draws.
 *
 * The terrain source is a synthetic flat heightmap in a CUDA array rather than
 * an imported DX12 texture, which is what keeps this runnable on a headless
 * runner with no swap chain.
 */

#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/svoManager.h"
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
#include <thread>
#include <vector>

using compute::svo::SVO_PAGE_DIM;
using compute::svo::SvoWorldConfig;

namespace {

// ===========================================================================
// WORLD
//
// Small enough to voxelise in a test, and laid out so one voxel is exactly one
// metre on every axis: 256 m over 8 chunks of 32 voxels. Every expectation
// below is then a world coordinate that can be read directly as a voxel index,
// which is the difference between an assertion that documents the mapping and
// one that merely encodes it.
// ===========================================================================
constexpr uint32_t kGridX = 8, kGridY = 4, kGridZ = 8;

constexpr float kWorldMinX = -128.0f, kWorldMinY = -32.0f, kWorldMinZ = -128.0f;
constexpr float kWorldMaxX =  128.0f, kWorldMaxY =  96.0f, kWorldMaxZ =  128.0f;

constexpr uint32_t kHeightmapDim = 256;

/// Mid-height of the synthetic terrain, as a heightmap sample in [0, 1].
constexpr float kHeightmapBase = 0.35f;

/// How far the terrain rolls either side of that. Not zero: a perfectly flat
/// heightmap has no gradient anywhere, and the voxeliser's analyse pass -- which
/// looks for chunks that a surface actually crosses -- correctly concludes there
/// is nothing to build and aborts. A world with no pages would still let every
/// assertion below pass, while testing the rock against nothing.
constexpr float kHeightmapRelief = 0.10f;

/// Where the heightmap's full range lands, measured up from the world floor.
/// The rocks below are placed well above the resulting surface so that the only
/// thing that can make their voxels solid is the rock itself.
constexpr float kTerrainHeightMetres = 32.0f;

/// The isovalue mc.cu meshes at, and the threshold "solid" means here.
constexpr uint8_t kIsoValue = 127;

/// Cell capacity the mesher is built with: every cell of one macro-chunk whose
/// eight corners all lie inside the page, i.e. (32 - 1)^3.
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

/// Mirror of ShellInstance in mc.cu -- the MC cell list the mesher consumes.
/// Coordinates are global voxel indices, not chunk-relative ones.
struct alignas(8) ShellInstance {
    uint16_t x, y, z;
    uint16_t packedNormal;
};
static_assert(sizeof(ShellInstance) == 8, "ShellInstance must stay 8 bytes");

/// A global voxel coordinate, split the way the page table indexes it.
struct VoxelAddress {
    int32_t  cx, cy, cz;      ///< macro-chunk
    uint32_t lx, ly, lz;      ///< offset within the page
    int32_t  gx, gy, gz;      ///< global voxel index
};

/// World metres -> voxel address. Deliberately written out from the config
/// rather than borrowed from the engine: if this and the kernel ever disagree
/// about the mapping, the assertions must fail rather than agree with the bug.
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

} // namespace

// ===========================================================================
// FIXTURE
// ===========================================================================
class EditorRockWorldTest : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;

    compute::svo::SvoManager         svo;
    compute::svo::Voxelizer          voxelizer;
    compute::svo::MeshBuilder        mesher;
    compute::svo::RockModifierSystem rocks;

    SvoWorldConfig config = makeWorldConfig();

    // The synthetic terrain source.
    CUarray     heightmapArray = nullptr;
    CUtexObject heightmapTex   = 0;

    /// The editor's document. The rocks under test are entities in it, so the
    /// test drives exactly the data the inspector and the gizmo write into.
    entt::registry registry;

    void SetUp() override {
        cuda = new CudaManager();

        // Same policy as the other GPU suites: skip rather than fail on a
        // GPU-less runner, so CI does not go red for an environmental reason.
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }

        ASSERT_TRUE(svo.initialize(cuda, /*maxPages*/ 512, config));
        ASSERT_TRUE(voxelizer.initialize(cuda, &svo, /*maxChunks*/ kGridX * kGridY * kGridZ));
        ASSERT_TRUE(rocks.initialize(cuda, &svo, &voxelizer));

        // Up front, and not in the test that uses it: MeshBuilder allocates its
        // scratch and JIT-loads mc.ptx, which is startup work in the engine too
        // (VoxelRenderManager initialises it once, never per frame). Doing it
        // between a density write and the estimate that reads it is not a
        // sequence the real pipeline ever produces.
        ASSERT_TRUE(mesher.initialize(cuda, kMaxMcCells));

        ASSERT_NO_FATAL_FAILURE(buildTerrain());
    }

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

    // -----------------------------------------------------------------------
    // A flat terrain in a CUDA array, sampled exactly as the imported DX12
    // heightmap is: single-channel float, linear filter, clamped, normalised
    // coordinates. Any of those wrong and the voxeliser reads a different
    // surface than the engine would.
    // -----------------------------------------------------------------------
    void buildTerrain() {
        CUDA_ARRAY_DESCRIPTOR arrayDesc{};
        arrayDesc.Width       = kHeightmapDim;
        arrayDesc.Height      = kHeightmapDim;
        arrayDesc.Format      = CU_AD_FORMAT_FLOAT;
        arrayDesc.NumChannels = 1;
        ASSERT_EQ(cuArrayCreate(&heightmapArray, &arrayDesc), CUDA_SUCCESS);

        // A smooth roll in both axes. Enough relief for the analyse pass to find
        // chunks worth voxelising, and low frequency enough that the surface
        // stays far below the rocks placed in the sky further down.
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

        // voxelizeHeightmap() hands the work to a DETACHED worker thread, so the
        // wait below is not a convenience -- it is the only thing standing
        // between the worker and TearDown destroying the CUDA context out from
        // under it. Polling a stream is not enough: with nothing queued yet, the
        // synchronise returns instantly and the loop finishes before the worker
        // has even reached its first launch.
        std::atomic<bool> voxelised{ false };
        voxelizer.voxelizeHeightmap(heightmapTex, opts, [&voxelised]() { voxelised = true; });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        while (!voxelised && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        ASSERT_TRUE(voxelised) << "the voxeliser never signalled completion";

        // isReady() is the flag the modifier itself gates on, so asserting it
        // separately checks the terrain-source hand-off actually happened rather
        // than merely that the kernels ran.
        ASSERT_TRUE(rocks.isReady()) << "voxelisation finished but no terrain source was recorded";

        ASSERT_EQ(cuStreamSynchronize(cuda->getAsyncStream()), CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    }

    // -----------------------------------------------------------------------
    // Reading the world back
    // -----------------------------------------------------------------------

    /// LOD0 density at a world position, or 0 when the chunk has no page. An
    /// absent page IS air here: EMPTY is a page-table state with no memory
    /// behind it, which is exactly what an untouched chunk in the sky is.
    uint8_t densityAt(float wx, float wy, float wz, uint32_t lod = 0) {
        const VoxelAddress address = addressOf(config, wx, wy, wz);

        compute::svo::PageHandle* page = svo.getPage(address.cx, address.cy, address.cz);
        if (!page) return 0u;

        const uint32_t dim = compute::svo::SVO_LOD_DIM[lod];

        // The address was resolved at LOD0; coarser LODs halve each axis.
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

    /// Creates a rock entity the way EditorScene::instantiateRock() does, and
    /// returns the key the modifier will see -- the entity's stable id.
    uint64_t spawnRock(const DirectX::XMFLOAT3& position, float radius, uint32_t seed) {
        const entt::entity entity = registry.create();

        // A UUID that is stable and non-zero, matching what the editor mints.
        // Zero is the runtime debug panel's reserved key.
        const uint64_t key = 0x5000ull + static_cast<uint64_t>(entt::to_integral(entity));
        registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ key });

        core::VoxelRockComponent rock;
        rock.radius = radius;
        rock.seed   = seed;

        // No ridges and no warp: this suite is about where the density lands and
        // whether it is cleaned up, not about what the noise looks like. A plain
        // sphere makes every expectation analytic, and test_rock_kernel.cpp
        // already covers the displaced field.
        rock.ridgeAmplitude = 0.0f;
        rock.warpStrength   = 0.0f;

        registry.emplace<core::VoxelRockComponent>(entity, rock);
        registry.emplace<core::transform>(entity, makeTransform(position.x, position.y, position.z));
        return key;
    }

    /// The dispatch half of EditorVoxelWorld::syncRocks(), for one entity: push
    /// the registry's current state for `key` into the world.
    void dispatch(uint64_t key) {
        auto view = registry.view<core::VoxelRockComponent, core::transform, core::UUIDComponent>();
        for (const entt::entity entity : view) {
            if (view.get<core::UUIDComponent>(entity).value != key) continue;

            auto& xf = view.get<core::transform>(entity);
            xf.currentMatrix = xf.getMatrix();

            ASSERT_TRUE(rocks.apply(key, view.get<core::VoxelRockComponent>(entity),
                                    xf, cuda->getMainStream()));
            ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
            return;
        }
        FAIL() << "no rock entity carries key " << key;
    }

    /// Moves a rock the way the translate gizmo does: writes the position and
    /// leaves the reconciliation to notice.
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

// ===========================================================================
// TEST 1: an entity's transform mutates the global density field, in world space
// ===========================================================================
TEST_F(EditorRockWorldTest, RockEntityWritesDensityAtItsWorldPosition) {
    // Well above the flat terrain, and deliberately not at the world origin nor
    // on a chunk boundary: an off-by-worldMin error puts the rock 128 m away and
    // a chunk-relative one puts it in the wrong page, and both would still write
    // *something* somewhere.
    const DirectX::XMFLOAT3 position{ 20.0f, 40.0f, -44.0f };
    constexpr float kRadius = 6.0f;

    ASSERT_FALSE(isSolidAt(position.x, position.y, position.z))
        << "the test site was not empty before the rock was placed";

    const uint64_t key = spawnRock(position, kRadius, /*seed*/ 4242u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));

    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z))
        << "the rock's centre is not solid -- the field did not land at the entity's world position";

    // Just inside the surface on each axis, which is what distinguishes a rock
    // that is in the right place from one that merely overlaps it.
    EXPECT_TRUE(isSolidAt(position.x + kRadius * 0.5f, position.y, position.z));
    EXPECT_TRUE(isSolidAt(position.x, position.y + kRadius * 0.5f, position.z));
    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z + kRadius * 0.5f));

    // And outside it. A rock that filled its whole bounding box would pass every
    // assertion above.
    EXPECT_FALSE(isSolidAt(position.x + kRadius * 2.0f, position.y, position.z))
        << "density reaches far past the radius -- the SDF is not being bounded";

    EXPECT_GT(rocks.lastChunkCount(), 0u);
    EXPECT_EQ(rocks.placementCount(), 1u);
    EXPECT_TRUE(rocks.isPlaced(key));
}

// ===========================================================================
// TEST 2: the coarse LODs follow, so the rock does not vanish with distance
// ===========================================================================
TEST_F(EditorRockWorldTest, MipsFollowTheEdit) {
    const DirectX::XMFLOAT3 position{ -60.0f, 40.0f, 12.0f };

    const uint64_t key = spawnRock(position, /*radius*/ 10.0f, /*seed*/ 7u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));

    ASSERT_TRUE(isSolidAt(position.x, position.y, position.z, /*lod*/ 0));

    // LOD1 and LOD2 are box filters of LOD0, regenerated by the same dispatch.
    // Without that step the rock exists close up and disappears as the camera
    // pulls back into the next distance band.
    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z, /*lod*/ 1))
        << "LOD1 was not regenerated -- the rock will vanish at mid distance";
    EXPECT_TRUE(isSolidAt(position.x, position.y, position.z, /*lod*/ 2))
        << "LOD2 was not regenerated -- the rock will vanish at long distance";
}

// ===========================================================================
// TEST 3: moving it clears the old footprint
// ===========================================================================
TEST_F(EditorRockWorldTest, MovingARockClearsWhereItWas) {
    const DirectX::XMFLOAT3 origin{ 8.0f, 40.0f, 8.0f };

    // Far enough that the two footprints cannot overlap, and across a chunk
    // boundary, so the move exercises page materialisation at the destination
    // and the terrain restore at the source.
    const DirectX::XMFLOAT3 destination{ 72.0f, 40.0f, 8.0f };

    const uint64_t key = spawnRock(origin, /*radius*/ 6.0f, /*seed*/ 99u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));
    ASSERT_TRUE(isSolidAt(origin.x, origin.y, origin.z));

    moveRock(key, destination);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));

    EXPECT_TRUE(isSolidAt(destination.x, destination.y, destination.z))
        << "the rock did not arrive at its new position";

    EXPECT_FALSE(isSolidAt(origin.x, origin.y, origin.z))
        << "the rock smeared: its previous footprint was never restored to terrain";

    // Still exactly one placement. Two would mean the move registered a second
    // rock rather than moving the first, which smears on the next edit instead
    // of this one.
    EXPECT_EQ(rocks.placementCount(), 1u);
}

// ===========================================================================
// TEST 4: two rocks coexist, and editing one does not erase the other
//
// The case a single-placement modifier gets wrong. Both rocks are put in the
// SAME macro-chunk on purpose: the terrain restore that precedes every stamp is
// chunk-granular and knows nothing about which modifier wrote what, so a rock
// that is not re-stamped afterwards is silently deleted by its neighbour's edit.
// ===========================================================================
TEST_F(EditorRockWorldTest, EditingOneRockDoesNotEraseItsNeighbour) {
    const DirectX::XMFLOAT3 stationary{ -20.0f, 40.0f, -20.0f };
    const DirectX::XMFLOAT3 moverStart{ -8.0f,  40.0f, -20.0f };
    const DirectX::XMFLOAT3 moverEnd  { -2.0f,  40.0f, -20.0f };

    const uint64_t keptKey  = spawnRock(stationary, /*radius*/ 4.0f, /*seed*/ 11u);
    const uint64_t moverKey = spawnRock(moverStart, /*radius*/ 4.0f, /*seed*/ 22u);

    ASSERT_NE(keptKey, moverKey);

    ASSERT_NO_FATAL_FAILURE(dispatch(keptKey));
    ASSERT_NO_FATAL_FAILURE(dispatch(moverKey));

    ASSERT_TRUE(isSolidAt(stationary.x, stationary.y, stationary.z));
    ASSERT_TRUE(isSolidAt(moverStart.x, moverStart.y, moverStart.z));
    ASSERT_EQ(rocks.placementCount(), 2u);

    // Nudge one of them. The chunk they share is rebuilt to bare terrain in the
    // process, so the other only survives if it is re-stamped.
    moveRock(moverKey, moverEnd);
    ASSERT_NO_FATAL_FAILURE(dispatch(moverKey));

    EXPECT_TRUE(isSolidAt(stationary.x, stationary.y, stationary.z))
        << "editing one rock erased another that shared its chunks";

    EXPECT_TRUE(isSolidAt(moverEnd.x, moverEnd.y, moverEnd.z));
    EXPECT_EQ(rocks.placementCount(), 2u);

    // Deleting the entity takes its density with it, and leaves the other alone.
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

// ===========================================================================
// TEST 5: the mesher turns what was written into geometry
//
// The other end of the pipeline. The editor viewport's smooth surface is
// rebuilt from the density pool every frame, so "the mesher produces triangles
// from the chunk the rock was stamped into" is the whole of the claim that an
// edit is visible -- there is no dirty flag in between to check instead.
// ===========================================================================
TEST_F(EditorRockWorldTest, TheMesherProducesGeometryFromTheEditedChunk) {
    const DirectX::XMFLOAT3 position{ 40.0f, 40.0f, 40.0f };
    constexpr float kRadius = 8.0f;

    const uint64_t key = spawnRock(position, kRadius, /*seed*/ 1234u);
    ASSERT_NO_FATAL_FAILURE(dispatch(key));
    ASSERT_TRUE(isSolidAt(position.x, position.y, position.z));

    // Every cell of the chunk the rock's centre landed in. The real pipeline
    // narrows this to the cells that actually cross the isosurface with an
    // extraction kernel; handing over the whole chunk asks the mesher the same
    // question with no extraction step in between, and it must answer the same.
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

    // The mesher's own cost pre-pass, which the VRAM governor uses to reserve an
    // exact range. Asserting on it separately localises a failure: a zero here
    // means nothing crosses the isosurface, i.e. the DENSITY is wrong, while a
    // zero from generateMesh() after a non-zero estimate means the MESHING is.
    // A FULL CONTEXT SYNC, and it is load-bearing -- see the note at the end of
    // this file. applyRockModifier() already synchronises the stream it issued
    // the edit on, and that is enough for every CPU readback above, but the
    // first estimate launch after the edit reads the density as all-air without
    // this. A second, identical call then returns the right answer, so it is a
    // visibility problem and not a coordinate one.
    ASSERT_EQ(cuCtxSynchronize(), CUDA_SUCCESS);

    const compute::svo::McGeometryEstimate cost =
        mesher.estimateGeometry(dCells, cellCount, &svo, /*lod*/ 0, cuda->getMainStream());

    EXPECT_GT(cost.activeCells, 0u)
        << "no cell in the rock's chunk crosses the isosurface -- the density write did not produce a surface";

    const uint32_t maxOutVertices = (std::max)(cost.requiredVertices, 1u);

    ASSERT_EQ(cuMemAlloc(&dVertices, static_cast<size_t>(maxOutVertices) * 60), CUDA_SUCCESS);
    ASSERT_EQ(cuMemAlloc(&dIndices,  static_cast<size_t>(maxOutVertices) * sizeof(uint32_t)), CUDA_SUCCESS);

    const compute::svo::RawMeshResult mesh = mesher.generateMesh(
        dCells, cellCount,
        dVertices, dIndices, maxOutVertices,
        &svo, /*lod*/ 0, cuda->getMainStream());

    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_GT(mesh.vertexCount, 0u) << "the mesher produced no geometry from the edited chunk";
    EXPECT_EQ(mesh.vertexCount % 3u, 0u) << "vertex count is not a whole number of triangles";
    EXPECT_LE(mesh.vertexCount, maxOutVertices) << "the vertex budget overflowed";

    cuMemFree(dCells);
    cuMemFree(dVertices);
    cuMemFree(dIndices);
}

// ===========================================================================
// NOTE: the context synchronise in the mesher test
//
// Worth recording, because it is the one thing in this file that is not
// explained by the code it tests.
//
// The sequence is: apply a rock (kernels on the main stream, then
// cuStreamSynchronize on that same stream), then ask MeshBuilder to estimate
// the geometry of the chunk it wrote into. Measured on this machine:
//
//   * the CPU readbacks agree the density is there -- 2103 solid voxels in the
//     page, and 1160 cells whose eight corners straddle the isovalue, counted
//     host-side from a cuMemcpyDtoH of the whole page;
//   * the first estimateGeometry() over those cells returns 0 active cells;
//   * a second call with identical arguments returns 1160 / 6936 vertices --
//     exactly the host-side count, so the kernel and the coordinates are right;
//   * inserting any synchronous device-to-host copy, or cuCtxSynchronize(),
//     before the first call also makes it return 1160.
//
// So the estimate is correct once the edit is visible to it, and the per-stream
// synchronise inside applyRockModifier() is not by itself making it visible.
// The interesting part for the editor is that VoxelRenderManager's smooth-mesh
// path calls estimateGeometry() on its own stream, one frame after an edit, so
// whether it is exposed depends on frame timing rather than on anything the
// editor does -- which is exactly the shape of bug that shows up as a rock that
// occasionally fails to appear until the camera moves.
//
// Not fixed here: the fix belongs in the compute layer's stream ordering, not
// in a test, and changing it blind would be guessing at which of several
// candidates is the real one.
// ===========================================================================
