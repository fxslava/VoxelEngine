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
#include "compute/svo/bitstreamArena.h"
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

        if (wantsTerrain()) {
            ASSERT_NO_FATAL_FAILURE(buildTerrain());
        }
    }

    /// Whether SetUp() voxelises the synthetic heightmap. False in
    /// EmptyVoxelWorldTest below, which is the whole point of that suite: an
    /// empty world is a supported and now DEFAULT state, and every write path
    /// has to work in it.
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

    // -----------------------------------------------------------------------
    // THE AST HALF. Hoisted here from VoxelStreamerTest so the paged suites can
    // author a CSG layer without a second copy of it -- the two differ only in
    // what they then do to the density, and a divergent copy of the node/layer
    // pairing is exactly the sort of thing that would make one suite's "the tree
    // is empty" mean something different from the other's.
    // -----------------------------------------------------------------------

    /// The last pair addCsgSphere() created, so a test can DELETE them -- which
    /// is what "Voxelize Procedural Layer" does when the migration finishes.
    entt::entity csgNode  = entt::null;
    entt::entity csgLayer = entt::null;

    /// A CSG sphere wrapped in a procedural layer -- an AST node, not a
    /// placement -- and the tree rebuild plus dispatch that puts it in the
    /// world. The two paths are genuinely different: a placement is stamped by
    /// its own kernel launch, a node is COMPILED per chunk and evaluated by the
    /// interpreter, and only the second one reads the chunk list this suite is
    /// really about.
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

    /// Destroys the pair addCsgSphere() made and pushes the emptied registry
    /// through the tree -- which is EditorApp's completion callback for the
    /// voxelize job, minus the undo record. The tree's own removal pass then
    /// pushes the layer's last influence box as a dirty rect, which is the
    /// input applyCsgEdits() acts on.
    void destroyCsgSphere() {
        if (registry.valid(csgNode))  registry.destroy(csgNode);
        if (registry.valid(csgLayer)) registry.destroy(csgLayer);
        csgNode = csgLayer = entt::null;
        refreshTree();
    }

    /// The context the editor derives from the scene's settings, spelled out
    /// against this fixture's world instead: the band has to be the one the
    /// density stage quantises with, or every bound in the tree is a systematic
    /// under- or over-estimate.
    void refreshTree() {
        compute::svo::CsgTreeContext context;
        context.bandMetres = compute::svo::kDensityBandVoxels * config.getVoxelSizeX();
        rocks.setCsgTree(registry, context);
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

// ===========================================================================
// THE EMPTY WORLD
//
// Same fixture, same helpers, no terrain -- which until recently was not a
// testable state because it was not a working one. Every write path in
// RockModifierSystem was gated on a voxelised heightmap, on the reasoning that
// a destructive field with no layer stack needs something to restore a chunk
// TO. The conclusion was right and the premise too narrow: the thing to restore
// to can be air, and now is (see RockModifierSystem::restoreBaseField).
//
// Why this suite matters more than its size suggests: the editor now boots into
// exactly this state. A regression here is not an edge case, it is every new
// scene -- and the symptom is not a crash but silence, because the old gate
// refused edits by returning false and dispatching nothing.
// ===========================================================================
class EmptyVoxelWorldTest : public EditorRockWorldTest {
protected:
    bool wantsTerrain() const override { return false; }
};

// ---------------------------------------------------------------------------
// The world really is empty, and the modifier is willing to work in it anyway.
// ---------------------------------------------------------------------------
TEST_F(EmptyVoxelWorldTest, StartsEmptyButAcceptsEdits) {
    EXPECT_FALSE(voxelizer.getTerrainSource().valid)
        << "no heightmap was voxelised, so no terrain source should have been recorded";
    EXPECT_EQ(svo.pageCount(), 0u) << "an empty world must not have allocated any page";

    // The old gate was isReady() == "a terrain source exists", so this one line
    // is the whole change.
    EXPECT_TRUE(rocks.isReady())
        << "an empty world must accept edits -- restoring to air is a valid base field";

    // Sampled well away from the origin, so a mapping error cannot make this
    // pass by reading an unallocated corner.
    EXPECT_FALSE(isSolidAt(40.0f, 20.0f, -60.0f));
}

// ---------------------------------------------------------------------------
// An edit lands in mid-air, with nothing underneath it.
// ---------------------------------------------------------------------------
TEST_F(EmptyVoxelWorldTest, RockWritesDensityWithNoTerrainBeneathIt) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    const uint64_t key = spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 4242);
    dispatch(key);

    EXPECT_TRUE(isSolidAt(centre.x, centre.y, centre.z))
        << "the rock's centre is not solid: the edit was refused, or written elsewhere";

    // Outside the radius, inside the same chunk. This is what distinguishes "the
    // rock was stamped" from "the chunk was filled": a materialised page starts
    // zeroed, and a restore that filled rather than cleared would pass the
    // assertion above and fail this one.
    EXPECT_FALSE(isSolidAt(centre.x + 20.0f, centre.y, centre.z))
        << "density outside the rock's radius: the chunk was filled, not stamped";

    EXPECT_GT(svo.pageCount(), 0u) << "the edit materialised no page";
}

// ===========================================================================
// THE EDIT PATH, THROUGH THE PAGER
//
// Migration step 3. With a pager attached, materialise() stops calling
// allocPage() and routes through the arena instead -- and the density it writes
// has to be ANNOUNCED, or the arena believes those slots still match their
// stored bitstreams, evicts one without encoding, and the stroke is gone. With
// the bitstream as the save format that is lost work, not a stale cache.
// ===========================================================================
class PagedEditTest : public EmptyVoxelWorldTest {
protected:
    compute::svo::DensityPager pager;

    void SetUp() override {
        EmptyVoxelWorldTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        // Small on purpose: a handful of slots against a grid that dwarfs them
        // is what forces the eviction path the assertions below care about.
        compute::svo::DensityArenaConfig cfg;
        cfg.slotCount = 8;
        cfg.encodeDebounceTicks = 1000;   // nothing encodes on its own
        ASSERT_TRUE(pager.initialize(cuda, &svo, cfg));

        rocks.setDensityPager(&pager);
    }

    void TearDown() override {
        rocks.setDensityPager(nullptr);
        pager.destroy();
        EmptyVoxelWorldTest::TearDown();
    }

    // ======================================================================
    // READ THROUGH THE PAGE TABLE, NOT THE PAGE MAP.
    //
    // SvoManager keeps two parallel structures, and the pager maintains only
    // one of them. allocPage() inserts into the page MAP that getPage() looks
    // up; the pager reserves its pages once at startup and thereafter only
    // re-points the page TABLE, so getPage() answers null for every chunk the
    // arena is holding.
    //
    // The base fixture's densityAt() goes through getPage(), which means it
    // reads air for a paged world no matter what the density actually is --
    // this cost an hour of blaming the write path for a broken read. Anything
    // else that resolves residency through getPage() has the same blind spot.
    // ======================================================================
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

    // ======================================================================
    // READ A CHUNK THAT MAY HAVE BEEN EVICTED SINCE IT WAS WRITTEN.
    //
    // pagedDensityAt() above reads the page table and answers 0 for anything
    // not resident, which is the correct reading of "what would a kernel see
    // right now" and the WRONG question to ask about an edit larger than the
    // arena: most of that edit is, by construction, not resident when it
    // finishes. Asking for residency first is what turns "is it in a slot" into
    // "does the world still contain it", which is the claim under test.
    //
    // Forced, because a test is entitled to the stall, and because
    // NonBlocking would answer ArenaFull and be indistinguishable from a chunk
    // that was genuinely lost.
    // ======================================================================
    uint8_t densityViaPager(float wx, float wy, float wz) {
        const VoxelAddress address = addressOf(config, wx, wy, wz);

        uint32_t pageIndex = UINT32_MAX;
        const compute::svo::ResidencyStatus st = pager.makeResident(
            address.cx, address.cy, address.cz, pageIndex, cuda->getMainStream(),
            compute::svo::DensityPager::ResidencyMode::Forced);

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

    /// Points inside a sphere that are spread over as many chunks as possible:
    /// the centre, and six points at 3/4 of the radius along each axis. With
    /// kRadius well over a chunk, no two of them share a macro-chunk, so an
    /// edit that reached only part of its footprint fails on a named axis
    /// rather than on "something was missing".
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

// ===========================================================================
// THE EDIT THAT DOES NOT FIT, AND MUST NOT BE TRIMMED TO FIT
//
// Until shift 15 a single edit whose footprint exceeded slotCount had its
// surplus chunks DROPPED with a LOG_ERROR -- the user drew a shape and part of
// it was simply not in the world afterwards. Forced residency could not fix it,
// because the chunks it would have evicted were the ones this edit had already
// pinned.
//
// The fix is to pin one PASS at a time, so the chunks written by pass N become
// evictable before pass N+1 asks for slots. This asserts the consequence rather
// than the mechanism: an edit eight times the size of the arena is complete on
// every axis.
//
// ⚠️ THE PRECONDITION IS PART OF THE TEST. Without the ASSERT_GT below, a change
// that shrank the footprint -- a different radius, a coarser overlap test, a
// larger default arena -- would leave this passing while testing nothing at all.
// ===========================================================================
TEST_F(PagedEditTest, AnEditLargerThanTheArenaIsAppliedInFull) {
    // Radius 48 against 32 m chunks: four chunks across on every axis, so 64
    // chunks against the fixture's 8 slots.
    const DirectX::XMFLOAT3 centre{ 0.0f, 32.0f, 0.0f };
    constexpr float kRadius = 48.0f;

    dispatch(spawnRock(centre, kRadius, /*seed*/ 8123));

    ASSERT_GT(rocks.lastChunkCount(), pager.arena().config().slotCount)
        << "this edit fits in the arena, so it does not test what it says it does";

    for (const DirectX::XMFLOAT3& p : probesAcross(centre, kRadius)) {
        EXPECT_TRUE(solidViaPager(p.x, p.y, p.z))
            << "no density at (" << p.x << ", " << p.y << ", " << p.z << "): this part of the "
               "edit was dropped because the arena was full when its chunk came up";
    }

    // ...and it is a stamp, not a fill. An implementation that gave up and
    // filled every chunk it touched would pass every assertion above.
    EXPECT_FALSE(solidViaPager(centre.x + kRadius * 2.0f, centre.y, centre.z))
        << "density far outside the radius: the chunks were filled, not stamped";
}

// ---------------------------------------------------------------------------
// The same edit, and the reason it is not merely a slower way to lose data:
// every chunk the passes displaced had to go SOMEWHERE. With no regenerator
// installed every write counts as user data, so the only lawful way to free a
// slot mid-edit is to encode it -- and the store is where those bytes are.
// ---------------------------------------------------------------------------
TEST_F(PagedEditTest, AnOversizedEditEncodesWhatItDisplaces) {
    ASSERT_EQ(pager.store()->totalBytes(), 0u) << "precondition: nothing has been encoded yet";
    ASSERT_FALSE(pager.allowsDiscard())
        << "this fixture installs no regenerator, so nothing may be discarded";

    dispatch(spawnRock({ 0.0f, 32.0f, 0.0f }, /*radius*/ 48.0f, /*seed*/ 8124));

    ASSERT_GT(rocks.lastChunkCount(), pager.arena().config().slotCount);

    EXPECT_GT(pager.stats().encodes, 0u)
        << "the edit overflowed the arena and yet nothing was encoded -- the displaced "
           "chunks were thrown away, and with no regenerator there is nothing to rebuild them";
    EXPECT_EQ(pager.stats().discards, 0u)
        << "density was discarded without a regenerator to put it back";
    EXPECT_GT(pager.store()->totalBytes(), 0u);
}

// The headline claim: an edit made through the pager leaves the arena knowing
// its density is unencoded, so the slot cannot be quietly reused.
TEST_F(PagedEditTest, AnEditMarksItsChunksDirtyInTheArena) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 99));

    std::vector<uint32_t> resident;
    pager.arena().collectResident(resident);
    ASSERT_FALSE(resident.empty()) << "the edit made nothing resident: it did not go through the pager";

    uint32_t dirty = 0;
    for (const uint32_t macroIdx : resident) {
        if (pager.arena().isDirty(macroIdx)) ++dirty;
    }
    EXPECT_GT(dirty, 0u)
        << "the edit wrote density but no slot is dirty -- markWritten() never fired, "
           "so the next eviction discards this stroke instead of encoding it";
}

// ...and no pin outlives the edit. A leaked pin strands its slot for the rest
// of the session, and the symptom is edits that stop working some minutes
// later, nowhere near the cause.
TEST_F(PagedEditTest, AnEditLeavesNoPinsBehind) {
    dispatch(spawnRock({ 40.0f, 20.0f, -60.0f }, 8.0f, 1234));

    std::vector<uint32_t> resident;
    pager.arena().collectResident(resident);
    ASSERT_FALSE(resident.empty());

    for (const uint32_t macroIdx : resident) {
        EXPECT_EQ(pager.arena().pinCount(macroIdx), 0u)
            << "macro " << macroIdx << " is still pinned after the edit returned";
    }
}

// The pool is now sized for the ARENA, not the world -- which is the whole
// point of the exercise. An edit must work against a page pool far smaller
// than the grid, because that is the configuration this unlocks.
TEST_F(PagedEditTest, EditsWorkWithAPoolSmallerThanTheWorld) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 5150));

    EXPECT_TRUE(pagedSolidAt(centre.x, centre.y, centre.z))
        << "the rock's centre is not solid: the paged edit was refused or written elsewhere";
    EXPECT_FALSE(pagedSolidAt(centre.x + 20.0f, centre.y, centre.z))
        << "density outside the radius: the chunk was filled, not stamped";
}

// ===========================================================================
// THE REGENERATOR, FOR REAL
//
// DensityPager's regenerator seam has been exercised against a fake since it
// was added: a lambda that writes a recognisable pattern proves the pager calls
// it and honours the result, and proves nothing about whether the ENGINE can
// actually rebuild a chunk. This fixture installs the real one --
// RockModifierSystem::regenerateChunk -- and asserts the claim the whole source
// tagging rests on:
//
//     a procedural chunk thrown away on eviction comes back BYTE-IDENTICAL.
//
// Anything less and "procedural density is not user data" is false, because the
// world would quietly differ either side of a camera move.
// ===========================================================================
class RegeneratedEditTest : public PagedEditTest {
protected:
    void SetUp() override {
        PagedEditTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        // Installing this is also what turns discarding ON -- allowsDiscard() is
        // defined as "a regenerator is installed", deliberately, so the two
        // cannot disagree.
        pager.setRegenerator([this](int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t pageIndex, CUstream stream) {
            return rocks.regenerateChunk(cx, cy, cz, pageIndex, stream);
        });
        ASSERT_TRUE(pager.allowsDiscard());
    }

    /// A whole LOD0 page, read back. The comparison has to be the page and not a
    /// handful of probe points: a regenerator that rebuilt the rock at a
    /// slightly different position, or that filled the chunk instead of stamping
    /// it, passes every point test taken near the centre.
    std::vector<uint8_t> pageOf(int32_t cx, int32_t cy, int32_t cz) {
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

    /// The chunk a world position falls in.
    void chunkOf(float wx, float wy, float wz, int32_t& cx, int32_t& cy, int32_t& cz) {
        const VoxelAddress address = addressOf(config, wx, wy, wz);
        cx = address.cx;
        cy = address.cy;
        cz = address.cz;
    }

    /// Pushes everything else out of the arena by making unrelated chunks
    /// resident, and MARKING EACH ONE WRITTEN.
    ///
    /// ⚠️ THE markWritten IS THE WHOLE TRICK, and leaving it out is what made
    /// the first version of this helper evict nothing at all.
    /// findEvictionVictim() is two passes: it takes a CLEAN slot before it
    /// discards a dirty procedural one, because a clean slot costs a decode of a
    /// bitstream that exists and a discard costs a CSG re-evaluation. So a run of
    /// bare acquires simply recycles its own clean slots round and round, and
    /// the edit's dirty chunks sit next to them untouched -- the policy working
    /// exactly as designed, and a test that quietly proved nothing.
    ///
    /// Dirtying them is also the honest simulation: the pressure a real session
    /// puts on the arena comes from other chunks being EVALUATED, not from empty
    /// ones being touched.
    void evict(int32_t keepX, int32_t keepY, int32_t keepZ) {
        uint32_t page = UINT32_MAX;
        int32_t issued = 0;

        for (int32_t i = 0; i < 32 && issued < 16; ++i) {
            const int32_t cx = i % kGridX;
            const int32_t cz = (i * 3 + 1) % kGridZ;
            const int32_t cy = (i * 5 + 2) % kGridY;
            if (cx == keepX && cy == keepY && cz == keepZ) continue;

            if (pager.makeResident(cx, cy, cz, page, cuda->getMainStream()) !=
                compute::svo::ResidencyStatus::ArenaFull) {
                pager.markWritten(cx, cy, cz, compute::svo::WriteSource::Procedural);
            }
            ++issued;
        }
        EXPECT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);
    }
};

// The headline. Discard, re-acquire, compare the page.
TEST_F(RegeneratedEditTest, ADiscardedChunkIsRebuiltByteForByte) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 2024));

    int32_t cx = 0, cy = 0, cz = 0;
    chunkOf(centre.x, centre.y, centre.z, cx, cy, cz);

    const std::vector<uint8_t> before = pageOf(cx, cy, cz);
    ASSERT_FALSE(before.empty()) << "the edit did not make the chunk resident";
    ASSERT_NE(std::count_if(before.begin(), before.end(), [](uint8_t d) { return d > 0; }),
              0)
        << "the reference page is empty -- this would pass against a regenerator that "
           "wrote nothing at all";

    const uint64_t discardsBefore = pager.stats().discards;
    const uint64_t encodesBefore  = pager.stats().encodes;

    evict(cx, cy, cz);
    ASSERT_GT(pager.stats().discards, discardsBefore)
        << "nothing was discarded, so the rebuild below is not being tested";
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

// The regenerator runs INSIDE materialise(), which runs inside an edit that is
// holding its own chunk list. It has its own scratch for exactly that reason,
// and this is what says so: a second edit, over a world whose chunks keep
// falling out of the tiny arena, must still land where it was asked to.
TEST_F(RegeneratedEditTest, AnEditWhoseChunksFaultInDuringItStillLandsCorrectly) {
    const DirectX::XMFLOAT3 first{ -60.0f, 20.0f, -60.0f };
    const DirectX::XMFLOAT3 second{ 60.0f, 20.0f, 60.0f };

    dispatch(spawnRock(first, /*radius*/ 8.0f, /*seed*/ 31));
    evict(-1, -1, -1);   // nothing kept: push the whole edit out

    // A second rock elsewhere. Its materialise() faults chunks back in through
    // the regenerator while the edit's own chunk list is live.
    dispatch(spawnRock(second, /*radius*/ 8.0f, /*seed*/ 32));

    EXPECT_TRUE(pagedSolidAt(second.x, second.y, second.z))
        << "the second edit did not land -- its chunk list was rewritten by a fault-in";
    EXPECT_FALSE(pagedSolidAt(second.x + 20.0f, second.y, second.z))
        << "density outside the radius: something stamped the wrong chunk";
}

// ---------------------------------------------------------------------------
// THE OVERSIZED EDIT AGAIN, WITH THE REGENERATOR IN PLACE -- AND THE POINT IS
// WHAT IT COSTS.
//
// PagedEditTest's version of this proves an edit eight times the arena's size
// lands in full. It pays for the space with encodes, because with no
// regenerator every write is user data. Here there IS one, so the same edit
// must land in full and cost the codec NOTHING: the displaced chunks are thrown
// away and rebuilt by re-running the very stamp that wrote them.
//
// That pairing is the whole argument for source tagging, on the one path where
// it is most expensive to get wrong: an edit whose own chunks are being evicted
// while it is still running.
// ---------------------------------------------------------------------------
TEST_F(RegeneratedEditTest, AnOversizedEditDiscardsRatherThanEncodes) {
    const DirectX::XMFLOAT3 centre{ 0.0f, 32.0f, 0.0f };
    constexpr float kRadius = 48.0f;

    dispatch(spawnRock(centre, kRadius, /*seed*/ 8125));

    ASSERT_GT(rocks.lastChunkCount(), pager.arena().config().slotCount)
        << "this edit fits in the arena, so it does not test what it says it does";

    for (const DirectX::XMFLOAT3& p : probesAcross(centre, kRadius)) {
        EXPECT_TRUE(solidViaPager(p.x, p.y, p.z))
            << "no density at (" << p.x << ", " << p.y << ", " << p.z
            << "): a chunk of this edit was lost rather than rebuilt";
    }

    EXPECT_GT(pager.stats().discards, 0u)
        << "an edit eight times the arena's size displaced nothing";
    EXPECT_EQ(pager.stats().encodes, 0u)
        << "procedural density reached the codec -- every byte of this edit is derivable "
           "from the registry, so the save file must not grow by any of it";
    EXPECT_EQ(pager.store()->totalBytes(), 0u);
}

// ===========================================================================
// THE VOXELIZED LAYER: A REGENERATED WORLD WITH AN L2 SECTOR TIER UNDER IT
//
// RegeneratedEditTest's pager has a regenerator and no sector store, which is
// the purely procedural engine and is the right shape for everything above.
// It cannot hold a voxelized chunk: the arena banks irreproducible density in
// 4x4x4 sectors (§0.13.0), and with nowhere to file them the pager logs "bytes
// of density nothing can rebuild are being dropped" and the chunk is gone on
// the next eviction -- which would fail the test below for a reason that has
// nothing to do with what it is asserting.
//
// So this fixture attaches the tier the editor attaches. It also buys the
// second half of DensityPager::isVoxelizedChunk(): with a store to be evicted
// INTO, a voxelized chunk can be out of the arena when the repaint asks about
// it, and the L2 lookup is the only thing that answers then.
// ===========================================================================
class VoxelizedLayerTest : public RegeneratedEditTest {
protected:
    compute::svo::BitstreamArena       l2;
    compute::svo::CascadeSectorSpace   space;
    compute::svo::SectorBitstreamStore sectors;

    void SetUp() override {
        RegeneratedEditTest::SetUp();
        if (::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped()) return;

        compute::svo::BitstreamArenaConfig arenaConfig;
        arenaConfig.budgetBytes = 8u * 1024u * 1024u;   // far more than this world needs
        l2.initialize(arenaConfig);

        ASSERT_TRUE(space.initialize(kGridX, kGridY, kGridZ));
        ASSERT_TRUE(sectors.initialize(&l2, &space));
        pager.setSectorStore(&sectors, &space);
    }

    void TearDown() override {
        // Detached and shut down BEFORE the parent destroys the pager: the pager
        // reads the store on the way out (flushAllDirty), and a store torn down
        // under it is a dangling read at teardown rather than a test failure.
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

// ===========================================================================
// ⚠️ THE REPAINT THAT ERASED THE THING IT WAS KEEPING CONSISTENT
//
// Deleting a CSG node pushes its LAST influence box as a dirty rect -- csgTree
// says why, and the reasoning is right for live CSG: "its old box is still
// holding density that nothing will write over otherwise". applyCsgEdits() then
// repaints that box, which means restoreBaseField() over every chunk in it
// followed by a stamp of whatever stack remains.
//
// "Voxelize Procedural Layer" makes that sequence destructive, because it
// deletes the primitives ON PURPOSE and only once every page has migrated. The
// repaint then ran with nothing left to stamp:
//
//     restoreBaseField()    the voxelized density becomes air
//     stampPlacementsInto() the AST is empty; nothing is written
//     markWritten()         the air is dirty, so the encoder banks it
//
// ...and the third line is the one that makes it final: the air goes over the
// layer's own L2 sector, which is the only copy there is. The layer vanishes,
// every chunk in it re-bakes to nothing, and the density cache still reads full
// -- because it is, of zeroes. That is the Visual QA report exactly.
//
// The A/B is the point of this test. ONE sphere is declared voxelized and the
// other is left live; both are deleted in the same frame, by the same call, out
// of the same dirty set. The live one MUST still be repainted to air.
// ===========================================================================
TEST_F(VoxelizedLayerTest, DeletingALayerDoesNotEraseVoxelizedDensity) {
    const DirectX::XMFLOAT3 voxelizedAt{ 40.0f, 20.0f, -60.0f };
    const DirectX::XMFLOAT3 liveAt{ -40.0f, 20.0f, 60.0f };

    addCsgSphere(voxelizedAt, /*radius*/ 10.0f);
    const entt::entity voxelizedNode  = csgNode;
    const entt::entity voxelizedLayer = csgLayer;

    addCsgSphere(liveAt, /*radius*/ 10.0f);

    ASSERT_TRUE(solidViaPager(voxelizedAt.x, voxelizedAt.y, voxelizedAt.z))
        << "precondition: the first sphere never reached the density pool";
    ASSERT_TRUE(solidViaPager(liveAt.x, liveAt.y, liveAt.z))
        << "precondition: the second sphere never reached the density pool";

    const uint8_t before = densityViaPager(voxelizedAt.x, voxelizedAt.y, voxelizedAt.z);

    // ── The migration, reduced to the one line that matters ─────────────────
    //
    // VoxelizeJob::writeChunk() is makeResident(Forced) followed by exactly
    // this call; the residency half has already happened above, and the sector
    // store the real pass banks into is not needed to state the claim -- the
    // arena's own flag is the first half of isVoxelizedChunk() and is what a
    // chunk carries between being written and being banked, which is precisely
    // the window the primitives are destroyed in.
    int32_t cx = 0, cy = 0, cz = 0;
    chunkOf(voxelizedAt.x, voxelizedAt.y, voxelizedAt.z, cx, cy, cz);
    pager.markWritten(cx, cy, cz, compute::svo::WriteSource::Voxelized);
    ASSERT_TRUE(pager.arena().isVoxelized(macroOf(cx, cy, cz)))
        << "the chunk did not take the Voxelized tag, so the guard has nothing to read";

    // ── Both layers deleted, in one frame ───────────────────────────────────
    registry.destroy(voxelizedNode);
    registry.destroy(voxelizedLayer);
    destroyCsgSphere();                     // the live pair, and refreshTree()

    ASSERT_EQ(rocks.csgTree().nodeCount(), size_t{ 0 })
        << "the tree still holds nodes, so the AST was not actually destroyed";

    rocks.applyCsgEdits(cuda->getMainStream());
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    // ── The voxelized layer survives ────────────────────────────────────────
    EXPECT_TRUE(solidViaPager(voxelizedAt.x, voxelizedAt.y, voxelizedAt.z))
        << "the voxelized chunk was repainted to air by the deletion of primitives it no "
           "longer depends on. Its density was the only copy of the layer";
    EXPECT_EQ(densityViaPager(voxelizedAt.x, voxelizedAt.y, voxelizedAt.z), before)
        << "the voxelized chunk survived but its density CHANGED -- something re-derived "
           "it from a scene that can no longer describe it";

    // ── ...and the live one does not, which is what keeps the guard narrow ──
    EXPECT_FALSE(solidViaPager(liveAt.x, liveAt.y, liveAt.z))
        << "a deleted LIVE layer was left standing in the density field. The guard is too "
           "wide: it is now suppressing the repaint that every CSG edit depends on, and "
           "deleting a node would stop taking its geometry with it";
}

// ---------------------------------------------------------------------------
// THE ONE THAT WAS BROKEN.
//
// Removing an edit from an empty world used to be a silent no-op: remove()
// returned false without dispatching, so the density stayed and the mesher went
// on drawing it. This is the "ghost geometry that refuses to clear".
// ---------------------------------------------------------------------------
TEST_F(EmptyVoxelWorldTest, RemovingARockRestoresTheChunkToAir) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    const uint64_t key = spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 7);
    dispatch(key);
    ASSERT_TRUE(isSolidAt(centre.x, centre.y, centre.z)) << "precondition: the rock is in the world";

    ASSERT_TRUE(rocks.remove(key, cuda->getMainStream()))
        << "remove() refused -- an empty world has no terrain, which used to be fatal here";
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_FALSE(isSolidAt(centre.x, centre.y, centre.z)) << "the rock survived its own removal";
    EXPECT_EQ(rocks.placementCount(), 0u);
}

// ---------------------------------------------------------------------------
// Moving smears in an empty world exactly as it would in a terrain one, so the
// vacated chunks have to be restored to air rather than merely overwritten.
// ---------------------------------------------------------------------------
TEST_F(EmptyVoxelWorldTest, MovingARockLeavesNothingBehind) {
    const DirectX::XMFLOAT3 from{ -60.0f, 20.0f, -60.0f };
    const DirectX::XMFLOAT3 to  {  60.0f, 20.0f,  60.0f };   // a different chunk entirely

    const uint64_t key = spawnRock(from, /*radius*/ 8.0f, /*seed*/ 11);
    dispatch(key);
    ASSERT_TRUE(isSolidAt(from.x, from.y, from.z));

    moveRock(key, to);
    dispatch(key);

    EXPECT_TRUE(isSolidAt(to.x, to.y, to.z)) << "the rock did not arrive";
    EXPECT_FALSE(isSolidAt(from.x, from.y, from.z))
        << "the rock smeared: the chunk it left was never restored to air";
}

// ---------------------------------------------------------------------------
// clearAll() over an empty world -- the path EditorVoxelWorld::clearRocks()
// takes, and the second thing the old terrain gate silently refused.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Page reclamation. Not a memory-accounting nicety: a page with storage behind
// it stays RESIDENT in the page table, and a resident page is one the meshing
// pre-pass must visit every frame forever -- so a chunk a rock was merely
// dragged through went on costing a thread block for the rest of the session.
// ---------------------------------------------------------------------------
TEST_F(EmptyVoxelWorldTest, EmptiedChunksAreReturnedToThePagePool) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };

    const uint64_t key = spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 99);
    dispatch(key);

    const uint32_t occupied = svo.pagesInUse();
    ASSERT_GT(occupied, 0u) << "precondition: the edit materialised at least one page";
    EXPECT_EQ(svo.pageCount(), occupied) << "the two ways of counting live pages disagree";

    ASSERT_TRUE(rocks.remove(key, cuda->getMainStream()));
    ASSERT_EQ(cuStreamSynchronize(cuda->getMainStream()), CUDA_SUCCESS);

    EXPECT_EQ(svo.pagesInUse(), 0u) << "the chunks the rock vacated were not returned to the pool";
    EXPECT_EQ(svo.pageCount(), 0u)  << "pages were freed but the page map still lists them";

    // And the pool is genuinely reusable rather than merely counted down: a
    // second rock in the same place must not exhaust anything, and must not read
    // the first one's leftovers out of a recycled page.
    const uint64_t second = spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 100);
    dispatch(second);

    EXPECT_TRUE(isSolidAt(centre.x, centre.y, centre.z));
    EXPECT_LE(svo.pagesInUse(), occupied) << "reusing a freed index should not have grown the pool";
}

// ---------------------------------------------------------------------------
// THE NUKE, storage side. SvoManager::clearAll() is the only thing that can
// remove density no placement claims -- which is the density that survives
// every clearRocks() and looks, from the viewport, like geometry that refuses
// to go away.
// ---------------------------------------------------------------------------
TEST_F(EmptyVoxelWorldTest, SvoClearAllZeroesEverythingIncludingUnclaimedDensity) {
    const DirectX::XMFLOAT3 centre{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 5));
    ASSERT_TRUE(isSolidAt(centre.x, centre.y, centre.z));

    // The placement is dropped WITHOUT restoring, which is exactly the state a
    // failed dispatch or a stale registry leaves behind: density in the pool
    // that nothing on the CPU admits to having written. clearRocks() cannot
    // reach it -- clearAll() over an empty registry returns without dispatching.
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

    // EMPTY rather than merely unreferenced, or the meshing candidate scan keeps
    // every wiped chunk on its list for the rest of the session.
    const uint32_t* table = svo.getHostPageTable();
    ASSERT_NE(table, nullptr);
    for (uint32_t i = 0; i < kGridX * kGridY * kGridZ; ++i) {
        ASSERT_EQ(table[i], compute::svo::SVO_PAGE_EMPTY)
            << "page table entry " << i << " was not reset";
    }

    // Usable afterwards, not merely empty. A wipe that left the allocator unable
    // to hand out another page would pass every assertion above.
    dispatch(spawnRock(centre, /*radius*/ 8.0f, /*seed*/ 6));
    EXPECT_TRUE(isSolidAt(centre.x, centre.y, centre.z))
        << "the world could not be rebuilt after being cleared";
}

// ===========================================================================
// STREAMING
//
// The streamer keeps a window of the world resident around the camera, which is
// what makes a world larger than the page pool possible at all. The property
// that makes it safe is that the PLACEMENT REGISTRY is the source of truth and
// the density is a cache of it: a chunk may be evicted and rebuilt any number of
// times and must come back identical, because it is re-stamped from the same
// placements that built it the first time.
//
// That round trip is what these tests are really about. Everything else --
// budgets, hysteresis, deferred page reuse -- exists to keep it from stuttering,
// and is checked here only where it is observable from the outside.
// ===========================================================================
class VoxelStreamerTest : public EmptyVoxelWorldTest {
protected:
    compute::svo::VoxelStreamer streamer;

    void SetUp() override {
        EmptyVoxelWorldTest::SetUp();
        if (::testing::Test::IsSkipped()) return;

        ASSERT_TRUE(streamer.initialize(cuda, &svo, &rocks));

        // Radii scaled to the 256 m test world, whose macro-chunks are 32 m. The
        // load radius takes in the chunk the camera is in plus its neighbours;
        // the evict radius is another chunk out, which is enough hysteresis to
        // be meaningful and small enough that the far corner is unambiguously
        // outside it.
        compute::svo::VoxelStreamingConfig config;
        config.loadRadius          = 64.0f;
        config.evictRadius         = 96.0f;
        config.maxChunkOpsPerTick  = 64;
        config.pageReuseDelayTicks = 1;   // ticks are driven by hand here
        streamer.setConfig(config);
    }

    void TearDown() override {
        streamer.destroy();
        EmptyVoxelWorldTest::TearDown();
    }

    /// One streaming tick, then a full device wait. The wait belongs to the test
    /// harness, not to the streamer -- the streamer deliberately never
    /// synchronises, so reading the density it just wrote is only safe here
    /// because this stands in for the frames that would otherwise have passed.
    void tick(const DirectX::XMFLOAT3& cameraPos) {
        streamer.update(cameraPos);
        ASSERT_EQ(cuCtxSynchronize(), CUDA_SUCCESS);
    }

};

// ---------------------------------------------------------------------------
// A chunk covered by a placement and near the camera becomes resident; the same
// placement seen from far away does not.
// ---------------------------------------------------------------------------
TEST_F(VoxelStreamerTest, LoadsOnlyWhatIsNearTheCamera) {
    const DirectX::XMFLOAT3 rockAt{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(rockAt, /*radius*/ 8.0f, /*seed*/ 21));

    // Far corner of the world, well outside evictRadius of the rock.
    tick(DirectX::XMFLOAT3{ -120.0f, -24.0f, 120.0f });
    EXPECT_EQ(streamer.stats().residentChunks, 0u)
        << "chunks were made resident for a camera nowhere near them";

    tick(rockAt);
    EXPECT_GT(streamer.stats().residentChunks, 0u)
        << "the chunk under the camera was never made resident";
    EXPECT_GT(streamer.stats().desiredChunks, 0u);
}

// ---------------------------------------------------------------------------
// Empty space costs nothing. A page is materialised only for chunks a placement
// actually reaches into -- otherwise the radius, not the scene, would decide how
// much of the pool is spent, and most of it would go on air.
// ---------------------------------------------------------------------------
// ===========================================================================
// THE PRIMING RAMP -- THE NEAR FIELD BEFORE THE FAR ONE
//
// maxChunkOpsPerTick has always bounded how fast the queue is SERVED. It has
// never bounded how big the queue may get, and the first rebuildDesiredSet()
// enumerated the whole load sphere in one tick: at the editor's defaults that
// is tens of thousands of chunks, every one of which reaches the bake as a
// chunk-LOD pair. Shift 17 measured that backlog climbing to 59,000 with the
// camera standing still and could not attribute it from the bake's side,
// because it was not the bake's doing.
// ===========================================================================
TEST_F(VoxelStreamerTest, PrimingFillsTheNearFieldBeforeReachingOut) {
    const DirectX::XMFLOAT3 camera{ 0.0f, 0.0f, 0.0f };
    const DirectX::XMFLOAT3 near_{ 20.0f, 0.0f, 0.0f };
    const DirectX::XMFLOAT3 far_ { 0.0f, 0.0f, -110.0f };

    dispatch(spawnRock(near_, /*radius*/ 8.0f, /*seed*/ 71));
    dispatch(spawnRock(far_,  /*radius*/ 8.0f, /*seed*/ 72));

    compute::svo::VoxelStreamingConfig config = streamer.config();
    config.loadRadius           = 160.0f;   // both rocks are inside this
    config.evictRadius          = 200.0f;
    config.primingStartRadius   = 40.0f;    // ...but only the near one is inside this
    config.primingGrowthPerTick = 40.0f;
    streamer.setConfig(config);

    tick(camera);
    EXPECT_FLOAT_EQ(streamer.stats().activeLoadRadius, 40.0f)
        << "the first tick did not start at the priming radius";
    const uint32_t firstTick = streamer.stats().desiredChunks;
    EXPECT_GT(firstTick, 0u) << "the ramp starved the near field as well as the far one";

    // Ticking until the ramp reaches the configured radius. The bound is
    // generous; what is being asserted is that it takes MORE THAN ONE.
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

// The ramp is about the COLD START. A camera walking through the world must not
// have it restarted under them every time they step into the next macro-chunk,
// or the far field would never arrive at all.
TEST_F(VoxelStreamerTest, WalkingDoesNotRestartThePrimingRamp) {
    dispatch(spawnRock(DirectX::XMFLOAT3{ 20.0f, 0.0f, 0.0f }, /*radius*/ 8.0f, /*seed*/ 73));

    compute::svo::VoxelStreamingConfig config = streamer.config();
    config.loadRadius           = 160.0f;
    config.evictRadius          = 200.0f;
    config.primingStartRadius   = 40.0f;
    config.primingGrowthPerTick = 40.0f;
    streamer.setConfig(config);

    for (uint32_t i = 0; i < 20; ++i) tick(DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });
    ASSERT_FLOAT_EQ(streamer.stats().activeLoadRadius, config.loadRadius);

    // One macro-chunk along. The world's chunks are 32 m.
    tick(DirectX::XMFLOAT3{ 40.0f, 0.0f, 0.0f });
    EXPECT_FLOAT_EQ(streamer.stats().activeLoadRadius, config.loadRadius)
        << "crossing a chunk boundary reset the ramp, so a moving camera would be permanently "
           "stuck at the priming radius";
}

// ⚠️ THE CAP IS WHAT MAKES A WORLD BIGGER THAN THE ARENA CONVERGE. A desired set
// larger than what can be held is not a slow load: the chunk at the back of the
// queue can only become resident by evicting one from the front, and the next
// rebuild asks for the evicted one again. Under a pager the ceiling is derived
// from the arena; here it is set by hand, which is the same code path.
TEST_F(VoxelStreamerTest, TheDesiredSetIsCappedAtTheNearestChunksItMayHold) {
    // Spread across the 256 m test world rather than marching off the end of
    // it: a rock outside the world is refused by RockModifierSystem, and the
    // failure reads as a streaming bug rather than as a placement one.
    const DirectX::XMFLOAT3 rocks5[5] = {
        { -100.0f, 0.0f,    0.0f }, { -50.0f, 0.0f,    0.0f },
        {   50.0f, 0.0f,    0.0f }, { 100.0f, 0.0f,    0.0f },
        {    0.0f, 0.0f, -100.0f },
    };
    for (int i = 0; i < 5; ++i) {
        dispatch(spawnRock(rocks5[i], /*radius*/ 8.0f, /*seed*/ 80 + i));
    }

    compute::svo::VoxelStreamingConfig config = streamer.config();
    config.loadRadius         = 240.0f;
    config.evictRadius        = 280.0f;
    config.primingStartRadius = 240.0f;   // no ramp: the cap is what is under test
    config.maxDesiredChunks   = 0;        // uncapped first, for the vacuity guard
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
    // No placements at all: every chunk in range is provably air.
    tick(DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });

    EXPECT_EQ(streamer.stats().residentChunks, 0u);
    EXPECT_EQ(svo.pagesInUse(), 0u) << "pages were spent on chunks no placement covers";
}

// ===========================================================================
// ⚠️ "NO AST" IS NOT "NO WORLD" -- THE PREDICATE THE VOXELIZE TOOL BROKE
//
// chunksCoveredByPlacements() is the filter the desired set is built through,
// and until this test it asked exactly one question: does the SCENE describe
// this chunk -- as a CSG node's influence, or as a legacy placement's footprint?
// That was the whole answer while the scene was the only source of density.
//
// "Voxelize Procedural Layer" ends that. It migrates a layer onto the codec's
// rails and then DESTROYS its primitives (§0.13.6), so the chunks holding it are
// covered by no node and no placement -- and were filtered out here. The desired
// set went empty, so the streamer asked for nothing, so nothing faulted in from
// L2, so nothing announced itself, so the geometry cache emptied. With the
// density sitting in the arena the entire time, which is why the editor's two
// windows disagreed: 4,313 slots resident against 0 blocks and 0 bytes.
//
// Nothing here calls the voxelize job -- it needs a sector store this fixture
// has no reason to build. What it reproduces is the state the job LEAVES: real
// density in the pages, and an empty tree above it.
// ===========================================================================
TEST_F(VoxelStreamerTest, AChunkWithDensityAndNoCsgIsStillDesired) {
    const DirectX::XMFLOAT3 sphereAt{ 40.0f, 20.0f, -60.0f };
    addCsgSphere(sphereAt, /*radius*/ 10.0f);

    ASSERT_TRUE(isSolidAt(sphereAt.x, sphereAt.y, sphereAt.z))
        << "precondition: the CSG node never reached the density pool";

    const VoxelAddress at = addressOf(config, sphereAt.x, sphereAt.y, sphereAt.z);

    compute::svo::ChunkRef authored{};
    authored.cx = at.cx; authored.cy = at.cy; authored.cz = at.cz;
    authored.macroIdx = static_cast<uint32_t>(at.cy) * kGridX * kGridZ
                      + static_cast<uint32_t>(at.cz) * kGridX
                      + static_cast<uint32_t>(at.cx);

    // A chunk in open air on the far side of the world. It is the control for
    // every assertion below: whatever widens coverage must NOT widen it to here,
    // or the filter has stopped filtering and the pool is sized by the scene
    // again.
    compute::svo::ChunkRef air{};
    air.cx = 0; air.cy = 0; air.cz = 0;
    air.macroIdx = 0;
    ASSERT_NE(air.macroIdx, authored.macroIdx);

    ASSERT_FALSE(rocks.chunksCoveredByPlacements({ authored }).empty())
        << "precondition: the tree does not cover its own sphere";
    ASSERT_TRUE(rocks.chunksCoveredByPlacements({ air }).empty())
        << "precondition: the filter already passes everything, so it proves nothing";

    // ── The primitives go. The density stays. ───────────────────────────────
    //
    // applyCsgEdits() is deliberately NOT called: this fixture is detached (no
    // pager, so nothing can be irreproducible) and the repaint would zero the
    // pages, which is the OTHER half of this bug and has its own test on the
    // paged fixture -- see DeletingALayerDoesNotEraseVoxelizedDensity.
    destroyCsgSphere();

    ASSERT_EQ(rocks.csgTree().nodeCount(), size_t{ 0 })
        << "the tree still holds nodes, so 'no AST' is not the state under test";
    ASSERT_TRUE(isSolidAt(sphereAt.x, sphereAt.y, sphereAt.z))
        << "the density went with the primitives; this test can no longer say anything "
           "about a chunk that has density and no AST";

    // ── ...and the chunk is still worth streaming ───────────────────────────
    EXPECT_FALSE(rocks.chunksCoveredByPlacements({ authored }).empty())
        << "a chunk holding real density was filtered out of the streamer's candidates "
           "because no CSG node describes it. Nothing will ever ask for this chunk again, "
           "so nothing will ever mesh it -- the layer is in memory and off the screen";

    EXPECT_TRUE(rocks.chunksCoveredByPlacements({ air }).empty())
        << "an EMPTY chunk became covered. EMPTY means 'there was never anything here', "
           "and spending a page on every one of them is what the filter exists to prevent";

    // And through the streamer, which is the caller that matters.
    tick(sphereAt);
    EXPECT_GT(streamer.stats().desiredChunks, 0u)
        << "the desired set is empty with density sitting under the camera";
}

// ---------------------------------------------------------------------------
// THE ROUND TRIP. Fly away, fly back, and the density must be exactly what it
// was -- because it is re-stamped from the registry rather than restored from
// anything the eviction saved.
// ---------------------------------------------------------------------------
TEST_F(VoxelStreamerTest, EvictedChunksComeBackIdentical) {
    const DirectX::XMFLOAT3 rockAt{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(rockAt, /*radius*/ 8.0f, /*seed*/ 33));

    ASSERT_TRUE(isSolidAt(rockAt.x, rockAt.y, rockAt.z)) << "precondition: the rock is in the world";
    const uint8_t densityBefore = densityAt(rockAt.x, rockAt.y, rockAt.z);

    // Adopt the chunk into the streamer's resident set.
    tick(rockAt);
    ASSERT_GT(streamer.stats().residentChunks, 0u);

    // Fly to the far corner. Two ticks: one to cross the boundary and issue the
    // eviction, one for the retired page index to clear its reuse delay.
    const DirectX::XMFLOAT3 farAway{ -120.0f, -24.0f, 120.0f };
    tick(farAway);
    tick(farAway);

    EXPECT_EQ(streamer.stats().residentChunks, 0u) << "the distant chunk was never evicted";
    EXPECT_FALSE(isSolidAt(rockAt.x, rockAt.y, rockAt.z))
        << "the evicted chunk still reads as solid -- the page was not actually released";
    EXPECT_EQ(svo.pagesInUse(), 0u) << "the evicted page was not returned to the pool";

    // ...and back again.
    tick(rockAt);

    EXPECT_TRUE(isSolidAt(rockAt.x, rockAt.y, rockAt.z))
        << "the rock did not come back: the chunk was not re-stamped from the registry";
    EXPECT_EQ(densityAt(rockAt.x, rockAt.y, rockAt.z), densityBefore)
        << "the rock came back DIFFERENT -- the rebuild is not reproducing the original stamp";
}

// ===========================================================================
// ⚠️ THE SAME ROUND TRIP, FOR AN AST NODE RATHER THAN A PLACEMENT.
//
// EvictedChunksComeBackIdentical above uses a legacy Placement, which is
// stamped by its own kernel launch over the caller's device list. A CSG NODE
// takes the other half of stampPlacementsInto(): CsgEvaluator compiles a
// program per chunk from the chunk REFS and runs it over the chunk PARAMS, so
// the two lists have to be parallel entry for entry.
//
// They were not. stampPlacementsInto() read RockModifierSystem's own
// m_chunkParams member for the AST path -- which is the last EDIT's chunk list,
// correct when the edit calls it and arbitrary when the streamer does. And the
// streamer sorted a COPY of its refs into macro order while leaving its params
// in distance order, so even the sizes agreeing was not enough.
//
// The two failure modes are both silent-looking:
//   * sizes differ  -> the evaluator refuses the dispatch and the chunk streams
//                      back in as AIR, which reads as a streaming bug;
//   * sizes agree   -> every chunk in the tick gets some OTHER chunk's field,
//                      which is real geometry standing where nothing was
//                      authored, and no node's dirty rect will ever repaint it.
//
// Hence the assertion is density equality after a round trip, not merely
// "something is there".
//
// ⚠️ WHAT THIS TEST DOES AND DOES NOT CATCH, checked by running it against the
// broken code rather than assumed. Reinstating the m_chunkParams read fails it
// on both halves -- the chunk comes back air AND differs. Reinstating the
// sorted-copy permutation does NOT fail it: in this small world the load queue
// comes off the camera already in macro order, so the "permutation" is the
// identity. The joint sort is still required -- a world where it is not the
// identity is the ordinary case -- but its guard is the parallel-list contract
// on stampPlacementsInto() and the length check inside it, not this test.
// ===========================================================================
TEST_F(VoxelStreamerTest, AnEvictedCsgNodeComesBackIdentical) {
    const DirectX::XMFLOAT3 sphereAt{ 40.0f, 20.0f, -60.0f };
    addCsgSphere(sphereAt, /*radius*/ 10.0f);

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

    // ...and nothing appeared where nothing was authored. This is the half that
    // catches the case where the two lists were the same LENGTH and a
    // permutation apart: the sphere's own chunk would still be filled by
    // somebody's program, and a neighbour would be filled by the sphere's.
    EXPECT_FALSE(isSolidAt(sphereAt.x + 40.0f, sphereAt.y, sphereAt.z))
        << "geometry appeared in a chunk no node covers";
}

// ---------------------------------------------------------------------------
// Hysteresis. A chunk that has drifted out of the load radius but not past the
// evict radius stays put. Without the gap, a camera sitting on the boundary
// loads and evicts the same chunk on alternate ticks forever.
// ---------------------------------------------------------------------------
TEST_F(VoxelStreamerTest, HysteresisKeepsBoundaryChunksResident) {
    const DirectX::XMFLOAT3 rockAt{ 0.0f, 0.0f, 0.0f };
    dispatch(spawnRock(rockAt, /*radius*/ 8.0f, /*seed*/ 44));

    tick(rockAt);
    const uint32_t resident = streamer.stats().residentChunks;
    ASSERT_GT(resident, 0u);

    // The camera position here is derived, and the derivation turns on something
    // easy to get wrong: distances are measured from the camera's CHUNK CENTRE
    // (the anchor), not from the camera itself. That quantisation is deliberate
    // -- it is what keeps the desired set stable while the camera moves inside
    // one chunk -- but it means a position picked by eye lands its anchor up to
    // half a chunk away in each axis from where you meant.
    //
    // A rock at the origin straddles a chunk corner, so its footprint is the
    // eight chunks whose centres sit at (+/-16, +/-16, +/-16). Anchoring at
    // (48, 16, 16), which is the centre of chunk (5, 1, 4):
    //
    //   nearest  ( 16,  16,  16) -> 32.0 m
    //   farthest (-16, -16, -16) -> sqrt(64^2 + 32^2 + 32^2) = 78.4 m
    //
    // So every chunk clears loadRadius (64 m) or sits just inside it, and all
    // eight stay within evictRadius (96 m) -- the whole footprint is in the
    // hysteresis band. Chunk (5,1,4) also differs from the origin's (4,1,4), so
    // the desired set is genuinely recomputed rather than skipped by the
    // boundary test.
    tick(DirectX::XMFLOAT3{ 48.0f, 16.0f, 16.0f });

    EXPECT_EQ(streamer.stats().residentChunks, resident)
        << "a chunk inside the hysteresis band was evicted -- the camera will thrash on the boundary";

    // ...and they are being RETAINED rather than merely still wanted. Nothing in
    // the footprint is inside the load radius any more, so a policy with a
    // single radius would have dropped every one of them here.
    EXPECT_LT(streamer.stats().desiredChunks, resident)
        << "the footprint is still within the load radius, so this did not test hysteresis at all";
}

// ---------------------------------------------------------------------------
// The per-tick budget is a hard ceiling. It is what turns a teleport across the
// world into several frames of streaming rather than one frame of stall, so it
// has to hold however much work one camera move generates.
// ---------------------------------------------------------------------------
TEST_F(VoxelStreamerTest, RespectsThePerTickBudget) {
    // Enough placements to generate more chunk work than one tick may serve.
    for (int i = 0; i < 8; ++i) {
        dispatch(spawnRock(DirectX::XMFLOAT3{ -60.0f + i * 16.0f, 0.0f, 0.0f },
                           /*radius*/ 10.0f, /*seed*/ static_cast<uint32_t>(500 + i)));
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

// ---------------------------------------------------------------------------
// reset() forgets everything without touching the world. It is what a wipe or a
// grid change calls, and a retired index surviving it would be handed back into
// a free list the wipe has already emptied -- i.e. given out twice.
// ---------------------------------------------------------------------------
TEST_F(VoxelStreamerTest, ResetForgetsResidencyWithoutTouchingTheWorld) {
    const DirectX::XMFLOAT3 rockAt{ 40.0f, 20.0f, -60.0f };
    dispatch(spawnRock(rockAt, /*radius*/ 8.0f, /*seed*/ 55));

    tick(rockAt);
    ASSERT_GT(streamer.stats().residentChunks, 0u);

    const uint32_t pagesBefore = svo.pagesInUse();
    streamer.reset();

    EXPECT_EQ(streamer.stats().residentChunks, 0u);
    EXPECT_EQ(svo.pagesInUse(), pagesBefore) << "reset() freed pages -- it must only forget";
    EXPECT_TRUE(isSolidAt(rockAt.x, rockAt.y, rockAt.z)) << "reset() destroyed density";
}


// ===========================================================================
// TERRAIN ON THE 2D CANVAS
//
// WHAT WAS HERE BEFORE, AND WHY IT WENT
//
// Five tests used to sit at this spot exercising ModifierShape::Heightmap: a
// VoxelHeightmapComponent pushed through RockModifierSystem::apply(), voxelised
// into the macro-chunks of its footprint AABB, and asserted on with isSolidAt().
// They passed. They were also testing a design that could not work at scale, and
// the passing was an artefact of the fixture being small enough to hide it:
//
//   * StampsASurfaceAtTheAuthoredHeight had to spawn a ROCK first, purely to
//     drag a chunk into residency so the heightmap had somewhere to write. In a
//     real world that is the whole story -- terrain existed only where something
//     else had already paid for a page.
//   * StaysInsideItsFootprint asserted on two chunks either side of an edge,
//     both made resident by rocks, for the same reason.
//
// Terrain is now composited onto the 2D canvas (compute::svo::TerrainCanvas) and
// costs no pages at all, so none of those five assertions has a subject any
// more. What replaces them splits in two:
//
//   1. The GEOMETRY -- which canvas texels a layer claims, and which chunks a
//      volumetric modifier promotes -- is pure CPU arithmetic and is tested
//      below, unconditionally, on any machine. This is the half that used to be
//      untested precisely because it was tangled up with a GPU dispatch.
//
//   2. The COMPOSITING and the seam behaviour need a canvas, and a canvas needs
//      a DX12 device to share with CUDA, which this CUDA-only fixture does not
//      have. Those are staked out as DISABLED_ below with the assertion each one
//      owes, so the list of what is not yet covered is in the suite rather than
//      in someone else's head.
// ===========================================================================

namespace {

/// The test world, as a config the footprint math can be asked about directly.
/// Deliberately NOT the fixture's SVO: these are pure functions and binding them
/// to a live manager would make a GPU-less machine skip them.
compute::svo::SvoWorldConfig canvasTestConfig() {
    compute::svo::SvoWorldConfig config{};
    config.worldMin = { -512.0f, -64.0f, -512.0f };
    config.worldMax = {  512.0f, 192.0f,  512.0f };
    config.gridX = 32; config.gridY = 8; config.gridZ = 32;
    return config;
}

/// A layer covering the negative-X, negative-Z quarter of that world.
core::VoxelHeightmapComponent quarterWorldLayer() {
    core::VoxelHeightmapComponent layer;
    layer.footprintMin = { -512.0f, -64.0f, -512.0f };
    layer.footprintMax = {    0.0f, 192.0f,    0.0f };
    return layer;
}

} // namespace

// ---------------------------------------------------------------------------
// A layer claims exactly its quarter of the canvas -- the successor to
// StaysInsideItsFootprint, and it no longer needs two rocks to make the
// question askable.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// The dispatch bound is the rect, not the canvas. This is the defect the old
// bake had -- it launched over the full resolution whatever it was baking -- and
// the number below is what makes the difference concrete.
// ---------------------------------------------------------------------------
TEST(TerrainCanvasFootprint, ASmallLayerClaimsASmallDispatch) {
    core::VoxelHeightmapComponent hill;
    hill.footprintMin = { -100.0f, -64.0f, -100.0f };
    hill.footprintMax = {  100.0f, 192.0f,  100.0f };

    const compute::svo::BakeRect rect =
        compute::svo::collectHeightmapBakeRect(canvasTestConfig(), 8192, hill);

    ASSERT_FALSE(rect.isEmpty());

    // 200 m of a 1024 m world at 8192 texels is 1600 texels a side.
    EXPECT_EQ(rect.width(),  1600u);
    EXPECT_EQ(rect.height(), 1600u);

    const uint64_t fullCanvas = 8192ull * 8192ull;
    EXPECT_LT(rect.count() * 26ull, fullCanvas)
        << "a 200 m hill must cost far less than a whole-canvas launch";
}

// ---------------------------------------------------------------------------
// Rounds OUTWARD. A texel the footprint touches at all has to be claimed: a
// texel written by nobody keeps whatever the layer underneath left in it, which
// is exactly the seam this rounding rule exists to prevent.
// ---------------------------------------------------------------------------
TEST(TerrainCanvasFootprint, BakeRectRoundsOutwardOntoPartialTexels) {
    const compute::svo::SvoWorldConfig config = canvasTestConfig();

    // One texel is 1024 m / 1024 texels = 1 m. This footprint straddles the
    // canvas centre by half a texel either side, so both partially covered
    // texels must be claimed.
    core::VoxelHeightmapComponent sliver;
    sliver.footprintMin = { -0.5f, -64.0f, -0.5f };
    sliver.footprintMax = {  1.5f, 192.0f,  1.5f };

    const compute::svo::BakeRect rect =
        compute::svo::collectHeightmapBakeRect(config, 1024, sliver);

    ASSERT_FALSE(rect.isEmpty());
    EXPECT_EQ(rect.minX, 511) << "the low edge was rounded in, dropping a half-covered texel";
    EXPECT_EQ(rect.maxX, 514) << "the high edge was rounded in, dropping a half-covered texel";
}

// ---------------------------------------------------------------------------
// A layer authored outside the world claims nothing -- and specifically not the
// one boundary texel that clamping both edges onto the same index would produce.
// ---------------------------------------------------------------------------
TEST(TerrainCanvasFootprint, ALayerOutsideTheWorldClaimsNoTexels) {
    core::VoxelHeightmapComponent elsewhere;
    elsewhere.footprintMin = { 2000.0f, -64.0f, 2000.0f };
    elsewhere.footprintMax = { 3000.0f, 192.0f, 3000.0f };

    const compute::svo::BakeRect rect =
        compute::svo::collectHeightmapBakeRect(canvasTestConfig(), 1024, elsewhere);

    EXPECT_TRUE(rect.isEmpty());
    EXPECT_EQ(rect.count(), 0ull);
}

// ---------------------------------------------------------------------------
// The union is what accumulates a frame's dirty region across several edited
// layers, and an empty rect has to be its identity in BOTH directions -- or a
// fold over a mixed list needs a first-iteration special case that somebody will
// eventually forget to write.
// ---------------------------------------------------------------------------
TEST(TerrainCanvasFootprint, AnEmptyRectIsTheIdentityOfTheDirtyRectUnion) {
    compute::svo::BakeRect accumulated;   // empty
    ASSERT_TRUE(accumulated.isEmpty());

    compute::svo::BakeRect hill;
    hill.minX = 100; hill.minZ = 100; hill.maxX = 200; hill.maxZ = 200;

    accumulated.unionWith(compute::svo::BakeRect{});   // an untouched layer
    accumulated.unionWith(hill);
    accumulated.unionWith(compute::svo::BakeRect{});   // another one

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

// ---------------------------------------------------------------------------
// A PURE HEIGHTFIELD PROMOTES NOTHING. This is the assertion the whole rework
// turns on: the old path spent 327,680 chunks' worth of intent on a shape that
// needs zero pages, and the fact that it only ever got 32,768 of them is what
// made terrain appear where rocks had been and nowhere else.
// ---------------------------------------------------------------------------
TEST(TerrainCanvasFootprint, APureHeightfieldPromotesNoChunks) {
    // What a layer with no volumetric modifier over it contributes.
    compute::svo::ChunkBounds promotion;

    EXPECT_TRUE(promotion.isEmpty());
    EXPECT_EQ(promotion.count(), 0ull);
    EXPECT_FALSE(promotion.contains(0, 0, 0));
    EXPECT_FALSE(promotion.containsColumn(0, 0));
}

// ---------------------------------------------------------------------------
// A cave-sized volume promotes a cave-sized set of chunks, and its COLUMN test
// -- the one tile suppression asks -- covers the same span in X and Z at every
// height.
// ---------------------------------------------------------------------------
TEST(TerrainCanvasFootprint, AVolumePromotesOnlyTheChunksItOccupies) {
    const compute::svo::SvoWorldConfig config = canvasTestConfig();

    // One chunk is 1024 m / 32 chunks = 32 m a side in X and Z.
    compute::svo::WorldBounds cave;
    cave.min = { 0.0f,  0.0f,  0.0f };
    cave.max = { 31.0f, 31.0f, 31.0f };

    const compute::svo::ChunkBounds promotion =
        compute::svo::collectPromotionBounds(config, cave);

    ASSERT_FALSE(promotion.isEmpty());
    EXPECT_EQ(promotion.count(), 1ull) << "a sub-chunk cave promoted more than one chunk";

    // Tile suppression asks about the column, not the chunk: a column with any
    // promoted chunk in it must not also draw its 2.5D fallback tile.
    EXPECT_TRUE(promotion.containsColumn(promotion.minCx, promotion.minCz));
    EXPECT_FALSE(promotion.containsColumn(promotion.minCx + 1, promotion.minCz));
}

// ---------------------------------------------------------------------------
// A promotion set entirely outside the world promotes nothing -- the same
// boundary-clamp trap as the bake rect, on the other coordinate system.
// ---------------------------------------------------------------------------
TEST(TerrainCanvasFootprint, AVolumeOutsideTheWorldPromotesNothing) {
    compute::svo::WorldBounds elsewhere;
    elsewhere.min = { 5000.0f, 5000.0f, 5000.0f };
    elsewhere.max = { 6000.0f, 6000.0f, 6000.0f };

    EXPECT_TRUE(compute::svo::collectPromotionBounds(canvasTestConfig(), elsewhere).isEmpty());
}

// ===========================================================================
// NOT YET COVERED -- needs a canvas, and a canvas needs a DX12 device
//
// TerrainCanvas allocates its G-buffer through renderTargetManager and shares it
// with CUDA through a DX12 shared handle. This fixture brings up CUDA alone, so
// these cannot run here; they belong in a fixture that owns a device, and they
// are written out rather than merely intended so that the gap is visible in the
// test list instead of only in the design document.
// ===========================================================================

TEST(TerrainCanvasCompositing, DISABLED_LayerOrderDecidesTheResultNotEnttIteration) {
    // Two layers with the same footprint and opposed blend ops, composited from
    // a registry walked in both directions. The canvas readback must be
    // byte-identical, because the stack is sorted by (layerOrder, stableId)
    // before any dispatch. This is the determinism constraint, and the failure
    // it guards is a scene that generates different terrain on reload.
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_SubtractiveLayerCutsBelowTheAdditiveOne) {
    // Add a hill, then Sub a valley through it at a higher layerOrder. The
    // canvas height inside the valley footprint must come out below the hill's,
    // and outside it must be untouched -- the 2D analogue of the union test that
    // ComposesWithAnotherModifierRatherThanOverwritingIt used to make.
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_SculptStrokesSurviveAProceduralRecomposite) {
    // Paint a stroke into the PersistentSculptLayer, then re-composite every
    // procedural layer over the same rect. The stroke must still be in the
    // canvas afterwards, because the sculpt layer is applied after the
    // procedural stack and is never an output of it.
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_APromotedColumnSuppressesItsFallbackTile) {
    // Promote one column to 3D and run mark_and_compact_2d_tiles_kernel. The
    // emitted tile list must not contain that column: the 2.5D tile and the 3D
    // surface both drawing is a double surface, which reads as z-fighting along
    // every cave mouth.
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}

TEST(TerrainCanvasCompositing, DISABLED_ChunksBorderingAPromotedColumnArePinnedToLod0) {
    // A promoted column's neighbours must mesh at LOD0 whatever the camera
    // distance band says, or the seam between a full-resolution cave mouth and a
    // half-resolution neighbour opens a crack you can see the sky through.
    GTEST_SKIP() << "needs a DX12 device to back the canvas";
}
