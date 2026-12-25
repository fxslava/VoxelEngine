#include <gtest/gtest.h>

#include "compute/svo/offlineVoxelizer.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/voxelLayer.h"
#include "core/engineContext.h"

using compute::svo::PageBox;
using compute::svo::SvoWorldConfig;
using compute::svo::VoxelLayerDesc;
using compute::svo::WorldBounds;
using compute::svo::layerFootprintBounds;
using compute::svo::pageBoxWorldBounds;
using compute::svo::worldMayHoldGeometry;

namespace {
SvoWorldConfig makeWorld() {
    SvoWorldConfig config;
    config.gridX = 128; config.gridY = 20; config.gridZ = 128;
    config.worldMin = { -1000.0f, -50.0f, -1000.0f };
    config.worldMax = {  1000.0f, 250.0f,  1000.0f };
    return config;
}

WorldBounds box(float minX, float minY, float minZ, float maxX, float maxY, float maxZ) {
    WorldBounds b;
    b.min = { minX, minY, minZ };
    b.max = { maxX, maxY, maxZ };
    return b;
}

VoxelLayerDesc footprint(uint32_t minCx, uint32_t minCy, uint32_t minCz,
                         uint32_t maxCx, uint32_t maxCy, uint32_t maxCz) {
    VoxelLayerDesc desc;
    desc.minCx = minCx; desc.minCy = minCy; desc.minCz = minCz;
    desc.maxCx = maxCx; desc.maxCy = maxCy; desc.maxCz = maxCz;
    return desc;
}
}

// The bug this pins: voxelizing a layer DESTROYS the primitives it baked, so once the
// last shape in a scene is baked the CSG tree is empty. An occupancy oracle that asks
// only the AST then answers "air" for the whole world, the vista culls every root, and
// the geometry disappears at the instant the bake publishes -- measured on
// Untitled.scene as "508 root(s) ... -> 0 drawn | 508 culled empty".
TEST(LayerOccupancyTest, ABakedLayerIsWorldEvenWithNoAstLeft) {
    const SvoWorldConfig config = makeWorld();
    const WorldBounds    baked  = layerFootprintBounds(footprint(57, 0, 57, 71, 11, 71), config);

    ASSERT_FALSE(baked.isEmpty());

    const WorldBounds noAst;
    ASSERT_TRUE(noAst.isEmpty());

    EXPECT_TRUE(worldMayHoldGeometry(noAst, baked,
                                     box(baked.min.x + 1.0f, baked.min.y + 1.0f,
                                         baked.min.z + 1.0f, baked.min.x + 2.0f,
                                         baked.min.y + 2.0f, baked.min.z + 2.0f)));
}

TEST(LayerOccupancyTest, EitherSourceAloneIsEnoughAndNeitherIsNot) {
    const SvoWorldConfig config = makeWorld();
    const WorldBounds    baked  = layerFootprintBounds(footprint(57, 0, 57, 71, 11, 71), config);
    const WorldBounds    ast    = box(-200.0f, -50.0f, -200.0f, -100.0f, 50.0f, -100.0f);

    const WorldBounds inAst   = box(-150.0f, 0.0f, -150.0f, -140.0f, 10.0f, -140.0f);
    const WorldBounds inBaked = box(baked.min.x + 1.0f, baked.min.y + 1.0f, baked.min.z + 1.0f,
                                    baked.min.x + 2.0f, baked.min.y + 2.0f, baked.min.z + 2.0f);

    EXPECT_TRUE(worldMayHoldGeometry(ast, WorldBounds{}, inAst));
    EXPECT_TRUE(worldMayHoldGeometry(WorldBounds{}, baked, inBaked));
    EXPECT_TRUE(worldMayHoldGeometry(ast, baked, inAst));
    EXPECT_TRUE(worldMayHoldGeometry(ast, baked, inBaked));

    // Air is still air. The oracle exists to cull, so a box outside both reaches must
    // stay culled -- otherwise the shells go back to requesting sky and bedrock.
    const WorldBounds sky = box(900.0f, 200.0f, 900.0f, 950.0f, 240.0f, 950.0f);
    EXPECT_FALSE(worldMayHoldGeometry(ast, baked, sky));
    EXPECT_FALSE(worldMayHoldGeometry(WorldBounds{}, WorldBounds{}, inBaked));
}

// The footprint is a CHUNK range, and the grid pitch is uniform in X on every axis
// (getVoxelSizeY is not the grid pitch). Deriving Y and Z from the other two puts a
// layer's region a whole chunk row out, which is what the cold-load path used to do.
TEST(LayerOccupancyTest, TheFootprintBoxIsThePageBoxAtCascadeZero) {
    const SvoWorldConfig config = makeWorld();

    PageBox page;
    page.empty = false;
    page.minX = 57; page.minY = 0;  page.minZ = 57;
    page.maxX = 71; page.maxY = 11; page.maxZ = 71;

    const WorldBounds viaPage  = pageBoxWorldBounds(config, 0, page);
    const WorldBounds viaLayer = layerFootprintBounds(footprint(57, 0, 57, 71, 11, 71), config);

    EXPECT_FLOAT_EQ(viaLayer.min.x, viaPage.min.x);
    EXPECT_FLOAT_EQ(viaLayer.min.y, viaPage.min.y);
    EXPECT_FLOAT_EQ(viaLayer.min.z, viaPage.min.z);
    EXPECT_FLOAT_EQ(viaLayer.max.x, viaPage.max.x);
    EXPECT_FLOAT_EQ(viaLayer.max.y, viaPage.max.y);
    EXPECT_FLOAT_EQ(viaLayer.max.z, viaPage.max.z);
}

TEST(LayerOccupancyTest, AnEmptyFootprintReachesNothing) {
    const SvoWorldConfig config = makeWorld();

    VoxelLayerDesc desc;
    ASSERT_TRUE(desc.footprintEmpty());

    EXPECT_TRUE(layerFootprintBounds(desc, config).isEmpty());
}

// ---------------------------------------------------------------------------
// The compression ratio the outliner draws.
// ---------------------------------------------------------------------------

// The denominator is not a guess: it is what a raw bake actually writes. Measured on
// Untitled.scene, the same layer baked both ways came to 91.65 MiB raw and 35.46 MiB
// compressed over an identical 2931 pages, so the ratio the bar shows is 39%.
TEST(LayerStorageTest, TheRawDenominatorIsWhatARawBakeWrites) {
    EXPECT_EQ(compute::svo::rawBytesPerChunk(),
              uint64_t(compute::svo::SVO_PAGE_VOXELS) + compute::kVoxelTOCEntrySize);

    constexpr uint64_t kMeasuredPages = 2931;
    const uint64_t raw = kMeasuredPages * compute::svo::rawBytesPerChunk();

    EXPECT_NEAR(raw / (1024.0 * 1024.0), 91.65, 0.01);
}

// The estimate the dialog shows and the ratio the outliner shows must divide by the same
// number. They used to hold separate copies of it.
TEST(LayerStorageTest, TheEstimateAndTheRatioShareOneConstant) {
    compute::svo::VoxelizeFootprint footprint;
    footprint.valid = true;
    footprint.box[0].empty = false;
    footprint.box[0].minX = 0; footprint.box[0].maxX = 9;
    footprint.box[0].minY = 0; footprint.box[0].maxY = 9;
    footprint.box[0].minZ = 0; footprint.box[0].maxZ = 9;

    ASSERT_EQ(footprint.totalPages(), 1000u);

    EXPECT_EQ(compute::svo::estimateVoxelizeBytes(footprint,
                                                  compute::svo::VoxelStorageMode::Raw),
              footprint.totalPages() * compute::svo::rawBytesPerChunk());
}

TEST(LayerStorageTest, TheRatioIsStoredOverRawAndSurvivesAnEmptyLayer) {
    core::EngineContext::VoxelLayerStorageReport report;
    report.known       = true;
    report.compressed  = true;
    report.chunks      = 2931;
    report.rawBytes    = report.chunks * compute::svo::rawBytesPerChunk();
    report.storedBytes = 37183180;

    EXPECT_NEAR(report.ratio(), 0.387f, 0.005f);

    // Raw storage is the baseline, so stored == raw is a ratio of exactly 1. The widget
    // draws that branch as "Uncompressed" rather than as a codec that achieved nothing.
    report.storedBytes = report.rawBytes;
    EXPECT_FLOAT_EQ(report.ratio(), 1.0f);

    // A layer with no pages must not divide by zero on its way to the screen.
    const core::EngineContext::VoxelLayerStorageReport empty;
    EXPECT_FALSE(empty.known);
    EXPECT_FLOAT_EQ(empty.ratio(), 0.0f);
}

// ---------------------------------------------------------------------------------------
// THE DUAL-PATH ROUTING DECISION, at the level it is actually made.
//
// A layer's storage mode is the ONE input that decides which of the two paths its density
// takes, and three separate places read it: StreamingManager::resolveSector refuses a RAW
// layer's sectors, VoxelLayerRegistry::anyStreamedCovers excludes it from the window's
// authority, and VoxelLayerCache::initialize declines to allocate a bitstream cache for it.
//
// ⚠️ THOSE THREE MUST AGREE. A RAW layer the streamer skips while the window is still
// called authoritative over it is a permanent hole: the sweep files no read, the composer
// never runs, and every chunk of that layer waits forever for bytes nobody will fetch. So
// what is asserted here is the routing table itself, and in particular the Inherit row --
// the case where the store has not seen a container yet.
// ---------------------------------------------------------------------------------------

TEST(LayerStorageTest, TheStorageModeIsWhatRoutesALayerAndInheritRoutesAsCompressed) {
    using compute::svo::SectorBitstreamStore;
    using compute::svo::VoxelStorageMode;

    compute::svo::BitstreamArena pool;
    pool.initialize(compute::svo::VoxelLayer::inMemoryPoolConfig());

    compute::svo::CascadeSectorSpace space;
    ASSERT_TRUE(space.initialize(16, 16, 16));

    SectorBitstreamStore store;
    ASSERT_TRUE(store.initialize(&pool, &space));

    // UNDECIDED IS NOT RAW. A store that has seen no container yet adopts a mode on its
    // first put; routing it to path B on a guess would leave a compressed layer with no
    // VRAM container cache and re-uploading on every fault, which is the slow-and-correct
    // failure -- but routing it to path A is free to undo and is what the code does.
    EXPECT_EQ(store.storageMode(), VoxelStorageMode::Inherit);
    EXPECT_FALSE(store.storesRaw())
        << "an undecided store claimed RAW storage, which would strip a layer that turns "
           "out to be compressed of its bitstream cache";

    store.setStorageMode(VoxelStorageMode::Compressed);
    EXPECT_FALSE(store.storesRaw());

    store.setStorageMode(VoxelStorageMode::Raw);
    EXPECT_TRUE(store.storesRaw())
        << "a RAW store did not declare itself, so the streamer would queue disk reads for "
           "containers the device decode kernel cannot parse";

    // Back to undecided, which is what setStorageMode(Inherit) means -- the .voxel header
    // of a file written before the mode was recorded produces exactly this.
    store.setStorageMode(VoxelStorageMode::Inherit);
    EXPECT_FALSE(store.storesRaw());
}
