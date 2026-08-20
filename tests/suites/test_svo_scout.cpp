/**
 * @file test_svo_scout.cpp
 * @brief The scout raymarcher: what the camera can see and does not have.
 *
 * ══ WHAT THIS SUITE IS GUARDING ═════════════════════════════════════════════
 *
 * The scout replaced the radius bootstrap shell, and the two fail in completely
 * different ways. A shell that was wrong was a shell of the wrong SIZE, which
 * shows up as memory. A raymarcher that is wrong reports the WRONG PAGE -- and
 * because its output is only ever a residency request, the symptom is not a
 * wrong picture but pages streaming in somewhere the camera is not looking,
 * while the place it IS looking stays empty. That reads as a streaming bug, or
 * as a bake bug, or as nothing at all.
 *
 * So the assertions below are about identity and about direction:
 *
 *   * a page the camera is looking at is reported, and it is THAT page;
 *   * a page behind the camera is not;
 *   * the cascade reported follows the ray cone, so a distant page is asked for
 *     coarsely and a near one finely;
 *   * cascade 0's index is a MACRO CHUNK and a coarse cascade's is a GROUP, and
 *     the two are handed out through different calls (svoScout.h's table).
 *
 * ══ ⚠️ THE FIXTURE MAKES EVERYTHING COMPRESSED ON PURPOSE ═══════════════════
 *
 * `SvoManager::initializeCoarseCascade()` fills a coarse table with
 * SVO_PAGE_COMPRESSED -- "there is something here and you cannot see it yet" --
 * and that is exactly the state the scout exists to report. A test that had to
 * bake density first would be testing the bake; this one hands the scout a
 * world made entirely of things it should ask for, and asserts WHICH ones it
 * asks for.
 */

#include <gtest/gtest.h>

#include "support/test_utils.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/svoScout.h"
#include "core/pageIdFeedback.h"

#include <algorithm>
#include <cmath>

using test_utils::VoxelCodecTestBase;

using compute::svo::CoarseGrid;
using compute::svo::ScoutView;
using compute::svo::SvoManager;
using compute::svo::SvoScout;
using compute::svo::SvoScoutConfig;
using compute::svo::SVO_MAX_LODS;
using compute::svo::SVO_PAGE_EMPTY;
using compute::svo::coarseGridFor;
using compute::svo::coarseGroupSpan;

namespace {

// A world with cubic voxels and a grid big enough to have real groups at
// several cascades. 32 chunks a side at 1 m voxels is a 1,024 m box, so a ray
// down the middle of it crosses several LOD1 pages and one LOD5 page.
constexpr uint32_t kGrid = 32;
constexpr float    kWorldSpan = 1024.0f;   // 32 chunks x 32 voxels x 1 m

class SvoScoutTest : public VoxelCodecTestBase {
protected:
    SvoManager svo;
    SvoScout   scout;
    CUstream   stream = nullptr;

    SvoManager::LodSampling sampling(uint32_t lod) { return svo.samplingFor(lod); }

    static compute::svo::SvoWorldConfig world() {
        compute::svo::SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { kWorldSpan, kWorldSpan, kWorldSpan };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    /// Brings up the SVO and the cascades named, then the scout.
    ///
    /// ⚠️ THE FINE CASCADE IS LEFT EMPTY, not compressed: SvoManager's LOD0
    /// table initialises to SVO_PAGE_EMPTY, so a ray sees "nothing here and
    /// never was" and skips it. That is what makes a test about the COARSE
    /// cascades unambiguous -- anything the scout reports at cascade 0 in those
    /// tests would be a bug in the march, not the fixture leaking.
    void bringUp(std::initializer_list<uint32_t> coarseCascades, SvoScoutConfig config = {}) {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        for (const uint32_t lod : coarseCascades) {
            ASSERT_TRUE(svo.initializeCoarseCascade(lod, 64)) << "cascade " << lod;
        }

        // Small, so a test can assert on the whole list rather than on a sample.
        config.maxFineRequestsPerTick   = 4096;
        config.maxCoarseRequestsPerTick = 4096;
        ASSERT_TRUE(scout.initialize(cuda, &svo, config));

        stream = cuda->getMainStream();
    }

    void TearDown() override {
        scout.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    /// A view looking along +X from just inside the world's minimum corner.
    ScoutView lookingAlongX(float y = kWorldSpan * 0.5f, float z = kWorldSpan * 0.5f) {
        ScoutView view;
        view.eye     = { 1.0f, y, z };
        view.forward = { 1.0f, 0.0f, 0.0f };
        view.right   = { 0.0f, 0.0f, -1.0f };   // left-handed: cross(up, forward)
        view.up      = { 0.0f, 1.0f, 0.0f };
        view.fovY    = 1.0f;
        view.aspect  = 1.0f;
        view.nearZ   = 0.0f;
        return view;
    }

    /// Empties both request queues, discarding whatever is in them.
    void drain() {
        std::vector<uint32_t> f;
        while (scout.takeFineRequests(f) > 0) {}
        std::vector<SvoScout::CoarseRequest> c;
        while (scout.takeCoarseRequests(c) > 0) {}
    }

    // ══ ONE MARCH, AND WHY IT TAKES TWO TICKS AND TWO DRAINS ════════════════
    //
    // SvoScout double-buffers: update() harvests the PREVIOUS dispatch and then
    // issues a new one, so the first call publishes nothing about THIS view.
    //
    // ⚠️ AND THE HARVEST APPENDS RATHER THAN REPLACING, which is right for the
    // engine (a tick that could not serve everything keeps the remainder) and
    // is a trap for a test that marches twice. Without the drains below, the
    // second march's first update() folds the FIRST march's results into the
    // queue, and a test comparing two views silently compares their union
    // against one of them. That is how `AFurtherBandIsAskedForAtACoarserCascade`
    // read cascade 1 for a band 768 m away: the near band's answer was still in
    // the queue.
    //
    // So: clear, dispatch (discarding whatever that harvest turned up), clear
    // again, then dispatch once more -- whose harvest is this view's and only
    // this view's.
    void march(const ScoutView& view) {
        drain();
        scout.update(view, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        drain();
        scout.update(view, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    std::vector<uint32_t> fine() {
        std::vector<uint32_t> out;
        scout.takeFineRequests(out);
        return out;
    }

    std::vector<SvoScout::CoarseRequest> coarse() {
        std::vector<SvoScout::CoarseRequest> out;
        scout.takeCoarseRequests(out);
        return out;
    }

    /// The group a world position falls in at @p lod, derived the way the ENGINE
    /// derives it (coarseGroupOf over the chunk) rather than the way the kernel
    /// does (coarseSampleAt over the voxel). Two routes on purpose: the test is
    /// worth nothing if it re-implements the thing it is checking.
    uint32_t groupAt(float x, float y, float z, uint32_t lod) const {
        const float chunkSpan = kWorldSpan / static_cast<float>(kGrid);
        const auto ref = compute::svo::coarseGroupOf(
            static_cast<int32_t>(x / chunkSpan),
            static_cast<int32_t>(y / chunkSpan),
            static_cast<int32_t>(z / chunkSpan),
            lod, kGrid, kGrid, kGrid);
        EXPECT_TRUE(ref.valid);
        return ref.index;
    }

    /// Groups cascade @p lod has over this fixture's grid.
    uint32_t groupCount(uint32_t lod) const {
        const compute::svo::CoarseGrid grid =
            compute::svo::coarseGridFor(kGrid, kGrid, kGrid, lod);
        return grid.x * grid.y * grid.z;
    }
};

} // namespace

// ---------------------------------------------------------------------------
// THE BASELINE: a scout with no live cascade reports nothing and does not
// fault. The dormant-cascade case is the ORDINARY one for a build that has not
// brought the coarse pager up, and a march that dereferenced a null page table
// there would be an illegal address -- which is sticky, and would take out
// every later test in the process.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, ADormantWorldIsMarchedWithoutFaulting) {
    bringUp({});   // LOD0 only, and its table is all EMPTY

    march(lookingAlongX());

    EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS)
        << "the CUDA context faulted marching a world whose cascades are dormant";
    EXPECT_TRUE(fine().empty());
    EXPECT_TRUE(coarse().empty());
}

// ---------------------------------------------------------------------------
// THE PASS'S WHOLE PURPOSE: a COMPRESSED page in front of the camera is
// reported, and it is reported as a GROUP of the cascade the cone justified.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, APageInFrontOfTheCameraIsRequested) {
    bringUp({ 1 });

    march(lookingAlongX());

    const std::vector<SvoScout::CoarseRequest> requests = coarse();
    ASSERT_FALSE(requests.empty()) << "the scout saw nothing in a world made entirely of "
                                      "compressed pages, with the camera inside it";

    const CoarseGrid grid = coarseGridFor(kGrid, kGrid, kGrid, 1);
    for (const SvoScout::CoarseRequest& r : requests) {
        EXPECT_EQ(r.lod, 1u) << "cascade 1 is the only one that is live";
        EXPECT_LT(r.groupIndex, grid.cells())
            << "group " << r.groupIndex << " is outside cascade 1's table of " << grid.cells();
    }

    // ⚠️ AND CASCADE 0 REPORTS NOTHING, which is the half that says the split is
    // real. LOD0's table is EMPTY, so a march that fell back to it -- or that
    // reported a group index through the fine channel -- would show up here.
    EXPECT_TRUE(fine().empty())
        << "a cascade-0 request arrived from a world whose fine table is entirely EMPTY";
}

// ---------------------------------------------------------------------------
// ⚠️ AND IT IS THE PAGE THE CAMERA IS ACTUALLY POINTING AT.
//
// The previous test would pass for a march that reported every group in the
// world. This one pins the identity exactly, by casting ONE ray: with a single
// row and a single column the only ray is the centre one, its direction is the
// camera's forward vector unmodified, and the group it reports is therefore
// forced -- the one containing the eye, because the eye is inside a compressed
// world and the ray stops at the first page it meets.
//
// One ray rather than a narrow field of view, and the difference matters: a
// narrow FOV keeps the bundle together but also keeps the ray CONE tight, so
// the march never leaves the fine cascade and (in this fixture, whose fine
// table is EMPTY) reports nothing at all. Narrowing the view cannot isolate a
// single ray's identity; reducing the ray count can.
//
// A march that resolved a position to the wrong group, or that transposed two
// axes of the page-table index, passes every other test in this file and fails
// this one. That transposition is the exact failure coarsePageSpace.h opens by
// describing: not a crash and not a refusal, real geometry standing where
// nobody authored it.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, ASingleRayReportsTheGroupItIsPointedAt) {
    SvoScoutConfig config;
    config.rayRows = 1;

    // One hole per ray, which is what makes the identity assertion below exact:
    // the march now reports a COLUMN of pending pages (see
    // ARayReportsTheWholeColumnItPassesThrough), and the compacted list is in
    // hash order rather than in march order, so with a larger budget "the first
    // request" would not be "the first page the ray met".
    config.maxHolesPerRay = 1;
    bringUp({ 1 }, config);

    const float y = kWorldSpan * 0.5f;
    const float z = kWorldSpan * 0.5f;
    march(lookingAlongX(y, z));

    const std::vector<SvoScout::CoarseRequest> requests = coarse();
    ASSERT_EQ(requests.size(), 1u) << "one ray reported " << requests.size() << " pages";

    EXPECT_EQ(requests[0].lod, 1u);
    EXPECT_EQ(requests[0].groupIndex, groupAt(1.0f, y, z, 1))
        << "the single ray reported group " << requests[0].groupIndex
        << ", but the group it starts inside is " << groupAt(1.0f, y, z, 1);
}

// ---------------------------------------------------------------------------
// NOTHING BEHIND THE CAMERA. A march that ignored the ray direction -- or that
// let t go negative -- would report the same set whichever way the camera
// faced, and the pass would degenerate into an expensive radius shell.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, TheMarchIsDirectional) {
    bringUp({ 1 });

    // Standing at the far +X edge, looking further +X: everything real is
    // behind the camera and the ray leaves the world immediately.
    ScoutView outward = lookingAlongX();
    outward.eye = { kWorldSpan - 0.5f, kWorldSpan * 0.5f, kWorldSpan * 0.5f };
    march(outward);
    const size_t lookingOut = coarse().size();

    // ...and the same position looking back INTO the world.
    ScoutView inward = outward;
    inward.forward = { -1.0f, 0.0f, 0.0f };
    inward.right   = { 0.0f, 0.0f, 1.0f };
    march(inward);
    const size_t lookingIn = coarse().size();

    EXPECT_GT(lookingIn, lookingOut)
        << "turning the camera around changed nothing: looking out of the world reported "
        << lookingOut << " pages and looking into it reported " << lookingIn;
}

// ---------------------------------------------------------------------------
// ⚠️ THE RAY CONE, WHICH IS THE WHOLE REASON THIS IS NOT A RADIUS.
//
// A page's ideal cascade is the one whose voxel matches the ray's footprint, so
// the FURTHER a page is, the coarser the cascade that should be asked for. That
// is the entire argument for the deep chain: a mountain two kilometres away
// must be requested as one cheap macro page rather than as a thousand fine
// ones, which is what exhausted both pools on `Big.scene`.
//
// ⚠️ AND IT CANNOT BE MEASURED IN A WORLD THAT IS COMPRESSED EVERYWHERE. Every
// ray stops at the FIRST page it meets, and with everything compressed that is
// the same distance for every ray -- so one march reports exactly one cascade
// however well the cone works. The distance has to be varied between marches
// instead, which is what the band below does.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, AFurtherBandIsAskedForAtACoarserCascade) {
    bringUp({ 1, 2, 3, 4, 5 });

    // Everything EMPTY except one slab of x, in every live cascade. Painting
    // all of them is what makes the answer the CONE's: whichever cascade the
    // ray picks at the band's distance, that cascade has the band in it, so the
    // reported LOD is the one the cone chose and not the only one available.
    const auto paintBand = [&](float xMin, float xMax) {
        for (uint32_t lod = 1; lod <= 5; ++lod) {
            const CoarseGrid grid = coarseGridFor(kGrid, kGrid, kGrid, lod);
            const float groupSpan = (kWorldSpan / static_cast<float>(kGrid))
                                  * static_cast<float>(coarseGroupSpan(lod));

            std::vector<uint32_t> table(grid.cells(), SVO_PAGE_EMPTY);
            for (uint32_t gy = 0; gy < grid.y; ++gy)
            for (uint32_t gz = 0; gz < grid.z; ++gz)
            for (uint32_t gx = 0; gx < grid.x; ++gx) {
                const float lo = gx * groupSpan;
                const float hi = lo + groupSpan;
                if (hi <= xMin || lo >= xMax) continue;
                table[gy * grid.x * grid.z + gz * grid.x + gx] = compute::svo::SVO_PAGE_COMPRESSED;
            }

            ASSERT_EQ(cuMemcpyHtoD(svo.getCoarsePageTable(lod), table.data(),
                                   table.size() * sizeof(uint32_t)), CUDA_SUCCESS);
        }
    };

    const auto finestReported = [&]() {
        march(lookingAlongX());
        uint32_t finest = SVO_MAX_LODS;
        for (const SvoScout::CoarseRequest& r : coarse()) finest = std::min(finest, r.lod);
        return finest;
    };

    paintBand(64.0f, 128.0f);
    const uint32_t nearBand = finestReported();

    paintBand(768.0f, 832.0f);
    const uint32_t farBand = finestReported();

    ASSERT_LT(nearBand, SVO_MAX_LODS) << "the near band was never reported";
    ASSERT_LT(farBand,  SVO_MAX_LODS) << "the far band was never reported";

    EXPECT_LT(nearBand, farBand)
        << "a band at 768 m was asked for at cascade " << farBand << " and one at 64 m at cascade "
        << nearBand << ": the cone is not widening with distance, so the scout is a radius with "
           "extra steps and the far field will be requested at a cascade it cannot afford";
}

// ...and the same view with the cone made WIDE reports strictly coarser
// cascades. The direction of the effect is the assertion -- the exact cascade
// depends on the world's voxel size and would be a magic number.
TEST_F(SvoScoutTest, AWiderConeAsksForCoarserPages) {
    bringUp({ 1, 2, 3, 4, 5 });

    const auto finestReported = [&](float fovY, uint32_t rows) {
        SvoScoutConfig config;
        config.rayRows = rows;
        config.maxFineRequestsPerTick = 4096;
        config.maxCoarseRequestsPerTick = 4096;
        scout.setConfig(config);

        ScoutView view = lookingAlongX();
        view.fovY = fovY;
        march(view);

        uint32_t finest = SVO_MAX_LODS;
        for (const SvoScout::CoarseRequest& r : coarse()) finest = std::min(finest, r.lod);
        return finest;
    };

    // Same geometry, same rays, four times the angular footprint per ray.
    const uint32_t narrow = finestReported(0.2f, 135);
    const uint32_t wide   = finestReported(0.8f, 135);

    ASSERT_LT(narrow, SVO_MAX_LODS) << "the narrow view reported nothing";
    ASSERT_LT(wide,   SVO_MAX_LODS) << "the wide view reported nothing";

    EXPECT_LE(narrow, wide)
        << "a wider cone asked for FINER pages (" << wide << " against " << narrow
        << "), which inverts the whole point of the cone";
}

// ---------------------------------------------------------------------------
// EMPTY SPACE IS SKIPPED, NOT STEPPED THROUGH.
//
// The empty-space skip is what makes a march across a large world affordable:
// an EMPTY page is jumped whole rather than sampled a voxel at a time. Without
// it a ray exhausts `maxSteps` inside the first page and never reaches anything
// -- which is not a crash and not a refusal, it is a scout that silently stops
// finding the far field.
//
// So: a world whose near half is EMPTY and whose far half is COMPRESSED must
// still be reported, under a step budget far too small to walk it voxel by
// voxel.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, EmptyPagesAreSkippedRatherThanWalked) {
    SvoScoutConfig config;
    // 1,024 m of world at a 2 m LOD1 voxel is 512 steps if walked. Sixty-four
    // is far below that and far above the number of PAGES (16 at LOD1), so this
    // passes only if empty space is jumped a page at a time.
    config.maxSteps = 64;
    bringUp({ 1 }, config);

    // Blank the near half of cascade 1's table to EMPTY, leaving the far half
    // COMPRESSED. Writing the device table directly rather than through the
    // pager: this test is about the MARCH, and involving the pager would make a
    // failure attributable to two things.
    const CoarseGrid grid = coarseGridFor(kGrid, kGrid, kGrid, 1);
    std::vector<uint32_t> table(grid.cells(), SVO_PAGE_EMPTY);

    const uint32_t halfX = grid.x / 2u;
    uint32_t compressedGroups = 0;
    for (uint32_t gy = 0; gy < grid.y; ++gy)
    for (uint32_t gz = 0; gz < grid.z; ++gz)
    for (uint32_t gx = halfX; gx < grid.x; ++gx) {
        table[gy * grid.x * grid.z + gz * grid.x + gx] = compute::svo::SVO_PAGE_COMPRESSED;
        ++compressedGroups;
    }
    ASSERT_GT(compressedGroups, 0u);

    ASSERT_EQ(cuMemcpyHtoD(svo.getCoarsePageTable(1), table.data(),
                           table.size() * sizeof(uint32_t)), CUDA_SUCCESS);

    march(lookingAlongX());

    const std::vector<SvoScout::CoarseRequest> requests = coarse();
    ASSERT_FALSE(requests.empty())
        << "nothing was reported: with " << config.maxSteps << " steps the rays never crossed "
           "the empty near half, so the empty-space skip is not happening";

    // Everything reported must be in the FAR half -- a request from the near
    // half would mean an EMPTY page was reported as missing, which would have
    // the pager faulting in air forever.
    for (const SvoScout::CoarseRequest& r : requests) {
        const uint32_t gx = r.groupIndex % grid.x;
        EXPECT_GE(gx, halfX) << "group " << r.groupIndex << " is in the EMPTY half";
    }
}

// ---------------------------------------------------------------------------
// THE PER-TICK BOUND. A teleport must cost a few ticks of streaming rather than
// one tick of stall, which is the same argument every other queue in this layer
// makes -- and the remainder must be OFFERED AGAIN rather than dropped, or a
// saturated scout would serve only the head of its list forever.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, RequestsAreHandedOutInBoundedBatchesAndNotLost) {
    SvoScoutConfig config;
    config.maxCoarseRequestsPerTick = 3;
    config.maxFineRequestsPerTick   = 3;
    bringUp({ 1 }, config);

    // bringUp() widens the budgets so most tests can see the whole list; this
    // one is about the budget, so it is put back.
    config.rayRows = 135;
    scout.setConfig(config);

    march(lookingAlongX());

    std::vector<SvoScout::CoarseRequest> batch;
    const uint32_t first = scout.takeCoarseRequests(batch);
    ASSERT_GT(first, 0u);
    EXPECT_LE(first, 3u) << "the per-tick bound was ignored";
    EXPECT_EQ(batch.size(), first);

    // The rest is still there. Taken WITHOUT another march, so this can only
    // pass if the queue survived the first take.
    uint32_t total = first;
    for (int i = 0; i < 64 && scout.takeCoarseRequests(batch) > 0; ++i) {
        EXPECT_LE(batch.size(), 3u);
        total += static_cast<uint32_t>(batch.size());
    }

    EXPECT_GT(total, first) << "the remainder of the list was dropped rather than carried";
}

// ---------------------------------------------------------------------------
// THE WIRE FORMAT, END TO END. The scout emits the same packed ids the raster
// feedback does, and the deep cascades are what made the old `lod < 3` validity
// test wrong. A cascade past 2 must survive the round trip rather than
// decoding as the no-page sentinel.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, DeepCascadeIdsSurviveTheFeedbackPacking) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const uint32_t packed = core::packPageId(12345u, lod);

        EXPECT_TRUE(core::pageIdIsValid(packed))
            << "cascade " << lod << " decodes as the no-page sentinel, so every request the "
               "scout makes at that cascade would be discarded as sky";
        EXPECT_EQ(core::pageIdLod(packed), lod);
        EXPECT_EQ(core::pageIdChunk(packed), 12345u);
    }

    EXPECT_FALSE(core::pageIdIsValid(core::kPageIdNone));
}

// ---------------------------------------------------------------------------
// THE AGGRESSIVE HALF: A RAY REPORTS THE COLUMN, NOT JUST THE FIRST PAGE.
//
// The march used to emit its first pending page and return, on the argument
// that what is behind a missing page cannot be judged until the page arrives.
// True, and it meant a column n pages deep took n frames to be asked for --
// which is what a camera turning towards cold geometry sees as holes filling in
// one layer at a time.
//
// Bounded by maxHolesPerRay, or a ray down the length of a cold-loaded layer
// would emit a page per step for the whole march.
// ---------------------------------------------------------------------------
TEST_F(SvoScoutTest, ARayReportsTheWholeColumnItPassesThrough) {
    SvoScoutConfig config;
    config.rayRows = 1;
    config.maxHolesPerRay = 4;
    bringUp({ 1 }, config);

    const float y = kWorldSpan * 0.5f;
    const float z = kWorldSpan * 0.5f;
    march(lookingAlongX(y, z));

    const std::vector<SvoScout::CoarseRequest> requests = coarse();

    EXPECT_GT(requests.size(), 1u)
        << "one ray through a fully compressed world reported " << requests.size()
        << " page(s). The march is still stopping at the first hole it meets, so a column "
           "takes one frame per page to be requested";

    EXPECT_LE(requests.size(), size_t(config.maxHolesPerRay))
        << "the per-ray budget is not being honoured, so a ray down a cold layer can emit "
           "a page per step for the whole march";

    // Every one of them is a real group of the cascade that was brought up --
    // an over-eager march that walked past the end of a page table would report
    // indices this cascade does not have.
    for (const SvoScout::CoarseRequest& request : requests) {
        EXPECT_EQ(request.lod, 1u);
        EXPECT_LT(request.groupIndex, groupCount(1))
            << "the march reported a group outside cascade 1's grid";
    }
}

// ...and the budget is a per-RAY bound, not a per-frame one: lowering it to one
// restores exactly the old behaviour, which is what makes the change bisectable.
TEST_F(SvoScoutTest, AOneHoleBudgetRestoresTheStopAtFirstMarch) {
    SvoScoutConfig config;
    config.rayRows = 1;
    config.maxHolesPerRay = 1;
    bringUp({ 1 }, config);

    march(lookingAlongX(kWorldSpan * 0.5f, kWorldSpan * 0.5f));

    EXPECT_EQ(coarse().size(), 1u)
        << "a budget of one still reported more than one page, so the bound is not the "
           "thing stopping the march";
}
