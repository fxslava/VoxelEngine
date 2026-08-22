/**
 * @file test_mesh_eviction_governor.cpp
 * @brief HARD LOD PRIORITY: coverage is never surrendered while detail remains.
 *
 * ══ WHAT THIS SUITE EXISTS TO PREVENT ══════════════════════════════════════
 *
 * The geometry cache must mirror the density path's coarse-to-fine priority.
 * Spatial COVERAGE (LOD1, LOD2 -- the horizon) outranks local DETAIL (LOD0 --
 * the close-up), because the two fail in different currencies: losing detail is
 * a blurry surface, losing coverage is a hole in the world.
 *
 * Every assertion below was written against a governor that did NOT enforce
 * this. The shipped sweep was visibility-major -- all cascades of the invisible
 * set, then all cascades of the visible set -- so an invisible LOD1 group run
 * was surrendered while visible LOD0 detail was still resident. Measured on
 * Big.scene at an 85% ceiling: 767 LOD0 runs AND 25 LOD1 group runs taken, and
 * a LOD1 run covers up to eight chunks.
 *
 * DEVICE-FREE. MeshResolution's record table and planMeshBudget() are both pure
 * bookkeeping, so the whole governor is exercised without a GPU -- which is what
 * makes this a plain ctest entry and what lets it assert on eviction ORDER
 * rather than on a picture.
 *
 * ⚠️ AND IT DOES NOT USE THE HEADLESS EDITOR, DELIBERATELY. RULE A visibility
 * comes from the PageID readback, which reports a handful of chunks or none at
 * all on a static camera -- so "every chunk is invisible" and the ranking the
 * governor exists to apply is untestable there. setVisibleChunks() is called
 * directly here, which is the mock feedback buffer.
 */

#include <gtest/gtest.h>

#include "compute/memory/meshBudget.h"
#include "compute/svo/meshResolution.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

using compute::render::MeshResolution;
using compute::render::MeshRun;
using compute::render::PendingResolution;
using compute::render::ReleasedRun;
using compute::svo::SVO_MAX_LODS;

namespace {

    // A world big enough that the resident set cannot fit, and shaped so the
    // three cascades are separable in the assertions: 16x1x16 chunks.
    constexpr uint32_t kGridX = 16, kGridY = 1, kGridZ = 16;

    uint32_t macroOf(uint32_t cx, uint32_t cz) { return cz * kGridX + cx; }

    MeshRun runOf(uint32_t vertices) {
        MeshRun run;
        run.firstVertex = 0;
        run.vertexCount = vertices;
        run.capacity    = vertices;
        return run;
    }

    /// Publishes one cascade's run for a chunk.
    void publish(MeshResolution& resolution, uint32_t cx, uint32_t cz,
                 uint32_t lod, uint32_t vertices) {
        PendingResolution pending;
        pending.macroIdx = macroOf(cx, cz);
        pending.cx = cx; pending.cy = 0; pending.cz = cz;
        pending.generation = 1;
        pending.lodMask = static_cast<uint16_t>(1u << lod);
        pending.lod[lod] = runOf(vertices);

        std::vector<ReleasedRun> released;
        resolution.publish(pending, released);
    }

    /// The grid the draw side descends: cascades 1 and 2 cover GROUPS, so a run
    /// there is coverage for many chunks rather than detail for one.
    MeshResolution::CoarseDrawGrid coarseGrid() {
        MeshResolution::CoarseDrawGrid grid;
        grid.gridX = kGridX; grid.gridY = kGridY; grid.gridZ = kGridZ;
        grid.coarse[0] = false;
        grid.coarse[1] = true;
        grid.coarse[2] = true;
        return grid;
    }

    /// Per-cascade vertex totals the record table currently holds.
    struct Held {
        uint64_t byLod[SVO_MAX_LODS] = {0};
        uint32_t chunksByLod[SVO_MAX_LODS] = {0};

        uint64_t total() const {
            uint64_t sum = 0;
            for (uint64_t v : byLod) sum += v;
            return sum;
        }
    };

    Held heldBy(const MeshResolution& resolution) {
        Held held;
        for (const auto& [macroIdx, record] : resolution.records()) {
            (void)macroIdx;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (!record.lod[lod].valid()) continue;
                held.byLod[lod] += record.lod[lod].vertexCount;
                ++held.chunksByLod[lod];
            }
        }
        return held;
    }

    // Per-chunk vertex costs. LOD0 is the expensive one, which is what makes the
    // ordering matter: surrendering coverage frees almost nothing.
    constexpr uint32_t kLod0Vertices = 20000;
    constexpr uint32_t kLod1Vertices = 6000;
    constexpr uint32_t kLod2Vertices = 2000;

    /// A world with detail everywhere and coverage on the group anchors.
    ///
    /// 256 chunks x 20,000 = 5.12M vertices of LOD0, plus 64 LOD1 anchors and 16
    /// LOD2 anchors. Over 20M vertices once the pressure multiplier below is
    /// applied by the ceiling rather than by the content.
    void buildWorld(MeshResolution& resolution) {
        for (uint32_t cz = 0; cz < kGridZ; ++cz) {
            for (uint32_t cx = 0; cx < kGridX; ++cx) {
                publish(resolution, cx, cz, 0, kLod0Vertices);

                // Group anchors only: a LOD1 group is 2x2 in this grid and a
                // LOD2 group 4x4, and the run lives on the anchor.
                if ((cx % 2) == 0 && (cz % 2) == 0) publish(resolution, cx, cz, 1, kLod1Vertices);
                if ((cx % 4) == 0 && (cz % 4) == 0) publish(resolution, cx, cz, 2, kLod2Vertices);
            }
        }
    }

    /// Rings that demand nothing by distance, so the ONLY thing that frees
    /// anything is the vertex ceiling. That isolates the sweep from the demotion
    /// stage, which is a different policy with its own guard.
    compute::memory::MeshBudgetRings ceilingOnly(uint64_t budgetVertices) {
        compute::memory::MeshBudgetRings rings;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            rings.lodMaxDistance[lod] = 1.0e9f;   // every chunk may hold LOD0
        }
        rings.budgetVertices = budgetVertices;
        return rings;
    }

} // namespace

// ===========================================================================
// COVERAGE IMMUNITY
// ===========================================================================

// The headline claim. Under a ceiling that cannot hold the world, every LOD1 and
// LOD2 run survives and the whole shortfall is taken out of LOD0.
//
// A governor that ranks by visibility first fails this: it surrenders the
// invisible set's coarse runs before it has touched the visible set's detail.
TEST(MeshEvictionGovernorTest, CoverageSurvivesAnyPressureThatDetailCanAbsorb) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);
    ASSERT_GT(before.byLod[0], 0u);
    ASSERT_GT(before.byLod[1], 0u);
    ASSERT_GT(before.byLod[2], 0u);

    // A ceiling that fits the coverage several times over but nowhere near the
    // detail: the shortfall is entirely fundable out of LOD0.
    const uint64_t ceiling = before.byLod[1] + before.byLod[2] + (before.byLod[0] / 4);
    ASSERT_LT(ceiling, before.total());

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released, coarseGrid());

    const Held after = heldBy(resolution);

    EXPECT_EQ(after.byLod[1], before.byLod[1])
        << "LOD1 coverage was surrendered while LOD0 detail was still resident";
    EXPECT_EQ(after.byLod[2], before.byLod[2])
        << "LOD2 coverage was surrendered while LOD0 detail was still resident";
    EXPECT_LT(after.byLod[0], before.byLod[0]) << "the ceiling freed nothing at all";
    EXPECT_LE(after.total(), ceiling) << "the ceiling was not met";
}

// ===========================================================================
// HARD LOD ISOLATION
// ===========================================================================

// The rule stated as an invariant over the RELEASE STREAM rather than over the
// end state: no LOD1-or-coarser run may be released while any LOD0 run is still
// held. This is what catches a sweep that interleaves cascades -- an end-state
// assertion can pass by luck when the shortfall happens to be small.
TEST(MeshEvictionGovernorTest, NoCoarseRunIsTakenWhileAnyDetailRemains) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);

    // Brutal: below even the coverage, so the sweep is forced through LOD0
    // entirely and into the coarse cascades. That is the case where the ORDER is
    // the only thing left to get right.
    const uint64_t ceiling = before.byLod[2] / 2;

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released, coarseGrid());

    // Replay the release stream against the starting inventory.
    uint32_t lod0Remaining = before.chunksByLod[0];
    for (const ReleasedRun& run : released) {
        if (run.lod == 0) {
            ASSERT_GT(lod0Remaining, 0u) << "more LOD0 runs released than were ever held";
            --lod0Remaining;
            continue;
        }

        EXPECT_EQ(lod0Remaining, 0u)
            << "a LOD" << run.lod << " run was released with " << lod0Remaining
            << " LOD0 runs still resident -- coverage surrendered to keep detail";
    }
}

// ...and the same rule one level up: LOD2 is not touched while any LOD1 remains.
TEST(MeshEvictionGovernorTest, TheCoarsestCascadeIsTheLastThingSurrendered) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);
    const uint64_t ceiling = before.byLod[2] / 2;

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released, coarseGrid());

    uint32_t lod1Remaining = before.chunksByLod[1];
    for (const ReleasedRun& run : released) {
        if (run.lod == 1) {
            ASSERT_GT(lod1Remaining, 0u);
            --lod1Remaining;
            continue;
        }
        if (run.lod < 2) continue;

        EXPECT_EQ(lod1Remaining, 0u)
            << "a LOD" << run.lod << " run was released with " << lod1Remaining
            << " LOD1 runs still resident";
    }
}

// ===========================================================================
// ORDERLY LOD0 EVICTION
// ===========================================================================

// Within a cascade the order is furthest-first, so the detail that goes is the
// detail the camera is least likely to be looking at. Asserted as a comparison
// of MEANS rather than a strict ordering: the sweep stops the moment the ceiling
// is met, so the tail is whatever happened to be left.
TEST(MeshEvictionGovernorTest, FarFieldDetailIsSurrenderedBeforeNearFieldDetail) {
    MeshResolution resolution;
    buildWorld(resolution);

    const Held before = heldBy(resolution);

    // Free about half the detail, so there is a clear kept set and a clear
    // released set to compare.
    const uint64_t ceiling = before.byLod[1] + before.byLod[2] + (before.byLod[0] / 2);

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released, coarseGrid());
    ASSERT_FALSE(released.empty());

    // The camera sits at the origin corner, so distance grows with cx and cz.
    const auto distanceOf = [](uint32_t macroIdx) {
        const uint32_t cx = macroIdx % kGridX;
        const uint32_t cz = macroIdx / kGridX;
        return static_cast<double>(cx) * cx + static_cast<double>(cz) * cz;
    };

    double releasedMean = 0.0;
    uint32_t releasedCount = 0;
    for (const ReleasedRun& run : released) {
        if (run.lod != 0) continue;
        releasedMean += distanceOf(run.macroIdx);
        ++releasedCount;
    }
    ASSERT_GT(releasedCount, 0u);
    releasedMean /= releasedCount;

    double keptMean = 0.0;
    uint32_t keptCount = 0;
    for (const auto& [macroIdx, record] : resolution.records()) {
        if (!record.lod[0].valid()) continue;
        keptMean += distanceOf(macroIdx);
        ++keptCount;
    }
    ASSERT_GT(keptCount, 0u);
    keptMean /= keptCount;

    EXPECT_GT(releasedMean, keptMean)
        << "the governor surrendered NEAR detail and kept FAR detail";
}

// ===========================================================================
// THE CASE THE OTHER FOUR CANNOT REACH
// ===========================================================================

// THE ONE THAT FAILS UNDER A VISIBILITY-MAJOR SWEEP, AND THE REASON THIS SUITE
// EXISTS.
//
// Every assertion above is satisfied by an ordering that merely puts coverage
// last WITHIN each visibility class -- invisible detail, invisible coverage,
// visible detail, visible coverage. That ordering still surrenders an INVISIBLE
// LOD1 group run before it touches VISIBLE LOD0 detail, which is the law
// inverted: the group run is the horizon for eight chunks, the LOD0 run is one
// close-up that a coarser cascade already covers.
//
// So the shortfall here is sized deliberately: larger than all the invisible
// detail in the world, and smaller than all the detail. Paying it requires
// reaching past the invisible LOD0 set, and the only two places left to reach
// are visible LOD0 and invisible coverage. Detail must lose.
TEST(MeshEvictionGovernorTest, VisibleDetailIsSurrenderedBeforeInvisibleCoverage) {
    MeshResolution resolution;
    buildWorld(resolution);

    // Half the world is on screen, so half the detail is visible.
    std::vector<uint32_t> visible;
    for (uint32_t cz = 0; cz < kGridZ; ++cz) {
        for (uint32_t cx = 0; cx < kGridX / 2; ++cx) visible.push_back(macroOf(cx, cz));
    }
    resolution.setVisibleChunks(visible.data(), static_cast<uint32_t>(visible.size()));

    const Held before = heldBy(resolution);

    // Every LOD0 run must go -- invisible and visible alike -- and the coverage
    // must still be standing when it has.
    const uint64_t ceiling = before.byLod[1] + before.byLod[2];
    ASSERT_LT(ceiling, before.total());

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released, coarseGrid());

    const Held after = heldBy(resolution);

    EXPECT_EQ(after.byLod[1], before.byLod[1])
        << "an INVISIBLE LOD1 group run was surrendered while VISIBLE LOD0 detail "
           "was still resident -- coverage traded for a close-up";
    EXPECT_EQ(after.byLod[2], before.byLod[2])
        << "an INVISIBLE LOD2 group run was surrendered while VISIBLE LOD0 detail "
           "was still resident";

    for (const ReleasedRun& run : released) {
        EXPECT_EQ(run.lod, 0u)
            << "cascade " << run.lod << " was surrendered while LOD0 detail remained";
    }
}

// ===========================================================================
// RULE A STILL APPLIES -- INSIDE A CASCADE
// ===========================================================================

// Visibility does not outrank the cascade, but it still decides WHICH chunks of
// a cascade go first. Both rules at once: every released run is LOD0 (coverage
// is immune) and the invisible LOD0 chunks go before the visible ones.
TEST(MeshEvictionGovernorTest, WithinACascadeTheInvisibleChunksGoFirst) {
    MeshResolution resolution;
    buildWorld(resolution);

    // The near quarter of the world is on screen. This is the mock feedback
    // buffer: the real one comes from the PageID readback, which a device-free
    // test has no way to drive.
    std::vector<uint32_t> visible;
    for (uint32_t cz = 0; cz < kGridZ / 2; ++cz) {
        for (uint32_t cx = 0; cx < kGridX / 2; ++cx) visible.push_back(macroOf(cx, cz));
    }
    resolution.setVisibleChunks(visible.data(), static_cast<uint32_t>(visible.size()));
    ASSERT_EQ(resolution.visibleChunkCount(), visible.size());

    const std::set<uint32_t> onScreen(visible.begin(), visible.end());
    const Held before = heldBy(resolution);

    // A shortfall small enough that the invisible LOD0 alone can fund it.
    const uint64_t ceiling = before.total() - (kLod0Vertices * 8);

    std::vector<ReleasedRun> released;
    resolution.enforceBudget(0.0f, 0.0f, 0.0f, ceilingOnly(ceiling), released, coarseGrid());
    ASSERT_FALSE(released.empty());

    for (const ReleasedRun& run : released) {
        EXPECT_EQ(run.lod, 0u) << "coverage was taken when invisible detail would have paid";
        EXPECT_EQ(onScreen.count(run.macroIdx), 0u)
            << "chunk " << run.macroIdx << " is on screen and was taken while "
               "invisible detail was still resident";
    }
}
