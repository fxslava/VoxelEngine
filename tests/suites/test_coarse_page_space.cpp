/**
 * @file test_coarse_page_space.cpp
 * @brief The addressing algebra for uniform 32^3 pages covering 1, 8 and 64
 *        chunks.
 *
 * NO DEVICE, and that is the whole reason this module exists separately from
 * the migration that will use it. Every consumer -- the sampler and its second
 * copy in render.cu, the mesher, the bake pipeline's residency and halo sets,
 * MeshResolution's records, buildDrawLists() -- has to agree about which group
 * a chunk belongs to and where that group's anchor is. A disagreement is not a
 * crash and not a refusal: it is real geometry standing in the wrong place,
 * minutes later, with nothing pointing back at the arithmetic.
 *
 * The consumers ARE now pointed at it -- SvoManager's coarse tables, CoarsePager's
 * residency and fill, the bake pipeline's group units and PingPongMeshCache's
 * descent -- so these tests have stopped being a promise and become the thing
 * those four agree through.
 */

#include <gtest/gtest.h>

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgCompiler.h"

#include <cmath>
#include <set>

using namespace compute::svo;

namespace {
    // The editor's live grid. Deliberately the real one: its Y axis is 20,
    // which is a multiple of neither 2 nor 4, and that is exactly the case the
    // ceil division exists for.
    constexpr uint32_t kGx = 128, kGy = 20, kGz = 128;
}

// ---------------------------------------------------------------------------
// The multipliers themselves, which everything else is derived from.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, ACascadesPageCoversTwiceTheWorldPerLevel) {
    EXPECT_EQ(coarseGroupSpan(0), 1u);
    EXPECT_EQ(coarseGroupSpan(1), 2u);
    EXPECT_EQ(coarseGroupSpan(2), 4u);

    EXPECT_EQ(coarseGroupChunks(0), 1u);
    EXPECT_EQ(coarseGroupChunks(1), 8u);
    EXPECT_EQ(coarseGroupChunks(2), 64u);

    // The spatial multiplier applied to AST sampling: 1x, 2x, 4x of the LOD0
    // voxel. At the editor's 0.49 m voxels that is ~0.49 / 0.98 / 1.95 m.
    EXPECT_FLOAT_EQ(coarseWorldStep(1.0f, 0), 1.0f);
    EXPECT_FLOAT_EQ(coarseWorldStep(1.0f, 1), 2.0f);
    EXPECT_FLOAT_EQ(coarseWorldStep(1.0f, 2), 4.0f);

    // ...and the page spans 32, 64 and 128 metres, which is the statement the
    // whole migration is: uniform pages, more world each.
    EXPECT_FLOAT_EQ(coarsePageWorldSpan(1.0f, 0), 32.0f);
    EXPECT_FLOAT_EQ(coarsePageWorldSpan(1.0f, 1), 64.0f);
    EXPECT_FLOAT_EQ(coarsePageWorldSpan(1.0f, 2), 128.0f);

    // Every cascade's page is the same 32 KiB, which is what lets one arena
    // slot serve any of them -- and is why DensityArena needs no change at all.
    EXPECT_EQ(kCoarsePageBytes, SVO_PAGE_VOXELS);
}

// ---------------------------------------------------------------------------
// ⚠️ CEIL DIVISION, AND THE EDITOR'S OWN GRID IS THE CASE THAT NEEDS IT.
// Flooring a 20-chunk Y axis at LOD2 gives 5 groups covering 20 chunks, which
// happens to be exact -- so the test uses an axis where it is NOT, or it would
// pass against the broken form.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, AGridThatIsNotAMultipleOfTheGroupStillFitsEntirely) {
    // 20 / 4 is exact; 129 / 4 is not, and 20 / 8 would not be either.
    const CoarseGrid lod2 = coarseGridFor(129, kGy, 130, 2);
    EXPECT_EQ(lod2.x, 33u) << "129 chunks need 33 groups of 4; flooring loses the last one";
    EXPECT_EQ(lod2.y, 5u);
    EXPECT_EQ(lod2.z, 33u);

    // The chunk at the very end of the axis has to land inside the table. That
    // is the failure flooring produces: a strip of world at the grid's maximum
    // corner with coarse geometry nowhere and no way to page it in.
    const GroupRef last = coarseGroupOf(128, 19, 129, 2, 129, kGy, 130);
    ASSERT_TRUE(last.valid);
    EXPECT_LT(last.index, lod2.cells());
    EXPECT_EQ(last.gx, 32u);

    // LOD0 is the identity: one group per chunk, and the index IS the macro
    // index. Anything else would make the fine cascade a special case.
    const CoarseGrid lod0 = coarseGridFor(kGx, kGy, kGz, 0);
    EXPECT_EQ(lod0.x, kGx);
    EXPECT_EQ(lod0.y, kGy);
    EXPECT_EQ(lod0.z, kGz);

    const GroupRef fine = coarseGroupOf(7, 3, 11, 0, kGx, kGy, kGz);
    ASSERT_TRUE(fine.valid);
    EXPECT_EQ(fine.index, 3u * kGx * kGz + 11u * kGx + 7u)
        << "at LOD0 the group index must be the macro index the page table already uses";
}

// ---------------------------------------------------------------------------
// Every chunk of a group maps to that group, and the group maps back to the
// chunk at its minimum corner. This is the round trip the sampler performs on
// every density read, in both directions.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, EveryChunkOfAGroupResolvesToItAndBackToTheAnchor) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const uint32_t span = coarseGroupSpan(lod);

        for (int32_t cy = 0; cy < 8; ++cy) {
            for (int32_t cz = 0; cz < 9; ++cz) {
                for (int32_t cx = 0; cx < 9; ++cx) {
                    const GroupRef ref = coarseGroupOf(cx, cy, cz, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(ref.valid) << "chunk " << cx << "," << cy << "," << cz;

                    const GroupAnchor anchor =
                        coarseGroupAnchor(ref.index, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(anchor.valid) << "group " << ref.index << " at LOD " << lod;

                    // The anchor is the minimum corner, so the chunk is at a
                    // non-negative offset strictly inside the span. Getting this
                    // backwards is what puts a group's density one page over.
                    EXPECT_GE(cx - anchor.cx, 0);
                    EXPECT_GE(cy - anchor.cy, 0);
                    EXPECT_GE(cz - anchor.cz, 0);
                    EXPECT_LT(static_cast<uint32_t>(cx - anchor.cx), span);
                    EXPECT_LT(static_cast<uint32_t>(cy - anchor.cy), span);
                    EXPECT_LT(static_cast<uint32_t>(cz - anchor.cz), span);

                    // ...and the anchor is itself in the group, which is the
                    // half that a plausible off-by-one still satisfies above.
                    const GroupRef reround =
                        coarseGroupOf(anchor.cx, anchor.cy, anchor.cz, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(reround.valid);
                    EXPECT_EQ(reround.index, ref.index);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exactly coarseGroupChunks() distinct chunks share a group, and no two groups
// share an index. The first is what makes the 64x saving real; the second is
// what makes it safe.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, GroupsPartitionTheGridWithNoOverlapAndNoGaps) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        std::set<uint32_t> seen;
        size_t chunksVisited = 0;

        for (int32_t cy = 0; cy < static_cast<int32_t>(kGy); ++cy) {
            for (int32_t cz = 0; cz < 16; ++cz) {
                for (int32_t cx = 0; cx < 16; ++cx) {
                    const GroupRef ref = coarseGroupOf(cx, cy, cz, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(ref.valid);
                    seen.insert(ref.index);
                    ++chunksVisited;
                }
            }
        }

        // 16x16 chunks over kGy layers, folded by the group span on each axis.
        //
        // ⚠️ CEIL ON EVERY AXIS, WHICH IS WHAT THE DEEP CASCADES EXPOSED. This
        // read `16 / span` on x and z and ceil only on y, which agrees with
        // coarseGroupOf() for every span up to 16 and then says ZERO groups for
        // span 32 and beyond -- while the code correctly answers one. The
        // expectation was wrong, not the arithmetic: a partial group is still a
        // group, which is the whole reason coarseGridFor() ceils, and a span
        // wider than the sampled extent is the ordinary case at cascade 5 and
        // deeper.
        const uint32_t span = coarseGroupSpan(lod);
        const auto ceilDiv = [](uint32_t a, uint32_t b) -> size_t {
            return size_t(a / b) + ((a % b) ? 1u : 0u);
        };
        const size_t expected = ceilDiv(16, span) * ceilDiv(16, span) * ceilDiv(kGy, span);
        EXPECT_EQ(seen.size(), expected)
            << "LOD " << lod << ": " << chunksVisited << " chunks collapsed to " << seen.size()
            << " groups, which is not the " << expected << " the span implies";
    }
}

// ---------------------------------------------------------------------------
// Out-of-grid coordinates are refused rather than wrapped. A negative chunk
// coordinate cast to unsigned becomes something enormous that still passes an
// upper-bound check, which is how a page index ends up naming another chunk's
// memory -- the same trap the PageID shader calls out.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, CoordinatesOutsideTheGridAreRefusedNotWrapped) {
    EXPECT_FALSE(coarseGroupOf(-1, 0, 0, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(0, -1, 0, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(0, 0, -1, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(static_cast<int32_t>(kGx), 0, 0, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(0, static_cast<int32_t>(kGy), 0, 1, kGx, kGy, kGz).valid);

    // A cascade that does not exist, and a group index past the table.
    EXPECT_FALSE(coarseGroupOf(0, 0, 0, SVO_MAX_LODS, kGx, kGy, kGz).valid);
    const size_t cells = coarseTableCells(kGx, kGy, kGz, 2);
    EXPECT_FALSE(coarseGroupAnchor(static_cast<uint32_t>(cells), 2, kGx, kGy, kGz).valid);
    EXPECT_TRUE(coarseGroupAnchor(static_cast<uint32_t>(cells) - 1, 2, kGx, kGy, kGz).valid);
}

// ---------------------------------------------------------------------------
// ⚠️ THE DECISION THIS MODULE EXISTS TO MAKE ARITHMETIC RATHER THAN ARGUMENT.
//
// §0.8.5 put the shared-index design's cost at 476 MiB of mostly-unused VRAM
// and recommended against it on that basis. The developer took the same
// decision in shift 18. Both numbers are asserted here, so a later change that
// quietly made sharing look cheap would have to argue with a test.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, SeparateCoarsePoolsAreWhatSavesTheHalfGigabyte) {
    // ⚠️ THE THREE-CASCADE CHAIN, PRICED EXPLICITLY. This is the decision
    // record: 476 MiB is the figure §0.8.5 argued against the shared design on
    // and the one the developer decided against in shift 18. Pricing the
    // SHIPPED chain here instead would give a much larger number and would read
    // as the record drifting rather than as the chain getting deeper -- so both
    // are asserted, and this one is pinned at three cascades forever.
    size_t shared = 0, separate = 0;
    coarsePoolComparison(/*slots*/ 8192, shared, separate, /*cascades*/ 3);

    // 8192 slots x 3 pools x 32 KiB.
    EXPECT_EQ(shared, 768ull * 1024ull * 1024ull);

    // The fine pool (256 MiB) plus one page per GROUP the residency spans:
    // 8192/8 for LOD1 and 8192/64 for LOD2.
    const size_t expected = (8192ull + 1024ull + 128ull) * 32768ull;
    EXPECT_EQ(separate, expected);

    const size_t savedMiB = (shared - separate) / (1024ull * 1024ull);
    EXPECT_EQ(savedMiB, 476u)
        << "the shared-index design's overhead is no longer 476 MiB, which is the figure "
           "§0.8.5 recommended against it on and the one the developer decided against";

    // And the page count, which is the far field's real prize: 64x fewer LOD2
    // pages for the same coverage.
    const size_t fine   = coarseTableCells(kGx, kGy, kGz, 0);
    const size_t coarse = coarseTableCells(kGx, kGy, kGz, 2);
    EXPECT_EQ(fine, size_t(kGx) * kGy * kGz);
    EXPECT_LE(coarse * 64u, fine + 64u * 64u)
        << "a LOD2 table should be ~1/64th of the fine one; it is " << coarse << " against " << fine;
}

// ---------------------------------------------------------------------------
// ⚠️ AND THE DEEP CHAIN IS THE SAME ARGUMENT, MORE SO.
//
// The shared-index design is LINEAR in the cascade count -- every slot reserves
// a full 32 KiB page in every pool -- so deepening the chain from three to
// eleven makes it 3.7x worse. The separate design's per-cascade term falls 8x a
// level, so the eight new cascades add well under a tenth of what cascade 1
// alone costs, and past the point where the whole residency fits in one group
// a cascade costs exactly ONE page however many more there are.
//
// That convergence is what makes "extend the chain to LOD10" a constant rather
// than a design, and it is asserted rather than asserted-about.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, TheDeepChainConvergesInsteadOfCompounding) {
    size_t sharedAt3 = 0, separateAt3 = 0;
    coarsePoolComparison(/*slots*/ 8192, sharedAt3, separateAt3, /*cascades*/ 3);

    size_t sharedAtMax = 0, separateAtMax = 0;
    coarsePoolComparison(/*slots*/ 8192, sharedAtMax, separateAtMax, SVO_MAX_LODS);

    // The shared design pays in full for every cascade added.
    EXPECT_EQ(sharedAtMax, sharedAt3 / 3ull * SVO_MAX_LODS);

    // The separate one barely notices: cascades 3..10 together cost less than
    // cascade 1 did on its own (8192/8 = 1024 pages).
    const size_t addedPages = (separateAtMax - separateAt3) / 32768ull;
    EXPECT_GT(addedPages, 0u) << "the deep cascades must cost SOMETHING, or they are not there";
    EXPECT_LT(addedPages, 1024u)
        << "cascades 3.." << (SVO_MAX_LODS - 1) << " added " << addedPages
        << " pages, which is more than cascade 1 costs on its own -- the 8x-a-level "
           "decay that makes a deep chain affordable is not happening";

    // ...and the tail really does bottom out at one page per cascade. Every
    // cascade whose group covers more chunks than the residency has slots must
    // cost exactly one, or the schedule is sized by something other than
    // coverage.
    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        if (coarseGroupChunks(lod) < 8192u) continue;

        size_t sharedHere = 0, thisMany = 0, oneFewer = 0, unused = 0;
        coarsePoolComparison(8192, sharedHere, thisMany, lod + 1);
        coarsePoolComparison(8192, unused,     oneFewer, lod);

        EXPECT_EQ((thisMany - oneFewer) / 32768ull, 1u)
            << "cascade " << lod << " covers " << coarseGroupChunks(lod)
            << " chunks per group, which is past the residency -- it must cost one page";
    }
}

// ===========================================================================
// THE VOXEL-SPACE HALF -- WHAT THE SAMPLER WILL DO
//
// Everything above is about CHUNKS. These are about the mapping the sampler
// actually performs, which is over a different grid and is the one whose
// mistakes are invisible: a wrong group index does not crash and does not
// refuse, it reads another part of the world's density and meshes it where
// nobody authored anything.
// ===========================================================================

// ⚠️ THE LOAD-BEARING FACT OF THE WHOLE MIGRATION, ASSERTED RATHER THAN ASSUMED.
//
// If the global voxel grid changed size, every caller that computes a voxel
// coordinate would have to be re-derived and the migration really would be a
// rewrite of the sampler's callers as well as of the sampler. It does not
// change: gridX chunks of (32 / 2^l) voxels and ceil(gridX / 2^l) groups of 32
// voxels are the same count, because the SPAN is the same world and the STEP is
// the same metres either way. That is what makes this a change to the second
// half of the sampler's arithmetic only.
TEST(CoarsePageSpaceTest, TheGlobalVoxelGridIsUnchangedByTheMigration) {
    // ⚠️ SVO_LEGACY_LODS, NOT SVO_MAX_LODS, AND THE BOUND IS THE CLAIM'S OWN.
    // "Unchanged" needs a BEFORE to be unchanged from, and only cascades 0..2
    // ever had one -- they are the ones with a per-chunk mip page of
    // SVO_LOD_DIM[lod] voxels. Cascade 3 and deeper have never existed in any
    // other form, so there is nothing here for them to agree with; what they
    // must satisfy is the doubling below, which is asserted separately.
    for (uint32_t lod = 0; lod < SVO_LEGACY_LODS; ++lod) {
        const CoarseVoxelGrid after = coarseVoxelGrid(kGx, kGy, kGz, lod);

        // What the engine had before the migration: gridX chunks x
        // SVO_LOD_DIM[lod] voxels.
        EXPECT_EQ(after.x, kGx * SVO_LOD_DIM[lod]) << "cascade " << lod;
        EXPECT_EQ(after.z, kGz * SVO_LOD_DIM[lod]) << "cascade " << lod;

        // ...except on an axis the group span does not divide, where ceil
        // division buys voxels PAST the authored world. That is deliberate: the
        // final group covers real chunks and some empty space, and flooring
        // instead would leave a strip at the maximum corner with no coarse page
        // at all. So the coarse grid is never SMALLER, and never larger by a
        // whole page.
        EXPECT_GE(after.y, kGy * SVO_LOD_DIM[lod]) << "cascade " << lod;
        EXPECT_LT(after.y - kGy * SVO_LOD_DIM[lod], kCoarsePageDim) << "cascade " << lod;
    }

    // kGy is 20, which divides by both 2 and 4 -- so the paragraph above would
    // pass on this grid against a FLOORING implementation. An axis that is
    // genuinely ragged is what makes the claim mean something.
    const CoarseVoxelGrid ragged = coarseVoxelGrid(129, 129, 129, 2);
    EXPECT_EQ(ragged.x, 33u * kCoarsePageDim)
        << "129 chunks at LOD2 needs 33 groups; flooring to 32 loses the last chunk";
}

// ---------------------------------------------------------------------------
// ⚠️ AND WHAT THE DEEP CASCADES HAVE INSTEAD: the world spans the SAME METRES
// at every cascade, in half as many voxels each level.
//
// This is the statement the legacy comparison above was making for cascades
// 0..2, freed of the per-chunk mip page it happened to be spelled in terms of.
// It is what makes "one page covers 2^lod chunks" and "one voxel covers 2^lod
// LOD0 voxels" the same fact, and it is the one a caller computing a voxel
// coordinate at cascade 7 depends on.
//
// A grid whose axes are ragged at several levels, so that no accidental
// divisibility can carry a wrong formula through.
// ---------------------------------------------------------------------------
TEST(CoarsePageSpaceTest, EveryCascadeSpansTheSameWorldInHalfTheVoxels) {
    constexpr uint32_t gx = 130, gy = 21, gz = 67;

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const CoarseVoxelGrid grid = coarseVoxelGrid(gx, gy, gz, lod);
        const uint32_t span = coarseGroupSpan(lod);

        // The authored world in cascade-lod voxels, rounded up to whole pages.
        // Never SMALLER than the world, and never larger by a whole page -- the
        // ceil-division slack is at most one page on each axis, and it is what
        // stops the maximum corner having no coarse page at all.
        const auto expectAxis = [&](uint32_t voxels, uint32_t chunks, const char* axis) {
            const uint32_t authored = (chunks * kCoarsePageDim + span - 1u) / span;
            EXPECT_GE(voxels, authored) << "cascade " << lod << ", axis " << axis;
            EXPECT_LT(voxels - authored, kCoarsePageDim) << "cascade " << lod << ", axis " << axis;
        };

        expectAxis(grid.x, gx, "x");
        expectAxis(grid.y, gy, "y");
        expectAxis(grid.z, gz, "z");
    }
}

// ⚠️ THE CROSS-CHECK, AND IT IS WHY THE VOXEL HALF IS IN THIS MODULE AT ALL.
//
// There are now two independent routes from a place in the world to a coarse
// page: through the CHUNK (coarseGroupOf -- what the bake's job unit, its halo
// and its residency set will use) and through the VOXEL (coarseSampleAt -- what
// the sampler and the mesher will use). Every consumer picks one.
//
// If the two ever disagree, the mesher reads one page while the pipeline pinned
// another, and what appears on screen is a different chunk's geometry standing
// in this chunk's place. Shift 11 and shift 14 each spent most of a session on
// exactly that shape of bug, and §0.8.5 names it as the worst this codebase has.
//
// So: for every voxel, the group its VOXEL coordinate resolves to must be the
// group of the CHUNK that voxel physically lies in.
TEST(CoarsePageSpaceTest, TheVoxelRouteAndTheChunkRouteNameTheSameGroup) {
    // Small enough to walk exhaustively, and ragged on every axis so that no
    // accidental divisibility can carry a wrong formula through.
    constexpr uint32_t gx = 5, gy = 3, gz = 7;

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const CoarseVoxelGrid voxels = coarseVoxelGrid(gx, gy, gz, lod);
        const uint32_t span = coarseGroupSpan(lod);
        uint32_t checked = 0;

        for (uint32_t vy = 0; vy < voxels.y; ++vy)
        for (uint32_t vz = 0; vz < voxels.z; ++vz)
        for (uint32_t vx = 0; vx < voxels.x; ++vx) {
            const CoarseSample s = coarseSampleAt((int32_t)vx, (int32_t)vy, (int32_t)vz,
                                                  lod, gx, gy, gz);
            ASSERT_TRUE(s.valid) << "cascade " << lod << ": voxel " << vx << "," << vy << ","
                                 << vz << " inside the cascade's own grid was refused";

            // The chunk this voxel lies in, at THIS cascade's resolution.
            //
            // ⚠️ `vx * span / 32`, NOT `vx / SVO_LOD_DIM[lod]`. The two agree
            // for cascades 0..2 and the second one stops existing after that:
            // SVO_LOD_DIM is the legacy per-chunk MIP dimension, it has three
            // entries, and 32 / 2^lod goes below one voxel at cascade 5 -- past
            // which a single cascade voxel spans more than a whole chunk and
            // "divide by the voxels per chunk" is not a mapping any more.
            //
            // Multiplying instead is the general form: a cascade voxel is
            // `span` LOD0 voxels across, a chunk is 32, so the chunk containing
            // this voxel's minimum corner is (vx * span) / 32 at every cascade.
            const uint32_t cx = (vx * span) / kCoarsePageDim;
            const uint32_t cy = (vy * span) / kCoarsePageDim;
            const uint32_t cz = (vz * span) / kCoarsePageDim;

            // Voxels past the authored world exist -- see the ceil note above --
            // and have no chunk to be compared against. Not a disagreement.
            if (cx >= gx || cy >= gy || cz >= gz) continue;

            const GroupRef ref = coarseGroupOf((int32_t)cx, (int32_t)cy, (int32_t)cz,
                                               lod, gx, gy, gz);
            ASSERT_TRUE(ref.valid);
            ASSERT_EQ(s.groupIndex, ref.index)
                << "cascade " << lod << ", voxel (" << vx << "," << vy << "," << vz
                << ") resolves to group " << s.groupIndex << ", but the chunk it lies in ("
                << cx << "," << cy << "," << cz << ") is in group " << ref.index;
            ++checked;
        }
        ASSERT_GT(checked, 0u) << "cascade " << lod << " compared nothing";
    }
}

// The local coordinate, and that it partitions the page EXACTLY. Every voxel of
// a group must land on a distinct offset inside 32^3, and together they must
// fill it -- a mapping that merely never collided could still leave half of
// every page unreachable, which is a world that meshes at half density with no
// error anywhere.
TEST(CoarsePageSpaceTest, AGroupsVoxelsFillItsPageExactlyOnce) {
    constexpr uint32_t gx = 4, gy = 4, gz = 4;
    constexpr uint32_t lod = 1;
    constexpr uint32_t pageVoxels = kCoarsePageDim * kCoarsePageDim * kCoarsePageDim;

    const CoarseVoxelGrid voxels = coarseVoxelGrid(gx, gy, gz, lod);
    std::set<uint64_t> seen;   // (group, localIndex) pairs, flattened

    for (uint32_t vy = 0; vy < voxels.y; ++vy)
    for (uint32_t vz = 0; vz < voxels.z; ++vz)
    for (uint32_t vx = 0; vx < voxels.x; ++vx) {
        const CoarseSample s = coarseSampleAt((int32_t)vx, (int32_t)vy, (int32_t)vz,
                                              lod, gx, gy, gz);
        ASSERT_TRUE(s.valid);
        ASSERT_LT(s.localIndex, pageVoxels);

        // The pool's own y-major-then-z-then-x order, spelled here independently
        // of the implementation so the two have to agree.
        EXPECT_EQ(s.localIndex,
                  s.ly * kCoarsePageDim * kCoarsePageDim + s.lz * kCoarsePageDim + s.lx);

        ASSERT_TRUE(seen.insert((uint64_t)s.groupIndex * pageVoxels + s.localIndex).second)
            << "two voxels share one address in group " << s.groupIndex;
    }

    EXPECT_EQ(seen.size(), coarseTableCells(gx, gy, gz, lod) * pageVoxels)
        << "the groups' pages are not completely covered";
}

// Negative coordinates are the ORDINARY case here and not a defensive
// afterthought: the mesher samples gx-1 at a chunk's lower boundary. A negative
// cast to unsigned wraps to something enormous that still passes an upper-bound
// check, which is a real page index computed from a place outside the world.
TEST(CoarsePageSpaceTest, ANegativeVoxelIsRefusedBeforeTheDivide) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        EXPECT_FALSE(coarseSampleAt(-1, 0, 0, lod, kGx, kGy, kGz).valid);
        EXPECT_FALSE(coarseSampleAt(0, -1, 0, lod, kGx, kGy, kGz).valid);
        EXPECT_FALSE(coarseSampleAt(0, 0, -1, lod, kGx, kGy, kGz).valid);

        // ...and the far side, which is the bound ceil division moved.
        const CoarseVoxelGrid v = coarseVoxelGrid(kGx, kGy, kGz, lod);
        EXPECT_FALSE(coarseSampleAt((int32_t)v.x, 0, 0, lod, kGx, kGy, kGz).valid);
        EXPECT_TRUE (coarseSampleAt((int32_t)v.x - 1, 0, 0, lod, kGx, kGy, kGz).valid);
    }
}

// ===========================================================================
// THE FILL SUBSTITUTION
// ===========================================================================

// ⚠️ THE ONE SUBSTITUTION WITH A PLAUSIBLE WRONG ANSWER.
//
// csg_eval_chunk_kernel multiplies ChunkParams::c{x,y,z} by lodDim, so a coarse
// fill wants the GROUP INDEX there. Passing the group's ANCHOR CHUNK -- which is
// group * span, and is what every other function in this module hands out -- puts
// the page `span` times too far from the world origin. At LOD2 that is four
// times: group 0 is right, group 1 is three pages out, and the error grows with
// distance from the origin, which reads exactly like a broken LOD transition and
// is not one.
//
// So the fill's world origin is derived BOTH ways and the two must agree:
// through the group (what the kernel will compute) and through the anchor chunk
// at the base voxel size (what the rest of the engine already computes).
TEST(CoarsePageSpaceTest, TheFillsWorldOriginMatchesTheAnchorChunks) {
    constexpr float worldMin  = -512.0f;
    constexpr float baseVoxel = 1.0f;

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const size_t cells = coarseTableCells(kGx, kGy, kGz, lod);
        ASSERT_GT(cells, 0u);

        // The fixed probes are skipped where the cascade does not have that many
        // groups -- a deep cascade over this grid is a handful of groups and at
        // LOD10 it is exactly one, which is the chain bottoming out rather than
        // a gap. `cells - 1` always exists, so every cascade is still probed.
        for (uint32_t g : { 0u, 1u, 7u, (uint32_t)(cells / 2), (uint32_t)(cells - 1) }) {
            if (g >= cells) continue;

            const CoarseFillLaunch fill = coarseFillFor(g, lod, kGx, kGy, kGz, baseVoxel);
            ASSERT_TRUE(fill.valid) << "group " << g << " at cascade " << lod;

            EXPECT_EQ(fill.pageDim, kCoarsePageDim) << "pages are uniform at every cascade";
            EXPECT_FLOAT_EQ(fill.voxelStep, baseVoxel * (float)coarseGroupSpan(lod));

            // Route 1: the kernel's, out of the group index.
            const float viaGroup = coarsePageWorldOrigin(worldMin, fill.gx, baseVoxel, lod);

            // Route 2: the engine's existing one, out of the anchor CHUNK at the
            // base voxel size -- worldMin + cx * 32 * baseVoxelSize.
            const GroupAnchor anchor = coarseGroupAnchor(g, lod, kGx, kGy, kGz);
            ASSERT_TRUE(anchor.valid);
            const float viaChunk = worldMin + (float)anchor.cx * (float)SVO_PAGE_DIM * baseVoxel;

            EXPECT_FLOAT_EQ(viaGroup, viaChunk)
                << "cascade " << lod << ", group " << g << ": the fill would evaluate this page "
                << "somewhere other than where its anchor chunk is. Passing the anchor instead "
                << "of the group index is the way to get exactly this.";

            // And the anchor really is span times the group index -- the
            // relationship that makes confusing the two wrong rather than merely
            // different.
            EXPECT_EQ((uint32_t)anchor.cx, (uint32_t)fill.gx * coarseGroupSpan(lod));
        }
    }
}

TEST(CoarsePageSpaceTest, AFillOutsideTheCascadesTableIsRefused) {
    const size_t cells = coarseTableCells(kGx, kGy, kGz, 2);
    EXPECT_FALSE(coarseFillFor((uint32_t)cells, 2, kGx, kGy, kGz, 1.0f).valid);
    EXPECT_TRUE (coarseFillFor((uint32_t)cells - 1, 2, kGx, kGy, kGz, 1.0f).valid);
    EXPECT_FALSE(coarseFillFor(0, SVO_MAX_LODS, kGx, kGy, kGz, 1.0f).valid);
}

// ===========================================================================
// THE QUERY BOX THE FILL IS COMPILED AGAINST
//
// coarseFillFor() says where the kernel WRITES. csgCoarseQueryBounds() says
// which part of the CSG tree is compiled into the program it runs -- and the two
// have to describe the same volume or the page is pruned against one box and
// evaluated over another. That produces a shape standing where nothing was
// authored, which is the failure this whole module exists to make impossible.
// ===========================================================================

namespace {
    SvoWorldConfig worldFor(uint32_t gx, uint32_t gy, uint32_t gz, float voxel) {
        SvoWorldConfig config;
        config.gridX = gx; config.gridY = gy; config.gridZ = gz;
        config.worldMin = { -100.0f, -20.0f, 40.0f };   // deliberately not the origin
        config.worldMax = { config.worldMin.x + voxel * gx * SVO_PAGE_DIM,
                            config.worldMin.y + voxel * gy * SVO_PAGE_DIM,
                            config.worldMin.z + voxel * gz * SVO_PAGE_DIM };
        return config;
    }
}

// LOD0 IS THE IDENTITY, and the reason it has to be checked is that
// csgCoarseQueryBounds() is a second derivation of a box csgChunkQueryBounds()
// already computes. Two spellings that agree at the cascade where they overlap
// is what makes the coarse one a generalisation rather than a rival.
TEST(CoarsePageSpaceTest, TheCoarseQueryBoxIsTheChunkQueryBoxAtLod0) {
    const SvoWorldConfig config = worldFor(8, 4, 8, 0.5f);

    for (int32_t c = 0; c < 8; ++c) {
        const WorldBounds chunkBox  = csgChunkQueryBounds(config, c, 1, 2);
        const WorldBounds coarseBox = csgCoarseQueryBounds(config, c, 1, 2, 0);

        EXPECT_FLOAT_EQ(coarseBox.min.x, chunkBox.min.x) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.min.y, chunkBox.min.y) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.min.z, chunkBox.min.z) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.max.x, chunkBox.max.x) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.max.y, chunkBox.max.y) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.max.z, chunkBox.max.z) << "at chunk " << c;
    }
}

// ⚠️ THE BOX STARTS WHERE THE FILL STARTS. Both derive a world origin from a
// group index, by different routes -- one through coarsePageWorldOrigin(), the
// other through the group's span -- and the trap is the same one
// coarseFillFor() carries: using the ANCHOR CHUNK, which is `group * span`,
// puts the box `span` times too far out. At LOD2 group 0 is right and group 1 is
// three pages away, which reads as a broken LOD transition rather than as a
// pruning bug.
TEST(CoarsePageSpaceTest, TheCoarseQueryBoxStartsWhereTheFillDoes) {
    constexpr float kVoxel = 0.5f;
    const SvoWorldConfig config = worldFor(16, 8, 16, kVoxel);

    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        const size_t cells = coarseTableCells(16, 8, 16, lod);

        for (uint32_t g = 0; g < cells; ++g) {
            const CoarseFillLaunch fill = coarseFillFor(g, lod, 16, 8, 16, kVoxel);
            ASSERT_TRUE(fill.valid) << "lod " << lod << " group " << g;

            const WorldBounds box = csgCoarseQueryBounds(config, fill.gx, fill.gy, fill.gz, lod);

            // The box's minimum is the page's own origin, pulled back by exactly
            // one voxel OF THIS CASCADE.
            const float step = coarseWorldStep(kVoxel, lod);
            EXPECT_FLOAT_EQ(box.min.x, coarsePageWorldOrigin(config.worldMin.x, fill.gx, kVoxel, lod) - step);
            EXPECT_FLOAT_EQ(box.min.y, coarsePageWorldOrigin(config.worldMin.y, fill.gy, kVoxel, lod) - step);
            EXPECT_FLOAT_EQ(box.min.z, coarsePageWorldOrigin(config.worldMin.z, fill.gz, kVoxel, lod) - step);
        }
    }
}

// ⚠️ THE DILATION SCALES WITH THE CASCADE, and a fixed one-LOD0-voxel dilation
// passes every other test here. The Marching Cubes stencil is one voxel wide in
// VOXELS, so at LOD2 it is four times the world distance it is at LOD0 -- and a
// box dilated too little prunes the nodes the group's own seam is reconstructed
// from. What that leaves is a crack exactly on the group boundaries, 128 m
// apart, which looks like a mesher precision bug and is not one.
TEST(CoarsePageSpaceTest, TheQueryDilationIsOneVoxelOfItsOwnCascade) {
    constexpr float kVoxel = 1.0f;
    const SvoWorldConfig config = worldFor(16, 8, 16, kVoxel);

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const WorldBounds box = csgCoarseQueryBounds(config, 1, 1, 1, lod);

        // Span of the box, minus the page it wraps, is two dilations.
        const float span   = box.max.x - box.min.x;
        const float page   = coarsePageWorldSpan(kVoxel, lod);
        const float dilate = (span - page) * 0.5f;

        EXPECT_NEAR(dilate, coarseWorldStep(kVoxel, lod), 1.0e-4f)
            << "cascade " << lod << " is dilated by the wrong voxel";
    }

    // ...stated as the comparison that a fixed dilation fails: LOD2's is four
    // times LOD0's, not equal to it.
    const WorldBounds fine   = csgCoarseQueryBounds(config, 1, 1, 1, 0);
    const WorldBounds coarse = csgCoarseQueryBounds(config, 1, 1, 1, 2);

    const float fineDilate   = (fine.max.x - fine.min.x) - coarsePageWorldSpan(kVoxel, 0);
    const float coarseDilate = (coarse.max.x - coarse.min.x) - coarsePageWorldSpan(kVoxel, 2);
    EXPECT_NEAR(coarseDilate, fineDilate * 4.0f, 1.0e-3f);
}

// A group's query box must contain every chunk the group covers, dilated. If it
// did not, a modifier sitting in one of the group's later chunks would be pruned
// out of the program and that part of the coarse page would evaluate to air --
// geometry present up close and missing at distance, which is the exact symptom
// a broken LOD transition produces and would be chased there instead.
TEST(CoarsePageSpaceTest, AGroupsQueryBoxContainsEveryChunkItCovers) {
    constexpr float kVoxel = 1.0f;
    constexpr uint32_t gx = 9, gy = 5, gz = 9;   // ragged on every axis
    const SvoWorldConfig config = worldFor(gx, gy, gz, kVoxel);

    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        const size_t cells = coarseTableCells(gx, gy, gz, lod);

        for (uint32_t g = 0; g < cells; ++g) {
            const CoarseFillLaunch fill = coarseFillFor(g, lod, gx, gy, gz, kVoxel);
            ASSERT_TRUE(fill.valid);
            const WorldBounds group = csgCoarseQueryBounds(config, fill.gx, fill.gy, fill.gz, lod);

            const GroupAnchor anchor = coarseGroupAnchor(g, lod, gx, gy, gz);
            ASSERT_TRUE(anchor.valid);

            const uint32_t span = coarseGroupSpan(lod);
            for (uint32_t dz = 0; dz < span; ++dz) {
                for (uint32_t dy = 0; dy < span; ++dy) {
                    for (uint32_t dx = 0; dx < span; ++dx) {
                        const int32_t cx = anchor.cx + (int32_t)dx;
                        const int32_t cy = anchor.cy + (int32_t)dy;
                        const int32_t cz = anchor.cz + (int32_t)dz;

                        // Only chunks that exist -- ceil division gives the last
                        // group of a ragged axis members past the grid's end.
                        if (cx >= (int32_t)gx || cy >= (int32_t)gy || cz >= (int32_t)gz) continue;

                        const WorldBounds chunk = csgChunkQueryBounds(config, cx, cy, cz);

                        EXPECT_LE(group.min.x, chunk.min.x) << "lod " << lod << " group " << g;
                        EXPECT_LE(group.min.y, chunk.min.y) << "lod " << lod << " group " << g;
                        EXPECT_LE(group.min.z, chunk.min.z) << "lod " << lod << " group " << g;
                        EXPECT_GE(group.max.x, chunk.max.x) << "lod " << lod << " group " << g;
                        EXPECT_GE(group.max.y, chunk.max.y) << "lod " << lod << " group " << g;
                        EXPECT_GE(group.max.z, chunk.max.z) << "lod " << lod << " group " << g;
                    }
                }
            }
        }
    }
}
