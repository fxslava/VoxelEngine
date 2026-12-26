// Device-free: the nested clipping CUBES that replaced every push into the geometry cache.
//
// The law this file exists for is SEAMLESSNESS, and it is a set-algebra statement rather
// than a picture: over the volume the outermost cascade covers, the chunks the cascades ask
// for must form a partition -- every chunk claimed by exactly one cascade, none claimed by
// two, none claimed by nobody. Spheres could not do this. A ball of units at cascade i and a
// ball of units at cascade i-1 are digitisations of the same radius on two different
// lattices, so the coarse cutout and the fine coverage disagree on the diagonal: measured 58
// chunk cells per boundary that fell inside the cutout and outside the fine ball, drawn by
// nobody. Cubes make the two sets THE SAME INTEGERS, so there is nothing left to disagree.

#include <gtest/gtest.h>

#include "compute/svo/csgBounds.h"
#include "compute/svo/vistaManager.h"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string>
#include <vector>

using compute::svo::cascadeWindowMinDim;
using compute::svo::cascadeWindowOrigin;
using compute::svo::coarseGroupSpan;
using compute::svo::kVistaHalfExtentUnits;
using compute::svo::kVistaMinHalfExtentUnits;
using compute::svo::NeededChunk;
using compute::svo::PageKey;
using compute::svo::pageKeyLod;
using compute::svo::pageKeyX;
using compute::svo::pageKeyY;
using compute::svo::pageKeyZ;
using compute::svo::SvoWorldConfig;
using compute::svo::SVO_MAX_LODS;
using compute::svo::VistaBox;
using compute::svo::VistaConfig;
using compute::svo::VistaManager;
using compute::svo::WorldBounds;

namespace {
    SvoWorldConfig testWorld(uint32_t gx = 128, uint32_t gy = 128, uint32_t gz = 128) {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { (float)gx * 16.0f, (float)gy * 16.0f, (float)gz * 16.0f };
        cfg.gridX = gx;
        cfg.gridY = gy;
        cfg.gridZ = gz;
        return cfg;
    }

    struct Eye { float x, y, z; };

    Eye centreOf(const SvoWorldConfig& cfg) {
        return { (cfg.worldMin.x + cfg.worldMax.x) * 0.5f,
                 (cfg.worldMin.y + cfg.worldMax.y) * 0.5f,
                 (cfg.worldMin.z + cfg.worldMax.z) * 0.5f };
    }

    // One pitch on all three axes -- the same conversion the kernels use. See
    // [[world-grid-is-x-uniform]].
    float chunkSpanOf(const SvoWorldConfig& cfg) {
        return cfg.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;
    }

    Eye eyeAtChunk(const SvoWorldConfig& cfg, float cx, float cy, float cz) {
        const float s = chunkSpanOf(cfg);
        return { cfg.worldMin.x + cx * s, cfg.worldMin.y + cy * s, cfg.worldMin.z + cz * s };
    }

    uint32_t countAtLod(const std::vector<NeededChunk>& needed, uint32_t lod) {
        uint32_t n = 0;
        for (const NeededChunk& c : needed) {
            if (pageKeyLod(c.key) == lod) ++n;
        }
        return n;
    }

    uint32_t coarsestLive(const VistaManager& vista) {
        uint32_t top = SVO_MAX_LODS;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (vista.live(lod) && !vista.boxOf(lod).empty()) top = lod;
        }
        return top;
    }

    struct Claim {
        uint32_t lod   = SVO_MAX_LODS;
        uint32_t times = 0;
    };

    using Cell = std::array<int32_t, 3>;

    // Expand every requested unit into the chunks it covers, clipped to the world grid, and
    // record who claimed each one. This is the whole apparatus of the proof.
    std::map<Cell, Claim> claimChunks(const SvoWorldConfig& cfg, const VistaManager& vista) {
        std::map<Cell, Claim> claims;

        for (const NeededChunk& needed : vista.needed()) {
            const uint32_t lod  = pageKeyLod(needed.key);
            const int32_t  span = (int32_t)coarseGroupSpan(lod);

            const int32_t ax = pageKeyX(needed.key);
            const int32_t ay = pageKeyY(needed.key);
            const int32_t az = pageKeyZ(needed.key);

            for (int32_t dz = 0; dz < span; ++dz) {
                for (int32_t dy = 0; dy < span; ++dy) {
                    for (int32_t dx = 0; dx < span; ++dx) {
                        const int32_t cx = ax + dx, cy = ay + dy, cz = az + dz;
                        if (cx < 0 || cy < 0 || cz < 0) continue;
                        if (cx >= (int32_t)cfg.gridX || cy >= (int32_t)cfg.gridY ||
                            cz >= (int32_t)cfg.gridZ) continue;

                        Claim& claim = claims[Cell{ cx, cy, cz }];
                        claim.lod = lod;
                        ++claim.times;
                    }
                }
            }
        }
        return claims;
    }

    // Every chunk of the outermost box that is also inside the world. This is what a
    // seamless vista must cover exactly.
    std::set<Cell> expectedCoverage(const SvoWorldConfig& cfg, const VistaBox& outer) {
        std::set<Cell> want;
        if (outer.empty()) return want;

        for (int32_t cz = std::max(0, outer.lo[2]);
             cz < std::min((int32_t)cfg.gridZ, outer.hi[2]); ++cz) {
            for (int32_t cy = std::max(0, outer.lo[1]);
                 cy < std::min((int32_t)cfg.gridY, outer.hi[1]); ++cy) {
                for (int32_t cx = std::max(0, outer.lo[0]);
                     cx < std::min((int32_t)cfg.gridX, outer.hi[0]); ++cx) {
                    want.insert(Cell{ cx, cy, cz });
                }
            }
        }
        return want;
    }

    // The proof itself, run at one camera position. Occupancy culling is deliberately NOT
    // installed: this is a statement about topology, and a sparse oracle would make every
    // gap look intentional.
    void expectSeamless(const SvoWorldConfig& cfg, VistaManager& vista, const Eye& eye,
                        const std::string& where) {
        vista.update(eye.x, eye.y, eye.z);

        const uint32_t top = coarsestLive(vista);
        ASSERT_LT(top, SVO_MAX_LODS) << where << ": no cascade is live, nothing to prove";

        const std::map<Cell, Claim> claims = claimChunks(cfg, vista);
        const std::set<Cell> want = expectedCoverage(cfg, vista.boxOf(top));

        uint32_t overlaps = 0;
        Cell firstOverlap{};
        uint32_t overlapTimes = 0;
        for (const auto& entry : claims) {
            if (entry.second.times <= 1) continue;
            if (overlaps == 0) { firstOverlap = entry.first; overlapTimes = entry.second.times; }
            ++overlaps;
        }

        EXPECT_EQ(overlaps, 0u)
            << where << ": " << overlaps << " chunk(s) are claimed by more than one cascade. "
            << "First is (" << firstOverlap[0] << "," << firstOverlap[1] << ","
            << firstOverlap[2] << ") claimed " << overlapTimes << " times -- the coarse "
            << "cutout does not match the fine box, so one cascade is drawn over another.";

        uint32_t gaps = 0;
        Cell firstGap{};
        for (const Cell& chunk : want) {
            if (claims.count(chunk) != 0) continue;
            if (gaps == 0) firstGap = chunk;
            ++gaps;
        }

        EXPECT_EQ(gaps, 0u)
            << where << ": " << gaps << " chunk(s) inside the outermost cascade's box are "
            << "claimed by NOBODY. First is (" << firstGap[0] << "," << firstGap[1] << ","
            << firstGap[2] << ") -- that is a window in the horizon.";

        uint32_t strays = 0;
        for (const auto& entry : claims) {
            if (want.count(entry.first) == 0) ++strays;
        }
        EXPECT_EQ(strays, 0u)
            << where << ": " << strays << " chunk(s) were requested from outside the "
            << "outermost box, which is geometry nothing asked for.";
    }
}

// ---------------------------------------------------------------------------------------
// The seamlessness proof.
// ---------------------------------------------------------------------------------------

TEST(VistaTest, TheCascadesPartitionTheVolumeWithZeroGapsAndZeroOverlaps) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b1111u;

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    expectSeamless(cfg, vista, centreOf(cfg), "world centre");
}

// Integer truncation and off-by-one are position-dependent: they hide at the centre of a
// cubic world and show up on odd coordinates, on unit boundaries, and one chunk either side
// of them. Sweep rather than sample.
TEST(VistaTest, SeamlessnessSurvivesEveryCameraPositionInASweep) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b1111u;

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const float offsets[] = { 0.0f, 0.5f, 0.99f };
    const int32_t bases[] = { 40, 41, 47, 48, 49, 63, 64, 65 };

    for (const int32_t bx : bases) {
        for (const float off : offsets) {
            const Eye eye = eyeAtChunk(cfg, (float)bx + off, 64.0f + off, (float)bx + off);

            expectSeamless(cfg, vista, eye,
                           "chunk x=" + std::to_string(bx) + " +" + std::to_string(off));
            if (::testing::Test::HasFailure()) return;
        }
    }
}

// A masked-off cascade must not open a seam. The cutout of a live cascade is the box of the
// next LIVE one below it, and the alignment it snaps to is the next LIVE one above -- if
// either reached for the immediate neighbour instead, a dead cascade in the middle would
// leave the cutout misaligned to the units that have to cover it.
TEST(VistaTest, ADeadCascadeInTheMiddleOpensNoSeam) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b1101u;   // LOD0, LOD2, LOD3 live; LOD1 dead

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    ASSERT_FALSE(vista.live(1));
    expectSeamless(cfg, vista, centreOf(cfg), "LOD1 masked off");

    EXPECT_EQ(countAtLod(vista.needed(), 1), 0u) << "a dead cascade asked for chunks anyway";
}

TEST(VistaTest, OnlyTheFinestLiveCascadeIsSolid) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b1110u;   // LOD0 masked off; LOD1 is the finest live one

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    EXPECT_TRUE(vista.holeOf(1).empty())
        << "the finest LIVE cascade cut a hole under the camera; there is nothing below it "
           "to fill that hole and it is a window straight through the world";

    for (uint32_t lod = 2; lod < SVO_MAX_LODS; ++lod) {
        if (!vista.live(lod) || vista.boxOf(lod).empty()) continue;
        EXPECT_FALSE(vista.holeOf(lod).empty())
            << "cascade " << lod << " is solid, so it overlaps everything below it and the "
               "whole nested saving is thrown away";
    }

    expectSeamless(cfg, vista, eye, "LOD0 masked off");
}

// The identity the proof rests on. Not "the cutout approximates the box below" -- the same
// six integers, so there is no second calculation that could round the other way.
TEST(VistaTest, ACutoutIsTheBoxBelowItExactly) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b11101u;   // LOD1 dead, so the pairing must skip it

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    uint32_t previous = SVO_MAX_LODS;
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        if (!vista.live(lod)) continue;

        if (previous == SVO_MAX_LODS) {
            EXPECT_TRUE(vista.holeOf(lod).empty()) << "cascade " << lod;
        } else {
            const VistaBox& hole  = vista.holeOf(lod);
            const VistaBox& below = vista.boxOf(previous);
            for (uint32_t axis = 0; axis < 3; ++axis) {
                EXPECT_EQ(hole.lo[axis], below.lo[axis]) << "cascade " << lod << " axis " << axis;
                EXPECT_EQ(hole.hi[axis], below.hi[axis]) << "cascade " << lod << " axis " << axis;
            }
        }
        previous = lod;
    }
}

// The construction that makes the identity above legal: a cascade's box must be a whole
// number of the units of the cascade that will cut a hole for it. Otherwise the cutout falls
// half-way across a coarse unit and that cascade has to choose between a gap and an overlap.
TEST(VistaTest, EveryBoxIsAWholeNumberOfTheNextLiveCascadesUnits) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b11101u;

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const Eye eye = eyeAtChunk(cfg, 61.3f, 64.0f, 66.7f);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        if (!vista.live(lod) || vista.boxOf(lod).empty()) continue;

        uint32_t above = SVO_MAX_LODS;
        for (uint32_t up = lod + 1u; up < SVO_MAX_LODS; ++up) {
            if (vista.live(up)) { above = up; break; }
        }

        const int32_t align = (int32_t)coarseGroupSpan(above < SVO_MAX_LODS ? above : lod);
        const VistaBox& box = vista.boxOf(lod);

        for (uint32_t axis = 0; axis < 3; ++axis) {
            EXPECT_EQ(box.lo[axis] % align, 0)
                << "cascade " << lod << " axis " << axis << " starts mid-unit";
            EXPECT_EQ(box.hi[axis] % align, 0)
                << "cascade " << lod << " axis " << axis << " ends mid-unit";
        }
    }
}

TEST(VistaTest, ABoxAlwaysContainsTheCutoutItMakes) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b11111u;

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    // Containment needs half-extent >= alignment, which is why the minimum is 2 and not 1.
    EXPECT_GE(vista.config().halfExtentUnits, kVistaMinHalfExtentUnits);

    for (float x = 60.0f; x <= 68.0f; x += 1.0f) {
        const Eye eye = eyeAtChunk(cfg, x, 64.0f, 64.0f);
        vista.update(eye.x, eye.y, eye.z);

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!vista.live(lod) || vista.boxOf(lod).empty()) continue;

            const VistaBox& box  = vista.boxOf(lod);
            const VistaBox& hole = vista.holeOf(lod);
            if (hole.empty()) continue;

            for (uint32_t axis = 0; axis < 3; ++axis) {
                EXPECT_LE(box.lo[axis], hole.lo[axis])
                    << "cascade " << lod << " axis " << axis << " at x=" << x;
                EXPECT_GE(box.hi[axis], hole.hi[axis])
                    << "cascade " << lod << " axis " << axis << " at x=" << x;
            }
        }
    }
}

TEST(VistaTest, AHalfExtentBelowTheMinimumIsRaisedRatherThanHonoured) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.halfExtentUnits = 1;

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    EXPECT_EQ(vista.config().halfExtentUnits, kVistaMinHalfExtentUnits)
        << "a half-extent of 1 breaks containment: the coarse box stops fitting round the "
           "fine box it cuts a hole for, and the proof above goes red";

    expectSeamless(cfg, vista, centreOf(cfg), "clamped half-extent");
}

// ---------------------------------------------------------------------------------------
// The laws that carried over from the spherical shells and still hold.
// ---------------------------------------------------------------------------------------

TEST(VistaTest, TurningTheCameraRebuildsNothing) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    const uint64_t rebuilds = vista.stats().rebuilds;
    const std::vector<NeededChunk> before = vista.needed();

    // update() takes a position and nothing else -- there is no orientation to pass, which
    // is the point. Calling it again from the same place is the whole of "the camera turned".
    for (int i = 0; i < 16; ++i) EXPECT_FALSE(vista.update(eye.x, eye.y, eye.z));

    EXPECT_EQ(vista.stats().rebuilds, rebuilds);
    EXPECT_GE(vista.stats().heldStill, 16u);

    ASSERT_EQ(vista.needed().size(), before.size());
    for (size_t i = 0; i < before.size(); ++i) {
        EXPECT_EQ(vista.needed()[i].key, before[i].key);
    }
}

TEST(VistaTest, ASubChunkStepRebuildsNothingAndWalkingFarEnoughDoes) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = eyeAtChunk(cfg, 64.0f, 64.0f, 64.0f);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    const uint64_t rebuilds = vista.stats().rebuilds;

    const float span = chunkSpanOf(cfg);
    EXPECT_FALSE(vista.update(eye.x + span * 0.25f, eye.y, eye.z));
    EXPECT_FALSE(vista.update(eye.x + span * 0.75f, eye.y, eye.z));
    EXPECT_EQ(vista.stats().rebuilds, rebuilds);

    // Crossing an ALIGNMENT boundary is what moves a box. LOD0 snaps to LOD1's unit, so two
    // chunks; walk far enough that something must have moved.
    bool moved = false;
    for (int step = 1; step <= 8 && !moved; ++step) {
        moved = vista.update(eye.x + span * step, eye.y, eye.z);
    }
    EXPECT_TRUE(moved) << "the camera walked eight chunks and no cascade noticed";
}

TEST(VistaTest, NoUnitIsEverRequestedTwice) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    std::set<PageKey> seen;
    for (const NeededChunk& c : vista.needed()) {
        EXPECT_TRUE(seen.insert(c.key).second)
            << "the same (chunk, cascade) was requested twice; the zip would hand one key "
               "two slots";
    }
}

TEST(VistaTest, TheBoxesAreCappedByTheWorldRatherThanRunningOffIt) {
    const SvoWorldConfig cfg = testWorld(16, 16, 16);
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    // A corner: the boxes reach well past the world on three sides.
    const Eye eye = eyeAtChunk(cfg, 0.5f, 0.5f, 0.5f);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    for (const NeededChunk& c : vista.needed()) {
        EXPECT_GE(pageKeyX(c.key), 0);
        EXPECT_GE(pageKeyY(c.key), 0);
        EXPECT_GE(pageKeyZ(c.key), 0);
        EXPECT_LT(pageKeyX(c.key), (int32_t)cfg.gridX);
        EXPECT_LT(pageKeyY(c.key), (int32_t)cfg.gridY);
        EXPECT_LT(pageKeyZ(c.key), (int32_t)cfg.gridZ);
    }

    EXPECT_GT(vista.stats().culledGrid, 0u) << "nothing was clipped at a world corner";
}

TEST(VistaTest, EmptySpaceIsCulledByTheAstRatherThanRequested) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));
    const uint32_t unculled = vista.stats().requested;
    ASSERT_GT(unculled, 0u);

    WorldBounds slab;
    slab.min = { cfg.worldMin.x, eye.y - 8.0f, cfg.worldMin.z };
    slab.max = { cfg.worldMax.x, eye.y + 8.0f, cfg.worldMax.z };

    vista.setOccupancy([slab](const WorldBounds& box) {
        return compute::svo::boundsOverlap(slab, box);
    });
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    EXPECT_LT(vista.stats().requested, unculled)
        << "the sparse rule culled nothing. A vista that asks for sky at every cascade "
           "spends the batch budget on chunks that mesh to nothing.";
    EXPECT_GT(vista.stats().culledEmpty, 0u);

    for (const NeededChunk& c : vista.needed()) {
        const uint32_t lod = pageKeyLod(c.key);
        const int32_t span = (int32_t)coarseGroupSpan(lod);
        const WorldBounds box = vista.unitBounds(lod, pageKeyX(c.key) / span,
                                                 pageKeyY(c.key) / span,
                                                 pageKeyZ(c.key) / span);
        EXPECT_TRUE(compute::svo::boundsOverlap(slab, box))
            << "a unit the AST cannot reach was requested anyway";
    }
}

TEST(VistaTest, AnEmptyAstAsksForNothingAtAll) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    vista.setOccupancy([](const WorldBounds&) { return false; });

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    EXPECT_EQ(vista.needed().size(), 0u);
    EXPECT_GT(vista.stats().culledEmpty, 0u);
}

// The shipping worlds are NOT cubic -- Untitled.scene is 128x20x128 chunks over a
// 2000x300x2000 box -- and the kernels place every chunk with the X-derived voxel size on
// all three axes. A unit box built from getVoxelSizeY/Z names a volume nothing occupies, so
// the AST is asked the wrong question and culls units that hold geometry. That is a
// conservativeness failure in the one oracle the whole horizon rests on, and a cubic test
// world hides it exactly: see [[world-grid-is-x-uniform]].
TEST(VistaTest, TheUnitBoxIsTheOneTheKernelsFill) {
    SvoWorldConfig cfg{};
    cfg.worldMin = { 0.0f, 0.0f, 0.0f };
    cfg.worldMax = { 2000.0f, 300.0f, 2000.0f };
    cfg.gridX = 128; cfg.gridY = 20; cfg.gridZ = 128;

    ASSERT_NE(cfg.getVoxelSizeY(), cfg.getVoxelSizeX()) << "fixture must be anisotropic";

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const float span = cfg.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;

    for (uint32_t lod = 0; lod < 4; ++lod) {
        const float unit = span * (float)coarseGroupSpan(lod);

        const WorldBounds box = vista.unitBounds(lod, 0, 3, 0);
        EXPECT_FLOAT_EQ(box.min.y, 3.0f * unit) << "cascade " << lod;
        EXPECT_FLOAT_EQ(box.max.y - box.min.y, unit) << "cascade " << lod;
        EXPECT_FLOAT_EQ(box.max.x - box.min.x, box.max.y - box.min.y)
            << "a unit is a cube in world space at cascade " << lod;
    }

    for (uint32_t lod = 0; lod + 1 < 4; ++lod) {
        const WorldBounds child  = vista.unitBounds(lod, 2, 3, 4);
        const WorldBounds parent = vista.unitBounds(lod + 1, 1, 1, 2);

        EXPECT_LE(parent.min.x, child.min.x); EXPECT_GE(parent.max.x, child.max.x);
        EXPECT_LE(parent.min.y, child.min.y); EXPECT_GE(parent.max.y, child.max.y);
        EXPECT_LE(parent.min.z, child.min.z); EXPECT_GE(parent.max.z, child.max.z);
    }
}

// The eviction queue asks this so it can refuse to name a vista chunk -- a
// queue-construction filter, evaluated once, rather than a refcount held across time.
TEST(VistaTest, HoldsUnitAgreesWithWhatWasActuallyRequested) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.lodMask = 0b1111u;

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    for (const NeededChunk& c : vista.needed()) {
        EXPECT_TRUE(vista.holdsUnit(pageKeyLod(c.key), pageKeyX(c.key),
                                    pageKeyY(c.key), pageKeyZ(c.key)))
            << "a chunk the vista asked for is not held, so the eviction queue may name it "
               "the frame after it arrives";
    }

    const uint32_t top = coarsestLive(vista);
    ASSERT_LT(top, SVO_MAX_LODS);

    // Inside the cutout is the finer cascade's business...
    if (!vista.holeOf(top).empty()) {
        const VistaBox& hole = vista.holeOf(top);
        EXPECT_FALSE(vista.holdsUnit(top, hole.lo[0], hole.lo[1], hole.lo[2]))
            << "the coarsest cascade claims a chunk inside its own cutout";
    }

    // ...and far outside is nobody's.
    const VistaBox& outer = vista.boxOf(top);
    EXPECT_FALSE(vista.holdsUnit(top, outer.hi[0] + 1, outer.lo[1], outer.lo[2]))
        << "a chunk outside the outermost box is held";
}

// ===========================================================================
// THE WINDOW MUST CONTAIN THE BOX -- AND THE HALO AROUND IT.
//
// VistaManager names what is DRAWN at each cascade; ToroidalPageCache holds what is
// RESIDENT. They are two clipmaps over one world, and they are deliberately NOT the same
// calculation: the window is placed symmetrically about the camera and knows nothing
// about the box, while the box is rounded outward to the next live cascade's units and
// knows nothing about the window. What ties them is a size, checked here.
//
// Both directions of getting that size wrong have shipped:
//
//   * dim 8 held less than the box. Measured on voxelized_rebake.scene, 95% of every
//     coarse residency request (L1 388 hit / 8581 miss) named a unit the window did not
//     cover -- a far field no amount of disk bandwidth could deliver.
//   * dim 12 held the box exactly and nothing more, so the MESHER'S HALO -- the unit
//     either side that gatherResidencyNeighbourhood() asks for -- fell outside on the low
//     face at half the camera residues and the high face at the other half.
//
// So the assertion here is over box PLUS halo, and it is checked in this file rather than
// the streamer's suite because it is a statement about the box; the streamer's half of it
// is two pure functions and needs no device.
// ===========================================================================
namespace {
    // The vista's own rounding, restated: box.lo/hi in the cascade's units.
    void vistaBoxUnits(const VistaManager& vista, uint32_t lod, int32_t axis,
                       int32_t& outLo, int32_t& outHi) {
        const int32_t span = (int32_t)coarseGroupSpan(lod);
        outLo = vista.boxOf(lod).lo[axis] / span;
        outHi = vista.boxOf(lod).hi[axis] / span;
    }

    // EVERY UNIT A CASCADE CAN ASK FOR, half-open. The vista bakes [lo, hi); the mesher
    // then asks for one unit either side of each of those, so the residency request set is
    // [lo - halo, hi + halo). Half-open on both ends because that is how the window's own
    // covers() reads.
    void requestedUnits(const VistaManager& vista, uint32_t lod, int32_t axis,
                        int32_t& outLo, int32_t& outHi) {
        vistaBoxUnits(vista, lod, axis, outLo, outHi);
        outLo -= (int32_t)compute::svo::kClipMesherHaloUnits;
        outHi += (int32_t)compute::svo::kClipMesherHaloUnits;
    }
}

class ClipWindowContainmentTest : public ::testing::Test {};

TEST_F(ClipWindowContainmentTest, TheWindowContainsEveryBoxTheVistaBuildsAtEveryCascade) {
    const SvoWorldConfig cfg = testWorld(512, 512, 512);
    const float span = chunkSpanOf(cfg);

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const uint32_t half = kVistaHalfExtentUnits;
    const uint32_t dim  = cascadeWindowMinDim(half);

    // Every camera residue that matters. A cascade's box only moves on its own alignment
    // boundary, so 64 consecutive chunks exercise every phase the first six cascades can
    // be in, and the deeper ones are the same arithmetic on a longer stride.
    for (int32_t step = 0; step < 64; ++step) {
        const float eye = 200.0f * span + (float)step * span + 0.5f * span;
        vista.update(eye, eye, eye);

        int32_t camCx = 0, camCy = 0, camCz = 0;
        ASSERT_TRUE(vista.cameraChunk(camCx, camCy, camCz));
        const int32_t cam[3] = { camCx, camCy, camCz };

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!vista.live(lod) || vista.boxOf(lod).empty()) continue;

            for (int32_t axis = 0; axis < 3; ++axis) {
                int32_t lo = 0, hi = 0;
                requestedUnits(vista, lod, axis, lo, hi);

                const int32_t origin = cascadeWindowOrigin(cam[axis], lod, dim);

                EXPECT_LE(origin, lo)
                    << "L" << lod << " axis " << axis << " step " << step
                    << ": the window starts at " << origin << ", inside the requested range ["
                    << lo << "," << hi << ") -- its low face is never streamed";
                EXPECT_LE(hi, origin + (int32_t)dim)
                    << "L" << lod << " axis " << axis << " step " << step
                    << ": requests [" << lo << "," << hi << ") run past window [" << origin
                    << "," << origin + (int32_t)dim << ") -- the outer ring of this cascade "
                       "is the far field, and it would never be resident";
            }
        }
    }
}

TEST_F(ClipWindowContainmentTest, TheMinimumDimensionIsTightAndOneSectorLessDoesNotCover) {
    const SvoWorldConfig cfg = testWorld(512, 512, 512);
    const float span = chunkSpanOf(cfg);

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const uint32_t half     = kVistaHalfExtentUnits;
    const uint32_t tooSmall = cascadeWindowMinDim(half) - 4;   // one sector narrower

    // 8 was the first shipped value and 12 the second, and this is the assertion that
    // neither could have worked: SOMEWHERE in a sweep of the camera a requested unit runs
    // off the end of a window one sector narrower than the minimum. Note the origin is
    // recomputed for the smaller dim -- the window is placed from its own size, so a
    // narrower one is centred, not merely truncated.
    bool everFailed = false;
    for (int32_t step = 0; step < 64 && !everFailed; ++step) {
        const float eye = 200.0f * span + (float)step * span + 0.5f * span;
        vista.update(eye, eye, eye);

        int32_t camCx = 0, camCy = 0, camCz = 0;
        ASSERT_TRUE(vista.cameraChunk(camCx, camCy, camCz));

        for (uint32_t lod = 0; lod < SVO_MAX_LODS && !everFailed; ++lod) {
            if (!vista.live(lod) || vista.boxOf(lod).empty()) continue;

            int32_t lo = 0, hi = 0;
            requestedUnits(vista, lod, 0, lo, hi);
            const int32_t origin = cascadeWindowOrigin(camCx, lod, tooSmall);
            if (origin > lo || hi > origin + (int32_t)tooSmall) everFailed = true;
        }
    }
    EXPECT_TRUE(everFailed)
        << "a window " << tooSmall << " units wide covered every request, so "
        << cascadeWindowMinDim(half) << " is over-sized and the constant should come down";
}

TEST_F(ClipWindowContainmentTest, TwelveUnitsCoverTheBoxAndNotTheHaloAroundIt) {
    // THE REGRESSION THIS WHOLE CHANGE IS ABOUT, pinned in both directions. 12 was not an
    // arbitrary wrong number: it covers what is DRAWN exactly, which is why the far field
    // looked present and the streamer still reported thousands of units outside the
    // window. The halo is what it never held.
    const SvoWorldConfig cfg = testWorld(512, 512, 512);
    const float span = chunkSpanOf(cfg);

    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    uint32_t boxOutside = 0, haloOutside = 0;
    for (int32_t step = 0; step < 64; ++step) {
        const float eye = 200.0f * span + (float)step * span + 0.5f * span;
        vista.update(eye, eye, eye);

        int32_t camCx = 0, camCy = 0, camCz = 0;
        ASSERT_TRUE(vista.cameraChunk(camCx, camCy, camCz));
        const int32_t cam[3] = { camCx, camCy, camCz };

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!vista.live(lod) || vista.boxOf(lod).empty()) continue;

            for (int32_t axis = 0; axis < 3; ++axis) {
                int32_t bLo = 0, bHi = 0, rLo = 0, rHi = 0;
                vistaBoxUnits(vista, lod, axis, bLo, bHi);
                requestedUnits(vista, lod, axis, rLo, rHi);

                const int32_t o = cascadeWindowOrigin(cam[axis], lod, 12u);
                if (o > bLo || bHi > o + 12) ++boxOutside;
                if (o > rLo || rHi > o + 12) ++haloOutside;
            }
        }
    }

    EXPECT_EQ(boxOutside, 0u)
        << "12 units failed to cover the drawn box itself, so the far field was missing "
           "for a second reason and the halo is not the whole story";
    EXPECT_GT(haloOutside, 0u)
        << "12 units covered box and halo, so cascadeWindowMinDim() is over-sized";
}

TEST_F(ClipWindowContainmentTest, TheWindowOriginIsAlwaysOnASectorBoundary) {
    // A decode writes an aligned 4x4x4 block of the torus. An origin off that boundary
    // scatters one sector's chunks across the wrap and half of them land in whatever the
    // opposite face was holding -- silently, because every index involved is still valid.
    const uint32_t dim = cascadeWindowMinDim(kVistaHalfExtentUnits);

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        for (int32_t cam = -600; cam <= 600; ++cam) {
            const int32_t origin = cascadeWindowOrigin(cam, lod, dim);
            EXPECT_EQ(origin % (int32_t)compute::svo::kClipSectorAlign, 0)
                << "L" << lod << " camera chunk " << cam << " gave origin " << origin;
        }
    }
}

#include "compute/svo/terrainStore.h"
#include "dxcompute/feedbackCoverage.h"
#include <chrono>

TEST(VistaTerrain, StationaryCameraSeesOnlyPublishedSupportWithoutReadingPayloads) {
    using namespace compute::svo;
    auto world = testWorld(64,16,32);
    world.worldMin = {-512,-64,-256};
    world.worldMax = {512,111,125};
    const auto dir = std::filesystem::temp_directory_path() / ("vista-atlas-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    ASSERT_TRUE(std::filesystem::create_directory(dir));
    VoxelDataProvider data;
    ASSERT_TRUE(data.open(dir));
    ASSERT_TRUE(data.bindGrid({64,16,32,-512,-64,-256,0.5f}));
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(world));
    vista.setProvider(&data);
    vista.setOccupancy([](const WorldBounds&){ return false; });
    ASSERT_TRUE(vista.update(0,0,0));
    ASSERT_TRUE(vista.needed().empty());

    TerrainPage tile{{1,{0,32,4,16},4,0,TerrainKind::Height,TerrainOp::Union,0,0,0},
                     std::vector<uint8_t>(4096)};
    auto tx = data.terrain().begin();
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(tile));
    EXPECT_FALSE(vista.update(0,0,0));
    ASSERT_TRUE(tx->commit());
    ASSERT_TRUE(vista.update(0,0,0));
    // The owner and the seven positive halo consumers, never a column.
    ASSERT_EQ(vista.needed().size(),8u);
    const auto before = vista.needed();
    for (auto c : before) {
        EXPECT_TRUE(c.guaranteed);
        EXPECT_EQ(pageKeyLod(c.key),0u);
        EXPECT_TRUE(pageKeyY(c.key)==3 || pageKeyY(c.key)==4);
    }
    tx = data.terrain().begin();
    tile.desc.layer = 2;
    tile.desc.key.x = 62;
    ASSERT_TRUE(tx);
    ASSERT_TRUE(tx->put(tile));
    ASSERT_TRUE(tx->commit());
    ASSERT_TRUE(vista.update(0,0,0));
    ASSERT_EQ(before.size(),vista.needed().size());
    for (size_t i=0;i<before.size();++i) EXPECT_EQ(before[i].key,vista.needed()[i].key);
    ASSERT_TRUE(data.terrain().undo());
    ASSERT_TRUE(data.terrain().undo());
    ASSERT_TRUE(vista.update(0,0,0));
    EXPECT_TRUE(vista.needed().empty());
    ASSERT_TRUE(data.terrain().redo());
    ASSERT_TRUE(vista.update(0,0,0));
    EXPECT_EQ(before.size(),vista.needed().size());
    EXPECT_EQ(data.terrain().stats().reads,0u);
    EXPECT_EQ(data.terrain().stats().queueDepth,0u);
    ASSERT_TRUE(data.close());
    std::error_code ec;
    std::filesystem::remove_all(dir,ec);
}

TEST(VistaTerrain, PageIdsRefineDisjointSiblingsAndPreserveParentOnPressure) {
    using namespace compute::svo;
    const auto root = makePageKey(1,0,0,2);
    const std::vector<NeededChunk> roots{{root,4,true}};
    std::vector<NeededChunk> leaves;
    const auto full = [](PageKey){ return true; };
    const auto observed = core::packPageId(5,0);
    std::vector<uint32_t> ids{observed,observed,core::kPageIdNone,core::packPageId(0,0)};
    EXPECT_EQ(dxcompute::refineVista(roots,{},8,4,4,100,full,leaves),0u);
    EXPECT_EQ(dxcompute::refineVista(roots,ids,8,4,4,9,full,leaves),0u);
    ASSERT_EQ(leaves.size(),1u);
    EXPECT_EQ(leaves[0].key,root);
    EXPECT_EQ(dxcompute::refineVista(roots,ids,8,4,4,100,full,leaves),2u);
    EXPECT_EQ(leaves.size(),15u);
    unsigned claims[8][4][4]{};
    for (const auto& c : leaves) {
        const auto size = 1 << pageKeyLod(c.key);
        ASSERT_TRUE(c.guaranteed);
        for (int x=0;x<size;++x) for (int y=0;y<size;++y) for (int z=0;z<size;++z)
            ++claims[size*pageKeyX(c.key)+x][size*pageKeyY(c.key)+y][size*pageKeyZ(c.key)+z];
    }
    for (int x=0;x<8;++x) for (int y=0;y<4;++y) for (int z=0;z<4;++z)
        EXPECT_EQ(claims[x][y][z],x>=4 ? 1u : 0u);
    expandNeededAncestors(leaves,SVO_MAX_LODS);
    EXPECT_EQ(std::count_if(leaves.begin(),leaves.end(),[&](auto c){return c.key==root;}),1);
}
