// Device-free: the spherical clipmap that replaced every push into the geometry cache.
//
// The laws that matter here are the ones a hole in the world comes from. A shell that
// cuts its inner hole to a NOMINAL radius rather than the one the finer cascades
// actually achieved leaves an annulus nothing draws, and a shell that reads the frustum
// makes a camera turn cost a rebuild -- which is the whole reason this exists.

#include <gtest/gtest.h>

#include "compute/svo/csgBounds.h"
#include "compute/svo/vistaManager.h"

#include <algorithm>
#include <set>
#include <vector>

using compute::svo::coarseGroupSpan;
using compute::svo::makePageKey;
using compute::svo::NeededChunk;
using compute::svo::PageKey;
using compute::svo::pageKeyLod;
using compute::svo::pageKeyX;
using compute::svo::pageKeyY;
using compute::svo::pageKeyZ;
using compute::svo::SvoWorldConfig;
using compute::svo::VistaConfig;
using compute::svo::VistaManager;
using compute::svo::WorldBounds;

namespace {
    SvoWorldConfig testWorld(uint32_t gx = 64, uint32_t gy = 16, uint32_t gz = 64) {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { (float)gx * 16.0f, (float)gy * 16.0f, (float)gz * 16.0f };
        cfg.gridX = gx;
        cfg.gridY = gy;
        cfg.gridZ = gz;
        return cfg;
    }

    // The centre of the world, so a radius-4 sphere is nowhere near an edge.
    struct Eye { float x, y, z; };

    Eye centreOf(const SvoWorldConfig& cfg) {
        return { (cfg.worldMin.x + cfg.worldMax.x) * 0.5f,
                 (cfg.worldMin.y + cfg.worldMax.y) * 0.5f,
                 (cfg.worldMin.z + cfg.worldMax.z) * 0.5f };
    }

    uint32_t countAtLod(const std::vector<NeededChunk>& needed, uint32_t lod) {
        uint32_t n = 0;
        for (const NeededChunk& c : needed) {
            if (pageKeyLod(c.key) == lod) ++n;
        }
        return n;
    }

    // Chebyshev-free: the shell test is on the integer unit lattice, so recover the unit
    // offset of an emitted anchor from its chunk coordinates.
    int32_t unitRadiusSq(const SvoWorldConfig& cfg, const VistaManager& vista,
                         PageKey key, const Eye& eye) {
        const uint32_t lod  = pageKeyLod(key);
        const int32_t  span = (int32_t)coarseGroupSpan(lod);

        const float chunkX = cfg.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;
        const float chunkY = cfg.getVoxelSizeY() * compute::svo::SVO_PAGE_DIM;
        const float chunkZ = cfg.getVoxelSizeZ() * compute::svo::SVO_PAGE_DIM;

        const int32_t ex = (int32_t)((eye.x - cfg.worldMin.x) / chunkX) / span;
        const int32_t ey = (int32_t)((eye.y - cfg.worldMin.y) / chunkY) / span;
        const int32_t ez = (int32_t)((eye.z - cfg.worldMin.z) / chunkZ) / span;

        (void)vista;

        const int32_t dx = pageKeyX(key) / span - ex;
        const int32_t dy = pageKeyY(key) / span - ey;
        const int32_t dz = pageKeyZ(key) / span - ez;
        return dx * dx + dy * dy + dz * dz;
    }
}

TEST(VistaTest, ACascadeGetsAShellUntilTheOnesBelowItCoverTheWholeWorld) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    const uint32_t worldSpan = std::max({ cfg.gridX, cfg.gridY, cfg.gridZ });

    uint32_t shells = 0;
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        if (!vista.live(lod)) continue;

        const uint32_t count = countAtLod(vista.needed(), lod);

        // The dolls stop nesting once a cascade's hole is bigger than the world: there is
        // nothing left outside it to draw, and asking anyway is pure overdraw. Below that
        // point every cascade owes a shell.
        const bool coveredAlready = lod > 0 && vista.stats().coveredChunks[lod - 1] >= worldSpan;

        if (coveredAlready) {
            EXPECT_EQ(count, 0u)
                << "cascade " << lod << " was asked for even though the cascades below it "
                   "already cover the whole world; every one of those chunks is overdraw";
        } else {
            EXPECT_GT(count, 0u)
                << "cascade " << lod << " got no vista geometry, so a whole LOD band of the "
                   "horizon is missing whatever the camera does";
            ++shells;
        }
    }

    EXPECT_GE(shells, 4u) << "the vista produced almost no cascades; it is not a horizon";
}

TEST(VistaTest, TheFinestCascadeIsASolidBallAndTheRestAreShells) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    EXPECT_EQ(vista.stats().innerRadius[0], 0u)
        << "LOD0 cut a hole under the camera; there is no finer cascade to fill it";

    for (uint32_t lod = 1; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        if (!vista.live(lod)) continue;
        EXPECT_GT(vista.stats().innerRadius[lod], 0u)
            << "cascade " << lod << " is a solid ball, so it overlaps every cascade below "
               "it and the overdraw is the whole nested-doll saving thrown away";
    }
}

TEST(VistaTest, TheHoleIsTheRadiusTheFinerCascadeActuallyAchieved) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.radiusUnits = 4;
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    // covered(i) = R * 2^i chunks; the hole at i+1 is that, in i+1's own units.
    for (uint32_t lod = 1; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        if (!vista.live(lod) || !vista.live(lod - 1)) continue;

        const uint32_t coveredBelow = vista.stats().coveredChunks[lod - 1];
        const uint32_t span         = coarseGroupSpan(lod);
        const uint32_t expected     = std::min(coveredBelow / span, config.radiusUnits);

        EXPECT_EQ(vista.stats().innerRadius[lod], expected)
            << "cascade " << lod << " cut a hole of " << vista.stats().innerRadius[lod]
            << " units where the cascades below reach " << coveredBelow << " chunks. Too "
               "big and there is an annulus nothing draws; too small and the two shells "
               "overlap.";
    }
}

TEST(VistaTest, ADeadCascadeDoesNotOpenAHoleTheLiveOnesCannotFill) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.radiusUnits = 4;
    config.lodMask     = ~(1u << 1);
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    ASSERT_FALSE(vista.live(1));
    EXPECT_EQ(countAtLod(vista.needed(), 1), 0u) << "a masked-off cascade was still asked for";

    // LOD0 reaches 4 chunks. LOD1 is dead and extends nothing, so LOD2 -- whose units are
    // 4 chunks wide -- must cut a hole of exactly one unit, not the two it would cut if
    // LOD1 had run.
    EXPECT_EQ(vista.stats().innerRadius[2], 1u)
        << "cascade 2 inherited a hole that the dead cascade 1 was supposed to fill. That "
           "annulus is a ring of missing world at every camera position.";
}

TEST(VistaTest, TurningTheCameraRebuildsNothing) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    const std::vector<NeededChunk> before = vista.needed();
    const uint64_t rebuilds = vista.stats().rebuilds;

    // There is no orientation to pass. A camera that spins in place calls update() with
    // the same position, and the shells are already all around it.
    for (int i = 0; i < 64; ++i) {
        EXPECT_FALSE(vista.update(eye.x, eye.y, eye.z))
            << "the vista rebuilt itself for a camera that did not move. Rotation "
               "invariance is the whole point: a 180-degree snap must land on baked "
               "geometry, not on a rebuild.";
    }

    EXPECT_EQ(vista.stats().rebuilds, rebuilds);
    EXPECT_EQ(vista.stats().heldStill, 64u);

    ASSERT_EQ(vista.needed().size(), before.size());
    for (size_t i = 0; i < before.size(); ++i) {
        EXPECT_EQ(vista.needed()[i].key, before[i].key);
    }
}

TEST(VistaTest, ASubUnitStepRebuildsNothingAndCrossingAUnitDoes) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    const float chunkX = cfg.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;

    EXPECT_FALSE(vista.update(eye.x + chunkX * 0.25f, eye.y, eye.z))
        << "a quarter-chunk step rebuilt the shells; the vista is not quantised to the "
           "unit lattice and will rebuild every frame the camera drifts";

    EXPECT_TRUE(vista.update(eye.x + chunkX * 1.5f, eye.y, eye.z))
        << "crossing a LOD0 unit boundary did not rebuild, so the shell no longer "
           "surrounds the camera";
}

TEST(VistaTest, TranslationIsTheOnlyThingThatMovesTheShells) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    std::set<PageKey> before;
    for (const NeededChunk& c : vista.needed()) before.insert(c.key);

    const float chunkX = cfg.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;
    ASSERT_TRUE(vista.update(eye.x + chunkX * 4.0f, eye.y, eye.z));

    std::set<PageKey> after;
    for (const NeededChunk& c : vista.needed()) after.insert(c.key);

    EXPECT_NE(before, after) << "a four-chunk translation changed nothing at all";

    size_t shared = 0;
    for (const PageKey key : after) {
        if (before.count(key)) ++shared;
    }
    EXPECT_GT(shared, after.size() / 4)
        << "a four-chunk step invalidated almost the whole vista. The shells are supposed "
           "to slide, not be rebuilt from nothing, or every step is a cold start.";
}

TEST(VistaTest, NothingOutsideTheRadiusIsEverRequested) {
    const SvoWorldConfig cfg = testWorld();

    VistaConfig config;
    config.radiusUnits = 4;
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg, config));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    const int32_t outer2 = (int32_t)(config.radiusUnits * config.radiusUnits);

    for (const NeededChunk& c : vista.needed()) {
        const int32_t r2 = unitRadiusSq(cfg, vista, c.key, eye);
        EXPECT_LE(r2, outer2)
            << "a unit at squared radius " << r2 << " escaped a radius-" << config.radiusUnits
            << " sphere at cascade " << pageKeyLod(c.key);
    }
}

TEST(VistaTest, TheShellsAreCappedByTheWorldRatherThanRunningOffIt) {
    const SvoWorldConfig cfg = testWorld(8, 4, 8);
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    ASSERT_TRUE(vista.update(cfg.worldMin.x, cfg.worldMin.y, cfg.worldMin.z));

    for (const NeededChunk& c : vista.needed()) {
        EXPECT_GE(pageKeyX(c.key), 0);
        EXPECT_GE(pageKeyY(c.key), 0);
        EXPECT_GE(pageKeyZ(c.key), 0);
        EXPECT_LT(pageKeyX(c.key), (int32_t)cfg.gridX);
        EXPECT_LT(pageKeyY(c.key), (int32_t)cfg.gridY);
        EXPECT_LT(pageKeyZ(c.key), (int32_t)cfg.gridZ);
    }

    EXPECT_GT(vista.stats().culledGrid, 0u)
        << "a corner camera clipped nothing; this world is too big for the test to bite";
}

TEST(VistaTest, EmptySpaceIsCulledByTheAstRatherThanRequested) {
    const SvoWorldConfig cfg = testWorld();
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));
    const uint32_t unculled = vista.stats().requested;
    ASSERT_GT(unculled, 0u);

    // A slab: the terrain band, and nothing above or below it.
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
    vista.update(eye.x, eye.y, eye.z);

    EXPECT_EQ(vista.needed().size(), size_t{ 0 })
        << "a world with no geometry in it still drove the cache. The vista is a baseline, "
           "not a floor: where there is nothing, it must ask for nothing.";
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
            << "cascade " << pageKeyLod(c.key) << " chunk (" << pageKeyX(c.key) << ","
            << pageKeyY(c.key) << "," << pageKeyZ(c.key) << ") is in the vista twice; the "
               "zip would hand it two slots";
    }
}

TEST(VistaTest, ARadiusOfFourIsAffordableAtEveryCascade) {
    const SvoWorldConfig cfg = testWorld(128, 20, 128);
    VistaManager vista;
    ASSERT_TRUE(vista.initialize(cfg));

    const Eye eye = centreOf(cfg);
    ASSERT_TRUE(vista.update(eye.x, eye.y, eye.z));

    // A radius-4 ball is ~268 units; a 2<r<=4 shell is ~235. Eleven cascades of that
    // against a 4096-page pool is the margin the radius was cut from 8 to buy.
    EXPECT_LT(vista.stats().requested, 4096u)
        << "the vista alone asks for " << vista.stats().requested << " chunks, which is "
           "the whole page pool before PageID feedback has asked for anything";

    EXPECT_LE(countAtLod(vista.needed(), 0), 300u)
        << "the LOD0 ball is larger than a radius-4 sphere can be";
}
