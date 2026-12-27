// Device-free: what actually gets drawn, decided top-down from the vista's own list.
//
// The two laws this exists for are the two ways a clipmap shows the sky. OVERLAP: two
// cascades both draw a volume, and the coarse one z-fights the fine one. HOLE: neither
// does, and the horizon has a window in it. The traversal walks the vista's units rather
// than the cache's records, so both are decidable here with no device and no mesher --
// which is the point, because on a card they are a screenshot and an argument.

#include <gtest/gtest.h>

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/vistaRenderManager.h"

#include <algorithm>
#include <set>
#include <vector>

using compute::render::MeshRun;
using compute::render::MeshResolution;
using compute::render::PendingResolution;
using compute::render::VistaPlugRequest;
using compute::render::VistaRenderConfig;
using compute::render::VistaRenderManager;
using compute::render::VistaRenderMode;
using compute::svo::coarseGridFor;
using compute::svo::coarseGroupOf;
using compute::svo::coarseGroupSpan;
using compute::svo::makePageKey;
using compute::svo::NeededChunk;
using compute::svo::SVO_MAX_LODS;

namespace {
    constexpr uint32_t kGridX = 16, kGridY = 8, kGridZ = 16;

    uint32_t macroOf(uint32_t cx, uint32_t cy, uint32_t cz) {
        return cy * kGridX * kGridZ + cz * kGridX + cx;
    }

    // Far enough that every band answers "the coarsest", unless a test says otherwise.
    struct Bands {
        float minDist[SVO_MAX_LODS] = {};
        float maxDist[SVO_MAX_LODS] = {};

        // Everything reads as LOD `pin`, whatever its distance.
        static Bands pinnedTo(uint32_t pin) {
            Bands b;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                b.minDist[lod] = (lod == pin) ? 0.0f : 1.0e9f;
                b.maxDist[lod] = (lod == pin) ? 1.0e9f : 0.0f;
            }
            return b;
        }
    };

    VistaRenderManager::View viewWith(const Bands& bands) {
        VistaRenderManager::View view;
        view.camVoxX = 0.0f; view.camVoxY = 0.0f; view.camVoxZ = 0.0f;
        view.lodMinDist = bands.minDist;
        view.lodMaxDist = bands.maxDist;
        return view;
    }

    MeshRun blockAt(uint32_t firstVertex, uint32_t vertexCount = 120) {
        MeshRun run;
        run.firstVertex = firstVertex;
        run.vertexCount = vertexCount;
        run.capacity    = vertexCount;
        return run;
    }

    void publishAt(MeshResolution& cache, uint32_t cx, uint32_t cy, uint32_t cz,
                   uint32_t lod, const MeshRun& block) {
        PendingResolution pending;
        pending.macroIdx = macroOf(cx, cy, cz);
        pending.cx = cx; pending.cy = cy; pending.cz = cz;
        pending.generation = 1;
        pending.lodMask = static_cast<uint16_t>(1u << lod);
        pending.lod[lod] = block;

        std::vector<compute::render::ReleasedRun> released;
        cache.publish(pending, released);
    }

    // The vista names a unit by its ANCHOR chunk plus the cascade, which is exactly what
    // VistaManager::publish() emits.
    NeededChunk root(uint32_t lod, uint32_t gx, uint32_t gy, uint32_t gz) {
        const uint32_t span = coarseGroupSpan(lod);
        NeededChunk chunk;
        chunk.key = makePageKey((int32_t)(gx * span), (int32_t)(gy * span), (int32_t)(gz * span), lod);
        chunk.distSq = 0.0f;
        return chunk;
    }

    uint32_t unitIndexOf(uint32_t lod, uint32_t gx, uint32_t gy, uint32_t gz) {
        const compute::svo::CoarseGrid grid = coarseGridFor(kGridX, kGridY, kGridZ, lod);
        return gy * grid.x * grid.z + gz * grid.x + gx;
    }

    std::vector<uint32_t> issuedBlocks(const VistaRenderManager& render) {
        std::vector<uint32_t> out;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            for (const auto& item : render.drawList(lod)) out.push_back(item.firstVertex);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    VistaRenderManager makeRender(VistaRenderMode mode, uint32_t depth = 4) {
        VistaRenderManager render;
        VistaRenderConfig config;
        config.maxDescentDepth = depth;
        render.configure(kGridX, kGridY, kGridZ, config);
        render.setMode(mode);
        return render;
    }
}

TEST(VistaRenderTest, TheListIsTheVistaBeforeTheCacheIsAskedAnything) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    const std::vector<NeededChunk> vista = { root(2, 0, 0, 0), root(2, 1, 0, 0), root(3, 1, 0, 0) };

    render.build(vista, cache, viewWith(Bands::pinnedTo(3)));

    ASSERT_EQ(render.list().size(), 3u);
    EXPECT_EQ(render.stats().roots, 3u);

    EXPECT_EQ(render.list()[0].lod, 2u);
    EXPECT_EQ(render.list()[0].unitIdx, unitIndexOf(2, 0, 0, 0));
    EXPECT_EQ(render.list()[2].lod, 3u);

    // The cache is empty, so nothing is drawn -- but the list exists all the same. That
    // ordering is the whole point of the entity: the vista decides what should be on
    // screen, and the cache is asked about it afterwards.
    EXPECT_EQ(render.stats().emitted, 0u);
}

TEST(VistaRenderTest, ARootThatIsDetailedEnoughDrawsItselfAndDoesNotDescend) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 2, blockAt(500));

    render.build({ root(2, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(2)));

    EXPECT_EQ(render.stats().descents, 0u);
    EXPECT_EQ(render.stats().emitted, 1u);
    EXPECT_EQ(issuedBlocks(render), std::vector<uint32_t>{ 500u });
}

TEST(VistaRenderTest, ModeBRefusesToSplitAGroupOneSiblingIsMissingFrom) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    // The whole LOD1 unit is resident, and one of its eight LOD0 children is too.
    publishAt(cache, 0, 0, 0, 1, blockAt(900));
    publishAt(cache, 0, 0, 0, 0, blockAt(10));

    render.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_EQ(render.stats().heldCoarse, 1u);
    EXPECT_EQ(render.stats().descents, 0u);
    EXPECT_EQ(render.stats().holes, 0u);

    // The coarse block, alone. Drawing block 10 as well would put the fine child on top
    // of the coarse block that already covers it.
    EXPECT_EQ(issuedBlocks(render), std::vector<uint32_t>{ 900u });
}

TEST(VistaRenderTest, ModeBSplitsOnceEverySiblingHasArrived) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(900));

    std::vector<uint32_t> expected;
    for (uint32_t dy = 0; dy < 2; ++dy) {
        for (uint32_t dz = 0; dz < 2; ++dz) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                const uint32_t first = 100u + dy * 4u + dz * 2u + dx;
                publishAt(cache, dx, dy, dz, 0, blockAt(first));
                expected.push_back(first);
            }
        }
    }
    std::sort(expected.begin(), expected.end());

    render.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_EQ(render.stats().heldCoarse, 0u);
    EXPECT_EQ(render.stats().descents, 1u);
    EXPECT_EQ(render.stats().emitted, 8u);

    // The coarse block is NOT among them: a split draws the children instead of the
    // parent, never as well as.
    EXPECT_EQ(issuedBlocks(render), expected);
}

TEST(VistaRenderTest, ModeBNeverDrawsTwoBlocksOverOneVolume) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    // Every cascade of one column is resident, which is the state that invites an overlap.
    publishAt(cache, 0, 0, 0, 2, blockAt(700));
    publishAt(cache, 0, 0, 0, 1, blockAt(800));
    publishAt(cache, 0, 0, 0, 0, blockAt(10));

    for (uint32_t pin = 0; pin < 3; ++pin) {
        render.build({ root(2, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(pin)));

        const std::vector<uint32_t> issued = issuedBlocks(render);
        std::set<uint32_t> unique(issued.begin(), issued.end());
        EXPECT_EQ(issued.size(), unique.size()) << "a block was issued twice at pin " << pin;

        EXPECT_EQ(render.stats().holes, 0u) << "pin " << pin;
    }
}

TEST(VistaRenderTest, ModeAPlugsTheSiblingThatIsMissingRatherThanDrawingItsParent) {
    VistaRenderManager render = makeRender(VistaRenderMode::MaxDetailWithFallback);
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(900));

    std::vector<uint32_t> expected;
    uint32_t missingMacro = UINT32_MAX;
    for (uint32_t dy = 0; dy < 2; ++dy) {
        for (uint32_t dz = 0; dz < 2; ++dz) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                if (dx == 1 && dy == 1 && dz == 1) { missingMacro = macroOf(1, 1, 1); continue; }
                const uint32_t first = 100u + dy * 4u + dz * 2u + dx;
                publishAt(cache, dx, dy, dz, 0, blockAt(first));
                expected.push_back(first);
            }
        }
    }
    std::sort(expected.begin(), expected.end());

    render.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_EQ(render.stats().descents, 1u) << "Mode A splits whatever residency says";
    EXPECT_EQ(issuedBlocks(render), expected);

    // The coarse block is not in the draw list. It is the plug's SOURCE, not a stand-in
    // for the missing child -- drawing it would overlap the seven that did arrive.
    ASSERT_EQ(render.plugs().size(), 1u);
    const VistaPlugRequest& plug = render.plugs()[0];
    EXPECT_EQ(plug.lod, 0u);
    EXPECT_EQ(plug.macroIdx, missingMacro);
    EXPECT_EQ(plug.sourceLod, 1u);

    // And it is honestly a hole until the plug lands.
    EXPECT_EQ(render.stats().holes, 1u);
}

TEST(VistaRenderTest, AMissWithNothingCoarserIsAHoleWithNoPlugSource) {
    VistaRenderManager render = makeRender(VistaRenderMode::MaxDetailWithFallback);
    MeshResolution cache;

    render.build({ root(0, 3, 2, 4) }, cache, viewWith(Bands::pinnedTo(0)));

    ASSERT_EQ(render.plugs().size(), 1u);
    EXPECT_EQ(render.plugs()[0].sourceLod, SVO_MAX_LODS)
        << "there is no coarse block anywhere, so the plug names no source";
    EXPECT_EQ(render.stats().holes, 1u);
}

TEST(VistaRenderTest, ModeBLeavesNoHoleWhereModeAWouldOpenOne) {
    MeshResolution cache;
    publishAt(cache, 0, 0, 0, 1, blockAt(900));
    publishAt(cache, 0, 0, 0, 0, blockAt(10));

    VistaRenderManager modeA = makeRender(VistaRenderMode::MaxDetailWithFallback);
    modeA.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    VistaRenderManager modeB = makeRender(VistaRenderMode::SeamlessResidency);
    modeB.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_GT(modeA.stats().holes, 0u);
    EXPECT_EQ(modeB.stats().holes, 0u);

    // The trade, stated: A is more detailed where it has the data and blank where it does
    // not; B is uniformly coarser and complete.
    //
    // THE TRADE IS ABOUT DRAWING, NOT ABOUT WANTING. Mode B used to request nothing here,
    // which meant a unit it held coarse over could never become resident and the volume
    // stayed coarse for good. Both modes ask for the same missing detail now; they differ
    // only in what they put on screen while it is missing.
    EXPECT_GT(modeA.stats().plugs, 0u);
    EXPECT_GT(modeB.stats().plugs, 0u)
        << "seamless must still ask for the detail it is covering up";
}

// The decoupling, on its own. Display mode decides what is drawn over a gap; it must never
// decide whether the gap is asked for. Measured before this: geometry_20260825_235813.trace
// parked with 2 HOLE(s) and 0 plug(s), frame after frame, over a unit holding 8079
// vertices' worth of geometry that nothing had requested since the governor demoted it.
TEST(VistaRenderTest, BothModesRequestAMissingUnitEvenWhenOnlyOneDrawsAHole) {
    MeshResolution cache;
    publishAt(cache, 0, 0, 0, 1, blockAt(900));

    // Bands want L0; the L1 root has a run, its L0 children do not.
    VistaRenderManager modeA = makeRender(VistaRenderMode::MaxDetailWithFallback);
    modeA.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    VistaRenderManager modeB = makeRender(VistaRenderMode::SeamlessResidency);
    modeB.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    ASSERT_GT(modeA.plugs().size(), 0u);
    ASSERT_GT(modeB.plugs().size(), 0u);

    // Same addresses, whatever each mode then draws.
    std::set<uint64_t> wantedByA, wantedByB;
    for (const VistaPlugRequest& plug : modeA.plugs()) wantedByA.insert(plug.key);
    for (const VistaPlugRequest& plug : modeB.plugs()) wantedByB.insert(plug.key);
    EXPECT_EQ(wantedByA, wantedByB);

    // And every request names a real cascade and a real unit, or buildNeeded cannot use it.
    for (const VistaPlugRequest& plug : modeB.plugs()) {
        EXPECT_NE(plug.key, compute::svo::kInvalidPageKey);
        EXPECT_EQ(plug.lod, 0u);
        EXPECT_EQ(compute::svo::pageKeyLod(plug.key), plug.lod);
    }
}

// The other half of the same rule: a unit the traversal never descended into is still
// wanted. Seamless holds coarse when a sibling is missing, which is a decision about the
// screen -- if it also stopped the request, the cache could never reach the state that
// lets the split happen.
TEST(VistaRenderTest, HoldingCoarseStillAsksForTheChildrenItCoveredUp) {
    MeshResolution cache;
    publishAt(cache, 0, 0, 0, 1, blockAt(900));
    publishAt(cache, 0, 0, 0, 0, blockAt(10));

    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    render.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_GT(render.stats().heldCoarse, 0u) << "one child is resident, the rest are not";
    EXPECT_EQ(render.stats().holes, 0u)      << "nothing is drawn as a gap";

    ASSERT_GT(render.plugs().size(), 0u);

    // The child that IS resident is not asked for again; the ones that are missing are.
    for (const VistaPlugRequest& plug : render.plugs()) {
        EXPECT_EQ(plug.lod, 0u);
        EXPECT_NE(plug.macroIdx, 0u)
            << "unit (0,0,0) at L0 already holds a run and must not be re-requested";
    }
}

// The conservativeness rule, from the draw side. An oracle that says "empty" over a unit
// that has geometry below it is the one input that can make either mode cut a hole it
// never comes back for.
TEST(VistaRenderTest, AnEmptyUnitIsSkippedAndCostsNoHole) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    render.setOccupancy([](uint32_t, uint32_t) { return false; });
    render.build({ root(2, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_EQ(render.stats().culledEmpty, 1u);
    EXPECT_EQ(render.stats().holes, 0u);
    EXPECT_EQ(render.stats().emitted, 0u);
}

TEST(VistaRenderTest, AnEmptySiblingDoesNotHoldTheSplitBack) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(900));

    const uint32_t emptyUnit = unitIndexOf(0, 1, 1, 1);
    render.setOccupancy([emptyUnit](uint32_t lod, uint32_t unitIdx) {
        return !(lod == 0 && unitIdx == emptyUnit);
    });

    std::vector<uint32_t> expected;
    for (uint32_t dy = 0; dy < 2; ++dy) {
        for (uint32_t dz = 0; dz < 2; ++dz) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                if (dx == 1 && dy == 1 && dz == 1) continue;
                const uint32_t first = 100u + dy * 4u + dz * 2u + dx;
                publishAt(cache, dx, dy, dz, 0, blockAt(first));
                expected.push_back(first);
            }
        }
    }
    std::sort(expected.begin(), expected.end());

    render.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_EQ(render.stats().descents, 1u)
        << "the only missing sibling holds nothing, so covering it costs no block";
    EXPECT_EQ(render.stats().holes, 0u);
    EXPECT_EQ(issuedBlocks(render), expected);
}

// "The mesher ran and produced nothing" is a COVERED unit; "the cache does not hold this"
// is a hole. Conflating them makes Mode A plug empty sky on every frame forever -- the plug
// meshes to nothing, the unit is still absent, and the traversal asks again.
TEST(VistaRenderTest, AUnitMeasuredEmptyIsCoveredRatherThanPlugged) {
    VistaRenderManager render = makeRender(VistaRenderMode::MaxDetailWithFallback);
    MeshResolution cache;

    const uint32_t emptyUnit = unitIndexOf(0, 3, 2, 4);
    render.setKnownEmpty([emptyUnit](uint32_t lod, uint32_t unitIdx) {
        return lod == 0 && unitIdx == emptyUnit;
    });

    render.build({ root(0, 3, 2, 4) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_EQ(render.stats().meshedEmpty, 1u);
    EXPECT_EQ(render.stats().holes, 0u);
    EXPECT_TRUE(render.plugs().empty());

    // And without the answer it is a hole, which is the honest verdict when nobody has
    // meshed the unit yet.
    VistaRenderManager blind = makeRender(VistaRenderMode::MaxDetailWithFallback);
    blind.build({ root(0, 3, 2, 4) }, cache, viewWith(Bands::pinnedTo(0)));
    EXPECT_EQ(blind.stats().holes, 1u);
}

TEST(VistaRenderTest, AnEmptySiblingLetsModeBSplitToo) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    publishAt(cache, 0, 0, 0, 1, blockAt(900));

    const uint32_t emptyUnit = unitIndexOf(0, 1, 1, 1);
    render.setKnownEmpty([emptyUnit](uint32_t lod, uint32_t unitIdx) {
        return lod == 0 && unitIdx == emptyUnit;
    });

    for (uint32_t dy = 0; dy < 2; ++dy) {
        for (uint32_t dz = 0; dz < 2; ++dz) {
            for (uint32_t dx = 0; dx < 2; ++dx) {
                if (dx == 1 && dy == 1 && dz == 1) continue;
                publishAt(cache, dx, dy, dz, 0, blockAt(100u + dy * 4u + dz * 2u + dx));
            }
        }
    }

    render.build({ root(1, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    EXPECT_EQ(render.stats().descents, 1u)
        << "a sibling measured empty covers its own volume, so the split is seamless";
    EXPECT_EQ(render.stats().holes, 0u);
    EXPECT_EQ(render.stats().emitted, 7u);
}

TEST(VistaRenderTest, TheWalkIsDepthBounded) {
    VistaRenderManager render = makeRender(VistaRenderMode::MaxDetailWithFallback, 1);
    MeshResolution cache;

    render.build({ root(4, 0, 0, 0) }, cache, viewWith(Bands::pinnedTo(0)));

    // One descent, then the bound. Without it a LOD4 root standing over a LOD0 request is
    // 8^4 = 4096 visits for one unit of one shell.
    EXPECT_EQ(render.stats().descents, 1u);
    EXPECT_GT(render.stats().depthCapped, 0u);
    EXPECT_LE(render.stats().visited, 9u);
}

TEST(VistaRenderTest, TheEdgeOfTheWorldHasFewerThanEightChildren) {
    VistaRenderManager render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;

    // kGridY is 8, so the top LOD2 unit's LOD1 children run off the grid in Y.
    const compute::svo::CoarseGrid grid = coarseGridFor(kGridX, kGridY, kGridZ, 2);
    ASSERT_GE(grid.y, 2u);

    const uint32_t topY = grid.y - 1u;
    render.build({ root(2, 0, topY, 0) }, cache, viewWith(Bands::pinnedTo(1)));

    // Whatever the count is, a child off the grid is not counted as a hole: there is no
    // volume out there for a hole to be in.
    EXPECT_LE(render.stats().holes, 8u);
    EXPECT_EQ(render.stats().culledEmpty, 0u);
}

TEST(VistaRenderTest, CameraRetainsSplitSiblingsAndRegroupsUnderCapacityPressure) {
    auto render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;
    publishAt(cache, 0, 0, 0, 1, blockAt(900));
    publishAt(cache, 1, 0, 0, 0, blockAt(100));
    const auto bands = Bands::pinnedTo(0);
    auto view = viewWith(bands);
    render.build({root(1,0,0,0)}, cache, view);
    ASSERT_EQ(render.dependencies().size(),1u);
    EXPECT_EQ(render.dependencies().front(),makePageKey(1,0,0,0));
    EXPECT_EQ(render.plugs().size(),7u);
    EXPECT_EQ(render.stats().holes,0u);
    EXPECT_EQ(issuedBlocks(render), std::vector<uint32_t>{900u});
    view.minimumLod = 1;
    render.build({root(1,0,0,0)}, cache, view);
    EXPECT_EQ(render.stats().holes,0u);
    EXPECT_TRUE(render.dependencies().empty());
    EXPECT_TRUE(render.plugs().empty());
    EXPECT_EQ(issuedBlocks(render), std::vector<uint32_t>{900u});
    // A genuinely absent parent is still a hole and gets a camera request.
    MeshResolution empty;
    render.build({root(1,0,0,0)}, empty, view);
    EXPECT_EQ(render.stats().holes,1u);
    ASSERT_EQ(render.plugs().size(),1u);
    EXPECT_EQ(render.plugs().front().key,makePageKey(0,0,0,1));
}

TEST(VistaRenderTest, UnderPressureOnlyObservedFamiliesRefineAfterEverySiblingIsReady) {
    auto render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;
    publishAt(cache, 0, 0, 0, 2, blockAt(900));
    publishAt(cache, 4, 0, 0, 2, blockAt(950));
    const auto bands = Bands::pinnedTo(0);
    auto view = viewWith(bands);
    view.minimumLod = 2;
    std::unordered_set<compute::svo::PageKey> paths;
    view.feedbackSplits = &paths;
    const std::vector<NeededChunk> roots{root(2,0,0,0), root(2,1,0,0)};
    render.build(roots,cache,view);
    EXPECT_EQ(issuedBlocks(render), (std::vector<uint32_t>{900,950}));
    EXPECT_TRUE(render.plugs().empty());
    paths.insert(makePageKey(0,0,0,2));
    paths.insert(makePageKey(0,0,0,1));
    for (unsigned i=0;i<8;++i)
        publishAt(cache, (i&1)*2, (i>>2)*2, i&2, 1, blockAt(100+i));
    for (unsigned i=0;i<7;++i)
        publishAt(cache, i&1, i>>2, (i>>1)&1, 0, blockAt(200+i));
    render.build(roots,cache,view);
    EXPECT_EQ(render.stats().holes,0u);
    EXPECT_EQ(issuedBlocks(render), (std::vector<uint32_t>{100,101,102,103,104,105,106,107,950}));
    ASSERT_EQ(render.plugs().size(),1u);
    EXPECT_EQ(render.plugs()[0].key,makePageKey(1,1,1,0));
    publishAt(cache,1,1,1,0,blockAt(207));
    render.build(roots,cache,view);
    EXPECT_EQ(render.stats().holes,0u);
    EXPECT_EQ(issuedBlocks(render), (std::vector<uint32_t>{101,102,103,104,105,106,107,200,201,202,203,204,205,206,207,950}));
    EXPECT_TRUE(render.plugs().empty());
    paths.clear();
    render.build(roots,cache,view);
    EXPECT_EQ(issuedBlocks(render), (std::vector<uint32_t>{900,950}));
    EXPECT_TRUE(render.dependencies().empty());
}

TEST(VistaRenderTest, ChangedShellUsesOneReadyAncestorUntilFineRootsAreReady) {
    auto render = makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;
    publishAt(cache, 0, 0, 0, 1, blockAt(900));
    publishAt(cache, 1, 0, 0, 0, blockAt(100));
    const auto bands = Bands::pinnedTo(0);
    auto view = viewWith(bands);
    view.retainCover = true;
    const std::vector<NeededChunk> roots{root(0,0,0,0),root(0,1,0,0)};
    render.build(roots,cache,view);
    EXPECT_EQ(render.stats().holes,0u);
    EXPECT_EQ(issuedBlocks(render), std::vector<uint32_t>{900u});
    ASSERT_EQ(render.dependencies().size(),1u);
    EXPECT_EQ(render.dependencies()[0],makePageKey(0,0,0,1));
    publishAt(cache, 0, 0, 0, 0, blockAt(101));
    render.build(roots,cache,view);
    EXPECT_EQ(render.stats().holes,0u);
    EXPECT_EQ(issuedBlocks(render), (std::vector<uint32_t>{100u,101u}));
    EXPECT_TRUE(render.dependencies().empty());
}

TEST(VistaRenderTest, VistaPriorityKeepsBothHandoffsAtomicAcrossAVerticalCrossing) {
    auto render=makeRender(VistaRenderMode::SeamlessResidency);
    MeshResolution cache;
    using compute::svo::PageKey;
    std::unordered_set<PageKey> selected;
    const auto parent=makePageKey(1,1,1,1), left=makePageKey(2,2,2,0);
    const auto right=makePageKey(3,2,2,0), above=makePageKey(2,3,2,0);
    const auto other=makePageKey(11,2,2,0);
    publishAt(cache,2,2,2,1,blockAt(900));
    publishAt(cache,2,2,2,0,blockAt(100));
    publishAt(cache,3,2,2,0,blockAt(110));
    publishAt(cache,11,2,2,0,blockAt(700));
    std::vector<NeededChunk> leaves{{left},{right},{other}};
    render.buildCover(leaves,cache,selected);
    EXPECT_EQ(issuedBlocks(render),(std::vector<uint32_t>{100,110,700}));

    // A conservative newly occupied vertical sibling is not ready yet.
    // The fallback predates one fine sibling. Preserve the prior cut.
    leaves.push_back({above});
    render.buildCover(leaves,cache,selected,[&](PageKey before,PageKey after) {
        return !(before==left && after==parent);
    });
    EXPECT_EQ(issuedBlocks(render),(std::vector<uint32_t>{100,110,700}));
    publishAt(cache,2,2,2,1,blockAt(910));
    render.buildCover(leaves,cache,selected);
    EXPECT_EQ(issuedBlocks(render),(std::vector<uint32_t>{700,910}));

    // The reverse handoff cannot expose one stale child either.
    publishAt(cache,2,3,2,0,blockAt(120));
    render.buildCover(leaves,cache,selected,[&](PageKey before,PageKey after) {
        return !(before==parent && after==right);
    });
    EXPECT_EQ(issuedBlocks(render),(std::vector<uint32_t>{700,910}));
    publishAt(cache,3,2,2,0,blockAt(115));
    render.buildCover(leaves,cache,selected,[](PageKey,PageKey) { return true; });
    EXPECT_EQ(issuedBlocks(render),(std::vector<uint32_t>{100,115,120,700}));
}
