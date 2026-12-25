// Device-free: THE VISTA'S FALLBACK MIP IS ALWAYS THERE.
//
// VistaRenderManager draws a unit at whatever cascade is resident and covers a hole with a
// coarser ancestor. That only works if the ancestor is there, and "there" is two separate
// claims that fail for completely different reasons:
//
//   1. ADDRESSABILITY. The parent cell has to be inside the parent cascade's window at all.
//      A window is a clipmap, not a cache: a cell outside it is not slow, it is unreachable,
//      and no queue order rescues it. This is a property of cascadeWindowOrigin() and
//      cascadeWindowDim() TOGETHER -- the two are placed independently per cascade, so
//      their nesting is arranged by arithmetic rather than by construction.
//
//   2. ORDER. Given the parent is addressable, it has to be SERVED before the child and
//      SURRENDERED after it. That is makeAdditionKey() and makeEvictionKey(), and the two
//      are mirrors: additions build the trunk, evictions trim the leaves.
//
// Both halves are asserted here, and the order half is asserted with a NEGATIVE CONTROL --
// the same queue under the distance-first comparator that used to live in
// sweepDirtyZones(), which must be shown to break the invariant. Without that, a test of
// "the trunk arrives first" passes just as well against a queue that was never sorted, and
// this suite would be proving nothing about the change that produced it.
//
// The failure this suite exists to catch does not crash and does not count: the world fills
// in from the wrong end, holes close and reopen as the camera moves, and every streaming
// counter reads healthy the whole time.

#include <gtest/gtest.h>

#include "compute/streaming/sectorIndexPool.h"
#include "compute/streaming/sectorStreamKeys.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/sectorSpace.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>

using compute::streaming::additionKeyLod;
using compute::streaming::evictionKeyLod;
using compute::streaming::kNoSectorSlot;
using compute::streaming::makeAdditionKey;
using compute::streaming::makeEvictionKey;
using compute::streaming::radixSortStreamKeys;
using compute::streaming::SectorCell;
using compute::streaming::sectorDistance;
using compute::streaming::SectorIndexPool;
using compute::streaming::SectorSwapJob;
using compute::streaming::SectorSwapPlan;
using compute::streaming::streamKeyPayload;

using compute::svo::cascadeWindowDim;
using compute::svo::cascadeWindowMinDim;
using compute::svo::cascadeWindowOrigin;
using compute::svo::cascadeWindowOriginClamped;
using compute::svo::clipFloorTo;
using compute::svo::coarseGridFor;
using compute::svo::coarseGroupSpan;
using compute::svo::kClipHalfExtentUnits;
using compute::svo::kSectorEdge;

namespace {
    constexpr uint32_t kCascades = 11;

    // The shipping window: 16 units per axis, which is 4 sectors.
    const uint32_t kDim = cascadeWindowMinDim(kClipHalfExtentUnits);

    int32_t floorDivI(int32_t v, int32_t d) {
        return (v >= 0) ? (v / d) : -(((-v) + d - 1) / d);
    }

    // ⚠️ THE PARENT RELATION, AND IT IS THE WHOLE SUBJECT OF THIS FILE.
    //
    // A sector at cascade L covers units [4s, 4s+4). Those units' parents at L+1 are
    // [2s, 2s+2), and both of them fall in sector floorDiv(2s, 4) == floorDiv(s, 2) --
    // 2s is even, so 2s and 2s+1 cannot straddle a sector boundary. So one sector's parent
    // is exactly one sector, per axis, and it is a halving.
    int32_t parentSector(int32_t s) { return floorDivI(s, 2); }

    // One cascade's window, in SECTOR cells. Mirrors what StreamingManager::shiftWindows()
    // and sweepDirtyZones() do between them: place the origin, snap it, divide by the
    // sector edge, and walk dim/4 cells per axis.
    struct Window {
        int32_t  originS[3] = { 0, 0, 0 };
        uint32_t dimS = 0;

        bool covers(int32_t sx, int32_t sy, int32_t sz) const {
            const int32_t d = static_cast<int32_t>(dimS);
            return sx >= originS[0] && sx < originS[0] + d
                && sy >= originS[1] && sy < originS[1] + d
                && sz >= originS[2] && sz < originS[2] + d;
        }
    };

    // `worldChunks` of 0 means "world unknown", which is the unbounded placement: every
    // cascade takes the full requested dimension and the origin is never clamped. Anything
    // else is the shipping case, where a deep cascade's window is capped at its own world
    // extent and dragged onto it.
    Window windowFor(int32_t cameraChunk[3], uint32_t lod, uint32_t worldChunks) {
        Window w;
        const uint32_t dim = cascadeWindowDim(kDim, worldChunks, worldChunks, worldChunks, lod);

        const uint32_t units = worldChunks == 0
                             ? 0u
                             : coarseGridFor(worldChunks, worldChunks, worldChunks, lod).x;

        for (uint32_t a = 0; a < 3; ++a) {
            const int32_t o = cascadeWindowOriginClamped(cameraChunk[a], lod, dim, units);
            w.originS[a] = floorDivI(o, static_cast<int32_t>(kSectorEdge));
        }
        w.dimS = dim / kSectorEdge;
        return w;
    }

    // The camera's own sector cell at a cascade -- what sectorDistance() is measured from,
    // and what sweepDirtyZones() computes.
    void cameraSector(int32_t cameraChunk[3], uint32_t lod, int32_t out[3]) {
        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));
        for (uint32_t a = 0; a < 3; ++a) {
            out[a] = floorDivI(clipFloorTo(cameraChunk[a], span) / span,
                               static_cast<int32_t>(kSectorEdge));
        }
    }

    // THE ADDITION QUEUE, built the way sweepDirtyZones() builds it: every cell of every
    // cascade's window, keyed by (lod, distance-from-camera, index), radix sorted.
    struct Queue {
        std::vector<SectorCell> cells;
        std::vector<uint64_t>   keys;
    };

    Queue buildAdditionQueue(int32_t cameraChunk[3], uint32_t cascades, uint32_t worldChunks) {
        Queue q;
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            const Window w = windowFor(cameraChunk, lod, worldChunks);

            int32_t cam[3];
            cameraSector(cameraChunk, lod, cam);

            const int32_t d = static_cast<int32_t>(w.dimS);
            for (int32_t z = 0; z < d; ++z) {
                for (int32_t y = 0; y < d; ++y) {
                    for (int32_t x = 0; x < d; ++x) {
                        const int32_t sx = w.originS[0] + x;
                        const int32_t sy = w.originS[1] + y;
                        const int32_t sz = w.originS[2] + z;

                        const uint32_t slot = static_cast<uint32_t>(q.cells.size());
                        q.cells.push_back(SectorCell{ lod, sx, sy, sz });
                        q.keys.push_back(makeAdditionKey(
                            lod, sectorDistance(sx, sy, sz, cam[0], cam[1], cam[2]), slot));
                    }
                }
            }
        }
        return q;
    }

    uint64_t cellId(const SectorCell& c) {
        return (static_cast<uint64_t>(c.lod) << 60)
             ^ (static_cast<uint64_t>(static_cast<uint32_t>(c.sx)) << 40)
             ^ (static_cast<uint64_t>(static_cast<uint32_t>(c.sy)) << 20)
             ^  static_cast<uint64_t>(static_cast<uint32_t>(c.sz));
    }

    // Serve a queue in the order given and report the FIRST moment a child became resident
    // while the parent it would have to fall back to was addressable and still missing.
    // Returns true when that never happened.
    //
    // `outWitness` names the offending child, so a failure says which cell and which
    // cascade rather than only that one exists.
    bool serveAndCheck(const Queue& q, const std::vector<uint64_t>& order,
                       int32_t cameraChunk[3], uint32_t cascades, uint32_t worldChunks,
                       SectorCell& outWitness) {
        std::vector<Window> windows(cascades);
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            windows[lod] = windowFor(cameraChunk, lod, worldChunks);
        }

        std::set<uint64_t> resident;

        for (const uint64_t key : order) {
            const SectorCell& c = q.cells[streamKeyPayload(key)];
            resident.insert(cellId(c));

            // The top cascade is the trunk: it has no ancestor to fall back to and needs
            // none. Everything below it does.
            if (c.lod + 1 >= cascades) continue;

            const SectorCell parent{ c.lod + 1, parentSector(c.sx), parentSector(c.sy),
                                     parentSector(c.sz) };

            // A parent outside its own window is unreachable and is failure (1), not
            // failure (2) -- it is asserted separately and directly, so it is not folded
            // into this answer.
            if (!windows[parent.lod].covers(parent.sx, parent.sy, parent.sz)) continue;

            if (resident.count(cellId(parent)) == 0) { outWitness = c; return false; }
        }
        return true;
    }
}

class VistaMipGuaranteeTest : public ::testing::Test {};

// ---------------------------------------------------------------------------------------
// 1. ADDRESSABILITY. No amount of queue order can serve a cell the window cannot name.
// ---------------------------------------------------------------------------------------

TEST_F(VistaMipGuaranteeTest, EveryCellsParentIsInsideTheParentCascadesWindow) {
    // Sweep the camera across two full sector periods on every axis, plus the negative
    // side of the origin -- the placement snaps DOWN, so unit -1 and unit 0 are where a
    // truncating divide would fold two cells into one and hide exactly this bug.
    for (int32_t cam = -40; cam <= 40; ++cam) {
        int32_t camera[3] = { cam, cam / 2, -cam };

        for (uint32_t lod = 0; lod + 1 < kCascades; ++lod) {
            const Window child  = windowFor(camera, lod, 0);
            const Window parent = windowFor(camera, lod + 1, 0);

            const int32_t d = static_cast<int32_t>(child.dimS);
            for (int32_t z = 0; z < d; ++z) {
                for (int32_t y = 0; y < d; ++y) {
                    for (int32_t x = 0; x < d; ++x) {
                        const int32_t sx = child.originS[0] + x;
                        const int32_t sy = child.originS[1] + y;
                        const int32_t sz = child.originS[2] + z;

                        ASSERT_TRUE(parent.covers(parentSector(sx), parentSector(sy),
                                                  parentSector(sz)))
                            << "camera " << cam << ": LOD" << lod << " sector ("
                            << sx << "," << sy << "," << sz << ") has its LOD" << (lod + 1)
                            << " parent (" << parentSector(sx) << "," << parentSector(sy)
                            << "," << parentSector(sz) << ") outside a window at ["
                            << parent.originS[0] << "," << parent.originS[1] << ","
                            << parent.originS[2] << ") + " << parent.dimS
                            << " -- that parent is unreachable, not late";
                    }
                }
            }
        }
    }
}

TEST_F(VistaMipGuaranteeTest, ParentAddressabilitySurvivesTheWorldClampAndTheNarrowCascades) {
    // The shipping shape: a bounded world, so the deep cascades are capped to a few units
    // and every window is dragged onto [0, units). Both of those are places the nesting
    // above could be lost -- a capped parent window is NARROWER than the child's in its own
    // units, and the clamp moves the two by different amounts.
    for (uint32_t worldChunks : { 16u, 64u, 128u, 200u }) {
        for (int32_t cam = 0; cam <= 64; ++cam) {
            int32_t camera[3] = { cam, cam, cam };

            for (uint32_t lod = 0; lod + 1 < kCascades; ++lod) {
                const Window child  = windowFor(camera, lod, worldChunks);
                const Window parent = windowFor(camera, lod + 1, worldChunks);

                const int32_t d = static_cast<int32_t>(child.dimS);
                for (int32_t z = 0; z < d; ++z) {
                    for (int32_t y = 0; y < d; ++y) {
                        for (int32_t x = 0; x < d; ++x) {
                            const int32_t sx = child.originS[0] + x;
                            const int32_t sy = child.originS[1] + y;
                            const int32_t sz = child.originS[2] + z;

                            ASSERT_TRUE(parent.covers(parentSector(sx), parentSector(sy),
                                                      parentSector(sz)))
                                << "world " << worldChunks << " chunks, camera " << cam
                                << ": LOD" << lod << " sector (" << sx << "," << sy << ","
                                << sz << ") has no addressable LOD" << (lod + 1) << " parent";
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// 2. ORDER: the addition queue.
// ---------------------------------------------------------------------------------------

TEST_F(VistaMipGuaranteeTest, TheSortedQueueIsPartitionedCoarsestCascadeFirst) {
    int32_t camera[3] = { 37, 5, -19 };

    Queue q = buildAdditionQueue(camera, kCascades, 0);
    ASSERT_FALSE(q.keys.empty());

    std::vector<uint64_t> scratch;
    radixSortStreamKeys(q.keys, scratch);

    // Descending cascade, with no interleaving whatsoever: the LAST LOD10 sector is queued
    // before the FIRST LOD9 one. Interleaving is the failure that produces a child with no
    // parent, and a merely "mostly coarse first" order produces it rarely enough to look
    // like a disk hiccup.
    uint32_t previous = additionKeyLod(q.keys.front());
    for (const uint64_t key : q.keys) {
        const uint32_t lod = additionKeyLod(key);
        EXPECT_LE(lod, previous) << "the addition queue went finer and then coarser again";
        previous = lod;
    }

    EXPECT_EQ(additionKeyLod(q.keys.front()), kCascades - 1)
        << "the trunk is not at the head of the addition queue";
    EXPECT_EQ(additionKeyLod(q.keys.back()), 0u)
        << "a LOD0 leaf is not at the tail of the addition queue";
}

TEST_F(VistaMipGuaranteeTest, WithinACascadeTheNearShellsAreQueuedBeforeTheFarOnes) {
    int32_t camera[3] = { 0, 0, 0 };

    Queue q = buildAdditionQueue(camera, kCascades, 0);
    std::vector<uint64_t> scratch;
    radixSortStreamKeys(q.keys, scratch);

    // Distance is the second field, so it must be monotone inside each cascade's run --
    // and must NOT be monotone across the whole queue, which would mean the cascade field
    // is not actually the more significant one.
    std::map<uint32_t, uint32_t> lastDistance;
    for (const uint64_t key : q.keys) {
        const uint32_t lod = additionKeyLod(key);
        const uint32_t distance = compute::streaming::additionKeyDistance(key);

        const auto seen = lastDistance.find(lod);
        if (seen != lastDistance.end()) {
            EXPECT_LE(seen->second, distance)
                << "LOD" << lod << " went far and then near again";
        }
        lastDistance[lod] = distance;
    }
}

TEST_F(VistaMipGuaranteeTest, NoChildIsEverServedBeforeItsParent) {
    // THE DELIVERABLE. Drain the real queue in the real order and check the real invariant
    // after every single service, not just at the end -- a queue that ends correct having
    // passed through an incorrect state is exactly a hole that opens and closes.
    for (int32_t cam : { -33, -4, 0, 1, 7, 16, 41 }) {
        int32_t camera[3] = { cam, cam + 3, cam - 11 };

        Queue q = buildAdditionQueue(camera, kCascades, 0);
        std::vector<uint64_t> scratch;
        radixSortStreamKeys(q.keys, scratch);

        SectorCell witness{};
        EXPECT_TRUE(serveAndCheck(q, q.keys, camera, kCascades, 0, witness))
            << "camera " << cam << ": LOD" << witness.lod << " sector (" << witness.sx
            << "," << witness.sy << "," << witness.sz << ") was made resident with its "
            << "fallback mip still missing";
    }
}

TEST_F(VistaMipGuaranteeTest, TheDistanceFirstOrderThisReplacedDoesBreakTheGuarantee) {
    // THE NEGATIVE CONTROL, and without it the test above proves nothing about the
    // ordering: an unsorted queue built cascade by cascade would pass it by accident.
    //
    // This is the comparator sweepDirtyZones() used to carry -- nearest first, then finest.
    // Its argument was that a coarse sector two rings out is still covering a hole the
    // camera is looking at, which is true; what it costs is asserted here.
    int32_t camera[3] = { 0, 0, 0 };

    Queue q = buildAdditionQueue(camera, kCascades, 0);

    std::vector<uint32_t> index(q.cells.size());
    for (uint32_t i = 0; i < index.size(); ++i) index[i] = i;

    std::vector<int32_t> chebyshev(q.cells.size());
    for (uint32_t i = 0; i < index.size(); ++i) {
        const SectorCell& c = q.cells[i];
        int32_t cam[3];
        cameraSector(camera, c.lod, cam);
        chebyshev[i] = std::max(std::max(std::abs(c.sx - cam[0]), std::abs(c.sy - cam[1])),
                                std::abs(c.sz - cam[2]));
    }

    std::stable_sort(index.begin(), index.end(), [&](uint32_t a, uint32_t b) {
        if (chebyshev[a] != chebyshev[b]) return chebyshev[a] < chebyshev[b];
        return q.cells[a].lod < q.cells[b].lod;
    });

    std::vector<uint64_t> order;
    order.reserve(index.size());
    for (const uint32_t i : index) order.push_back(makeAdditionKey(0, 0, i));

    SectorCell witness{};
    EXPECT_FALSE(serveAndCheck(q, order, camera, kCascades, 0, witness))
        << "the distance-first order served every parent before its child, which would "
           "mean the cascade-first key buys nothing and this whole change is inert";
}

// ---------------------------------------------------------------------------------------
// 3. ORDER: the eviction queue, which is the same claim run backwards.
// ---------------------------------------------------------------------------------------

TEST_F(VistaMipGuaranteeTest, EveryLeafIsSurrenderedBeforeAnyTrunkSector) {
    int32_t camera[3] = { 12, 12, 12 };

    std::vector<uint64_t> keys;
    for (uint32_t lod = 0; lod < kCascades; ++lod) {
        int32_t cam[3];
        cameraSector(camera, lod, cam);

        const Window w = windowFor(camera, lod, 0);
        const int32_t d = static_cast<int32_t>(w.dimS);
        for (int32_t z = 0; z < d; ++z) {
            for (int32_t y = 0; y < d; ++y) {
                for (int32_t x = 0; x < d; ++x) {
                    const int32_t sx = w.originS[0] + x;
                    const int32_t sy = w.originS[1] + y;
                    const int32_t sz = w.originS[2] + z;
                    keys.push_back(makeEvictionKey(
                        lod, sectorDistance(sx, sy, sz, cam[0], cam[1], cam[2]),
                        static_cast<uint32_t>(keys.size())));
                }
            }
        }
    }

    std::vector<uint64_t> scratch;
    radixSortStreamKeys(keys, scratch);

    uint32_t previous = evictionKeyLod(keys.front());
    for (const uint64_t key : keys) {
        const uint32_t lod = evictionKeyLod(key);
        EXPECT_GE(lod, previous) << "the eviction queue offered the trunk before a leaf";
        previous = lod;
    }

    EXPECT_EQ(evictionKeyLod(keys.front()), 0u) << "a leaf is not first to be sacrificed";
    EXPECT_EQ(evictionKeyLod(keys.back()), kCascades - 1) << "the trunk is not last";
}

TEST_F(VistaMipGuaranteeTest, AWindowProtectPredicateCannotStrandAChildAboveAnEvictedParent) {
    // ⚠️ THE NON-OBVIOUS HALF. `protect` keeps the two queues from fighting by refusing to
    // offer a cell that is inside its own cascade's window -- otherwise the addition queue
    // re-proposes it the moment it is evicted, and that cycle spends the whole decode
    // budget on one cell with every counter reading healthy.
    //
    // On its face that predicate could strand a child: protect the child because it is in
    // window, then evict its parent because the parent is not. It cannot, and the reason is
    // the FIRST test in this file -- a child in window has its parent in window too, so
    // protection propagates UP the tree by exactly the nesting that makes the parent
    // addressable. Asserted rather than reasoned, because the two live in different files.
    int32_t camera[3] = { 20, 20, 20 };

    std::vector<Window> windows(kCascades);
    for (uint32_t lod = 0; lod < kCascades; ++lod) windows[lod] = windowFor(camera, lod, 0);

    const auto inWindow = [&](const SectorCell& c) {
        return c.lod < kCascades && windows[c.lod].covers(c.sx, c.sy, c.sz);
    };

    for (uint32_t lod = 0; lod + 1 < kCascades; ++lod) {
        const Window& w = windows[lod];
        const int32_t d = static_cast<int32_t>(w.dimS);
        for (int32_t z = 0; z < d; ++z) {
            for (int32_t y = 0; y < d; ++y) {
                for (int32_t x = 0; x < d; ++x) {
                    const SectorCell child{ lod, w.originS[0] + x, w.originS[1] + y,
                                            w.originS[2] + z };
                    ASSERT_TRUE(inWindow(child));

                    const SectorCell parent{ lod + 1, parentSector(child.sx),
                                             parentSector(child.sy), parentSector(child.sz) };
                    ASSERT_TRUE(inWindow(parent))
                        << "LOD" << lod << " sector (" << child.sx << "," << child.sy << ","
                        << child.sz << ") is protected from eviction while its parent is "
                        << "not -- the protect predicate would evict the mip under it";
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// 4. THE TWO QUEUES DRIVING THE REAL ALLOCATOR, under pressure.
// ---------------------------------------------------------------------------------------

TEST_F(VistaMipGuaranteeTest, APoolTooSmallForTheWindowKeepsTheTrunkAndDropsTheLeaves) {
    // The pool cannot hold every cascade's window, which is the only condition under which
    // eviction runs at all -- see [[pool-size-is-the-only-pressure]]. What must come out is
    // LOD0, and what must survive is everything the traversal falls back to.
    int32_t camera[3] = { 0, 0, 0 };

    Queue q = buildAdditionQueue(camera, kCascades, 0);
    std::vector<uint64_t> scratch;
    radixSortStreamKeys(q.keys, scratch);

    // Room for well under the queue, so the tail is starved by construction.
    const uint32_t slots = static_cast<uint32_t>(q.cells.size()) / 3u;
    ASSERT_GT(slots, 0u);

    SectorIndexPool pool;
    ASSERT_TRUE(pool.initialize(kCascades, slots));

    SectorSwapPlan plan;
    plan.additionKeys  = q.keys.data();
    plan.additionCount = static_cast<uint32_t>(q.keys.size());
    plan.cells         = q.cells.data();
    plan.cellCount     = static_cast<uint32_t>(q.cells.size());
    plan.maxJobs       = slots;

    std::vector<SectorSwapJob> jobs;
    ASSERT_GT(pool.planSwap(plan, jobs), 0u);
    for (const SectorSwapJob& job : jobs) ASSERT_TRUE(pool.publish(job.slot, ~0ull));

    // The pool was filled from the head of the queue, so what it holds is a PREFIX of the
    // cascade order. The frontier is the finest cascade any slot reached; everything
    // coarser than it must be whole, and everything finer must be untouched.
    uint32_t frontier = kCascades;
    for (const SectorCell& c : q.cells) {
        if (pool.holds(c.lod, c.sx, c.sy, c.sz) && c.lod < frontier) frontier = c.lod;
    }
    ASSERT_LT(frontier, kCascades) << "the pool seated nothing at all";
    EXPECT_GT(frontier, 0u) << "a pool a third the size of the window reached LOD0, which "
                               "means the queue was not cascade-ordered";

    // ABOVE THE FRONTIER: whole. This is the fallback guarantee stated as a pool census --
    // whatever the traversal cannot find at the frontier, it finds at every cascade above.
    for (const SectorCell& c : q.cells) {
        if (c.lod <= frontier) continue;
        EXPECT_TRUE(pool.holds(c.lod, c.sx, c.sy, c.sz))
            << "LOD" << c.lod << " sector (" << c.sx << "," << c.sy << "," << c.sz
            << ") is missing although the pool reached LOD" << frontier
            << " -- slots went to leaves before the trunk was whole";
    }

    // BELOW THE FRONTIER: untouched. The mirror claim, and the one that fails if the queue
    // is merely mostly-ordered: a single LOD0 slot seated while LOD5 is still short is a
    // leaf drawn over a hole its own parent could have covered.
    for (const SectorCell& c : q.cells) {
        if (c.lod >= frontier) continue;
        EXPECT_FALSE(pool.holds(c.lod, c.sx, c.sy, c.sz))
            << "LOD" << c.lod << " sector (" << c.sx << "," << c.sy << "," << c.sz
            << ") took a slot while LOD" << frontier << " was still incomplete";
    }
}

// ---------------------------------------------------------------------------------------
// 5. THE SORT ITSELF. Everything above is only true if this is.
// ---------------------------------------------------------------------------------------

TEST_F(VistaMipGuaranteeTest, TheRadixPassAgreesWithAComparatorAndIsStable) {
    std::vector<uint64_t> keys;

    // Deliberately adversarial: repeated (lod, distance) pairs with distinct payloads, so
    // stability is observable, and a spread across every byte lane of the key.
    for (uint32_t lod = 0; lod < kCascades; ++lod) {
        for (uint32_t d = 0; d < 40; ++d) {
            for (uint32_t p = 0; p < 3; ++p) {
                keys.push_back(makeAdditionKey(lod, (d * 7919u) % 1024u,
                                               lod * 1000u + d * 10u + p));
            }
        }
    }

    std::vector<uint64_t> expected = keys;
    std::stable_sort(expected.begin(), expected.end());

    std::vector<uint64_t> scratch;
    radixSortStreamKeys(keys, scratch);

    ASSERT_EQ(keys.size(), expected.size());
    EXPECT_EQ(keys, expected) << "the radix pass and a comparator disagree, so every "
                                "ordering claim in this file is about a different queue";
}

TEST_F(VistaMipGuaranteeTest, TheRadixPassHandlesTheDegenerateSizes) {
    std::vector<uint64_t> scratch;

    std::vector<uint64_t> empty;
    radixSortStreamKeys(empty, scratch);
    EXPECT_TRUE(empty.empty());

    std::vector<uint64_t> one{ makeAdditionKey(4, 9, 77) };
    radixSortStreamKeys(one, scratch);
    ASSERT_EQ(one.size(), 1u);
    EXPECT_EQ(streamKeyPayload(one[0]), 77u);

    // One cascade only, which puts every key in a single bucket for the top two bytes --
    // the case the skip-this-byte shortcut exists for, and the one where a buffer flip
    // that was not skipped would leave the answer in the scratch vector.
    std::vector<uint64_t> single;
    for (uint32_t d = 20; d > 0; --d) single.push_back(makeAdditionKey(3, d, d));
    radixSortStreamKeys(single, scratch);

    for (size_t i = 1; i < single.size(); ++i) {
        EXPECT_LT(single[i - 1], single[i]) << "a single-cascade queue came back unsorted";
    }
}
