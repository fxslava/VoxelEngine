// Device-free: the four-phase frame's queue construction and matching, driven
// against a fake ledger and a fake phase sink. These are the contracts every
// later stage of the migration is built on top of -- additions coarse-to-fine so
// an ancestor is requested ahead of its children, evictions fine-to-coarse so
// detail is surrendered before coverage, no parent with resident children in the
// eviction queue at all, a matching that is a 1:1 linear zip, and a Phase 4
// dispatch that is exactly the batch Phase 2 committed. A drift in any of them
// is silent: the world goes holey, or a page the frame's own mesh dispatch is
// about to sample is handed to somebody else mid-frame.

#include <gtest/gtest.h>

#include "compute/svo/virtualGeometryFrame.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

using compute::svo::AdditionCandidate;
using compute::svo::buildAdditionQueue;
using compute::svo::buildEvictionQueue;
using compute::svo::EvictionCandidate;
using compute::svo::expandNeededAncestors;
using compute::svo::GeometryOperation;
using compute::svo::IGeometryLedger;
using compute::svo::IGeometryPhaseSink;
using compute::svo::kInvalidGeometrySlot;
using compute::svo::kInvalidPageKey;
using compute::svo::makePageKey;
using compute::svo::MatchBound;
using compute::svo::matchQueues;
using compute::svo::NeededChunk;
using compute::svo::PageKey;
using compute::svo::pageKeyLod;
using compute::svo::parentKeyOf;
using compute::svo::ResidentPageView;
using compute::svo::sortAdditionQueue;
using compute::svo::sortEvictionQueue;
using compute::svo::VirtualGeometryFrame;

namespace {
    class FakeLedger : public IGeometryLedger {
    public:
        std::vector<ResidentPageView> pages;

        void add(PageKey key, uint32_t slot, uint64_t lastVisibleFrame = 0,
                 uint32_t residentChildren = 0) {
            pages.push_back({key, slot, lastVisibleFrame, residentChildren});
        }

        bool isResident(PageKey key) const override {
            for (const ResidentPageView& page : pages) {
                if (page.key == key) return true;
            }
            return false;
        }

        void collectResidentPages(std::vector<ResidentPageView>& out) const override {
            out = pages;
        }
    };

    class FakeSink : public IGeometryPhaseSink {
    public:
        std::vector<GeometryOperation> applied;
        std::vector<GeometryOperation> meshed;
        int  flips        = 0;
        int  flipAtApply  = -1;
        int  flipAtMesh   = -1;

        void applyOperations(const std::vector<GeometryOperation>& ops) override {
            applied     = ops;
            flipAtApply = flips;
        }

        void meshOperations(const std::vector<GeometryOperation>& ops) override {
            meshed     = ops;
            flipAtMesh = flips;
        }

        void flipTables() override { ++flips; }
    };

    PageKey key(int32_t x, int32_t y, int32_t z, uint32_t lod) {
        return makePageKey(x, y, z, lod);
    }

    std::vector<uint32_t> slots(std::initializer_list<uint32_t> list) {
        return std::vector<uint32_t>(list);
    }

    bool sameOperations(const std::vector<GeometryOperation>& a,
                        const std::vector<GeometryOperation>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].slot != b[i].slot) return false;
            if (a[i].evictKey != b[i].evictKey) return false;
            if (a[i].addKey != b[i].addKey) return false;
        }
        return true;
    }
}

TEST(VirtualGeometryQueueTest, AdditionsAreSortedCoarseToFine) {
    std::vector<AdditionCandidate> queue = {
        {key(0, 0, 0, 0), 10.0f},
        {key(1, 0, 0, 3), 90.0f},
        {key(2, 0, 0, 1), 50.0f},
        {key(3, 0, 0, 2), 20.0f},
    };

    sortAdditionQueue(queue);

    ASSERT_EQ(queue.size(), 4u);
    EXPECT_EQ(pageKeyLod(queue[0].key), 3u);
    EXPECT_EQ(pageKeyLod(queue[1].key), 2u);
    EXPECT_EQ(pageKeyLod(queue[2].key), 1u);
    EXPECT_EQ(pageKeyLod(queue[3].key), 0u);
}

TEST(VirtualGeometryQueueTest, AdditionsBreakTiesByDistanceNearestFirst) {
    std::vector<AdditionCandidate> queue = {
        {key(0, 0, 0, 2), 400.0f},
        {key(1, 0, 0, 2), 4.0f},
        {key(2, 0, 0, 2), 100.0f},
        {key(3, 0, 0, 5), 900.0f},
    };

    sortAdditionQueue(queue);

    ASSERT_EQ(queue.size(), 4u);
    EXPECT_EQ(pageKeyLod(queue[0].key), 5u);
    EXPECT_FLOAT_EQ(queue[1].distSq, 4.0f);
    EXPECT_FLOAT_EQ(queue[2].distSq, 100.0f);
    EXPECT_FLOAT_EQ(queue[3].distSq, 400.0f);
}

TEST(VirtualGeometryQueueTest, AnAncestorIsAlwaysQueuedAheadOfItsChildren) {
    const PageKey leaf   = key(12, 4, 20, 0);
    const PageKey parent = parentKeyOf(leaf);
    const PageKey grand  = parentKeyOf(parent);

    std::vector<NeededChunk> needed = {{leaf, 1.0f}};
    expandNeededAncestors(needed, 3);

    FakeLedger ledger;
    std::vector<AdditionCandidate> queue;
    buildAdditionQueue(needed, ledger, queue);

    ASSERT_EQ(queue.size(), 3u);
    EXPECT_EQ(queue[0].key, grand);
    EXPECT_EQ(queue[1].key, parent);
    EXPECT_EQ(queue[2].key, leaf);
}

TEST(VirtualGeometryQueueTest, AncestorExpansionStopsAtMaxLod) {
    std::vector<NeededChunk> needed = {{key(64, 8, 64, 0), 1.0f}};
    expandNeededAncestors(needed, 11);

    ASSERT_EQ(needed.size(), 11u);

    std::unordered_set<uint32_t> lods;
    for (const NeededChunk& chunk : needed) lods.insert(pageKeyLod(chunk.key));
    EXPECT_EQ(lods.size(), 11u);
    EXPECT_EQ(lods.count(10u), 1u);
    EXPECT_EQ(lods.count(11u), 0u);
}

TEST(VirtualGeometryQueueTest, AnAncestorInheritsTheNearestDescendantDistance) {
    const PageKey nearLeaf = key(0, 0, 0, 0);
    const PageKey farLeaf  = key(1, 0, 0, 0);
    ASSERT_EQ(parentKeyOf(nearLeaf), parentKeyOf(farLeaf));

    std::vector<NeededChunk> needed = {{farLeaf, 900.0f}, {nearLeaf, 4.0f}};
    expandNeededAncestors(needed, 2);

    const PageKey parent = parentKeyOf(nearLeaf);
    float parentDist = -1.0f;
    for (const NeededChunk& chunk : needed) {
        if (chunk.key == parent) parentDist = chunk.distSq;
    }
    EXPECT_FLOAT_EQ(parentDist, 4.0f);
}

TEST(VirtualGeometryQueueTest, ResidentChunksNeverEnterTheAdditionQueue) {
    FakeLedger ledger;
    ledger.add(key(0, 0, 0, 0), 7);

    const std::vector<NeededChunk> needed = {
        {key(0, 0, 0, 0), 1.0f},
        {key(1, 0, 0, 0), 2.0f},
    };

    std::vector<AdditionCandidate> queue;
    buildAdditionQueue(needed, ledger, queue);

    ASSERT_EQ(queue.size(), 1u);
    EXPECT_EQ(queue[0].key, key(1, 0, 0, 0));
}

TEST(VirtualGeometryQueueTest, EvictionsAreSortedFineToCoarse) {
    std::vector<EvictionCandidate> queue = {
        {key(0, 0, 0, 4), 0, 100},
        {key(1, 0, 0, 0), 1, 100},
        {key(2, 0, 0, 2), 2, 100},
        {key(3, 0, 0, 1), 3, 100},
    };

    sortEvictionQueue(queue);

    ASSERT_EQ(queue.size(), 4u);
    EXPECT_EQ(pageKeyLod(queue[0].key), 0u);
    EXPECT_EQ(pageKeyLod(queue[1].key), 1u);
    EXPECT_EQ(pageKeyLod(queue[2].key), 2u);
    EXPECT_EQ(pageKeyLod(queue[3].key), 4u);
}

TEST(VirtualGeometryQueueTest, EvictionsBreakTiesByStalenessOldestFirst) {
    std::vector<EvictionCandidate> queue = {
        {key(0, 0, 0, 0), 0, 900},
        {key(1, 0, 0, 0), 1, 3},
        {key(2, 0, 0, 0), 2, 50},
    };

    sortEvictionQueue(queue);

    ASSERT_EQ(queue.size(), 3u);
    EXPECT_EQ(queue[0].lastVisibleFrame, 3u);
    EXPECT_EQ(queue[1].lastVisibleFrame, 50u);
    EXPECT_EQ(queue[2].lastVisibleFrame, 900u);
}

TEST(VirtualGeometryQueueTest, TheCascadeKeyOutranksStaleness) {
    std::vector<EvictionCandidate> queue = {
        {key(0, 0, 0, 0), 0, 999999},
        {key(1, 0, 0, 3), 1, 1},
    };

    sortEvictionQueue(queue);

    EXPECT_EQ(pageKeyLod(queue[0].key), 0u);
    EXPECT_EQ(pageKeyLod(queue[1].key), 3u);
}

TEST(VirtualGeometryQueueTest, APageWithResidentChildrenNeverEntersTheEvictionQueue) {
    const PageKey leaf   = key(6, 2, 10, 0);
    const PageKey parent = parentKeyOf(leaf);

    std::vector<ResidentPageView> resident = {
        {leaf, 0, 5, 0},
        {parent, 1, 5, 1},
    };

    std::vector<EvictionCandidate> queue;
    buildEvictionQueue(resident, {}, queue);

    ASSERT_EQ(queue.size(), 1u);
    EXPECT_EQ(queue[0].key, leaf);
}

TEST(VirtualGeometryQueueTest, ThePyramidSurvivesAWholeFrameOfPressure) {
    std::vector<ResidentPageView> resident;
    for (int32_t x = 0; x < 8; ++x) resident.push_back({key(x, 0, 0, 0), (uint32_t)x, 1, 0});
    for (int32_t x = 0; x < 4; ++x) resident.push_back({key(x, 0, 0, 1), (uint32_t)(8 + x), 1, 2});
    for (int32_t x = 0; x < 2; ++x) resident.push_back({key(x, 0, 0, 2), (uint32_t)(12 + x), 1, 2});

    std::vector<EvictionCandidate> queue;
    buildEvictionQueue(resident, {}, queue);

    ASSERT_EQ(queue.size(), 8u);
    for (const EvictionCandidate& candidate : queue) EXPECT_EQ(pageKeyLod(candidate.key), 0u);
}

TEST(VirtualGeometryQueueTest, NeededPagesAreFilteredOutOfTheEvictionQueue) {
    const PageKey boundaryNeighbour = key(9, 0, 0, 0);

    std::vector<ResidentPageView> resident = {
        {key(8, 0, 0, 0), 0, 1, 0},
        {boundaryNeighbour, 1, 1, 0},
    };

    std::unordered_set<PageKey> needed = {boundaryNeighbour};

    std::vector<EvictionCandidate> queue;
    buildEvictionQueue(resident, needed, queue);

    ASSERT_EQ(queue.size(), 1u);
    EXPECT_EQ(queue[0].key, key(8, 0, 0, 0));
}

// The vista is the hole-free baseline, so its chunks go first -- but only INSIDE their
// cascade. A priority that could reorder across cascades would put a child ahead of its
// parent, and the pyramid invariant outranks any guarantee.
TEST(VirtualGeometryQueueTest, AGuaranteedChunkOutranksItsPeersButNeverACoarserCascade) {
    std::vector<NeededChunk> needed = {
        { key(0, 0, 0, 0), 1.0f,   false },   // LOD0, nearest, from feedback
        { key(1, 0, 0, 0), 900.0f, true  },   // LOD0, far, from the vista
        { key(0, 0, 0, 2), 500.0f, false },   // LOD2, from feedback
    };

    FakeLedger ledger;
    std::vector<AdditionCandidate> queue;
    buildAdditionQueue(needed, ledger, queue);

    ASSERT_EQ(queue.size(), 3u);

    EXPECT_EQ(pageKeyLod(queue[0].key), 2u)
        << "a guaranteed LOD0 chunk jumped ahead of a coarser cascade and broke the "
           "ancestor-before-children order";

    EXPECT_TRUE(queue[1].guaranteed)
        << "the vista's chunk lost its cascade to a nearer feedback chunk; a clipmap with a "
           "chunk missing is a hole, and a feedback chunk that waits a frame is a blur";
    EXPECT_EQ(queue[1].key, key(1, 0, 0, 0));
    EXPECT_EQ(queue[2].key, key(0, 0, 0, 0));
}

TEST(VirtualGeometryQueueTest, AGuaranteePropagatesToTheAncestorsItDependsOn) {
    std::vector<NeededChunk> needed = {
        { key(4, 4, 4, 0), 10.0f, true },
    };

    expandNeededAncestors(needed, 3);

    ASSERT_GT(needed.size(), 1u);
    for (const NeededChunk& chunk : needed) {
        EXPECT_TRUE(chunk.guaranteed)
            << "an ancestor of a guaranteed chunk lost the guarantee, so the page the puller "
               "reads while the chunk bakes can be evicted out from under it";
    }
}

// DECISION 3's residency guarantee, stated where it is actually enforced: the eviction
// queue is BUILT without the needed set rather than filtered afterwards, so a vista chunk
// inside its box is unnameable rather than merely unlikely. No pin, no refcount.
TEST(VirtualGeometryQueueTest, AVistaChunkInsideItsBoxCannotBeNamedForEviction) {
    const PageKey vistaChunk = key(3, 1, 4, 0);

    std::vector<ResidentPageView> resident = {
        { vistaChunk,       0, 0, 0 },
        { key(9, 9, 9, 0),  1, 0, 0 },
    };

    std::vector<NeededChunk> needed = { { vistaChunk, 4.0f, true } };

    std::unordered_set<PageKey> keys;
    for (const NeededChunk& chunk : needed) keys.insert(chunk.key);

    std::vector<EvictionCandidate> queue;
    buildEvictionQueue(resident, keys, queue);

    for (const EvictionCandidate& candidate : queue) {
        EXPECT_NE(candidate.key, vistaChunk)
            << "the vista's baseline was offered up for eviction while it was still asked "
               "for, which is the frame the horizon gets a window in it";
    }
    EXPECT_EQ(queue.size(), 1u);
}

TEST(VirtualGeometryMatchTest, MatchingIsAOneToOneLinearZip) {
    const std::vector<AdditionCandidate> additions = {
        {key(0, 0, 0, 2), 1.0f},
        {key(1, 0, 0, 1), 2.0f},
        {key(2, 0, 0, 0), 3.0f},
    };
    const std::vector<EvictionCandidate> evictions = {
        {key(10, 0, 0, 0), 30, 1},
        {key(11, 0, 0, 0), 31, 2},
        {key(12, 0, 0, 1), 32, 3},
    };

    std::vector<GeometryOperation> ops;
    const size_t matched = matchQueues(additions, evictions, {}, 64, ops);

    ASSERT_EQ(matched, 3u);
    ASSERT_EQ(ops.size(), 3u);
    for (size_t i = 0; i < ops.size(); ++i) {
        EXPECT_EQ(ops[i].addKey, additions[i].key);
        EXPECT_EQ(ops[i].evictKey, evictions[i].key);
        EXPECT_EQ(ops[i].slot, evictions[i].slot);
    }
}

TEST(VirtualGeometryMatchTest, NoSlotIsNamedTwiceInOneBatch) {
    std::vector<AdditionCandidate> additions;
    std::vector<EvictionCandidate> evictions;
    for (int32_t i = 0; i < 16; ++i) {
        additions.push_back({key(i, 0, 0, 0), (float)i});
        evictions.push_back({key(100 + i, 0, 0, 0), (uint32_t)i, (uint64_t)i});
    }

    std::vector<GeometryOperation> ops;
    matchQueues(additions, evictions, slots({200, 201}), 64, ops);

    ASSERT_EQ(ops.size(), 16u);

    std::unordered_set<uint32_t> seen;
    for (const GeometryOperation& op : ops) {
        EXPECT_EQ(seen.count(op.slot), 0u);
        seen.insert(op.slot);
    }
}

TEST(VirtualGeometryMatchTest, FreeSlotsAreSpentBeforeAnythingIsEvicted) {
    const std::vector<AdditionCandidate> additions = {
        {key(0, 0, 0, 1), 1.0f},
        {key(1, 0, 0, 0), 2.0f},
        {key(2, 0, 0, 0), 3.0f},
    };
    const std::vector<EvictionCandidate> evictions = {
        {key(10, 0, 0, 0), 90, 1},
    };

    std::vector<GeometryOperation> ops;
    matchQueues(additions, evictions, slots({5, 6}), 64, ops);

    ASSERT_EQ(ops.size(), 3u);
    EXPECT_FALSE(ops[0].evicts());
    EXPECT_EQ(ops[0].slot, 5u);
    EXPECT_FALSE(ops[1].evicts());
    EXPECT_EQ(ops[1].slot, 6u);
    EXPECT_TRUE(ops[2].evicts());
    EXPECT_EQ(ops[2].slot, 90u);
    EXPECT_EQ(ops[2].evictKey, key(10, 0, 0, 0));
}

TEST(VirtualGeometryMatchTest, TheMeshBudgetIsTheBindingTerm) {
    std::vector<AdditionCandidate> additions;
    std::vector<EvictionCandidate> evictions;
    for (int32_t i = 0; i < 32; ++i) {
        additions.push_back({key(i, 0, 0, 0), (float)i});
        evictions.push_back({key(100 + i, 0, 0, 0), (uint32_t)i, (uint64_t)i});
    }

    std::vector<GeometryOperation> ops;
    const size_t matched = matchQueues(additions, evictions, slots({500}), 4, ops);

    EXPECT_EQ(matched, 4u);
    EXPECT_EQ(ops.size(), 4u);
}

TEST(VirtualGeometryMatchTest, AZeroMeshBudgetAdmitsNothingToTheDensityCache) {
    const std::vector<AdditionCandidate> additions = {{key(0, 0, 0, 0), 1.0f}};
    const std::vector<EvictionCandidate> evictions = {{key(9, 0, 0, 0), 3, 1}};

    std::vector<GeometryOperation> ops;
    EXPECT_EQ(matchQueues(additions, evictions, slots({1, 2, 3}), 0, ops), 0u);
    EXPECT_TRUE(ops.empty());
}

TEST(VirtualGeometryMatchTest, SupplyBoundsTheBatchWhenThereIsNothingLawfulToEvict) {
    std::vector<AdditionCandidate> additions;
    for (int32_t i = 0; i < 10; ++i) additions.push_back({key(i, 0, 0, 0), (float)i});

    std::vector<GeometryOperation> ops;
    const size_t matched = matchQueues(additions, {}, slots({1, 2}), 64, ops);

    EXPECT_EQ(matched, 2u);
    for (const GeometryOperation& op : ops) EXPECT_FALSE(op.evicts());
}

TEST(VirtualGeometryFrameTest, Phase1MutatesNothingAndPhase2SpendsTheBudget) {
    FakeLedger ledger;
    ledger.add(key(50, 0, 0, 0), 0, 1, 0);
    ledger.add(key(51, 0, 0, 0), 1, 2, 0);
    const std::vector<ResidentPageView> before = ledger.pages;

    std::vector<NeededChunk> needed = {{key(0, 0, 0, 0), 1.0f}, {key(1, 0, 0, 0), 2.0f}};
    expandNeededAncestors(needed, 2);

    VirtualGeometryFrame frame;
    frame.phase1(needed, ledger);

    ASSERT_EQ(ledger.pages.size(), before.size());
    for (size_t i = 0; i < before.size(); ++i) EXPECT_EQ(ledger.pages[i].key, before[i].key);
    EXPECT_TRUE(frame.batch().empty());

    EXPECT_EQ(frame.additions().size(), 3u);
    EXPECT_EQ(frame.evictions().size(), 2u);

    EXPECT_EQ(frame.phase2({}, 64), 2u);
    EXPECT_EQ(frame.stats().bound, MatchBound::Supply);
}

TEST(VirtualGeometryFrameTest, ThePhase4DispatchIsExactlyThePhase2Batch) {
    FakeLedger ledger;
    for (int32_t i = 0; i < 6; ++i) ledger.add(key(100 + i, 0, 0, 0), (uint32_t)i, (uint64_t)i, 0);

    std::vector<NeededChunk> needed;
    for (int32_t i = 0; i < 4; ++i) needed.push_back({key(i, 0, 0, 0), (float)i});
    expandNeededAncestors(needed, 3);

    VirtualGeometryFrame frame;
    frame.phase1(needed, ledger);
    const size_t matched = frame.phase2(slots({77}), 5);
    ASSERT_EQ(matched, 5u);

    const std::vector<GeometryOperation> committed = frame.batch();

    FakeSink sink;
    frame.phase3(sink);
    frame.phase4(sink);

    EXPECT_TRUE(sameOperations(sink.applied, committed));
    EXPECT_TRUE(sameOperations(sink.meshed, committed));
    EXPECT_TRUE(sameOperations(sink.applied, sink.meshed));
}

TEST(VirtualGeometryFrameTest, TheTableFlipLandsBetweenApplyAndMesh) {
    FakeLedger ledger;
    std::vector<NeededChunk> needed = {{key(0, 0, 0, 0), 1.0f}};

    VirtualGeometryFrame frame;
    frame.phase1(needed, ledger);
    ASSERT_EQ(frame.phase2(slots({3}), 8), 1u);

    FakeSink sink;
    frame.phase3(sink);
    frame.phase4(sink);

    EXPECT_EQ(sink.flips, 1);
    EXPECT_EQ(sink.flipAtApply, 0);
    EXPECT_EQ(sink.flipAtMesh, 1);
}

TEST(VirtualGeometryFrameTest, AFrameThatMatchesNothingDispatchesNothing) {
    FakeLedger ledger;
    ledger.add(key(0, 0, 0, 0), 0, 1, 0);

    const std::vector<NeededChunk> needed = {{key(0, 0, 0, 0), 1.0f}};

    VirtualGeometryFrame frame;
    frame.phase1(needed, ledger);

    EXPECT_TRUE(frame.additions().empty());
    EXPECT_TRUE(frame.evictions().empty());
    EXPECT_EQ(frame.phase2({}, 64), 0u);

    FakeSink sink;
    frame.phase3(sink);
    frame.phase4(sink);

    EXPECT_TRUE(sink.applied.empty());
    EXPECT_TRUE(sink.meshed.empty());
}

TEST(VirtualGeometryFrameTest, ANeededPageIsNeverBothAddedAndEvictedInOneFrame) {
    FakeLedger ledger;
    for (int32_t i = 0; i < 12; ++i) ledger.add(key(i, 0, 0, 0), (uint32_t)i, (uint64_t)i, 0);

    std::vector<NeededChunk> needed;
    for (int32_t i = 6; i < 20; ++i) needed.push_back({key(i, 0, 0, 0), (float)i});
    expandNeededAncestors(needed, 4);

    VirtualGeometryFrame frame;
    frame.phase1(needed, ledger);
    frame.phase2({}, 64);

    std::unordered_set<PageKey> added;
    std::unordered_set<PageKey> evicted;
    for (const GeometryOperation& op : frame.batch()) {
        added.insert(op.addKey);
        if (op.evicts()) evicted.insert(op.evictKey);
    }

    for (PageKey k : evicted) EXPECT_EQ(added.count(k), 0u);
    for (PageKey k : added) EXPECT_EQ(evicted.count(k), 0u);
}

TEST(VirtualGeometryFrameTest, ResetLeavesNoBatchForTheNextFrameToDispatch) {
    FakeLedger ledger;
    const std::vector<NeededChunk> needed = {{key(0, 0, 0, 0), 1.0f}};

    VirtualGeometryFrame frame;
    frame.phase1(needed, ledger);
    ASSERT_EQ(frame.phase2(slots({1}), 8), 1u);

    frame.reset();

    EXPECT_TRUE(frame.batch().empty());
    EXPECT_TRUE(frame.additions().empty());
    EXPECT_TRUE(frame.evictions().empty());

    FakeSink sink;
    frame.phase4(sink);
    EXPECT_TRUE(sink.meshed.empty());
}

TEST(VirtualGeometryFrameTest, APhase1RebuildDiscardsThePreviousBatch) {
    FakeLedger ledger;
    const std::vector<NeededChunk> first = {{key(0, 0, 0, 0), 1.0f}};

    VirtualGeometryFrame frame;
    frame.phase1(first, ledger);
    ASSERT_EQ(frame.phase2(slots({1}), 8), 1u);
    ASSERT_FALSE(frame.batch().empty());

    ledger.add(key(0, 0, 0, 0), 1, 1, 0);
    frame.phase1(first, ledger);

    EXPECT_TRUE(frame.batch().empty());

    FakeSink sink;
    frame.phase4(sink);
    EXPECT_TRUE(sink.meshed.empty());
}
