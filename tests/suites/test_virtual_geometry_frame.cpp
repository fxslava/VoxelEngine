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
#include <unordered_map>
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

    // A cache with a fixed number of slots that actually applies what the frame commits.
    // The queue tests above check one frame in isolation; a multi-frame ingestion needs
    // more than that -- an addition that did not fit the budget has to come back next
    // frame, and the thing it would have replaced has to still be there when it does.
    class CacheModel : public IGeometryLedger, public IGeometryPhaseSink {
    public:
        explicit CacheModel(uint32_t slotCount) : m_keyAt(slotCount, kInvalidPageKey) {}

        void prefill(PageKey page) {
            const uint32_t slot = takeFreeSlot();
            ASSERT_NE(slot, kInvalidGeometrySlot)
                << "the model was given fewer slots than the prefill needs";
            admit(page, slot);
        }

        std::vector<uint32_t> freeSlots() const {
            std::vector<uint32_t> out;
            for (uint32_t slot = 0; slot < m_keyAt.size(); ++slot) {
                if (m_keyAt[slot] == kInvalidPageKey) out.push_back(slot);
            }
            return out;
        }

        bool isResident(PageKey page) const override { return m_slotOf.count(page) != 0; }

        void collectResidentPages(std::vector<ResidentPageView>& out) const override {
            out.clear();
            out.reserve(m_slotOf.size());
            for (const auto& [page, slot] : m_slotOf) {
                ResidentPageView view;
                view.key              = page;
                view.slot             = slot;
                view.lastVisibleFrame = m_admittedAt.at(page);

                const auto children = m_childCount.find(page);
                view.residentChildren = (children == m_childCount.end()) ? 0u : children->second;

                out.push_back(view);
            }

            // The real ledger walks a hash map too, but a test that depends on its order is
            // a test that passes for the wrong reason.
            std::sort(out.begin(), out.end(),
                      [](const ResidentPageView& a, const ResidentPageView& b) {
                          return a.key < b.key;
                      });
        }

        void applyOperations(const std::vector<GeometryOperation>& ops) override {
            for (const GeometryOperation& op : ops) {
                if (!op.evicts()) continue;
                evicted.push_back(op.evictKey);
                evict(op.evictKey);
            }

            for (const GeometryOperation& op : ops) {
                if (op.addKey == kInvalidPageKey) continue;
                admitted.push_back(op.addKey);
                admit(op.addKey, op.slot);
            }
        }

        void meshOperations(const std::vector<GeometryOperation>&) override {}
        void flipTables() override { ++flips; }

        size_t residentCount() const { return m_slotOf.size(); }

        // Every slot holds at most one key, and every resident key holds exactly one slot.
        bool slotsAreOneToOne() const {
            std::unordered_set<uint32_t> seen;
            for (const auto& [page, slot] : m_slotOf) {
                if (slot >= m_keyAt.size())    return false;
                if (m_keyAt[slot] != page)     return false;
                if (!seen.insert(slot).second) return false;
            }
            return true;
        }

        std::vector<PageKey> evicted;
        std::vector<PageKey> admitted;
        int flips = 0;

    private:
        uint32_t takeFreeSlot() const {
            for (uint32_t slot = 0; slot < m_keyAt.size(); ++slot) {
                if (m_keyAt[slot] == kInvalidPageKey) return slot;
            }
            return kInvalidGeometrySlot;
        }

        void admit(PageKey page, uint32_t slot) {
            if (slot >= m_keyAt.size()) slot = takeFreeSlot();
            ASSERT_NE(slot, kInvalidGeometrySlot)
                << "the frame committed an addition with no slot to put it in";
            ASSERT_EQ(m_keyAt[slot], kInvalidPageKey)
                << "the frame handed one slot to two additions in the same batch";

            m_keyAt[slot]      = page;
            m_slotOf[page]     = slot;
            m_admittedAt[page] = ++m_clock;
            ++m_childCount[parentKeyOf(page)];
        }

        void evict(PageKey page) {
            const auto it = m_slotOf.find(page);
            if (it == m_slotOf.end()) return;

            m_keyAt[it->second] = kInvalidPageKey;
            m_slotOf.erase(it);
            m_admittedAt.erase(page);

            const auto parent = m_childCount.find(parentKeyOf(page));
            if (parent != m_childCount.end() && --parent->second == 0) m_childCount.erase(parent);
        }

        std::vector<PageKey>                  m_keyAt;
        std::unordered_map<PageKey, uint32_t> m_slotOf;
        std::unordered_map<PageKey, uint64_t> m_admittedAt;
        std::unordered_map<PageKey, uint32_t> m_childCount;
        uint64_t                              m_clock = 0;
    };

    struct PumpResult {
        uint32_t frames  = 0;
        uint32_t matched = 0;
        bool     drained = false;
    };

    // The eviction queue is a list of candidates, not of work: it is non-empty for as long
    // as anything resident is unwanted, so it is the ADDITION queue emptying that says the
    // ingestion is done. A frame that matches nothing with additions still owed is a stall,
    // and the guard is what tells that apart from a live-lock.
    PumpResult pump(VirtualGeometryFrame& frame, const std::vector<NeededChunk>& needed,
                    CacheModel& cache, uint32_t meshBudget, uint32_t guard = 4096) {
        PumpResult result;

        while (result.frames < guard) {
            frame.phase1(needed, cache);
            const size_t matched = frame.phase2(cache.freeSlots(), meshBudget);
            frame.phase3(cache);
            frame.phase4(cache);

            ++result.frames;
            result.matched += static_cast<uint32_t>(matched);

            if (frame.additions().empty()) { result.drained = true; break; }
            if (matched == 0) break;
        }
        return result;
    }

    std::vector<NeededChunk> vistaBlock(int32_t spanX, int32_t spanY, int32_t spanZ, uint32_t lod) {
        std::vector<NeededChunk> out;
        out.reserve((size_t)spanX * spanY * spanZ);

        for (int32_t y = 0; y < spanY; ++y) {
            for (int32_t z = 0; z < spanZ; ++z) {
                for (int32_t x = 0; x < spanX; ++x) {
                    const float dx = (float)x, dy = (float)y, dz = (float)z;
                    out.push_back({ makePageKey(x, y, z, lod), dx * dx + dy * dy + dz * dz, true });
                }
            }
        }
        return out;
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

TEST(VirtualGeometryQueueTest, StalenessOutranksCascadeForIndependentLeaves) {
    std::vector<EvictionCandidate> queue = {
        {key(0, 0, 0, 0), 0, 999999},
        {key(1, 0, 0, 3), 1, 1},
    };

    sortEvictionQueue(queue);

    EXPECT_EQ(pageKeyLod(queue[0].key), 3u);
    EXPECT_EQ(pageKeyLod(queue[1].key), 0u);
    queue.front().retention = 1;
    sortEvictionQueue(queue);
    EXPECT_EQ(pageKeyLod(queue[0].key), 0u);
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

// --- Dirty-cache ingestion: a Vista block far larger than one frame's budget ---
//
// Feedback off, so the Vista is the only thing asking. The cache is pre-filled with keys
// the Vista never names, so the block cannot land without evicting, and the mesh budget is
// a small fraction of the block, so it cannot land in one frame either. What these pin is
// that a deferred addition is not a lost one: it comes back next frame with its guarantee
// intact, and nothing the Vista still wants is surrendered to make room for it.

TEST(VirtualGeometryFrameTest, AVistaBlockLargerThanTheBudgetIsFullyIngestedAcrossFrames) {
    constexpr uint32_t kMeshBudget = 64;
    constexpr uint32_t kSlots      = 600;
    constexpr uint32_t kDirty      = 200;

    const std::vector<NeededChunk> needed = vistaBlock(10, 5, 10, 0);
    ASSERT_EQ(needed.size(), 500u);

    CacheModel cache(kSlots);
    for (uint32_t i = 0; i < kDirty; ++i) {
        // Far outside the block, so every one of them is lawful to evict and none of them
        // is an ancestor of anything the Vista wants.
        cache.prefill(makePageKey(1000 + (int32_t)i, 0, 0, 0));
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
    }
    ASSERT_EQ(cache.residentCount(), kDirty);

    VirtualGeometryFrame frame;
    const PumpResult run = pump(frame, needed, cache, kMeshBudget);

    EXPECT_TRUE(run.drained) << "the pump gave up after " << run.frames << " frames with "
                             << frame.additions().size() << " additions still owed";

    size_t missing = 0;
    for (const NeededChunk& chunk : needed) {
        if (!cache.isResident(chunk.key)) ++missing;
    }
    EXPECT_EQ(missing, 0u) << missing << " of " << needed.size()
                           << " Vista chunks never became resident";

    EXPECT_TRUE(cache.slotsAreOneToOne());
    EXPECT_EQ(cache.residentCount(), kSlots)
        << "the cache should be full: 500 Vista chunks and the 100 dirty ones there was "
           "still room for";

    // 500 chunks at 64 a frame is eight batches, plus the frame that finds nothing left.
    EXPECT_LE(run.frames, 10u) << "the ingestion took " << run.frames
                               << " frames -- something is being re-requested";
    EXPECT_EQ(run.matched, needed.size())
        << "an addition was committed more than once, so a chunk was evicted and re-baked "
           "inside the ingestion it was supposed to be immune to";
}

TEST(VirtualGeometryFrameTest, NothingTheVistaStillWantsIsEvictedDuringTheIngestion) {
    const std::vector<NeededChunk> needed = vistaBlock(8, 4, 8, 0);
    ASSERT_EQ(needed.size(), 256u);

    std::unordered_set<PageKey> wanted;
    for (const NeededChunk& chunk : needed) wanted.insert(chunk.key);

    CacheModel cache(300);
    for (uint32_t i = 0; i < 250; ++i) {
        cache.prefill(makePageKey(-1000 - (int32_t)i, 0, 0, 0));
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
    }

    VirtualGeometryFrame frame;
    const PumpResult run = pump(frame, needed, cache, 16);
    ASSERT_TRUE(run.drained);

    size_t guaranteedEvictions = 0;
    for (const PageKey evicted : cache.evicted) {
        if (wanted.count(evicted) != 0) ++guaranteedEvictions;
    }
    EXPECT_EQ(guaranteedEvictions, 0u)
        << guaranteedEvictions << " of " << cache.evicted.size()
        << " evictions took a chunk the Vista was still asking for";

    EXPECT_EQ(cache.admitted.size(), needed.size())
        << "a chunk was admitted twice, which means it was evicted in between";
}

TEST(VirtualGeometryFrameTest, ADeferredAdditionKeepsItsGuaranteeIntoTheNextFrame) {
    std::vector<NeededChunk> needed = vistaBlock(4, 1, 4, 0);
    ASSERT_EQ(needed.size(), 16u);

    // One opportunistic chunk in the same cascade, nearer than all of them. It must not be
    // able to jump ahead of a Vista chunk that has already been deferred once.
    needed.push_back({ makePageKey(500, 0, 0, 0), -1.0f, false });

    CacheModel cache(64);
    VirtualGeometryFrame frame;

    frame.phase1(needed, cache);
    ASSERT_EQ(frame.additions().size(), 17u);
    ASSERT_TRUE(frame.additions().front().guaranteed)
        << "the opportunistic chunk sorted ahead of the guaranteed ones";

    frame.phase2(cache.freeSlots(), 4);
    frame.phase3(cache);
    frame.phase4(cache);
    ASSERT_EQ(cache.residentCount(), 4u);

    frame.phase1(needed, cache);
    ASSERT_EQ(frame.additions().size(), 13u);
    for (size_t i = 0; i + 1 < frame.additions().size(); ++i) {
        EXPECT_TRUE(frame.additions()[i].guaranteed)
            << "addition " << i << " lost its guarantee by being deferred a frame";
    }
    EXPECT_FALSE(frame.additions().back().guaranteed)
        << "the opportunistic chunk is still last, behind every deferred Vista chunk";
}

TEST(VirtualGeometryFrameTest, ABlockLargerThanTheCacheStallsAtSupplyRatherThanThrashing) {
    const std::vector<NeededChunk> needed = vistaBlock(10, 1, 10, 0);
    ASSERT_EQ(needed.size(), 100u);

    CacheModel cache(40);

    VirtualGeometryFrame frame;
    const PumpResult run = pump(frame, needed, cache, 8);

    EXPECT_FALSE(run.drained) << "40 slots cannot hold 100 chunks; a drain here would mean the "
                                 "model lost track of what it admitted";
    EXPECT_EQ(cache.residentCount(), 40u);
    EXPECT_EQ(frame.stats().bound, MatchBound::Supply)
        << "the frame stalled for some reason other than having nothing lawful to evict";

    // The stall is the point: with nothing left to evict, the frame stops asking rather
    // than cycling the same forty slots through the same hundred chunks forever.
    EXPECT_EQ(cache.admitted.size(), 40u);
    EXPECT_TRUE(cache.evicted.empty());
}

TEST(VirtualGeometryFrameIsolation, ReplacementIsVisibilityGatedAndNeverBorrowsAVictim) {
    class RevisionLedger final : public FakeLedger {
    public:
        PageKey stale = kInvalidPageKey;
        bool needsRefresh(PageKey key) const override { return key == stale; }
    } ledger;
    const auto visible = key(3, 0, 0, 0);
    const auto other = key(4, 0, 0, 0);
    ledger.add(visible, 0);
    ledger.add(other, 1);
    VirtualGeometryFrame frame;
    ledger.stale = other;
    frame.phase1({{visible, 0.0f}}, ledger);
    EXPECT_EQ(frame.phase2({}, 1), 0u);
    EXPECT_TRUE(frame.additions().empty());

    ledger.stale = visible;
    frame.phase1({{visible, 0.0f}}, ledger);
    ASSERT_EQ(frame.evictions().size(), 1u);
    EXPECT_EQ(frame.phase2({}, 0), 0u);
    ASSERT_EQ(frame.phase2({}, 1), 1u);
    EXPECT_EQ(frame.batch().front().addKey, visible);
    EXPECT_FALSE(frame.batch().front().evicts());
    EXPECT_EQ(frame.batch().front().slot, kInvalidGeometrySlot);

    FakeSink sink;
    frame.phase3(sink);
    frame.phase4(sink);
    ASSERT_EQ(sink.flips, 1);
    ASSERT_EQ(sink.meshed.size(), 1u);
    EXPECT_EQ(sink.meshed[0].addKey, visible);
}

TEST(VirtualGeometryFrameIsolation, FocusChoosesSameRetainedRegionInBothCoordinateSpaces) {
    class RevisionLedger final : public FakeLedger {
    public:
        bool needsRefresh(PageKey k) const override { return isResident(k); }
    } ledger;
    const auto tip=key(11,7,5,0);
    for(const auto mask:{UINT32_MAX,4u,0u}) {
        const auto target=mask==UINT32_MAX ? key(2,1,1,2) : mask ? key(8,4,4,2) : key(11,7,5,2);
        const auto a=key(0,0,0,0), b=key(1,0,0,0);
        ledger.pages.clear();
        ledger.add(a,1); ledger.add(b,2); ledger.add(target,3);
        VirtualGeometryFrame frame;
        frame.phase1({{a,0},{b,1},{target,2},{target,2}},ledger);
        ASSERT_EQ(frame.phase2({},0,2,tip,mask),2u);
        EXPECT_EQ(frame.batch().front().addKey,a);
        EXPECT_EQ(frame.batch().back().addKey,target);
        EXPECT_TRUE(frame.batch().back().refresh);
        EXPECT_FALSE(frame.batch().back().evicts());
        EXPECT_TRUE(frame.additions().empty());
    }
}

TEST(VirtualGeometryFrameIsolation, SelectedCoverAndEveryCascadeProgressWithoutFineResidency) {
    class RevisionLedger final : public FakeLedger {
    public:
        bool needsRefresh(PageKey k) const override { return isResident(k); }
    };
    for (const auto mask : {UINT32_MAX, 0x7feu}) for (unsigned first : {0u,2u,4u}) {
        RevisionLedger ledger;
        VirtualGeometryFrame frame;
        std::vector<NeededChunk> wanted;
        const auto tip=key(128,27,127,0);
        const auto anchor=[&](unsigned lod) {
            const auto shift=mask==UINT32_MAX ? 0u : lod;
            return key((128>>lod)<<shift,(27>>lod)<<shift,(127>>lod)<<shift,lod);
        };
        // Input center's L4 ancestor is still covering incomplete children.
        const std::unordered_set<PageKey> selected{key(8,1,7,4)};
        auto add=[&](PageKey k) {
            ledger.add(k,static_cast<uint32_t>(wanted.size()));
            wanted.push_back({k,static_cast<float>(wanted.size())});
        };
        for(unsigned i=0;i<60;++i) add(key(i,5,50,first));
        for(unsigned l=first;l<=10;++l) add(anchor(l));
        const auto dormant=key(200,2,20,first);
        ledger.add(dormant,100);
        std::unordered_set<PageKey> seen;
        for(unsigned tick=0;tick<20;++tick) {
            frame.phase1(wanted,ledger);
            ASSERT_EQ(frame.phase2({},0,8,tip,mask,8,&selected),8u);
            std::unordered_set<PageKey> current;
            for(const auto& op:frame.batch()) {
                EXPECT_TRUE(op.refresh);
                EXPECT_FALSE(op.evicts());
                EXPECT_NE(op.addKey,dormant);
                EXPECT_TRUE(current.insert(op.addKey).second);
                seen.insert(op.addKey);
            }
            EXPECT_EQ(current.count(anchor(4)),1u);
            EXPECT_EQ(current.count(anchor(first)),1u);
        }
        EXPECT_EQ(seen.size(),wanted.size());
    }
}

TEST(VirtualGeometryFrameIsolation, LatchedCameraAdmissionCannotConsumeAVictimOrRegressRevision) {
    GeometryOperation op;
    op.addKey=key(9,8,7,2);
    EXPECT_FALSE(compute::svo::canLatchPreview(op,0,9));
    op.slot=5;
    EXPECT_TRUE(compute::svo::canLatchPreview(op,0,9));
    EXPECT_FALSE(compute::svo::canLatchPreview(op,9,9));
    EXPECT_FALSE(compute::svo::canLatchPreview(op,10,9));
    op.evictKey=key(10,8,7,2);
    EXPECT_FALSE(compute::svo::canLatchPreview(op,0,9));
    EXPECT_FALSE(compute::svo::estimateStillWanted(op,{op.addKey},8,8,9,10));
    EXPECT_FALSE(compute::svo::estimateStillWanted(op,{op.addKey,op.evictKey},8,8,9,9));
}

TEST(VirtualGeometryFrameIsolation, DirtyQueueIsExclusiveDeduplicatedAndFairUnderRepeatedEdits) {
    class RevisionLedger final : public FakeLedger {
    public:
        bool needsRefresh(PageKey k) const override { return isResident(k); }
    } ledger;
    std::vector<NeededChunk> wanted;
    for (int i = 0; i < 10; ++i) {
        const auto k = key(i,0,0,0);
        ledger.add(k,i);
        wanted.push_back({k,float(i)});
        wanted.push_back({k,float(i)});
    }
    const auto incoming = key(20,0,0,0);
    const auto victim = key(21,0,0,0);
    ledger.add(victim,10);
    wanted.push_back({incoming,1});
    wanted.push_back({incoming,1});
    VirtualGeometryFrame frame;
    std::unordered_set<PageKey> served;
    for (int i = 0; i < 5; ++i) {
        frame.phase1(wanted, ledger);
        ASSERT_EQ(frame.refreshes().size(),10u);
        ASSERT_EQ(frame.additions().size(),1u);
        ASSERT_EQ(frame.evictions().size(),1u);
        ASSERT_EQ(frame.phase2({},1,3),3u);
        EXPECT_EQ(frame.batch()[0].addKey,incoming);
        EXPECT_EQ(frame.batch()[0].evictKey,victim);
        EXPECT_FALSE(frame.batch()[0].refresh);
        for (size_t j=1; j<3; ++j) {
            const auto& op = frame.batch()[j];
            EXPECT_TRUE(op.refresh);
            EXPECT_FALSE(op.evicts());
            EXPECT_EQ(op.slot,kInvalidGeometrySlot);
            EXPECT_NE(op.addKey,victim);
            EXPECT_TRUE(served.insert(op.addKey).second);
        }
    }
    frame.phase1({{victim,0}}, ledger);
    ASSERT_EQ(frame.refreshes().size(),1u);
    EXPECT_EQ(frame.refreshes().front().key,victim);
    EXPECT_EQ(frame.evictions().size(),10u);
}

TEST(VirtualGeometryFrameIsolation, DrawnSeamNeighboursRefreshBeforeHiddenDependencies) {
    class RevisionLedger final : public FakeLedger {
    public:
        bool needsRefresh(PageKey k) const override { return isResident(k); }
    };
    // A held brush crosses the X/Z corner of an L2 tile. The two
    // neighbours on its -X side are still covered by one L3 draw.
    for (auto mask : {UINT32_MAX, 0x7feu}) {
        RevisionLedger ledger;
        VirtualGeometryFrame frame;
        std::vector<NeededChunk> wanted;
        const auto tip=key(32,16,20,0);
        const auto anchor=[&](int x,int y,int z,unsigned lod) {
            const int scale=mask==UINT32_MAX ? 1 : 1<<lod;
            return key(x*scale,y*scale,z*scale,lod);
        };
        const auto add=[&](PageKey k) {
            ledger.add(k,static_cast<uint32_t>(wanted.size()));
            wanted.push_back({k,static_cast<float>(wanted.size())});
        };
        // Other pending refreshes currently have lower camera distances.
        for(int i=0;i<32;++i) add(anchor(i,2,2,1));
        for(unsigned l=2;l<=10;++l) add(anchor(32>>l,16>>l,20>>l,l));
        add(anchor(8,4,4,2));
        add(anchor(3,2,2,3));
        const std::unordered_set<PageKey> selected{key(8,4,5,2),key(8,4,4,2),key(3,2,2,3)};
        std::unordered_set<PageKey> served;
        for(int i=0;i<16;++i) {
            frame.phase1(wanted,ledger);
            ASSERT_EQ(frame.phase2({},0,8,tip,mask,8,&selected),8u);
            std::unordered_set<PageKey> batch;
            for(const auto& op : frame.batch()) {
                EXPECT_TRUE(op.refresh);
                EXPECT_FALSE(op.evicts());
                EXPECT_TRUE(batch.insert(op.addKey).second);
                served.insert(op.addKey);
            }
            ASSERT_TRUE(batch.count(anchor(8,4,5,2)));
            EXPECT_TRUE(batch.count(anchor(8,4,4,2))) << "missing L2 seam draw, frame " << i;
            EXPECT_TRUE(batch.count(anchor(3,2,2,3))) << "missing L3 seam draw, frame " << i;
        }
        EXPECT_EQ(served.size(),wanted.size());
    }
}
