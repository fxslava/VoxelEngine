#include "dxcompute/residency.h"
#include <gtest/gtest.h>

namespace {
using namespace compute::svo;
using dxcompute::Residency;

// The real native ledger and the shared four-phase planner, with no device.
// X sets a one-metre pitch, even on the deliberately mismatched Y axis.
class Dx12Residency : public testing::Test {
protected:
    const SvoWorldConfig world{{0, 0, 0}, {512, 64, 512}, 16, 8, 16};
    const PageKey left = makePageKey(0, 0, 0, 0);
    const PageKey right = makePageKey(1, 0, 0, 0);
    const PageKey farPage = makePageKey(7, 0, 0, 0);
    Residency ledger;
    VirtualGeometryFrame frame;
    uint64_t tick = 0;

    void step(std::initializer_list<PageKey> requests, unsigned budget = 24) {
        std::vector<NeededChunk> needed;
        for (auto k : requests) needed.push_back({k, 0.f, true});
        expandNeededAncestors(needed, SVO_MAX_LODS);
        ledger.plan(frame, needed, budget);
        EXPECT_LE(frame.batch().size(), budget);
        ledger.apply(frame.batch(), ++tick);
        ledger.flip();
        std::unordered_set<unsigned> slots;
        for (const auto& [key, entry] : ledger.pages()) {
            EXPECT_LT(entry.slot, Residency::Slots);
            EXPECT_TRUE(slots.insert(entry.slot).second);
            if (pageKeyLod(key) + 1 < SVO_MAX_LODS)
                EXPECT_TRUE(ledger.isResident(parentKeyOf(key)));
        }
    }
};

TEST_F(Dx12Residency, ResidentSnapshotOverwritesPreviousVictims) {
    step({left});
    std::vector<ResidentPageView> snapshot;
    ledger.collectResidentPages(snapshot);
    ASSERT_EQ(snapshot.size(), SVO_MAX_LODS);
    step({right});
    ledger.collectResidentPages(snapshot);
    ASSERT_EQ(snapshot.size(), SVO_MAX_LODS);
    for (const auto& page : snapshot) EXPECT_NE(page.key, left);
    step({right});
    EXPECT_TRUE(frame.evictions().empty());
    EXPECT_TRUE(frame.batch().empty());
}

TEST_F(Dx12Residency, EditsCoverBothHalosAndAllAncestorsButRetainDistantSlots) {
    step({left, right, farPage});
    const auto untouched = ledger.pages().at(farPage).slot;
    ledger.invalidate(world, {{32.5f, 27, 8}, {32.6f, 28, 9}}, false);
    EXPECT_FALSE(ledger.isResident(left));  // negative neighbour, positive halo
    EXPECT_FALSE(ledger.isResident(right));
    EXPECT_TRUE(ledger.isResident(farPage));
    EXPECT_TRUE(ledger.pages().count(left)); // previous packet still intact
    step({left, right, farPage});
    EXPECT_EQ(frame.batch().size(), SVO_MAX_LODS + 1u);
    EXPECT_EQ(ledger.pages().at(farPage).slot, untouched);
    EXPECT_EQ(ledger.counters(0).fills, 5u);
    EXPECT_EQ(ledger.counters(0).evictions, 2u);
    step({left, right, farPage});
    EXPECT_TRUE(frame.batch().empty());
}

TEST_F(Dx12Residency, UnfundedEditedParentCannotOrphanAnUnchangedChild) {
    step({left, right});
    ledger.invalidate(world, {{4, 4, 4}, {8, 8, 8}}, false);
    ASSERT_TRUE(ledger.isResident(right));
    step({left, right}, 1);
    ASSERT_EQ(ledger.pages().size(), 1u);
    EXPECT_EQ(pageKeyLod(ledger.pages().begin()->first), SVO_MAX_LODS - 1);
    for (unsigned i = 0; i < SVO_MAX_LODS; ++i) step({left, right}, 1);
    EXPECT_TRUE(ledger.isResident(left));
    EXPECT_TRUE(ledger.isResident(right));
}

TEST_F(Dx12Residency, GridReplacementAndEmptySceneDoNotRecycleStaleHandles) {
    step({left, right, farPage});
    ledger.invalidate(world, {}, true);
    step({});
    EXPECT_TRUE(ledger.pages().empty());
    EXPECT_TRUE(frame.evictions().empty());
    EXPECT_TRUE(frame.batch().empty());
    step({left});
    EXPECT_EQ(frame.batch().size(), SVO_MAX_LODS);
    EXPECT_TRUE(ledger.isResident(left));
}
} // namespace
