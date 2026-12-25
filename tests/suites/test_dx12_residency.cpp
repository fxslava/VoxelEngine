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
        for (auto k : requests) if (ledger.drawable(k)) ledger.markVisible(k, tick);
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
    EXPECT_TRUE(ledger.pages().at(left).dirty);  // negative neighbour, positive halo
    EXPECT_TRUE(ledger.pages().at(right).dirty);
    EXPECT_TRUE(ledger.isResident(farPage));
    EXPECT_TRUE(ledger.pages().count(left)); // previous packet still intact
    step({left, right, farPage});
    EXPECT_TRUE(frame.batch().empty());
    EXPECT_EQ(ledger.refreshes().size(), 8u);
    EXPECT_EQ(ledger.pages().at(farPage).slot, untouched);
    EXPECT_EQ(ledger.counters(0).fills, 3u);
    EXPECT_EQ(ledger.counters(0).evictions, 0u);
    step({left, right, farPage});
    EXPECT_TRUE(frame.batch().empty());
}

TEST_F(Dx12Residency, UnfundedEditedParentCannotOrphanAnUnchangedChild) {
    step({left, right});
    ledger.invalidate(world, {{4, 4, 4}, {8, 8, 8}}, false);
    ASSERT_TRUE(ledger.isResident(right));
    step({left, right}, 1);
    EXPECT_TRUE(frame.batch().empty());
    ASSERT_EQ(ledger.pages().size(), SVO_MAX_LODS + 1u);
    EXPECT_EQ(pageKeyLod(ledger.refreshes().front()), SVO_MAX_LODS - 1);
    EXPECT_EQ(ledger.pages().at(parentKeyOf(left)).lastVisible, 0u);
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

TEST_F(Dx12Residency, OffscreenEditingHasIdenticalCameraTraceUnderPressure) {
    Residency baseline;
    VirtualGeometryFrame control;
    uint64_t requests = 0, allocations = 0, evictions = 0, temperature = 0;
    for (unsigned f = 1; f <= 180; ++f) {
        std::vector<NeededChunk> visible;
        for (int x = 0; x < 42; ++x)
            visible.push_back({makePageKey((x + f*17) % 512,0,0,0), float(x),true});
        auto needed = visible;
        expandNeededAncestors(needed, SVO_MAX_LODS);
        // Includes a now-invisible previous hit, a still-protected
        // ancestor and keys far beyond the resident set.
        for (auto& [k,entry] : ledger.pages())
            if (pageKeyLod(k) || pageKeyX(k) == int((f-1)*17 % 512))
                ledger.dirtyIfChanged(k, f);
        for (int i = 0; i < 2048; ++i)
            ledger.dirtyIfChanged(makePageKey(2048+i,0,1,0), f);
        auto run = [&](Residency& r, VirtualGeometryFrame& plan) {
            r.plan(plan, needed, 24);
            r.apply(plan.batch(), f);
            r.flip();
            for (auto& c : visible) if (r.drawable(c.key)) r.markVisible(c.key, f);
        };
        run(baseline,control);
        run(ledger,frame);
        ASSERT_EQ(control.batch().size(), frame.batch().size());
        ASSERT_EQ(baseline.pages().size(), ledger.pages().size());
        for (const auto& [key,expected] : baseline.pages()) {
            const auto& actual = ledger.pages().at(key);
            ASSERT_EQ(actual.slot, expected.slot);
            ASSERT_EQ(actual.lastVisible, expected.lastVisible);
        }
        for (auto k : ledger.refreshes())
            ASSERT_NE(std::find_if(needed.begin(), needed.end(), [k](auto c){return c.key==k;}), needed.end());
    }
    for (unsigned i = 0; i < SVO_MAX_LODS; ++i) {
        auto a = ledger.counters(i), b = baseline.counters(i);
        EXPECT_EQ(a.requests,b.requests);
        EXPECT_EQ(a.fills,b.fills);
        EXPECT_EQ(a.evictions,b.evictions);
        EXPECT_EQ(a.temperatureUpdates,b.temperatureUpdates);
        requests += a.requests;
        allocations += a.fills;
        evictions += a.evictions;
        temperature += a.temperatureUpdates;
    }
    EXPECT_GT(allocations, Residency::Slots);
    EXPECT_GT(temperature, 0u);
    printf("180 frames per run, requests %llu fills %llu evictions %llu temperatures %llu\n",
           requests, allocations, evictions, temperature);
}

} // namespace
