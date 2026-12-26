#include "compute/svo/globalPageManager.h"
#include "compute/svo/svoManager.h"
#include "dxcompute/residency.h"
#include <gtest/gtest.h>
#include <array>
#include <cstdio>

namespace {
using namespace compute::svo;

// Both production ledgers, with unbacked slots and no registered GPU page
// table. Keep the L1 dependency frontier fixed and leave warm leaves eligible
// for reuse. This isolates the actual free-then-victim match from differences
// in halo storage, pre-emptive retirement and render packet timing.
TEST(Wave5Parity, MatchedDensityDecisions1537) {
    constexpr unsigned slots = dxcompute::Residency::Slots;
    constexpr unsigned budget = 24;
    compute::memory::UnifiedPagePool pool;
    pool.adopt(0, slots);
    SvoManager svo;
    GlobalPageManager cu;
    ASSERT_TRUE(cu.initialize(&svo, &pool));
    dxcompute::Residency dx;
    VirtualGeometryFrame frame;
    std::vector<PageOperation> ops;
    std::unordered_map<PageKey, uint64_t> last;
    uint64_t grants = 0, evictions = 0, heat = 0, refreshes = 0;
    for (unsigned f = 0; f < 1537; ++f) {
        SCOPED_TRACE(f);
        cu.beginFrame();
        const auto tick = cu.coordinatorView().frame();
        // Warmup, slow travel, rapid traversal, cuts, then stationary recovery.
        const unsigned eye = f < 128 ? 0 : f < 768 ? f - 128 :
            f < 1200 ? (f * 23) % 1024 : f < 1440 ? ((f / 15) % 2) * 768 : 0;
        std::vector<PageKey> keys, visible;
        for (int x = 0; x < 512; ++x) keys.push_back(makePageKey(x, 0, 0, 1));
        for (unsigned j = 0; j < 32; ++j) {
            const auto key = makePageKey((eye+j) % 1024, 0, 0, 0);
            keys.push_back(key);
            visible.push_back(key);
        }
        // Dirty a retained visible mirror while streaming. The density
        // planner must make identical matches without a refresh input.
        const auto refresh = visible.front();
        const bool dirty = f >= 100 && dx.isResident(refresh);
        const auto oldDx = dirty ? dx.pages().at(refresh).slot : UINT32_MAX;
        const auto oldCu = cu.pageOf(refresh);
        if (dirty) dx.dirtyIfChanged(refresh, tick);
        std::vector<NeededChunk> needed;
        for (auto k : keys) needed.push_back({k, 0.f});
        expandNeededAncestors(needed, SVO_MAX_LODS);
        dx.plan(frame, needed, budget, 8, 0);
        const auto granted = cu.planResidency(keys, budget, ops);
        ASSERT_EQ(cu.residencyStats().lastAdditions, frame.additions().size());
        ASSERT_EQ(granted, ops.size());
        ASSERT_EQ(granted, frame.batch().size());
        ASSERT_LE(granted, budget);
        for (size_t i = 0; i < ops.size(); ++i) {
            ASSERT_EQ(ops[i].addKey, frame.batch()[i].addKey);
            ASSERT_EQ(ops[i].evictKey, frame.batch()[i].evictKey);
            ASSERT_TRUE(ops[i].granted);
            ++grants;
            if (ops[i].evicted) {
                ASSERT_EQ(pageKeyLod(ops[i].evictKey), 0u);
                last.erase(ops[i].evictKey);
                ++evictions;
            }
        }
        dx.apply(frame.batch(), tick);
        ASSERT_EQ(dx.refreshes().size(), size_t(dirty));
        if (dirty) {
            ASSERT_EQ(dx.refreshes().front(), refresh);
            dx.stage(refresh, tick, true, false);
            ++refreshes;
        }
        dx.flip();
        if (dirty) {
            ASSERT_EQ(dx.pages().at(refresh).slot, oldDx);
            ASSERT_EQ(dx.pages().at(refresh).revision, tick);
            ASSERT_EQ(cu.pageOf(refresh), oldCu);
        }
        for (auto k : visible) {
            ASSERT_EQ(cu.isResident(k), dx.drawable(k));
            if (!cu.isResident(k)) continue;
            ASSERT_TRUE(cu.noteVisible(k));
            dx.markVisible(k, tick);
            last[k] = tick;
            ++heat;
        }
        ASSERT_EQ(dx.pages().size(), pool.pagesInUse());
        ASSERT_TRUE(cu.validate());
        ASSERT_EQ(cu.coordinatorView().brokenMipChains(), 0u);
        std::array<bool, slots> used{};
        for (const auto& [key, e] : dx.pages()) {
            ASSERT_TRUE(cu.isResident(key)) << key;
            ASSERT_LT(e.slot, slots);
            ASSERT_FALSE(used[e.slot]);
            used[e.slot] = true;
            const auto expected = last.count(key) ? last.at(key) : 0;
            ASSERT_EQ(cu.coordinatorView().lastVisibleFrame(key), expected) << key;
            ASSERT_EQ(e.lastVisible, expected) << key;
        }
        ASSERT_EQ(cu.stats().temperatureUpdates, heat);
        ASSERT_EQ(dx.counters(0).temperatureUpdates, heat);
        if (f >= 1500) for (auto k : visible) ASSERT_TRUE(dx.drawable(k));
    }
    EXPECT_GT(evictions, 0u);
    EXPECT_GT(refreshes, 0u);
    EXPECT_GT(heat, 1537u);
    std::printf("Matched 1537 frames, grants=%llu evictions=%llu heat=%llu retained refreshes=%llu\n",
                grants, evictions, heat, refreshes);
    cu.destroy();
    pool.destroy();
}
}
