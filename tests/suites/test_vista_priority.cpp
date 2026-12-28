#include "compute/svo/adaptiveResidency.h"
#include "dxcompute/residency.h"
#include <gtest/gtest.h>
#include <map>
#include <set>

namespace {
using namespace compute::svo;
constexpr VistaDemand brush{0,0,0,7,9};
constexpr VistaDemand coarse{0,2,2,8,7};
constexpr auto point(int x) { return makePageKey(x,4,8,0); }

// Derive the reference tree directly from integers, independent of
// parentKeyOf, the production expansion, its comparator and its history.
std::map<PageKey,unsigned> referenceTree() {
    std::map<PageKey,unsigned> out;
    for (int x : {8,9,10,11,14,96}) for (unsigned l=0;l<=10;++l) {
        const auto k=makePageKey(x>>l,4>>l,8>>l,l);
        out.emplace(k,x==96 ? 255u : 0u);
    }
    return out;
}

std::vector<NeededChunk> snapshot() {
    std::vector<NeededChunk> result{{point(96),0,true}};
    for (int x : {14,10,11,8,9,9}) result.push_back({point(x),1,true,brush});
    result.push_back({makePageKey(2,1,2,2),1,true,coarse});
    expandNeededAncestors(result,11);
    return result;
}

TEST(VistaPriority, ColdGrantsMatchIndependentPyramidOnBothLedgers) {
    auto needed=snapshot();
    const auto expected=referenceTree();
    ASSERT_EQ(needed.size(),expected.size());
    std::vector<PageKey> oracle;
    for (unsigned priority : {0u,255u}) for (int level=10;level>=0;--level)
        for (auto [k,p] : expected) if (p==priority && pageKeyLod(k)==level) oracle.push_back(k);
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    ledger.plan(frame,needed,64);
    ASSERT_EQ(frame.batch().size(),oracle.size());
    std::vector<AdditionCandidate> density;
    buildAdditionQueue(needed,ledger,density);
    std::vector<PageOperation> ops;
    zipDensity(density,{},64,64,ops);
    ASSERT_EQ(ops.size(),oracle.size());
    for (size_t i=0;i<oracle.size();++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(frame.batch()[i].addKey,oracle[i]);
        EXPECT_EQ(ops[i].addKey,oracle[i]);
        EXPECT_EQ(frame.batch()[i].demand.priority,expected.at(oracle[i]));
    }
    ledger.apply(frame.batch(),1);
    ledger.flip();
    ledger.plan(frame,needed,64);
    EXPECT_TRUE(frame.batch().empty());
    EXPECT_EQ(ledger.pages().size(),expected.size());
}

TEST(VistaPriority, RegionBatchesSurviveReinvalidatingFineSiblings) {
    auto needed=snapshot();
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    ledger.plan(frame,needed,64);
    ledger.apply(frame.batch(),1);
    ledger.flip();
    const auto expected=referenceTree();
    std::vector<PageKey> order;
    for (auto [k,p] : expected) if (!p) order.push_back(k);
    std::set<PageKey> served;
    size_t i=0;
    for (unsigned t=2;t<=160;++t) {
        for (auto [k,p] : expected) ledger.dirtyIfChanged(k,t);
        ledger.plan(frame,needed,0,2);
        ASSERT_EQ(ledger.refreshes().size(),2u);
        for (auto k : ledger.refreshes()) {
            if (i<order.size() && k!=frame.progressException()) {
                SCOPED_TRACE(i);
                EXPECT_EQ(k,order[i++]);
            }
            served.insert(k);
        }
        ledger.apply(frame.batch(),t);
        for (auto k : ledger.refreshes()) ledger.stage(k,t,true,false);
        ledger.flip();
    }
    EXPECT_EQ(i,order.size());
    EXPECT_EQ(served.size(),expected.size());
}

TEST(VistaPriority, CoarseDemandDoesNotPromoteFineDescendants) {
    AdaptiveResidency policy;
    std::vector<NeededChunk> leaves;
    SpatialInterest region{{272,144,272},{273,145,273},9,0,2,7};
    auto run=[&](std::vector<SpatialInterest> clients) {
        policy.refine({{point(8),0,true}}, {},128,128,128,8,{},[](auto){return true;},leaves,0,{},clients);
        expandNeededAncestors(leaves,11);
        policy.applyPriorities(leaves);
    };
    auto other=region;
    other.owner=8;
    other.priority=2;
    other.target=0;
    run({region,other});
    for (auto c : leaves) EXPECT_EQ(c.demand.priority,pageKeyLod(c.key)<2 ? 2u : 0u);
    run({other});
    for (auto c : leaves) EXPECT_EQ(c.demand.priority,2u);
    run({});
    for (auto c : leaves) EXPECT_EQ(c.demand.priority,255u);
}

TEST(VistaPriority, InsufficientBudgetKeepsOneCoherentFeasibleLevel) {
    AdaptiveResidency policy;
    std::vector<NeededChunk> leaves;
    const SpatialInterest p0{{1,1,1},{126,126,126},8,0,0,7};
    for (int tick=0;tick<6;++tick) {
        policy.refine({{makePageKey(0,0,0,2),0,true}}, {},4,4,4,16,{},[](auto){return true;},leaves,0,{}, {p0});
        ASSERT_EQ(leaves.size(),8u);
        for (auto c : leaves) {
            EXPECT_EQ(pageKeyLod(c.key),1u);
            EXPECT_EQ(c.demand.target,0u);
            EXPECT_EQ(c.demand.effective,1u);
        }
        EXPECT_EQ(policy.decision().limited,8u);
    }
}

TEST(VistaPriority, ThreeDensitySlotsEvictOnlyUnprotectedThenRelease) {
    const auto a=point(8), b=point(9), c=point(10), d=point(11);
    dxcompute::Residency ledger(3);
    VirtualGeometryFrame frame;
    ledger.plan(frame,{{a,0,true,brush},{b,1},{c,2}},3);
    ledger.apply(frame.batch(),1);
    ledger.flip();
    ledger.markVisible(c,1);
    const auto slot=ledger.pages().at(a).slot;
    ledger.plan(frame,{{a,0,true,brush},{d,1,true,brush}},1,0,1);
    ASSERT_EQ(frame.batch().size(),1u);
    EXPECT_EQ(frame.batch()[0].evictKey,b);
    ledger.apply(frame.batch(),2);
    ledger.flip();
    EXPECT_EQ(ledger.pages().at(a).slot,slot);
    EXPECT_EQ(ledger.pages().at(a).lastVisible,0u);
    EXPECT_FALSE(ledger.isResident(b));
    ledger.plan(frame,{{d,0,true,brush},{b,1,true,brush},{c,2}},1);
    ASSERT_EQ(frame.batch().size(),1u);
    EXPECT_EQ(frame.batch()[0].evictKey,a);

    // Native density path, using the production ledger with an adopted
    // three-page arena and no GPU allocation or mesh pressure.
    compute::memory::UnifiedPagePool pool;
    pool.adopt(0,3);
    CascadeBudgetCoordinator co;
    co.initialize(&pool,{1});
    std::vector<PageOperation> ops;
    for (auto k : {a,b,c}) ops.push_back({kInvalidPageKey,k});
    ASSERT_EQ(co.applyOperations(ops),3u);
    co.beginFrame();
    co.noteVisible(c);
    co.beginFrame();
    std::vector<ResidentPage> census;
    co.collectResidentPages(census);
    std::vector<ResidentPageView> pages;
    for (auto r : census) pages.push_back({r.key,r.pageIndex,r.visibleFrame,r.residentChildren});
    std::vector<EvictionCandidate> victims;
    buildEvictionQueue(pages,{a,d},victims);
    zipDensity({{d,1,true,false,brush}},victims,0,1,ops);
    ASSERT_EQ(ops.size(),1u);
    EXPECT_EQ(ops.front().evictKey,b);
    ASSERT_EQ(co.applyOperations(ops),1u);
    EXPECT_TRUE(ops.front().evicted);
    EXPECT_TRUE(co.isResident(a));
    EXPECT_FALSE(co.isResident(b));
    EXPECT_TRUE(co.isResident(d));
    EXPECT_TRUE(co.validate());
}
}


TEST(VistaPriority, RegisteredFootprintDoesNotReorderUnrelatedDirtyWorkAfterDrain) {
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    std::vector<NeededChunk> needed{{point(8),0,true,brush}};
    for (int x=91;x<=96;++x) needed.push_back({point(x),float(x)});
    ledger.plan(frame,needed,8);
    ledger.apply(frame.batch(),1);
    ledger.flip();
    for (int x=91;x<=96;++x) ledger.dirtyIfChanged(point(x),11);
    const std::unordered_set<PageKey> selected{point(8),point(95),point(96)};
    ledger.plan(frame,needed,0,2,UINT64_MAX,point(8),&selected);
    EXPECT_EQ(ledger.refreshes(),(std::vector<PageKey>{point(95),point(96)}));
}

TEST(VistaPriority, MissingFineLevelImmediatelyServicesTheDrawnTip) {
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    const auto tip=point(14), cover=parentKeyOf(tip);
    const VistaDemand limited{0,0,1,7,9};
    std::vector<NeededChunk> needed;
    for (int x=0;x<8;++x) needed.push_back({makePageKey(x,2,4,1),float(x),true,limited});
    ledger.plan(frame,needed,8);
    ledger.apply(frame.batch(),1);
    ledger.flip();
    std::unordered_set<PageKey> selected;
    for (auto c : needed) {
        ledger.dirtyIfChanged(c.key,9);
        selected.insert(c.key);
    }
    ledger.plan(frame,needed,0,2,UINT64_MAX,tip,&selected);
    ASSERT_EQ(ledger.refreshes().size(),2u);
    EXPECT_EQ(ledger.refreshes().front(),cover);
    EXPECT_TRUE(frame.refreshes().front().fallback);
    EXPECT_EQ(ledger.refreshes().back(),needed.front().key);
}

TEST(VistaPriority, IntegratedVisibleFocusConsumersShareOneGrantWithoutStarvingAncestors) {
    const auto tip = makePageKey(128,27,127,0);
    std::unordered_set<PageKey> selected;
    std::vector<NeededChunk> needed;
    for (int x : {127,128}) for (int y : {26,27}) for (int z : {126,127}) {
        auto key = makePageKey(x,y,z,0);
        selected.insert(key);
        needed.push_back({key,1,true,brush});
    }
    expandNeededAncestors(needed,11);
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    ledger.plan(frame,needed,64);
    ASSERT_EQ(frame.batch().size(),needed.size());
    ledger.apply(frame.batch(),1);
    ledger.flip();
    std::unordered_set<PageKey> seen;
    for (unsigned tick=2; tick<48; ++tick) {
        for (auto c : needed) ledger.dirtyIfChanged(c.key,tick);
        ledger.plan(frame,needed,0,8,UINT64_MAX,tip,&selected,true);
        ASSERT_EQ(ledger.refreshes().size(),8u);
        for (size_t i=0; i<8; ++i) {
            const auto& job = frame.refreshes()[i];
            EXPECT_EQ(job.focusFamily, tick%2==1);
            if (tick%2) EXPECT_TRUE(selected.count(job.key));
            seen.insert(job.key);
        }
        ledger.apply(frame.batch(),tick);
        for (auto key : ledger.refreshes()) ledger.stage(key,tick,true,false);
        ledger.flip();
    }
    EXPECT_EQ(seen.size(),needed.size());
}
TEST(VistaPriority, ComplementaryFacesUseSpareIntegratedFocusLanesOnly) {
    // At the bottom of the grid only four of the corner family exist.
    const auto tip = makePageKey(12,0,9,0);
    std::unordered_set<PageKey> selected;
    std::vector<NeededChunk> needed;
    for (int x : {11,12}) for (int z : {8,9})
        selected.insert(makePageKey(x,0,z,0));
    selected.insert(makePageKey(13,0,9,0));
    selected.insert(makePageKey(12,1,9,0));
    selected.insert(makePageKey(12,0,10,0));
    const auto expected = selected;
    for (auto k : selected) needed.push_back({k,9,true,brush});
    for (int x=24; x<34; ++x) {
        const auto k = makePageKey(x,0,9,0);
        selected.insert(k);
        needed.push_back({k,1,true,brush});
    }
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    ledger.plan(frame,needed,64);
    ledger.apply(frame.batch(),1);
    ledger.flip();
    for (unsigned tick=2; tick<=5; ++tick) {
        for (auto c : needed) ledger.dirtyIfChanged(c.key,tick);
        ledger.plan(frame,needed,0,8,UINT64_MAX,tip,&selected,tick<=3);
        ASSERT_EQ(ledger.refreshes().size(),8u);
        std::unordered_set<PageKey> grouped;
        for (size_t i=0; i<frame.refreshes().size(); ++i)
            if (frame.refreshes()[i].focusFamily) {
                EXPECT_LT(i,8u);
                grouped.insert(frame.refreshes()[i].key);
            }
        if (tick==3) EXPECT_EQ(grouped,expected);
        else EXPECT_TRUE(grouped.empty());
        ledger.apply(frame.batch(),tick);
        ledger.flip();
    }
}

TEST(VistaPriority, OrdinaryIntegratedUndoPreservesDrawnSiblingBatchAndMakesProgress) {
    std::vector<NeededChunk> needed{{point(2),1}, {point(3),1}};
    for (int x : {6,7}) for (int y : {4,5}) for (int z : {8,9})
        needed.push_back({makePageKey(x,y,z,0),1});
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    ledger.plan(frame,needed,64);
    ledger.apply(frame.batch(),1);
    ledger.flip();
    std::unordered_set<PageKey> selected;
    for (auto c : needed) {
        selected.insert(c.key);
        ledger.dirtyIfChanged(c.key,2);
    }
    ledger.plan(frame,needed,0,8,UINT64_MAX,kInvalidPageKey,&selected,true);
    EXPECT_EQ(ledger.refreshes(),(std::vector<PageKey>{point(2),point(3)}));
    EXPECT_EQ(frame.refreshGranted(),2u);
    ledger.apply(frame.batch(),2);
    ledger.flip();
    // Dirtier new work must stay behind the closed epoch.
    ledger.dirtyIfChanged(point(2),3);
    ledger.plan(frame,needed,0,8,UINT64_MAX,kInvalidPageKey,&selected,true);
    ASSERT_EQ(ledger.refreshes().size(),8u);
    for (auto key : ledger.refreshes()) EXPECT_EQ(parentKeyOf(key),parentKeyOf(point(6)));
    // Explicit interest takes precedence and removes the ordinary tie-break.
    needed.front().demand=brush;
    ledger.plan(frame,needed,0,8,UINT64_MAX,kInvalidPageKey,&selected,true);
    ASSERT_EQ(ledger.refreshes().size(),8u);
    EXPECT_EQ(ledger.refreshes().front(),point(2));
    for (const auto& c : frame.refreshes()) EXPECT_FALSE(c.siblings);
}
