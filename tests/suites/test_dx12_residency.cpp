#include "compute/svo/adaptiveResidency.h"
#include "dxcompute/feedbackCoverage.h"
#include "dxcompute/residency.h"
#include "dxcompute/sectionClip.h"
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

TEST_F(Dx12Residency, SectionMatchesGpuPlaneAndRetainsParentsAtEveryLod) {
    using Cut = dxcompute::SectionPartition;
    auto grid = world;
    grid.worldMin = {-256, -75, -1000};
    grid.worldMax = {256, -11, -488};
    const float origin[] = {-256, -75, -1000};
    core::fields::Overlay view;
    view.section = true;
    for (int axis=0; axis<3; ++axis) for (bool positive : {false,true}) {
        view.axis = axis;
        view.keepPositive = positive;
        view.plane = origin[axis]+128;
        const auto cut = Cut::from(view,grid);
        const auto plane = dxcompute::sectionClip(view);
        const float normal[] = {plane.x,plane.y,plane.z};
        EXPECT_EQ(normal[axis],positive ? 1.f : -1.f);
        EXPECT_EQ(normal[axis]*view.plane + plane.w,0.f);
        for (unsigned l=0; l<SVO_MAX_LODS; ++l) {
            const int span = 1<<l;
            for (int i=0; i<8; ++i) {
                int point[3]{};
                point[axis]=i;
                const auto side = cut.classify(point[0],point[1],point[2],l);
                const bool crossing = i*span <= 4 && (i+1)*span >= 4;
                EXPECT_EQ(side == Cut::Crossing,crossing);
                EXPECT_EQ(side == Cut::Rejected,positive ? (i+1)*span < 4 : i*span > 4);
                if (side != Cut::Rejected && l+1<SVO_MAX_LODS)
                    EXPECT_NE(cut.classify(point[0]/2,point[1]/2,point[2]/2,l+1),Cut::Rejected);
            }
        }
    }
    view.fieldOnly = true;
    EXPECT_EQ(Cut::from(view,grid).axis,-1);
    EXPECT_EQ(dxcompute::sectionClip(view).w,0);
    view.fieldOnly = view.section = false;
    EXPECT_EQ(Cut::from(view,grid).axis,-1);
}

TEST_F(Dx12Residency, SectionCrossingChangesOnlyAtPageFacesAndRejectsLateIds) {
    using Cut = dxcompute::SectionPartition;
    core::fields::Overlay view;
    view.section = true;
    view.axis = 0;
    view.plane = 33;
    const auto a = Cut::from(view,world);
    view.plane = 63;
    EXPECT_TRUE(a == Cut::from(view,world));
    const auto hit = dxcompute::feedbackKey(core::packPageId(1,0),16,8,16);
    ASSERT_EQ(hit,right);
    EXPECT_EQ(a.classify(pageKeyX(hit),0,0,0),Cut::Crossing);
    view.plane = 65;
    const auto b = Cut::from(view,world);
    EXPECT_EQ(b.classify(pageKeyX(hit),0,0,0),Cut::Rejected);
    EXPECT_EQ(b.classify(0,0,0,2),Cut::Crossing);
    EXPECT_EQ(dxcompute::feedbackKey(core::kPageIdNone,16,8,16),kInvalidPageKey);
    EXPECT_EQ(dxcompute::feedbackKey(core::packPageId(0,11),16,8,16),kInvalidPageKey);
    EXPECT_EQ(dxcompute::feedbackKey(core::packPageId(8*4*8,1),16,8,16),kInvalidPageKey);
    EXPECT_EQ(dxcompute::feedbackKey(core::packPageId(8*4*8-1,1),16,8,16),makePageKey(7,3,7,1));
}

TEST_F(Dx12Residency, IsolationClassifiesClosedFacesAndAllAncestors) {
    using Cut=dxcompute::SectionPartition;
    core::fields::Overlay view;
    auto& box=view.box;
    box.enabled=true;
    box.bounds={{64,64,64},{192,192,192}};
    for (bool inverse : {false,true}) {
        box.inverted=inverse;
        const auto cut=Cut::from(view,world);
        EXPECT_EQ(cut.boxSign, inverse ? -1 : 1);
        for (int axis=0; axis<3; ++axis) for (int c=0; c<8; ++c) {
            int p[3]={3,3,3};
            p[axis]=c;
            auto leaf=cut.classify(p[0],p[1],p[2],0);
            if (c==1 || c==2 || c==5 || c==6) EXPECT_EQ(leaf,Cut::Crossing);
            else EXPECT_EQ(leaf, ((c==3 || c==4)!=inverse) ? Cut::Retained : Cut::Rejected);
            if (leaf==Cut::Rejected) continue;
            for (unsigned l=1; l<SVO_MAX_LODS; ++l)
                EXPECT_NE(cut.classify(p[0]>>l,p[1]>>l,p[2]>>l,l),Cut::Rejected);
        }
        // Aligned with X face but entirely beyond finite extent in Y.
        EXPECT_EQ(cut.classify(2,7,3,0),inverse ? Cut::Retained : Cut::Rejected);
    }
}

TEST_F(Dx12Residency, IsolationTracksBoundaryCrossingsAndIndependentSection) {
    using Cut=dxcompute::SectionPartition;
    core::fields::Overlay view;
    view.section=true;
    view.axis=0;
    view.plane=144;
    view.box.enabled=true;
    view.box.bounds={{65,65,65},{191,191,191}};
    auto cut=Cut::from(view,world);
    EXPECT_EQ(cut.classify(4,3,3,0),Cut::Crossing);
    EXPECT_EQ(cut.classify(2,3,3,0),Cut::Rejected);
    view.box.bounds.hi[0]=170;
    EXPECT_TRUE(cut==Cut::from(view,world));
    view.box.bounds.hi[0]=159;
    EXPECT_FALSE(cut==Cut::from(view,world));
    EXPECT_TRUE(cut.sameOrientation(Cut::from(view,world)));
    view.box.inverted=true;
    EXPECT_FALSE(cut.sameOrientation(Cut::from(view,world)));
    view.fieldOnly=true;
    cut=Cut::from(view,world);
    EXPECT_EQ(cut.axis,-1);
    EXPECT_EQ(cut.classify(2,3,3,0),Cut::Crossing);
    view.box.bounds.hi[0]=view.box.bounds.lo[0];
    EXPECT_EQ(Cut::from(view,world).boxSign,0);
}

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
    ASSERT_FALSE(ledger.refreshes().empty());
    EXPECT_EQ(ledger.refreshes().front(),left);
    EXPECT_TRUE(std::is_sorted(ledger.refreshes().begin(), ledger.refreshes().end(),
        [](PageKey a, PageKey b){ return pageKeyLod(a)<pageKeyLod(b); }));
    EXPECT_EQ(ledger.pages().at(parentKeyOf(left)).lastVisible, 0u);
    for (unsigned i = 0; i < SVO_MAX_LODS; ++i) step({left, right}, 1);
    EXPECT_TRUE(ledger.isResident(left));
    EXPECT_TRUE(ledger.isResident(right));
}

TEST_F(Dx12Residency, DisjointSplineEditsPreserveInterveningDensitySlots) {
    step({left,right,farPage});
    const auto slot=ledger.pages().at(right).slot;
    const WorldBounds a{{4,4,4},{8,8,8}}, b{{228,4,4},{232,8,8}};
    ledger.invalidate(world,boundsHull(a,b),false,{a,b});
    EXPECT_FALSE(ledger.needsRefresh(right));
    for (auto k : {left,farPage}) {
        for (unsigned lod=0;lod<SVO_MAX_LODS;++lod) {
            EXPECT_TRUE(ledger.needsRefresh(k));
            if (lod+1<SVO_MAX_LODS) k=parentKeyOf(k);
        }
    }
    step({left,right,farPage});
    EXPECT_EQ(ledger.pages().at(right).slot,slot);
    EXPECT_EQ(ledger.counters(0).evictions,0u);
}

TEST_F(Dx12Residency, PreviewAdvancesOnlyAnExistingRefreshAndPreservesTheOldestWaiter) {
    step({left,right});
    const auto slot = ledger.pages().at(right).slot;
    ledger.invalidate(world, {{0,0,0},{64,32,32}}, false);
    std::vector<NeededChunk> needed{{left,0.f,true},{right,0.f,true}};
    expandNeededAncestors(needed, SVO_MAX_LODS);
    ledger.plan(frame,needed,0,2,UINT64_MAX,right);
    ASSERT_EQ(ledger.refreshes().size(),2u);
    EXPECT_EQ(ledger.refreshes()[0],left);
    EXPECT_EQ(ledger.refreshes()[1],right);
    ledger.apply(frame.batch(),++tick);
    ledger.flip();
    ledger.plan(frame,needed,0,2,UINT64_MAX,farPage);
    ASSERT_EQ(ledger.refreshes().size(),2u);
    EXPECT_EQ(ledger.refreshes()[0],parentKeyOf(left));
    // The compatibility focus lane can advance only the first shared
    // ancestor already in this queue. X=7 and X=0 first meet at L3.
    EXPECT_EQ(ledger.refreshes()[1],parentKeyOf(parentKeyOf(parentKeyOf(farPage))));
    EXPECT_TRUE(frame.batch().empty());
    EXPECT_FALSE(ledger.isResident(farPage));
    EXPECT_EQ(ledger.pages().at(right).slot,slot);
    EXPECT_EQ(ledger.pages().at(right).lastVisible,1u);
}

TEST_F(Dx12Residency, ColdLayerRetriesBeforeHaloEvictionAndYieldsOnPersistentMisses) {
    // One refresh grant, enough decoded RAM for one job. Each attempt
    // starts a read, and only the next tick can consume its owners.
    step({left,right,farPage});
    std::vector<NeededChunk> needed{{left,0,true},{right,1,true},{farPage,2,true}};
    expandNeededAncestors(needed,SVO_MAX_LODS);
    for (auto k : {left,right,farPage}) ledger.dirtyIfChanged(k,1);
    auto cached = kInvalidPageKey;
    auto attempt = [&](PageKey expected, bool stuck = false) {
        ledger.plan(frame,needed,0,1);
        ASSERT_TRUE(frame.batch().empty());
        ASSERT_EQ(ledger.refreshes(),std::vector<PageKey>{expected});
        ledger.apply(frame.batch(),++tick);
        ledger.stage(expected,1,!stuck && cached == expected,false,&frame);
        cached = expected;
        ledger.flip();
    };
    for (auto k : {left,right,farPage}) {
        attempt(k);
        ASSERT_TRUE(ledger.needsRefresh(k));
        attempt(k);
        ASSERT_FALSE(ledger.needsRefresh(k));
    }
    EXPECT_EQ(ledger.counters(0).refreshes,3u);
    EXPECT_EQ(ledger.counters(0).fills,3u);
    for (auto k : {left,right}) ledger.dirtyIfChanged(k,2);
    for (int i=0;i<4;++i) attempt(left,true);
    attempt(right);
    ASSERT_TRUE(ledger.needsRefresh(left));
    ASSERT_EQ(ledger.counters(0).evictions,0u);
}

TEST_F(Dx12Residency, VistaRetainsChildrenUntilCoarserRunCatchesUp) {
    step({left,right});
    const auto parent=parentKeyOf(left);
    ledger.dirtyIfChanged(left,7);
    ledger.dirtyIfChanged(parent,7);
    std::vector<NeededChunk> wanted{{left},{right}};
    expandNeededAncestors(wanted,SVO_MAX_LODS);
    ledger.plan(frame,wanted,0,1);
    ASSERT_EQ(ledger.refreshes(),std::vector<PageKey>{left});
    ledger.apply(frame.batch(),++tick);
    ledger.stage(left,7,true,false);
    ledger.flip();
    const std::unordered_set<PageKey> previous{left,right};
    std::vector<NeededChunk> contracted{{parent}};
    expandNeededAncestors(contracted,SVO_MAX_LODS);
    ledger.retainForHandoff(previous,contracted,0);
    ledger.plan(frame,contracted,0,0);
    ledger.apply(frame.batch(),++tick);
    ledger.flip();
    std::unordered_set<PageKey> selected{parent};
    ledger.preserveCover(previous,selected);
    EXPECT_EQ(selected,previous);
    EXPECT_TRUE(ledger.wouldRegress(parent,7));
    ledger.plan(frame,contracted,0,1);
    ASSERT_EQ(ledger.refreshes(),std::vector<PageKey>{parent});
    ledger.apply(frame.batch(),++tick);
    ledger.stage(parent,7,true,false);
    ledger.flip();
    selected={parent};
    ledger.preserveCover(previous,selected);
    EXPECT_EQ(selected,std::unordered_set<PageKey>{parent});
    EXPECT_FALSE(ledger.wouldRegress(parent,8)); // unrelated change outside local support
}

TEST_F(Dx12Residency, VistaHiddenChildRechecksProgressAgainstDrawnGrandparent) {
    step({left});
    const auto cover=parentKeyOf(parentKeyOf(left));
    std::vector<NeededChunk> wanted{{left}};
    expandNeededAncestors(wanted,SVO_MAX_LODS);
    std::unordered_set<PageKey> visible{cover};
    ledger.dirtyIfChanged(left,2);
    ledger.plan(frame,wanted,0,1,UINT64_MAX,left,&visible);
    ledger.apply(frame.batch(),++tick);
    ledger.stage(left,2,true,false);
    ledger.flip();
    ASSERT_TRUE(ledger.readyForHandoff(left));
    ledger.dirtyIfChanged(cover,6);
    ledger.plan(frame,wanted,0,1,UINT64_MAX,left,&visible);
    ledger.apply(frame.batch(),++tick);
    ledger.stage(cover,6,true,false);
    ledger.flip();
    // An unrelated update to the grandparent does not block a current child.
    ASSERT_TRUE(ledger.readyForHandoff(left));
    ledger.dirtyIfChanged(left,7);
    ledger.plan(frame,wanted,0,0,UINT64_MAX,left,&visible);
    ledger.apply(frame.batch(),++tick);
    ledger.flip();
    EXPECT_FALSE(ledger.readyForHandoff(left));
    ledger.plan(frame,wanted,0,1,UINT64_MAX,left,&visible);
    ledger.apply(frame.batch(),++tick);
    ledger.stage(left,7,true,false);
    ledger.flip();
    EXPECT_TRUE(ledger.readyForHandoff(left));
}

TEST_F(Dx12Residency, VistaDensityPressureReusesOnlyUnprotectedLeaf) {
    // All four siblings have the same prerequisites. Fund exactly two.
    Residency tiny(SVO_MAX_LODS+1);
    const auto third=makePageKey(0,0,1,0), fourth=makePageKey(1,0,1,0);
    const auto submit=[&](std::vector<NeededChunk> needed) {
        expandNeededAncestors(needed,SVO_MAX_LODS);
        tiny.plan(frame,needed,24);
        tiny.apply(frame.batch(),++tick);
        tiny.flip();
        std::unordered_set<unsigned> slots;
        for (const auto& [key,entry] : tiny.pages()) {
            EXPECT_LT(entry.slot,SVO_MAX_LODS+1);
            EXPECT_TRUE(slots.insert(entry.slot).second);
            if (pageKeyLod(key)+1<SVO_MAX_LODS) EXPECT_TRUE(tiny.isResident(parentKeyOf(key)));
        }
    };
    const NeededChunk active{left,100,true,{0,0,0,42,1}};
    submit({active,{right}});
    ASSERT_TRUE(tiny.drawable(left));
    const auto retained=tiny.pages().at(left).slot, victim=tiny.pages().at(right).slot;
    tiny.markVisible(right,1);
    submit({active,{third}});
    ASSERT_EQ(frame.batch().size(),1u);
    EXPECT_EQ(frame.batch()[0].evictKey,right);
    EXPECT_EQ(tiny.pages().at(left).slot,retained);
    EXPECT_EQ(tiny.pages().at(third).slot,victim);
    submit({active,{third},{fourth}});
    EXPECT_TRUE(frame.batch().empty());
    EXPECT_EQ(frame.stats().bound,MatchBound::Supply);
    submit({{third},{fourth}});
    ASSERT_EQ(frame.batch().size(),1u);
    EXPECT_EQ(frame.batch()[0].evictKey,left);
    EXPECT_EQ(tiny.pages().at(fourth).slot,retained);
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

TEST(AdaptiveResidency, HaltonDropoutsDoNotChurnCompleteSiblingGroups) {
    using namespace compute::svo;
    std::vector<NeededChunk> roots{{makePageKey(0,0,0,1),0.f,true}};
    std::vector<NeededChunk> expanded=roots, before, after;
    expandNeededAncestors(expanded,SVO_MAX_LODS);
    const auto limit = unsigned(expanded.size())+8;
    const auto occupied = [](PageKey){ return true; };
    const AdaptiveResidency::View eye{32,32,32,512};
    AdaptiveResidency adaptive;
    dxcompute::Residency baseline, candidate;
    VirtualGeometryFrame frame;
    unsigned transitions[2]{}, fineFrames[2]{};
    unsigned last[2]{1,1};
    for (unsigned tick=1; tick<=180; ++tick) {
        std::vector<unsigned> ids;
        std::vector<PageKey> hits;
        if (tick%3 != 0) {
            ids.push_back(core::packPageId(0,0));
            hits.push_back(makePageKey(0,0,0,0));
        }
        dxcompute::refineVista(roots,ids,2,2,2,limit,occupied,before);
        adaptive.refine(roots,hits,2,2,2,8,eye,occupied,after);
        for (unsigned variant=0; variant<2; ++variant) {
            auto& ledger = variant ? candidate : baseline;
            auto needed = variant ? after : before;
            const auto lod = pageKeyLod(needed.at(0).key);
            if (lod!=last[variant]) ++transitions[variant];
            if (!lod) ++fineFrames[variant];
            last[variant]=lod;
            ASSERT_EQ(needed.size(),lod ? 1u : 8u);
            expandNeededAncestors(needed,SVO_MAX_LODS);
            ASSERT_LE(needed.size(),limit);
            ledger.plan(frame,needed,24);
            ledger.apply(frame.batch(),tick);
            ledger.flip();
            ASSERT_TRUE(ledger.drawable(roots[0].key));
            for (const auto& c : needed) ASSERT_TRUE(ledger.drawable(c.key));
        }
    }
    printf("180 frames, %u pages, legacy/adaptive L0 fills %llu/%llu evictions %llu/%llu transitions %u/%u fine frames %u/%u\n",
           limit,baseline.counters(0).fills,candidate.counters(0).fills,
           baseline.counters(0).evictions,candidate.counters(0).evictions,
           transitions[0],transitions[1],fineFrames[0],fineFrames[1]);
    EXPECT_EQ(candidate.counters(0).fills,8u);
    EXPECT_EQ(candidate.counters(0).evictions,0u);
    EXPECT_EQ(transitions[1],1u);
    EXPECT_GT(fineFrames[1],fineFrames[0]);
    for (unsigned i=0; i<25; ++i) adaptive.refine(roots,{},2,2,2,8,eye,occupied,after);
    EXPECT_EQ(after.at(0).key,roots[0].key);
}

TEST(AdaptiveResidency, SparseFringeSurvivesThirtyTickFeedbackGapThenExpires) {
    using namespace compute::svo;
    AdaptiveResidency adaptive;
    const auto root=makePageKey(0,0,0,1);
    const std::vector<NeededChunk> roots{{root,0,true}};
    std::vector<NeededChunk> leaves;
    for (unsigned tick=1; tick<=71; ++tick) {
        std::vector<PageKey> hits;
        if (tick==1 || tick==2 || tick==8 || tick==38)
            hits.push_back(makePageKey(0,0,0,0));
        adaptive.refine(roots,hits,2,2,2,8,{32,32,32,512},
                        [](PageKey){ return true; },leaves);
        ASSERT_EQ(leaves.size(), tick==1 || tick==71 ? 1u : 8u) << tick;
    }
    EXPECT_EQ(leaves.front().key,root);
}

TEST(AdaptiveResidency, ReclaimCostAndPressureRespectWholeFamiliesAndCameraCuts) {
    using namespace compute::svo;
    AdaptiveResidency a;
    const auto nearRoot = makePageKey(0,0,0,1);
    const auto farRoot = makePageKey(1,0,0,1);
    const std::vector<NeededChunk> roots{{nearRoot,0,true},{farRoot,1,true}};
    std::vector<NeededChunk> leaves;
    std::vector<PageKey> hits{makePageKey(0,0,0,0),makePageKey(2,0,0,0)};
    // Slightly farther sparse family buys more projected detail per slot.
    const auto occupied=[](PageKey k) {
        return pageKeyX(k)<2 || (pageKeyX(k)==2 && !pageKeyY(k) && !pageKeyZ(k));
    };
    const auto run=[&](unsigned budget) {
        a.refine(roots,hits,4,2,2,budget,{32,32,32,512},occupied,leaves);
    };
    run(8); run(8);
    ASSERT_EQ(a.splits().size(),1u);
    EXPECT_TRUE(a.splits().count(farRoot));
    EXPECT_EQ(a.decision().limited,1u);
    EXPECT_GT(a.decision().maxRejectedPixels,0.f);
    run(0);
    EXPECT_TRUE(a.splits().empty());
    a.reset();
    run(9);
    EXPECT_TRUE(a.splits().empty());
    run(9);
    EXPECT_EQ(a.splits().size(),2u);
    const float nominal=a.target();
    for (int i=0;i<8;++i) a.update({100,100,10,100,true,false});
    const float underPressure=a.target();
    EXPECT_GT(underPressure,nominal);
    for (int i=0;i<29;++i) a.update({10,100,10,100});
    EXPECT_EQ(a.target(),underPressure);
    EXPECT_FALSE(a.recoverFloor());
    for (int i=0;i<180;++i) a.update({10,100,10,100});
    EXPECT_FLOAT_EQ(a.target(),nominal);
    EXPECT_TRUE(a.recoverFloor());
    EXPECT_FALSE(a.recoverFloor());
}

TEST(AdaptiveResidency, IdleVisibleLeafIsColdAgainAfterGraceWithoutNewTemperature) {
    using namespace compute::svo;
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    const auto key=makePageKey(0,0,0,0);
    ledger.plan(frame,{{key,0,true}},1);
    ledger.apply(frame.batch(),100);
    ledger.flip();
    ledger.markVisible(key,100);
    for (uint64_t t=101;t<=125;++t) {
        ledger.plan(frame,{},1,8,t-24);
        ledger.apply(frame.batch(),t);
        ledger.flip();
        EXPECT_EQ(ledger.isResident(key),t<=124);
    }
    EXPECT_EQ(ledger.counters(0).temperatureUpdates,1u);
    EXPECT_EQ(ledger.counters(0).evictions,1u);
}

TEST(AdaptiveResidency, ProjectedThresholdJitterAndPressureAreIndependentOfMeshPopping) {
    using namespace compute::svo;
    const auto root=makePageKey(0,0,0,1);
    const auto child=makePageKey(0,0,0,0);
    const auto filled=[](PageKey) {return true;};
    std::vector<NeededChunk> leaves;
    AdaptiveResidency a;
    unsigned sharpTransitions=0, stableTransitions=0, fine=0, pressuredFine=0;
    bool lastSharp=false, lastStable=false;
    for (unsigned i=0; i<270; ++i) {
        const bool pressure = i>=60 && i<120;
        a.update({0,100,pressure ? 100u : 20u,100});
        // 3.5 pixels for acquisition, then 2.4/2.6 on alternate frames.
        const float pixels = (i<5 || i>=120) ? 3.5f : (i%2 ? 2.4f : 2.6f);
        const AdaptiveResidency::View cam{32,32,32+896/pixels,448};
        a.refine({{root,0,true}},{child},2,2,2,8,cam,filled,leaves);
        const bool sharp=AdaptiveResidency::errorPixels(root,cam)>2.5f;
        const bool stable=!a.splits().empty();
        if (sharp!=lastSharp) ++sharpTransitions;
        if (stable!=lastStable) ++stableTransitions;
        fine += stable;
        pressuredFine += stable && pressure;
        lastSharp=sharp;
        lastStable=stable;
    }
    printf("270 frames, threshold-only/controlled transitions %u/%u, controlled fine frames %u, under mesh pressure %u/60\n",
           sharpTransitions,stableTransitions,fine,pressuredFine);
    EXPECT_LT(stableTransitions,sharpTransitions);
    EXPECT_EQ(stableTransitions,3u);
    EXPECT_TRUE(lastStable);
    EXPECT_LT(pressuredFine,10u);
    EXPECT_GT(fine,120u);
}

TEST(AdaptiveResidency, SpatialInterestUsesOnlyFundedCameraFamiliesAndOrdinaryAdmissions) {
    using namespace compute::svo;
    AdaptiveResidency policy;
    const auto edited=makePageKey(0,0,0,1), other=makePageKey(1,0,0,1);
    const SpatialInterest interest{{16,16,16},{17,17,17},9};
    std::vector<NeededChunk> leaves;
    const auto run=[&](std::vector<NeededChunk> roots,unsigned budget) {
        policy.refine(roots,{},4,2,2,budget,{32,32,32,512},[](PageKey){return true;},
                      leaves,0,interest);
    };
    run({{other,1,true}},8);
    ASSERT_EQ(leaves.size(),1u);
    EXPECT_EQ(leaves.front().key,other);
    EXPECT_TRUE(policy.pendingInterests().empty());
    const std::vector<NeededChunk> both{{other,1,true},{edited,2,true}};
    run(both,7);
    EXPECT_TRUE(policy.splits().empty());
    run(both,8);
    ASSERT_EQ(leaves.size(),9u);
    EXPECT_TRUE(policy.splits().count(edited));
    EXPECT_FALSE(policy.splits().count(other));
    // Admission follows the original coarse-first queue. Limited
    // supply holds the entire family under its parent until ready.
    auto needed=leaves;
    expandNeededAncestors(needed,SVO_MAX_LODS);
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    for (unsigned tick=1;tick<=2;++tick) {
        ledger.plan(frame,needed,tick==1 ? unsigned(needed.size())-1 : 1);
        ASSERT_EQ(frame.batch().size(),tick==1 ? needed.size()-1 : 1);
        ledger.apply(frame.batch(),tick);
        ledger.flip();
        std::unordered_set<PageKey> visible;
        const auto ready=[&](PageKey k){return ledger.drawable(k);};
        unsigned held=0;
        EXPECT_EQ(AdaptiveResidency::selectCover(leaves,ready,ready,visible,held),0u);
        EXPECT_TRUE(visible.count(other));
        EXPECT_EQ(visible.count(edited),tick==1);
        EXPECT_EQ(visible.size(),tick==1 ? 2u : 9u);
        policy.retireInterests(leaves,[&](PageKey k) {return visible.count(k)!=0;});
        EXPECT_EQ(policy.pendingInterests().size(),tick==1 ? 1u : 0u);
    }
    run({},8);
    EXPECT_TRUE(leaves.empty());
    EXPECT_TRUE(policy.pendingInterests().empty());
}

TEST(AdaptiveResidency, ColdHandoffCannotReExposeTheUneditedChildren) {
    using namespace compute::svo;
    // DX Mountain, packets 104-106. A coarse run caught every preview while
    // two dirty owners were hidden by their last unready sibling.
    const auto a=makePageKey(69,14,44,0), b=makePageKey(68,14,45,0);
    const auto last=makePageKey(69,15,45,0), parent=parentKeyOf(a);
    const std::vector<NeededChunk> leaves{{a},{b},{last}};
    std::unordered_set<PageKey> visible;
    unsigned held=0;
    bool complete=false, keepParent=true;
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    auto needed=leaves;
    expandNeededAncestors(needed,SVO_MAX_LODS);
    ledger.plan(frame,needed,24);
    ledger.apply(frame.batch(),1);
    for (auto op : frame.batch()) ledger.stage(op.addKey,1,true,true);
    ledger.flip();
    const auto ready=[&](PageKey k) {
        return k==last ? complete : ledger.readyForHandoff(k);
    };
    unsigned tick=50;
    const auto select=[&](unsigned budget=0) {
        ledger.dirtyIfChanged(a,tick);
        ledger.dirtyIfChanged(b,tick);
        ledger.plan(frame,needed,0,budget,UINT64_MAX,a,&visible);
        ledger.apply(frame.batch(),tick);
        if (!keepParent) ledger.stage(parent,tick,false,true);
        for (auto k : ledger.refreshes()) ledger.stage(k,tick,true,false);
        ledger.flip();
        EXPECT_EQ(AdaptiveResidency::selectCover(leaves,ready,ready,visible,held),0u);
        for (auto k : visible) ledger.markVisible(k,tick);
        ++tick;
        EXPECT_TRUE((visible.size()==1 && visible.count(parent)) ||
                    (visible.size()==3 && visible.count(a) && visible.count(b) && visible.count(last)));
    };
    select();
    EXPECT_TRUE(visible.count(parent));
    complete=true;
    select();
    EXPECT_TRUE(visible.count(parent));
    // Updates need not land together, and continuous previews can keep
    // changing all three owners. Do not wait for a perfectly clean packet.
    select(1);
    EXPECT_TRUE(visible.count(parent));
    select(1);
    EXPECT_FALSE(visible.count(parent));
    select();
    EXPECT_FALSE(visible.count(parent));
    complete=false;
    select();
    ASSERT_TRUE(visible.count(parent));
    complete=true;
    keepParent=false;
    select();
    EXPECT_EQ(visible.size(),3u);
}

TEST_F(Dx12Residency, ColdHandoffMakesProgressDuringBusySculptRefreshes) {
    // A cold fill that did not stage must retry in its existing slot. In
    // Canyon this owner's first retry came 140 frames after admission.
    const auto parent=parentKeyOf(left);
    std::unordered_set<PageKey> selected{parent};
    std::vector<NeededChunk> needed{{left,1000.f},{right,1000.f}};
    for (int i=0;i<32;++i) {
        const auto k=makePageKey(i+8,0,0,0);
        selected.insert(k);
        needed.push_back({k,1.f});
    }
    expandNeededAncestors(needed,SVO_MAX_LODS);
    ledger.plan(frame,needed,static_cast<unsigned>(needed.size()));
    ledger.apply(frame.batch(),++tick);
    for (auto op : frame.batch()) ledger.stage(op.addKey,1,op.addKey!=right,true);
    ledger.flip();
    ASSERT_FALSE(ledger.drawable(right));
    const auto slot=ledger.pages().at(right).slot;
    for (unsigned i=0; i<4; ++i) {
        for (auto c : needed) ledger.dirtyIfChanged(c.key,tick+1);
        ledger.plan(frame,needed,24,8,UINT64_MAX,left,&selected);
        ASSERT_TRUE(frame.batch().empty());
        auto& work=ledger.refreshes();
        ASSERT_EQ(work.size(),8u);
        EXPECT_NE(std::find(work.begin(),work.end(),parent),work.end());
        ledger.apply(frame.batch(),++tick);
        for (auto k : work) ledger.stage(k,tick,true,false);
        ledger.flip();
        if (ledger.drawable(right) && ledger.pages().at(left).revision>1) break;
    }
    EXPECT_TRUE(ledger.drawable(right));
    EXPECT_EQ(ledger.pages().at(right).slot,slot);
    EXPECT_GT(ledger.pages().at(left).revision,1u);
}

#include "dxcompute/geometryBudget.h"

TEST(GeometryBudget, RetiredSamplesBoundFeedback) {
    dxcompute::GeometryBudget g;
    g.observe(50000, 32, true);
    EXPECT_EQ(g.current,32u);
    g.targetUs = 15000;
    g.observe(50000, 0, false);
    EXPECT_EQ(g.current,32u);
    for (int i=0;i<20;++i) g.observe(50000, 8, false);
    EXPECT_EQ(g.current,9u);
    g.observe(2000, 3, false);
    EXPECT_EQ(g.current,9u);
    for (int i=0;i<20;++i) g.observe(2000, g.current, false);
    EXPECT_EQ(g.current,32u);
    g.observe(2000, 32, true);
    EXPECT_LT(g.current,32u);
}

TEST(GeometryBudget, SharedLimitReservesFocusAndCameraProgress) {
    using namespace compute::svo;
    dxcompute::Residency ledger;
    VirtualGeometryFrame frame;
    std::vector<NeededChunk> wanted;
    for (int i=0;i<16;++i) wanted.push_back({makePageKey(i,0,0,0),0.f,true});
    ledger.plan(frame,wanted,8);
    ledger.apply(frame.batch(),1);
    for (const auto& op : frame.batch()) ledger.stage(op.addKey,1,true,true);
    ledger.flip();
    for (const auto& op : frame.batch()) ledger.dirtyIfChanged(op.addKey,2);
    ledger.plan(frame,wanted,64,16,UINT64_MAX,kInvalidPageKey,nullptr,true,9);
    EXPECT_EQ(frame.batch().size(),1u);
    EXPECT_EQ(ledger.refreshes().size(),8u);
}

TEST_F(Dx12Residency, EditCoverageMixesVisibleFallbackAndFineRefreshes) {
    using namespace compute::svo;
    std::vector<NeededChunk> leaves;
    std::unordered_set<PageKey> selected;
    for(int x=0;x<8;++x) {
        const auto key=makePageKey(x,0,0,0);
        leaves.push_back({key,float(x),true});
        selected.insert(key);
    }
    auto needed=leaves;
    expandNeededAncestors(needed,SVO_MAX_LODS);
    ledger.plan(frame,needed,64);
    ledger.apply(frame.batch(),++tick);
    for(const auto& op:frame.batch()) ledger.stage(op.addKey,1,true,true);
    ledger.flip();
    for(const auto& c:needed) ledger.dirtyIfChanged(c.key,2);
    ledger.plan(frame,needed,0,3,UINT64_MAX,kInvalidPageKey,&selected,true,UINT_MAX,true);
    ASSERT_EQ(ledger.refreshes().size(),3u);
    EXPECT_EQ(ledger.refreshes()[0],parentKeyOf(left));
    EXPECT_EQ(pageKeyLod(ledger.refreshes()[1]),0u);
    EXPECT_EQ(pageKeyLod(ledger.refreshes()[2]),0u);
    ledger.apply(frame.batch(),++tick);
    for(auto k:ledger.refreshes()) ledger.stage(k,2,true,false);
    ledger.flip();
    EXPECT_FALSE(ledger.needsRefresh(left));
    EXPECT_FALSE(ledger.needsRefresh(parentKeyOf(left)));
    EXPECT_TRUE(ledger.needsRefresh(farPage));
}

TEST_F(Dx12Residency, OnlyFreshParentsMayTemporarilyReplaceDirtyDraws) {
    using namespace compute::svo;
    step({left,right});
    const auto parent=parentKeyOf(left);
    ledger.dirtyIfChanged(left,2);
    EXPECT_TRUE(ledger.readyForEditCover(left)); // old parent predates the edit
    ledger.dirtyIfChanged(parent,2);
    std::vector<NeededChunk> cover{{parent}};
    expandNeededAncestors(cover,SVO_MAX_LODS);
    ledger.plan(frame,cover,0,1,0);
    ledger.apply(frame.batch(),++tick);
    ledger.stage(parent,2,true,false);
    ledger.flip();
    EXPECT_FALSE(ledger.readyForEditCover(left));
    EXPECT_TRUE(ledger.readyForEditCover(parent));
    const auto ready=[&](PageKey k){return ledger.readyForEditCover(k);};
    std::unordered_set<PageKey> visible;
    unsigned held=0;
    EXPECT_EQ(AdaptiveResidency::selectCover({{left},{right}},ready,ready,visible,held),0u);
    EXPECT_EQ(visible,std::unordered_set<PageKey>{parent});
    ledger.invalidate(world,{{4,4,4},{8,8,8}},false);
    EXPECT_TRUE(ledger.regressesFrom(left,parent));
    EXPECT_FALSE(ledger.readyForEditCover(parent) && !ledger.needsRefresh(parent));
}

TEST_F(Dx12Residency, ProceduralHandoffTracksTransformsWithoutTerrainRevision) {
    using namespace compute::svo;
    step({left,right});
    const auto parent=parentKeyOf(left);
    ledger.invalidate(world,{{4,4,4},{8,8,8}},false);
    std::vector<NeededChunk> wanted{{left},{right}};
    expandNeededAncestors(wanted,SVO_MAX_LODS);
    ledger.plan(frame,wanted,0,1);
    ASSERT_EQ(ledger.refreshes(),std::vector<PageKey>{left});
    ledger.apply(frame.batch(),++tick);
    ledger.stage(left,0,true,false);
    ledger.flip();
    EXPECT_TRUE(ledger.regressesFrom(parent,left));
    std::unordered_set<PageKey> selected{parent};
    const std::unordered_set<PageKey> previous{left,right};
    ledger.preserveCover(previous,selected);
    EXPECT_EQ(selected,previous);
}

#include "shaders/geoPlan.hlsli"

TEST(GeometryBudget, BrushFirstSupportReserveTracksVisibleCoarseDeficit) {
    using namespace wave6::editPlan;
    EXPECT_EQ(gpSupportGrant(0,100,100,0,true),0u);
    EXPECT_EQ(gpSupportGrant(12,100,100,0,false),4u);
    EXPECT_EQ(gpSupportGrant(12,100,100,0,true),8u);
    EXPECT_EQ(gpSupportGrant(12,100,5,0,true),5u);
    EXPECT_EQ(gpSupportGrant(12,100,0,0,true),4u);
    EXPECT_EQ(gpSupportGrant(12,2,2,0,true),2u);
    EXPECT_EQ(gpSupportGrant(1,100,100,7,true),0u);
    EXPECT_EQ(gpSupportGrant(1,100,100,8,true),1u);
    for(unsigned grant=2;grant<=GP_MAX_JOBS;++grant) {
        const auto reserved=gpSupportGrant(grant,GP_MAX_SLOTS,GP_MAX_SLOTS,0,true);
        ASSERT_LE(reserved,2*grant/3);
        ASSERT_GT(reserved,0u);
    }
}

TEST(GeometryBudget, BrushFirstRotationIsAPermutationAndHiddenOwnersRemainLast) {
    using namespace wave6::editPlan;
    for(unsigned direct=0;direct<=15;++direct) for(unsigned support=0;support<=15;++support)
        for(unsigned reserve=0;reserve<=support;++reserve) {
            const unsigned total=direct+support+3;
            std::vector<bool> used(total);
            for(unsigned rank=0;rank<total;++rank) {
                unsigned next=gpRefreshRank(rank,direct,reserve);
                ASSERT_LT(next,total);
                ASSERT_FALSE(used[next]);
                used[next]=true;
                if(rank>=direct+support) ASSERT_EQ(rank,next);
                if(next<reserve) ASSERT_EQ(rank,direct+next);
            }
        }
}

TEST_F(Dx12Residency, EditCoverageLeavesFullOctetsTogetherOnEveryGrant) {
    using namespace compute::svo;
    std::vector<NeededChunk> needed;
    std::unordered_set<PageKey> selected;
    for(int z=0;z<2;++z) for(int y=0;y<2;++y) for(int x=0;x<2;++x) {
        auto k=makePageKey(x,y,z,0);
        selected.insert(k);
        needed.push_back({k,1.f,true});
    }
    expandNeededAncestors(needed,SVO_MAX_LODS);
    ledger.plan(frame,needed,64);
    ledger.apply(frame.batch(),++tick);
    for(const auto& op:frame.batch()) ledger.stage(op.addKey,1,true,true);
    ledger.flip();
    for(const auto& c:needed) ledger.dirtyIfChanged(c.key,2);
    unsigned whole=0,parents=0;
    for(int i=0;i<4;++i) {
        ledger.plan(frame,needed,0,8,UINT64_MAX,kInvalidPageKey,&selected,true,UINT_MAX,true);
        const auto& jobs=ledger.refreshes();
        const auto fine=std::count_if(jobs.begin(),jobs.end(),[](auto k){return pageKeyLod(k)==0;});
        EXPECT_TRUE(fine==0 || fine==8);
        if(fine==8) ++whole;
        else if(std::find(jobs.begin(),jobs.end(),parentKeyOf(left))!=jobs.end()) ++parents;
        EXPECT_LE(jobs.size(),8u);
    }
    EXPECT_GT(whole,0u);
    EXPECT_GT(parents,0u);
}
