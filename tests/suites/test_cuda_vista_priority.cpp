#include "compute/svo/globalPageManager.h"
#include "compute/svo/svoManager.h"
#include "dxcompute/residency.h"

#include <gtest/gtest.h>
#include <map>
#include <set>

namespace {
using namespace compute::svo;

// Both production ledgers see exactly the same cascade-local demand.
// Adopt a finite arena without GPU backing to isolate density pressure.
TEST(VistaPriority, CudaDensityPlannerMatchesDx12GrantsAndRelease) {
    constexpr VistaDemand brush{0,0,0,7,9};
    const auto point=[](int x) { return makePageKey(x,4,8,0); };
    std::map<PageKey,unsigned> oracle;
    for (int x : {8,9,10,11,14,96}) for (unsigned l=0;l<=10;++l)
        oracle.emplace(makePageKey(x>>l,4>>l,8>>l,l),x==96 ? 255u : 0u);
    std::vector<PageKey> expected;
    for (unsigned p : {0u,255u}) for (int l=10;l>=0;--l)
        for (auto [k,priority] : oracle)
            if (priority==p && int(pageKeyLod(k))==l) expected.push_back(k);

    const unsigned slots=unsigned(expected.size());
    compute::memory::UnifiedPagePool pool;
    pool.adopt(0,slots);
    SvoManager svo;
    GlobalPageManager cu;
    ASSERT_TRUE(cu.initialize(&svo,&pool));
    dxcompute::Residency dx(slots);
    VirtualGeometryFrame frame;
    std::vector<PageOperation> ops;
    const auto schedule=[&](std::initializer_list<int> xs,unsigned limit) {
        cu.beginFrame();
        std::vector<PageKey> keys;
        std::vector<NeededChunk> needed;
        std::unordered_map<PageKey,VistaDemand> priorities;
        for (auto x : xs) {
            const auto key=point(x);
            const auto rank=x==96 ? VistaDemand{} : brush;
            keys.push_back(key);
            priorities[key]=rank;
            needed.push_back({key,0,true,rank});
        }
        expandNeededAncestors(needed,SVO_MAX_LODS);
        dx.plan(frame,needed,limit,0,0);
        const auto granted=cu.planResidency(keys,limit,ops,nullptr,&priorities);
        ASSERT_EQ(granted,ops.size());
        ASSERT_EQ(ops.size(),frame.batch().size());
        for (size_t i=0;i<ops.size();++i) {
            EXPECT_EQ(ops[i].addKey,frame.batch()[i].addKey);
            EXPECT_EQ(ops[i].evictKey,frame.batch()[i].evictKey);
            EXPECT_TRUE(ops[i].granted);
        }
        dx.apply(frame.batch(),cu.coordinatorView().frame());
        dx.flip();
        EXPECT_TRUE(cu.validate());
        EXPECT_EQ(cu.coordinatorView().brokenMipChains(),0u);
        EXPECT_EQ(dx.pages().size(),pool.pagesInUse());
        std::set<unsigned> allocated;
        for (auto& [k,entry] : dx.pages()) {
            EXPECT_TRUE(cu.isResident(k));
            EXPECT_TRUE(allocated.insert(cu.pageOf(k)).second);
        }
    };
    schedule({96,14,10,11,8,9,9},slots);
    ASSERT_EQ(ops.size(),expected.size());
    for (size_t i=0;i<ops.size();++i) EXPECT_EQ(ops[i].addKey,expected[i]);
    const auto held=cu.pageOf(point(8));
    ASSERT_TRUE(cu.noteVisible(point(11)));
    dx.markVisible(point(11),cu.coordinatorView().frame());

    // A fully protected set cannot admit an extra sibling. Repeated
    // attempts have no legal victim and must leave every slot intact.
    for (unsigned t=0;t<3;++t) {
        schedule({96,14,15,10,11,8,9},1);
        EXPECT_TRUE(ops.empty());
        EXPECT_EQ(cu.pageOf(point(8)),held);
    }
    // Two leaves become eligible. The warmer of them must survive.
    schedule({96,14,15,10,8},1);
    ASSERT_EQ(ops.size(),1u);
    EXPECT_TRUE(ops.front().evicted);
    EXPECT_EQ(ops.front().evictKey,point(9));
    EXPECT_EQ(cu.pageOf(point(8)),held);
    EXPECT_EQ(cu.coordinatorView().lastVisibleFrame(point(8)),0u);
    // Drop the owner's final demand for 8. Its slot can now be reused.
    schedule({96,14,15,10,9},1);
    ASSERT_EQ(ops.size(),1u);
    EXPECT_TRUE(ops.front().evicted);
    EXPECT_EQ(ops.front().evictKey,point(8));
    EXPECT_TRUE(cu.isResident(point(11)));
    cu.destroy();
    pool.destroy();
}
}
