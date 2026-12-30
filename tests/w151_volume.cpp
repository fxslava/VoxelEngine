// Standalone C++17. Build with /EHsc /O2 /Isrc from the integrated checkout.
#include "renderer/passes/grassPools.h"
#include "renderer/passes/grassZones.h"
#include <chrono>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace {
using namespace renderer::grass;
#define CHECK(expr) do { if(!(expr)) throw std::runtime_error(std::to_string(__LINE__)+": " #expr); } while(0)
struct Source {
    struct {float x,y,z;} worldMin{-8,-8,-8};
    float pagePitch=8;
    struct Page {int x,y,z; uint32_t slot,revision;};
    std::vector<Page> pages{{0,0,0,1,1},{0,1,0,2,2}};
};
using Key=std::array<int,3>;
using Chunks=std::vector<Chunk>;
Key key(const Chunk& c) {return {c.x,c.y,c.z};}
size_t find(const Chunks& rows,Key k) {
    for(size_t i=0;i<rows.size();++i) if(rows[i].identity && key(rows[i])==k) return i;
    return rows.size();
}
void streamingHold() {
    for(unsigned lod=0;lod<3;++lod) {
        GrassVolume volume;
        GrassPools pools;
        Source source;
        std::vector<uint32_t> votes(64);
        auto run=[&](unsigned f) {
            auto c=volume.plan(16,{-6,-6,-6},.25f,60,16,source,votes.data(),1);
            pools.plan(c,votes.data(),f);
            return c;
        };
        auto initial=run(1);
        const auto i=find(initial,{0,0,0});
        CHECK(i<16);
        votes[4*i]=initial[i].identity;
        votes[4*i+1+lod]=4;
        auto warm=run(2);
        CHECK(warm[i].slot[lod]!=~0u);
        source.pages[0].slot=~0u;
        ++source.pages[0].revision;
        volume.revise(source,{-6,-6,-6},{-6,-6,-6});
        auto held=run(3);
        CHECK(!held[i].identity && held[i].slot[lod]==~0u && volume.stats().deferred==1);
        source.pages[0].slot=3;
        auto back=run(4);
        CHECK(back[i].identity && back[i].identity!=initial[i].identity);
        CHECK(back[i].slot[lod]==warm[i].slot[lod] && (back[i].dirty&(2u<<lod)));
        CHECK(pools.stats()[lod].generated==1 && !pools.stats()[lod].requested);
        for(size_t j=0;j<16;++j) if(i!=j) CHECK(back[j].identity==initial[j].identity);
    }
}
void newPageBudget() {
    GrassVolume v;
    Source src;
    auto plan=[&] {return v.plan(24,{-6,-6,-6},.25f,60,24,src,nullptr,2);};
    auto first=plan();
    CHECK(v.stats().generated==16);
    ++src.pages[0].revision;
    src.pages.push_back({2,0,0,3,3});
    v.revise(src,{-6,-6,-6},{-6,-6,-6});
    unsigned n=0;
    for(unsigned tick=0;tick<6;++tick) {
        auto now=plan();
        CHECK(v.stats().generated<=2);
        if(!tick) CHECK(first[0].identity!=now[0].identity && now[0].identity);
        n+=v.stats().generated;
    }
    CHECK(n==9 && !v.stats().deferred);
}
void localized() {
    GrassVolume volume;
    GrassPools pools;
    Source source;
    std::vector<uint32_t> votes(64);
    auto run=[&](unsigned grants=16) {
        return volume.plan(16,{-6,-6,-6},.25f,60,16,source,votes.data(),grants);
    };
    auto before=run();
    auto low=find(before,{0,0,0}), high=find(before,{1,1,1});
    CHECK(low<16 && high<16);
    votes[4*low]=before[low].identity;
    votes[4*low+1]=8;
    pools.plan(before,votes.data(),1);
    auto old=before[low].slot[0];
    CHECK(old!=~0u);
    ++source.pages[0].revision;
    volume.revise(source,{-6,-6,-6},{-6,-6,-6});
    votes[4*low+1]=0x80000000u;
    auto changed=run();
    pools.plan(changed,votes.data(),2);
    CHECK(volume.stats().generated==1 && volume.stats().empty==0);
    CHECK(changed[low].identity!=before[low].identity && changed[low].slot[0]==old);
    CHECK(changed[low].dirty&2);
    for(size_t i=0;i<16;++i) if(i!=low)
        CHECK(before[i].identity==changed[i].identity && !changed[i].dirty);
    // Brush center lies in the far X cube. Both neighbors are affected.
    ++source.pages[0].revision;
    volume.revise(source,{-4,-6,-6},{-2,-6,-6});
    changed=run(1);
    CHECK(find(changed,{1,0,0})<16 && find(changed,{0,0,0})==16);
    CHECK(volume.stats().generated==1 && volume.stats().deferred==1);
    changed=run(1);
    CHECK(volume.stats().generated==1 && !volume.stats().deferred);
    votes[4*high]=changed[high].identity;
    votes[4*high+1]=0x80000000u;
    run();
    CHECK(volume.stats().empty==1);
    ++source.pages[0].revision;
    ++source.pages[1].revision;
    volume.revise(source,{-6,0,-6},{-6,0,-6});
    run();
    CHECK(volume.stats().empty==1 && volume.stats().generated==2);
    ++source.pages[0].revision;
    run();
    CHECK(!volume.stats().empty && volume.stats().generated==8);
}
void residency() {
    GrassZones zones;
    zones.configure(16);
    CHECK(zones.subdivisions(8,.25f)==2);
    CHECK(zones.subdivisions(15.625f,.24f)==4);
    CHECK(zones.subdivisions(1,10)==1);
    CHECK(zones.subdivisions(32,.01f)==32);
    Source src;
    std::vector<uint32_t> feedback(64);
    auto run=[&](unsigned budget=16) {
        return zones.planVolume(-6,-6,-6,.25f,60,budget,src,feedback.data());
    };
    Chunks first;
    for(unsigned tick=1;tick<=4;++tick) {
        first=run(4);
        auto stats=zones.volumeStats();
        CHECK(stats.generated==4 && stats.resident==tick*4 && stats.deferred==16-tick*4);
        CHECK(!stats.evicted && !stats.pressure);
    }
    const auto low=find(first,{0,0,0}), high=find(first,{0,2,0});
    CHECK(low<16 && high<16 && low!=high);
    CHECK(first[low].pageSlot==1 && first[high].pageSlot==2);
    // Source order and physical density slot do not identify a root.
    std::reverse(src.pages.begin(),src.pages.end());
    src.pages[1].slot=3;
    auto next=run();
    CHECK(next[low].pageSlot==3);
    for(size_t i=0;i<16;++i) CHECK(next[i].identity==first[i].identity && !next[i].dirty);
    // Scalar edits recheck admission locally and do not allocate a new slot.
    zones.invalidate(-6,-6,-6,-5,-5,-5,16);
    next=run();
    for(size_t i=0;i<16;++i)
        CHECK(next[i].identity==first[i].identity && next[i].dirty==(i==low ? 16u : 0u));
    // Dirty face between the two stacked pages invalidates both owners.
    zones.invalidate(-6,0,-6,-6,0,-6);
    next=run();
    CHECK(zones.volumeStats().generated==2 && zones.volumeStats().evicted==2);
    CHECK(next[low].identity==first[low].identity && !next[low].dirty);
    CHECK(next[high].identity!=first[high].identity && next[high].dirty);
    // A late rejection cannot hide a re-published surface.
    feedback[4*low]=first[low].identity;
    feedback[4*low+1]=0x80000000u;
    ++src.pages[1].revision;
    next=run(0);
    CHECK(zones.volumeStats().empty==0 && zones.volumeStats().deferred==8);
    CHECK(find(next,{0,0,0})==16 && find(next,{0,2,0})==high);
    next=run();
    CHECK(zones.volumeStats().empty==0 && zones.volumeStats().generated==8);
    size_t slot=find(next,{0,0,0});
    CHECK(slot<16 && next[slot].identity!=first[low].identity);
    feedback[4*slot]=next[slot].identity;
    feedback[4*slot+1]=0x80000000u;
    GrassPools pools;
    pools.plan(next,feedback.data(),1);
    CHECK(pools.stats()[0].requested==0);
    next=run();
    CHECK(find(next,{0,0,0})==16 && zones.volumeStats().empty==1);
    src.pages.pop_back();
    next=run();
    CHECK(zones.volumeStats().empty==0 && zones.volumeStats().resident==8);
    src.pages.push_back({0,0,0,1,15});
    next=run();
    CHECK(find(next,{0,0,0})<16 && zones.volumeStats().resident==16);
    // Mode changes retire pending volume feedback and still work on plane grids.
    next=zones.plan(-6,-6,.25f,1);
    CHECK(!zones.isVolume());
    for(auto& row:next) CHECK(row.dirty==15 && row.identity);
    next=run();
    CHECK(zones.isVolume() && zones.volumeStats().generated==16);
    next=zones.planVolume(0,std::numeric_limits<float>::quiet_NaN(),0,.25f,1,16,src);
    for(auto& row:next) CHECK(!row.identity);
}
void pressure() {
    GrassZones zones;
    zones.configure(1);
    Source src;
    auto run=[&](float y) { return zones.planVolume(-6,y,-6,.25f,60,1,src)[0]; };
    auto a=run(-6);
    CHECK(zones.volumeStats().pressure && key(a)==Key({0,0,0}));
    auto b=run(6);
    CHECK(key(b)==Key({0,3,0}) && a.identity!=b.identity && zones.volumeStats().evicted==1);
    auto c=run(-6);
    CHECK(key(c)==key(a) && a.identity!=c.identity && c.dirty==15);
    // Full 32-bit row. Late feedback for the highest x bit must be accepted.
    src.pagePitch=32;
    auto corner=zones.planVolume(23.5f,23.5f,23.5f,.05f,2,1,src);
    CHECK(key(corner[0])==Key({31,31,31}));
    uint32_t noRoot[]={corner[0].identity,0x80000000u,0,0};
    auto replacement=zones.planVolume(23.5f,23.5f,23.5f,.05f,2,1,src,noRoot);
    CHECK(zones.volumeStats().empty==1 && key(replacement[0])!=key(corner[0]));
}
Source fixture() {
    Source src;
    src.pagePitch=15.625f;
    src.pages.clear();
    for(int y=0;y<4;++y) for(int z=0;z<8;++z) for(int x=0;x<8;++x) {
        auto i=uint32_t(src.pages.size());
        src.pages.push_back({x,y,z,i,i+1});
    }
    return src;
}
void vacancy() {
    GrassZones zones;
    zones.configure(1024);
    auto src=fixture();
    std::array<std::vector<uint32_t>,3> ring;
    for(auto& votes:ring) votes.resize(4*1024);
    std::set<Key> inspected;
    for(unsigned frame=0;frame<75;++frame) {
        // A worst case broad phase, every page is nominated, all miss.
        auto& votes=ring[frame%ring.size()];
        const auto rows=zones.planVolume(52,22,54,.24f,128,256,src,votes.data());
        const auto stats=zones.volumeStats();
        CHECK(stats.generated<=256 && stats.resident<=1024);
        std::fill(votes.begin(),votes.end(),0u);
        for(size_t i=0;i<rows.size();++i) {
            if(!rows[i].identity) continue;
            if(rows[i].dirty&1) CHECK(inspected.insert(key(rows[i])).second);
            votes[4*i]=rows[i].identity;
            votes[4*i+1]=0x80000000u;
        }
    }
    CHECK(inspected.size()==16384 && zones.volumeStats().empty==16384);
    CHECK(!zones.volumeStats().resident && !zones.volumeStats().pressure);
    // An edit at a cube center touches just one cell after the sampling halo.
    zones.invalidate(-6,-6,-6,-6,-6,-6);
    auto plan=zones.planVolume(52,22,54,.24f,128,256,src);
    CHECK(zones.volumeStats().empty==16383 && zones.volumeStats().generated==1);
    CHECK(find(plan,{0,0,0})<plan.size());
    // A new publication withdraws the old negative evidence for that page.
    ++src.pages[1].revision;
    plan=zones.planVolume(52,22,54,.24f,128,256,src);
    CHECK(zones.volumeStats().empty==16319 && zones.volumeStats().generated==64);
}
void timings() {
    GrassZones zones;
    auto src=fixture();
    zones.configure(1024);
    using Clock=std::chrono::steady_clock;
    for(bool moving:{false,true}) {
        constexpr unsigned steps=320;
        auto start=Clock::now();
        unsigned generated=0;
        for(unsigned step=0;step<steps;++step) {
            const float x=moving ? 20.f+float(step%64) : 52.f;
            auto plan=zones.planVolume(x,22,54,.24f,60,128,src);
            const auto stats=zones.volumeStats();
            CHECK(plan.size()==1024 && stats.generated<=128 && stats.resident+stats.deferred==1024);
            generated+=stats.generated;
        }
        const auto us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/steps;
        std::cout<<(moving?"flight":"stationary")<<" CPU planner, 256 synthetic pages, "
                 <<us<<" us/frame, "<<generated<<" grants\n";
    }
}
}
int main() {
    newPageBudget();
    streamingHold();
    localized();
    residency();
    pressure();
    vacancy();
    timings();
    std::cout<<"Volume planner OK\n";
}
