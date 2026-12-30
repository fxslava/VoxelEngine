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
    residency();
    pressure();
    vacancy();
    timings();
    std::cout<<"Volume planner OK\n";
}
