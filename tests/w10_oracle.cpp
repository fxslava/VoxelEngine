#include "renderer/passes/grassZones.h"
#include "renderer/passes/grassPools.h"
#include <charconv>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

// Standalone, no engine or driver dependencies. Never compile checks out in Release.
namespace {
using namespace renderer::grass;
constexpr uint32_t missing = UINT32_MAX;
using Capacities = std::array<uint32_t,3>;
constexpr Capacities defaultsSlots{64,160,384};
uint32_t tick;
#define CHECK(test) do { if (!(test)) throw std::runtime_error( \
    "iteration " + std::to_string(tick) + ", line " + std::to_string(__LINE__) + ": " #test); } while (0)
using Key = std::pair<int,int>;
struct Box { float x,z,X,Z; };
struct Memory { uint32_t slot, touched; };

// Rank requested owners and unrequested survivors in one ordered list. No
// simulation of physical slot assignment, the implementation can choose any
// unused address. Keep the prior address of each surviving owner as a witness.
struct Oracle {
    std::map<uint32_t,Memory> warm;
    uint64_t generations=0, displacements=0, pressure=0, reuses=0;
    void verify(const std::vector<Chunk>& c, const uint32_t* feedback, uint32_t lod, PoolStats got, uint32_t cap) {
        using Rank=std::tuple<int,uint32_t,uint32_t>;
        std::vector<Rank> order;
        uint32_t requests=0;
        for(uint32_t i=0;i<c.size();++i) {
            const auto prior=warm.find(c[i].identity);
            const auto n=feedback && feedback[4*i]==c[i].identity ? feedback[4*i+1+lod] : 0;
            if(n) {
                ++requests;
                order.emplace_back(-int(std::min(256u,n))-(prior!=warm.end()?2:0),i,i);
            } else if(prior!=warm.end()) {
                // Latest first. Equal-age ties discard the lowest slot first.
                order.emplace_back(0,UINT32_MAX-prior->second.touched,
                                   UINT32_MAX-prior->second.slot);
            }
        }
        std::sort(order.begin(),order.end());
        order.resize(std::min<size_t>(order.size(),cap));
        std::set<uint32_t> admitted, retained, used;
        for(auto [score,key,which]:order) {
            if(score<0) admitted.insert(key);
            else retained.insert(UINT32_MAX-which);
        }
        std::map<uint32_t,Memory> next;
        uint32_t regenerated=0, existing=0;
        for(uint32_t i=0;i<c.size();++i) {
            auto prior=warm.find(c[i].identity);
            const bool hit=prior!=warm.end();
            const auto s=c[i].slot[lod];
            const bool vote=admitted.count(i)!=0;
            const bool resident=vote || (hit && retained.count(prior->second.slot));
            CHECK(resident==(s!=missing));
            const bool dirty=resident && (!hit || (c[i].dirty&1));
            CHECK(bool(c[i].dirty&(2u<<lod))==dirty);
            if(!resident) continue;
            CHECK(s<cap && used.insert(s).second);
            if(hit) { CHECK(prior->second.slot==s); ++existing; }
            if(dirty) ++regenerated;
            next.emplace(c[i].identity,Memory{s, vote ? tick : prior->second.touched});
        }
        CHECK(got.requested==requests);
        CHECK(got.denied==requests-admitted.size());
        CHECK(got.resident==next.size());
        CHECK(got.generated==regenerated);
        CHECK(got.reused==next.size()-regenerated);
        CHECK(got.evicted==warm.size()-existing);
        generations+=got.generated; reuses+=got.reused;
        pressure+=got.denied; displacements+=got.evicted;
        warm.swap(next);
    }
};
using Blades = std::array<uint32_t,3>;
constexpr Blades defaults{24,8,3}, maximum{30,10,3}, perBlade{15,9,3};

// Validate the full address space even when a test path never requests the
// last slot. Geometry remains partitioned by LOD under every legal selection.
uint64_t checkLayout(const Blades& blades,const Capacities& capacity=defaultsSlots) {
    uint64_t cursor=0;
    for(unsigned lod=0;lod<3;++lod) {
        const auto cap=capacity[lod];
        CHECK(cap && cap<=4096);
        CHECK(blades[lod]>0 && blades[lod]<=maximum[lod]);
        const uint64_t base=cursor;
        const uint32_t perPatch=blades[lod]*perBlade[lod];
        for(unsigned slot=0;slot<cap;++slot) {
            for(unsigned lane=0;lane<256;++lane) {
                const uint64_t addr=base+(slot*256+lane)*perPatch;
                CHECK(addr==cursor);
                cursor+=perPatch;
            }
        }
        CHECK(cursor*16<=UINT32_MAX);
    }
    return cursor*16; // packed uint4
}

void run(const Blades& blades,uint32_t count,const Capacities& caps) {
    CHECK(checkLayout(defaults)==155713536u);
    CHECK(checkLayout(maximum)==191102976u);
    std::cout<<count<<" chunks, "<<count*256<<" patches, geometry capacity "<<checkLayout(blades,caps)<<" bytes\n";
    GrassZones zones;
    GrassPools pools;
    zones.configure(count);
    pools.configure(caps);
    Oracle oracle[3];
    std::vector<uint32_t> votes(count*4);
    int width=1;
    while(width*width<int(count)) ++width;
    const int height=(int(count)+width-1)/width;
    std::map<Key,uint32_t> tags, previous;
    std::mt19937 rng(100021);
    float spacing=.25f, oldSpacing=0, x=0,z=0;
    uint32_t reentries=0, edited=0, stale=0;
    for(tick=0;tick<256;++tick) {
        if(tick==5) x=z=-.01f;
        if(tick==6) x=-64;
        if(tick==7) x=z=0;
        if(tick==8) x=512;
        if(tick==9) x=0;
        if(tick==10) spacing=.125f;
        if(tick>10) {
            x+=float(int(rng()%13)-6);
            z+=float(int(rng()%9)-4);
        }
        const float side=16*spacing;
        std::vector<Box> edits;
        if(tick==3) edits.push_back({0,0,0,0});
        if(tick%5==1) edits.push_back({x-1,z-1,x+1,z+1});
        if(tick%7==3) edits.push_back({x+32,z+8,x+48,z+24});
        for(auto e:edits) zones.invalidate(e.x,e.z,e.X,e.Z);
        const uint32_t frame=UINT32_MAX-80u+tick; // exercise LRU clock wrap
        auto chunks=zones.plan(x,z,spacing,frame);
        CHECK(chunks.size()==count);
        std::map<Key,uint32_t> current;
        std::set<uint32_t> unique;
        for(uint32_t i=0;i<chunks.size();++i) {
            auto& c=chunks[i];
            Key k{c.x,c.z};
            CHECK(c.identity && unique.insert(c.identity).second);
            CHECK(current.emplace(k,i).second);
            if(auto it=tags.find(k); it!=tags.end()) {
                CHECK(c.identity==it->second);
                if(!previous.count(k)) ++reentries;
            } else tags[k]=c.identity;
            bool expected=spacing!=oldSpacing || !previous.count(k);
            if(!expected) {
                CHECK(previous.at(k)==i);
                constexpr float halo=2000.f/4096.f;
                for(auto e:edits) {
                    const float dx=std::max(e.x-(c.x+1)*side,c.x*side-e.X);
                    const float dz=std::max(e.z-(c.z+1)*side,c.z*side-e.Z);
                    if(std::max(dx,dz)<=halo) { ++edited; expected=true; break; }
                }
            }
            CHECK(bool(c.dirty&1)==expected);
            if(votes[4*i] && votes[4*i]!=c.identity) ++stale;
        }
        // Walk backwards from the last cell. The 2048 case has a clipped
        // first row, so a square-only oracle would miss wrap collisions.
        for(int n=0;n<int(count);++n) {
            const int a=width-1-width/2-n%width;
            const int b=height-1-height/2-n/width;
            CHECK(current.count({int(std::floor(x/side))+a,int(std::floor(z/side))+b}));
        }
        const uint32_t* feedback=tick%13==0 ? nullptr : votes.data();
        pools.plan(chunks,feedback,frame);
        for(unsigned l=0;l<3;++l) oracle[l].verify(chunks,feedback,l,pools.stats()[l],caps[l]);
        for(unsigned i=0;i<count;++i) {
            votes[4*i]=chunks[i].identity;
            // Burst, ties, partial pressure, quiet frames and offscreen holds.
            for(unsigned l=0;l<3;++l) {
                unsigned n=tick%6==0 ? 1u : tick%6==1 ? 0u : (rng()%100 < tick%50 ? rng()%85 : 0u);
                votes[4*i+1+l]=n;
            }
        }
        previous.swap(current); oldSpacing=spacing;
    }
    CHECK(edited && reentries && stale);
    for(float bad:{0.f,-.1f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        auto chunks=zones.plan(0,0,bad,0);
        pools.plan(chunks,votes.data(),0);
        for(auto& c:chunks) {
            CHECK(!c.identity && !c.dirty);
            for(auto s:c.slot) CHECK(s==missing);
        }
    }
    std::cout<<"256 plans, "<<edited<<" dirty overlaps, "<<reentries<<" returning keys, "<<stale<<" stale tags\n";
    for(unsigned lod=0;lod<3;++lod) {
        const auto& o=oracle[lod];
        std::cout<<"LOD "<<lod<<", vertices per patch "<<blades[lod]*perBlade[lod]
                 <<", generated bytes "<<o.generations*256*blades[lod]*perBlade[lod]*16<<", ";
        CHECK(o.generations && o.displacements && o.pressure && o.reuses);
        std::cout<<"generated "<<o.generations<<", reused "<<o.reuses<<", evicted "<<o.displacements
                 <<", denied "<<o.pressure<<"\n";
    }
}
}
int main(int argc,char** argv) {
    try {
        Blades blades=defaults;
        if(argc!=1) {
            if(argc!=5 || std::string(argv[1])!="--blades")
                throw std::invalid_argument("usage: oracle [--blades NEAR MID FAR]");
            for(unsigned i=0;i<3;++i) {
                const std::string arg=argv[i+2];
                const auto end=arg.data()+arg.size();
                const auto result=std::from_chars(arg.data(),end,blades[i]);
                if(result.ec!=std::errc{} || result.ptr!=end || blades[i]==0 || blades[i]>maximum[i])
                    throw std::invalid_argument("blade counts outside 1..30, 1..10, 1..3");
            }
        }
        run(blades,256,{16,40,96});
        run(blades,1024,defaultsSlots);
        run(blades,2048,{127,301,773});
        run(blades,4096,{256,640,1536});
    }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
    return 0;
}
