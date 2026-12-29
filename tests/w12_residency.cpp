// Standalone CPU policy regression. Use /DVOXEL_DX12_ONLY /std:c++20 /EHsc,
// include src and link src/compute/svo/virtualGeometryFrame.cpp.
#include "material/atlas.h"
#include "compute/svo/virtualGeometryFrame.h"
#include <iostream>
#include <random>
#include <set>
#include <map>

namespace {
using namespace wave6;
void check(bool value,const char* why) { if(!value) throw std::runtime_error(why); }

void signedFootprints() {
    unsigned taps=0;
    for (int l=-4;l<3;++l) for (int parent=l+1;parent<=3;++parent) {
        const int ratio=1<<(parent-l);
        for (int x=-2*ratio;x<2*ratio;++x) {
            Key child{x,-x-1,x+1,l};
            std::set<Key> cover;
            coverTaps(child,parent,[&](Key k){cover.insert(k);});
            for(int i=0;i<4;++i) {
                auto base=[&](int k){return int(std::floor((k*4+i+.99)/ratio));};
                for(int t=0;t<8;++t) {
                    const Key tap{divFloor(base(child.x)+(t&1),4),
                                  divFloor(base(child.y)+((t>>1)&1),4),
                                  divFloor(base(child.z)+(t>>2),4),parent};
                    check(cover.count(tap)!=0,"parent halo uncovered");
                    ++taps;
                }
            }
        }
    }
    std::cout<<"PASS signed parent filter taps "<<taps<<"\n";
}

Settings makeSettings() {
    Settings s;
    s.geology=true;
    s.geoBatch=4;
    s.ox=s.oy=s.oz=0;
    s.step=1;
    return s;
}

void bootstrap() {
    auto s=makeSettings();
    Atlas atlas(128,8);
    const core::virtualPages::Vista regions{{-16,-16,-16,16,16,16},{1e5f,0,1e5f,2e5f,1,2e5f}};
    MaterialCamera c{0,0,0,&regions};
    auto b=atlas.plan({},s,8192,&c);
    check(s.requested==8 && b.count==4 && atlas.frontier.exact==0,"world-space Vista bootstrap");
    check(b.halfCapacity==2 && !b.updateCount,"latent work for geology");
    atlas.publish();
    atlas.plan({},s,8192,&c);
    atlas.publish();
    check(s.active==8 && s.hits==4,"bootstrap resumption");
    c.bootstrap=nullptr;
    atlas.plan({},s,8192,&c);
    check(!s.generated && !s.requested,"empty feedback heated cache");
    std::cout<<"PASS independent grids, Vista bootstrap, batch limit, no latent expansion\n";
}

void pressure() {
    auto s=makeSettings();
    MaterialCamera c{0,0,0};
    std::mt19937 rand(12);
    std::vector<Key> demand;
    for(int z=-6;z<6;++z) for(int x=-6;x<6;++x) {
        demand.push_back({x,0,z,-2});
        demand.push_back({x,0,z,-2});
    }
    Atlas atlas(64,8);
    for(int i=0;i<40;++i) {
        std::shuffle(demand.begin(),demand.end(),rand);
        auto b=atlas.plan(demand,s,2048,&c);
        check(atlas.frontier.exact==144,"duplicate request");
        check(s.requested==s.hits+s.generated+s.pending && s.generated<=4,"budget accounting");
        if (!i) for(U j=0;j<b.count;++j) check(b.jobs[j].key.lod==3,"root priority");
        atlas.publish();
        if (i>=16) check(!s.generated && s.active==64 && atlas.frontier.unfunded==s.pending,
                         "stationary churn");
    }
    for(auto k:demand) coverTaps(k,3,[&](Key parent){check(atlas.decoded.ready(parent),"lost fallback");});
    c.x=1024;
    for(auto& k:demand) k.x+=1024;
    atlas.plan(demand,s,2048,&c);
    check(s.generated==4 && atlas.removed.size()==4 && atlas.decoded.evictions==4,"teleport pressure");
    atlas.publish();
    std::cout<<"PASS shuffled fixed camera, pressure, fallback, teleport, in-place turnover\n";
}

void edits() {
    auto s=makeSettings();
    MaterialCamera c{0,0,0};
    std::vector<Key> demand{{-1,0,0,0},{0,0,0,0},{2,0,0,0}};
    Atlas atlas(32,8);
    for(int i=0;i<8;++i) {
        atlas.plan(demand,s,2048,&c);
        atlas.publish();
    }
    ++s.geometry;
    check(atlas.plan(demand,s,2048,&c).count==0,"density-only edit regenerated material");
    const auto old=atlas.decoded.slotOf(demand[0]);
    const auto other=atlas.decoded.slotOf(demand[2]);
    s.dirty.push_back({0,0,0,0,0,0});
    check(atlas.invalidate(s)>1 && s.dirty.empty(),"dirty halo omitted");
    check(!atlas.decoded.ready(demand[0]) && !atlas.decoded.ready(demand[1]),"stale ready");
    check(atlas.decoded.slotOf(demand[2])==other && other!=~0u,"unrelated edit lost page");
    atlas.plan(demand,s,2048,&c);
    check(atlas.removed.size()==atlas.invalidated && atlas.decoded.refreshes==s.generated,"missing withdrawal");
    atlas.publish();
    check(old==atlas.decoded.slotOf(demand[0]) && !atlas.decoded.evictions,"refresh reallocated");
    Cache cache(1);
    auto stale=cache.reserve(demand[1],1);
    cache.pressure(2,1);
    check(cache.reserve(demand[2],2).slot==~0u,"stole in-flight slot");
    s.dirty.push_back({0,0,0,0,0,0});
    std::vector<Key> removed;
    cache.invalidate(s,removed);
    check(!cache.publish(stale),"old completion overwrote pending revision");
    std::cout<<"PASS density independence, sampling halo, stale rejection, in-flight protection, regional slot reuse\n";
}

void geometry() {
    using namespace compute::svo;
    std::mt19937 gen(741);
    uint64_t digest=0;
    for (int trial=0;trial<100;++trial) {
        std::vector<NeededChunk> requests;
        std::vector<EvictionCandidate> evict;
        std::vector<AdditionCandidate> add;
        for (int i=0;i<128;++i) {
            auto key=makePageKey(int(gen()%32)-16,int(gen()%8)-4,int(gen()%32)-16,gen()%5);
            requests.push_back({key,float(gen()%100),bool(gen()%4),{gen()%256}});
            evict.push_back({key,U(i),gen()%128,gen()%8});
        }
        expandNeededAncestors(requests,8);
        for (auto r:requests) add.push_back({r.key,r.distSq,r.guaranteed,false,r.demand});
        sortAdditionQueue(add);
        sortEvictionQueue(evict);
        std::vector<GeometryOperation> operations;
        matchQueues(add,evict,{500,501,502},gen()%256,operations);
        for (const auto& op:operations) digest=digest*179+op.addKey+op.evictKey*13+op.slot;
    }
    std::cout<<"Geometry decisions over 100 synthetic sweeps: "<<digest<<"\n";
}
} // namespace

int main() {
    try {
        geometry();
        signedFootprints();
        bootstrap();
        pressure();
        edits();
    } catch (const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
