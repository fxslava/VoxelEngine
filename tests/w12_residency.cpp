// Standalone CPU policy regression. Use /DVOXEL_DX12_ONLY /std:c++20 /EHsc,
// include src and link src/compute/svo/virtualGeometryFrame.cpp.
#include "material/atlas.h"
#include "material/pageIndex.h"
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
    for (int l=-4;l<8;++l) for (int parent=l+1;parent<=8;++parent) {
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

void refinement() {
    MaterialCamera eye{0,0,0};
    const core::virtualPages::Vista regions{{-16,-16,-16,16,16,16}};
    for(int refine=0;refine<=5;++refine) {
        Settings s=makeSettings();
        s.refinement=refine;
        s.step=1.f/float(1<<refine);
        s.geoBatch=32;
        const int root=3+refine;
        check(rootLod(s)==root && span(s,root)==32,"changed physical root extent");
        // Every old level must have an exact world-space counterpart.
        for(int lod=-4;lod<=3;++lod)
            check(span(s,lod+refine)==span(makeSettings(),lod),"lost world pitch");

        Atlas atlas(128,8);
        eye.bootstrap=&regions;
        eye.remember=true;
        auto batch=atlas.plan({},s,32,&eye);
        check(batch.count==8 && atlas.frontier.roots==8,"refined Vista count");
        for(U j=0;j<batch.count;++j) {
            const Key k=batch.jobs[j].key;
            check(k.lod==root && (k.x==-1 || k.x==0) && (k.y==-1 || k.y==0) &&
                  (k.z==-1 || k.z==0),"refined Vista key");
        }
        atlas.publish();
        atlas.decoded.clear();
        eye.bootstrap=nullptr;
        eye.remember=false;
        eye.recall=true;
        batch=atlas.plan({},s,32,&eye);
        check(batch.count==8 && batch.jobs[0].key.lod==root,"refined return bootstrap");
        atlas.publish();
        eye.recall=false;

        std::vector<Key> demand{{1,1,1,-5},{2,2,2,root+1}};
        for(int lod=-4;lod<=root;++lod) demand.push_back({0,0,0,lod});
        batch=atlas.plan(demand,s,32,&eye);
        check(atlas.frontier.exact==U(8+refine) && s.requested==U(8+refine),
              "feedback level range");
        check(batch.count==U(7+refine) && !batch.updateCount && batch.halfCapacity==2,
              "unexpected latent work or generation");
        for(U i=0;i<batch.count;++i)
            check(batch.jobs[i].key.lod==root-1-int(i) && batch.jobs[i].step==s.step,
                  "coarse-to-fine job order");
        atlas.publish();
        check(!atlas.plan(demand,s,32,&eye).count && !s.pending,"warm refinement churn");
        atlas.publish();

        // For a pending fine page, retain the nearest complete ancestor, even
        // when that ancestor is above the legacy ceiling. Pin its old slot first
        // in LRU order to expose omissions in the pressure walk.
        const Key fine{0,0,0,-4},mid{0,0,0,root-1},base{0,0,0,root},cold{8,8,8,0};
        Atlas limited(3,8);
        limited.plan({mid,base,cold},s,32);
        limited.publish();
        const auto middleSlot=limited.decoded.slotOf(mid);
        batch=limited.plan({fine},s,32,&eye);
        check(batch.count==1 && batch.jobs[0].key==fine,"unable to grant finer request");
        check(limited.decoded.ready(base) && limited.decoded.ready(mid) &&
              limited.decoded.slotOf(mid)==middleSlot && !limited.decoded.ready(cold),
              "lost best valid ancestor under pressure");
        limited.publish();

        // Even when step rounds to the same value after a scene scale change,
        // the code domain and remembered roots belong to the old layout.
        auto other=s;
        other.refinement=refine ? refine-1 : 1;
        eye.recall=true;
        check(!atlas.plan({},other,32,&eye).count && !other.pending && !atlas.decoded.size(),
              "refinement change retained stale layout");
        eye.recall=false;
    }

    auto legacy=makeSettings();
    legacy.geology=false;
    legacy.refinement=5;
    check(rootLod(legacy)==3 && !supported({0,0,0,4},legacy),"legacy ceiling changed");
    Atlas normal(64,8);
    auto b=normal.plan({{0,0,0,3},{0,0,0,4}},legacy,32,&eye);
    check(b.count==1 && b.jobs[0].key.lod==3 && b.updateCount && b.halfCapacity>2,
          "legacy latent dispatch");
    normal.publish();
    for(int bad:{-1,6}) {
        auto s=makeSettings();
        s.refinement=bad;
        bool rejected=false;
        try {normal.configure(s);} catch(const std::invalid_argument&) {rejected=true;}
        check(rejected,"unsupported geology code range");
    }
    std::cout<<"PASS 0..5 refinement, fixed root pitch, latent isolation, stale reset, pressure ancestor\n";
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

void history() {
    auto s=makeSettings();
    Atlas atlas(4,4);
    MaterialCamera camera{0,0,0};
    camera.remember=true;
    for(int pos=0;pos<5;++pos) {
        camera.x=float(pos*64);
        atlas.plan({{pos,0,0,3}},s,4,&camera);
        atlas.publish();
    }
    atlas.decoded.clear();
    camera.remember=false;
    camera.recall=true;
    camera.x=0;
    check(atlas.plan({},s,4,&camera).count==0,"history not bounded");
    camera.x=64;
    auto b=atlas.plan({},s,4,&camera);
    check(b.count==1 && b.jobs[0].key==Key{1,0,0,3},"lost return bootstrap");
    atlas.publish();
    camera.direction={1,0,0};
    atlas.plan({},s,4,&camera);
    check(!s.requested,"reused a different view");
    camera.direction={};
    ++s.source;
    atlas.plan({},s,4,&camera);
    check(!s.requested,"reused stale source geometry");
    std::cout<<"PASS bounded camera history, fresh jobs on return, direction and source guards\n";
}

void throughput() {
    auto s=makeSettings();
    MaterialCamera c{0,0,0};
    c.retain=true;
    c.continuous=true;
    std::vector<Key> input;
    for(int i=0;i<70000;++i) input.push_back({i,0,0,3});
    for(U limit:{512u,1024u,2048u,4096u,8192u,0u}) {
        Atlas atlas(70000);
        c.feedbackFrame=1;
        c.frame=3;
        s.geoBatch=int(limit);
        auto b=atlas.plan(input,s,70000,&c);
        U expected=limit?limit:70000;
        check(b.count==expected && b.count==atlas.admitted,"batch was clipped");
        check(atlas.frontier.latencySum==2*expected,"cold feedback latency");
        atlas.publish();
        c.feedbackFrame++;
        c.frame++;
        b=atlas.plan(input,s,70000,&c);
        check(atlas.frontier.latencySum==3*b.count,"queue age lost");
        atlas.publish();
    }
    for(int mode=0;mode<5;mode++) {
        Atlas atlas(8);
        c.frame=3;
        c.feedbackFrame=1;
        c.retain=true;
        c.continuous=true;
        s.geoBatch=1;
        atlas.plan({input[0],input[1],input[1]},s,8,&c);
        atlas.publish();
        check(atlas.frontier.backlog()==1,"deferred duplicates");
        c.frame+=mode==1?16:1;
        c.feedbackFrame=c.frame-2;
        if(mode==2) c.continuous=false;
        if(mode==3) ++s.source;
        if(mode==4) c.retain=false;
        auto b=atlas.plan({},s,8,&c);
        check(b.count==(mode==0?1u:0u) && !s.pending,"retention expiry/guard");
        atlas.publish();
        check(!mode?atlas.decoded.ready(input[1]):!atlas.decoded.ready(input[1]),"wrong deferred key");
    }
    std::cout<<"PASS 512..8192, unrestricted 70000, latency, jitter retention and expiry\n";
}

void scaling() {
    auto s=makeSettings();
    s.geoBatch=2048;
    size_t empty=0,partial=0;
    for (U mib:{8u,64u,128u,256u,512u,1024u,2048u}) {
        Atlas atlas(mib*1024);
        const auto initial=atlas.metadataBytes();
        check(initial<4096,"capacity-sized metadata at startup");
        if (!empty) empty=initial;
        check(initial==empty && atlas.preview.empty(),"initial memory varies by cap");
        std::vector<Key> input;
        for(int i=0;i<2048;++i) input.push_back({i,0,0,0});
        atlas.plan(input,s,2048);
        atlas.publish();
        if (!partial) partial=atlas.metadataBytes();
        check(partial==atlas.metadataBytes(),"metadata grew with unused slots");
        check(atlas.decoded.slotOf(input[2047])==2047,"slot moved on growth");
        std::cout<<"CAP MiB="<<mib<<" startup="<<initial<<" owners=2048 bytes="<<partial<<"\n";
    }

    Cache cache(131072);
    for(U i=0;i<cache.capacity();++i)
        check(cache.publish(cache.reserve({int(i),0,0,0},1)),"large fill");
    cache.begin();
    for(U i=0;i<8192;++i) check(cache.touch({int(i),0,0,0},2,true),"visible touch");
    cache.pressure(2,64);
    check(cache.pressureVisits<=96,"eviction scanned idle capacity");
    for(int i=0;i<64;++i) check(cache.publish(cache.reserve({-1-i,0,0,0},2)),"victim grant");
    for(int i=0;i<8192;++i) check(cache.slotOf({i,0,0,0})==U(i),"lost protected page");
    std::cout<<"PASS 131072 active, 8192 pinned, 64 evictions, visits="<<cache.pressureVisits
             <<" index and owner bytes="<<cache.metadataBytes()<<"\n";
}

void indexChurn() {
    PageIndex index;
    constexpr U capacity=256;
    const auto bytes=index.init(capacity);
    const U count=index.buckets(),mask=count-1;
    check(count==512 && bytes==16+16*count+4*capacity,"index layout");
    // CPU backing for the GPU table. A separate unpaged map is the oracle.
    struct Entry {U x,y,z,tag;};
    std::vector<Entry> gpu(count);
    std::vector<U> preview(capacity),colors(capacity);
    std::map<Key,U> oracle;
    std::vector<Key> keys,removed;
    std::vector<Job> jobs;
    unsigned submitted=0,probes=0,maxChain=0;
    for(int x=0;keys.size()<160;++x) {
        Key key{x-50000,-43,x%17,x%13-4};
        if ((Hash{}(key)&mask)==count-5) keys.push_back(key);
    }
    for(int x=0;x<512;++x)keys.push_back({x,-123,37,x%13-4});
    auto find=[&](Key k) {
        for(U j=0;j<count;++j) {
            const auto& row=gpu[(Hash{}(k)+j)&mask];
            ++probes;
            if(!row.tag) return ~0u;
            if(row.x==U(k.x) && row.y==U(k.y) && row.z==U(k.z) && (row.tag&15)==U(k.lod+4)) {
                maxChain=std::max(maxChain,j+1);
                return (row.tag>>4)-1;
            }
        }
        throw std::runtime_error("unterminated index chain");
    };
    auto apply=[&](bool reset) {
        index.update(reset,removed,jobs,preview);
        if(reset) {
            oracle.clear();
            std::fill(gpu.begin(),gpu.end(),Entry{});
        }
        for(auto k:removed)oracle.erase(k);
        for(auto j:jobs)oracle[j.key]=j.slot;
        std::set<U> destinations;
        for(auto patch:index.patches) {
            ++submitted;
            check(patch.bucket<count && destinations.insert(patch.bucket).second,"patch write conflict");
            gpu[patch.bucket]={patch.x,patch.y,patch.z,patch.tag};
            if(patch.tag) colors.at((patch.tag>>4)-1)=patch.preview;
        }
        const auto owners=std::count_if(gpu.begin(),gpu.end(),[](auto p){return p.tag!=0;});
        check(size_t(owners)==oracle.size(),"stale table entry");
        for(auto k:keys) {
            const auto slot=find(k);
            const auto it=oracle.find(k);
            check(slot==(it==oracle.end()?~0u:it->second),"patch oracle mismatch");
            if(slot!=~0u)check(colors.at(slot)==preview.at(slot),"preview mismatch");
        }
        removed.clear();
        jobs.clear();
    };
    auto insert=[&](Key k,U slot,U value) {
        preview.at(slot)=value;
        Job j{}; j.key=k; j.slot=slot;
        jobs.push_back(j);
    };
    for(U i=0;i<capacity;++i)insert(keys[i],i,i+7);
    apply(true);
    check(maxChain>=160,"collision setup");
    std::mt19937 rng(123);
    for(U frame=1;frame<=320;++frame) {
        std::shuffle(keys.begin(),keys.end(),rng);
        U slot=0;
        for(auto k:keys) {
            if(!oracle.count(k)) continue;
            removed.push_back(k);
            if(removed.size()==19)break;
        }
        for(auto k:keys) {
            if(oracle.count(k))continue;
            insert(k,oracle.at(removed[slot]),frame*42+slot);
            if(++slot==removed.size())break;
        }
        apply(false);
    }
    auto same=oracle.begin();
    removed.push_back(same->first);
    insert(same->first,same->second,11);
    apply(false);
    apply(false);
    check(index.patches.empty(),"unchanged frame patched");
    apply(true);
    check(oracle.empty(),"reset retained rows");
    std::cout<<"PASS 320 churn frames, longest wrapped chain="<<maxChain
             <<" patches="<<submitted<<" probes="<<probes<<"\n";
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
        indexChurn();
        scaling();
        throughput();
        history();
        signedFootprints();
        refinement();
        bootstrap();
        pressure();
        edits();
    } catch (const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
