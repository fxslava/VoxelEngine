// cl /O2 /EHsc /std:c++17 /DVOXEL_DX12_ONLY /Isrc tests/priority_residency.cpp
#include "material/atlas.h"
#include <iostream>
#include <random>
#include <set>
#include <chrono>

namespace {
using namespace wave6;
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
Settings settingsFor(U grant,int refinement=0) {
    Settings s;
    s.geology=true;
    s.geoBatch=int(grant);
    s.refinement=refinement;
    s.step=1.f/float(1<<refinement);
    s.ox=s.oy=s.oz=0;
    return s;
}
MaterialCamera view(U mode) {
    MaterialCamera c{0,0,0};
    c.scheduler=mode; c.continuous=c.retain=true;
    c.frame=3; c.feedbackFrame=1;
    return c;
}
std::vector<Key> step(Atlas& a,Settings& s,MaterialCamera& c,const std::vector<Key>& input) {
    const auto batch=a.plan(input,s,U(s.geoBatch),&c);
    check(batch.count<=U(s.geoBatch) && a.admitted==batch.count,"budget or admission");
    check(s.requested==s.generated+s.pending+s.hits,"trace accounting");
    std::set<Key> selected;
    std::set<U> slots;
    std::vector<Key> result;
    for(const auto& j:a.jobs) {
        check(slots.insert(j.slot).second && j.slot<a.decoded.capacity(),"aliased batch");
        check(!a.decoded.ready(j.key),"visible before publication");
        if(c.scheduler && j.key.lod<rootLod(s)) coverTaps(j.key,j.key.lod+1,[&](Key p){
            check(a.decoded.ready(p) || selected.count(p),"incomplete prefix");
        });
        check(selected.insert(j.key).second,"duplicate generation");
        result.push_back(j.key);
    }
    a.publish();
    if(c.scheduler) a.decoded.resident([&](Key k,U){
        if(k.lod<rootLod(s)) coverTaps(k,k.lod+1,[&](Key p){
            check(a.decoded.ready(p),"evicted dependency of resident");
        });
    });
    a.frontier.measureChains(input,s,a.decoded,a.jobs);
    ++c.frame; ++c.feedbackFrame;
    return result;
}
void signedAndShared(U mode) {
    auto s=settingsFor(1,5);
    auto c=view(mode);
    Atlas a(256);
    std::vector<Key> keys{{-1,-1,-1,-4},{0,0,0,-4},{-1,-1,-1,-4}};
    U completions=0;
    for(int f=0;f<120;++f) {
        step(a,s,c,keys);
        completions+=a.frontier.completeChains;
    }
    check(a.frontier.readyChains==2 && completions==2,"chain count");
    check(!s.pending && !s.generated && s.active==98,"shared corner ancestors"); // 12*8 + 2
    s.dirty={{1,1,1,1,1,1}};
    check(a.invalidate(s)>0,"no withdrawal");
    step(a,s,c,keys);
    for(int f=0;f<110;++f) step(a,s,c,keys);
    check(a.frontier.readyChains==2,"repair after invalidation");
}
void stable(U mode) {
    std::vector<Key> keys;
    for(int i=-20;i<20;++i) keys.push_back({i,0,-2,-1});
    auto aView=view(mode),bView=aView;
    auto s=settingsFor(12),t=s;
    Atlas a(36),b(36);
    std::mt19937 rng(1701);
    U evictions=0;
    for(int i=0;i<32;++i) {
        if(i==16) {
            for(auto& k:keys) k.x+=400;
            aView.continuous=bView.continuous=false;
        }
        auto before=step(a,s,aView,keys);
        std::shuffle(keys.begin(),keys.end(),rng);
        check(before==step(b,t,bView,keys),"GPU input order changed schedule");
        aView.continuous=bView.continuous=true;
        check(a.frontier.unfunded>0 && s.active<=36,"unfunded accounting");
        evictions+=a.decoded.evictions;
    }
    check(evictions>0,"pressure path untested");
}
void orderAndAge(U mode) {
    auto s=settingsFor(16);
    auto c=view(mode);
    Atlas a(256);
    Key closeKey{0,0,0,-4},distantKey{1000,0,0,-4};
    auto jobs=step(a,s,c,{distantKey,closeKey});
    check(a.decoded.ready(closeKey),"near pyramid did not finish in one batch");
    check(jobs.front().lod==3 && jobs.back().lod<3,"mixed LOD batch");
    auto small=settingsFor(1);
    auto v=view(mode);
    Atlas q(64);
    Key farRoot{300,0,0,3};
    for(int i=0;i<=16;++i) step(q,small,v,{{i,0,0,3},farRoot});
    check(q.decoded.ready(farRoot),"persistent request starvation");
    Atlas overcommitted(2);
    v=view(mode);
    for(int i=0;i<=16;++i) step(overcommitted,small,v,{{0,0,0,3},{1,0,0,3},farRoot});
    check(overcommitted.decoded.ready(farRoot),"existing roots starved an older root");
}
void largeBatch(U mode) {
    auto s=settingsFor(65536);
    auto c=view(mode);
    Atlas a(180000);
    std::vector<Key> keys;
    for(int i=0;i<180000;++i) keys.push_back({i%450,i/450,0,3});
    auto b=a.plan(keys,s,65536,&c);
    check(b.count==65536,"64K clipped");
    a.publish();
    a.frontier.measureChains(keys,s,a.decoded,a.jobs);
    check(a.frontier.completeChains==65536,"64K counter truncated");
    keys.clear();
    for(int i=0;i<180000;++i) keys.push_back({i%450,i/450,0,-2});
    Atlas active(419328);
    s=settingsFor(4096,5);
    c=view(mode);
    for(int i=0;i<3;i++) {
        auto start=std::chrono::steady_clock::now();
        auto generated=active.plan(keys,s,4096,&c);
        auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        check(generated.count==4096,"unexpected underfill");
        active.publish();
        ++c.frame; ++c.feedbackFrame;
        std::cout<<"policy "<<mode<<" plan ms "<<elapsed<<" requests "<<s.requested<<"\n";
    }
}
}
int main() try {
    for(unsigned m:{1u,2u}) {
        signedAndShared(m); stable(m); orderAndAge(m); largeBatch(m);
    }
    auto s=settingsFor(3);
    auto c=view(0);
    wave6::Atlas control(12);
    step(control,s,c,{{0,0,0,-4}});
    check(s.generated==2 && !control.frontier.readyChains,"control modified");
    std::cout<<"PASS priority residency\n";
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 1; }
