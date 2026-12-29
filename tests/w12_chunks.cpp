// CPU readback oracle for the shader address and patch ABI.
// cl /EHsc /std:c++20 /O2 /Isrc tests/w12_chunks.cpp
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include "material/pageIndex.h"

namespace {
using namespace wave6;
void check(bool value,const char* why) {
    if(!value) throw std::runtime_error(why);
}
struct Oracle {
    PageIndex index;
    std::vector<U> words,preview;
    std::map<Key,U> owners;
    std::set<Key> history;
    std::vector<Key> removed;
    std::vector<Job> jobs;
    U edge,peakSpills=0,maxChain=0,probes=0,cleared=0,patches=0;
    explicit Oracle(U cap,U size,U mib):preview(cap),edge(size) {
        const auto bytes=index.init(cap,edge,mib);
        words.resize(bytes/4,0xabcd1234u);
        check(bytes==16+16*index.buckets()+index.spillBytes()+index.chunkBytes()+4*cap,
              "index allocation");
    }
    void insert(Key k,U slot,U value) {
        Job j{};j.key=k;j.slot=slot;
        preview.at(slot)=value;
        jobs.push_back(j);
        history.insert(k);
    }
    U find(Key k) {
        const int n=int(edge);
        Key coarse{divFloor(k.x,n),divFloor(k.y,n),divFloor(k.z,n),k.lod};
        U local=U(k.x-coarse.x*n)+edge*(U(k.y-coarse.y*n)+edge*U(k.z-coarse.z*n));
        const U mask=words[0];
        U tag=0;
        for(U j=0;j<=mask;++j) {
            U b=4+4*((Hash{}(coarse)+j)&mask);
            tag=words.at(b+3);
            ++probes;
            if(!tag) return ~0u;
            if(words[b]==U(coarse.x) && words[b+1]==U(coarse.y) &&
               words[b+2]==U(coarse.z) && (tag&15)==U(k.lod+4)) break;
            check(j!=mask,"directory exhausted");
        }
        if(!(tag&0x80000000u)) return words.at((tag&~15u)/4+local)-1;
        U slot=(tag&0x7fffffffu)>>4;
        for(U step=1;slot;++step) {
            check(step<=edge*edge*edge,"spill cycle");
            maxChain=std::max(maxChain,step);
            const U pos=words[3]/4+2*(slot-1);
            if(words.at(pos)==local) return slot-1;
            slot=words.at(pos+1);
        }
        return ~0u;
    }
    void apply(bool reset=false) {
        index.update(reset,removed,jobs,preview);
        if(reset) {
            owners.clear();
            words[0]=index.buckets()-1;
            words[1]=index.previewOffset();
            words[2]=index.chunkShift();
            words[3]=16+16*index.buckets();
            std::fill(words.begin()+4,words.begin()+words[3]/4,0u);
        }
        for(auto k:removed) owners.erase(k);
        for(auto j:jobs) check(owners.emplace(j.key,j.slot).second,"fixture duplicate");
        removed.clear();
        jobs.clear();
        std::set<U> buffers;
        for(U base:index.clears) {
            check(buffers.insert(base).second,"duplicate clear");
            check(base>=words[3]+index.spillBytes() && base+4*edge*edge*edge<=words[1],
                  "clear out of bounds");
            std::fill_n(words.begin()+base/4,edge*edge*edge,0u);
            ++cleared;
        }
        std::set<U> touched;
        auto put=[&](U i,U x) {
            check(touched.insert(i).second,"GPU patch race");
            words.at(i)=x;
        };
        for(auto p:index.patches) {
            ++patches;
            check(p.bucket>>31,"expected hierarchical address");
            const U kind=p.bucket&3;
            const U i=(p.bucket&0x7ffffffcu)/4;
            if(kind==2) {
                put(i,p.x);put(i+1,p.y);put(i+2,p.z);put(i+3,p.tag);
            } else {
                if(kind==1) {put(i,p.x);put(i+1,p.y);}
                else put(i,p.tag);
                if(p.tag) put(words[1]/4+p.tag-1,p.preview);
            }
        }
        peakSpills=std::max(peakSpills,index.spillPages());
        U rowCount=0;
        for(U i=7;i<words[3]/4;i+=4) rowCount+=words[i]!=0;
        check(rowCount==index.chunkCount()+index.spillChunks(),"stale directory entry");
        check(index.chunkCount()<=index.chunkCapacity(),"over budget");
        for(auto k:history) {
            U slot=find(k);
            auto it=owners.find(k);
            check(slot==(it==owners.end()?~0u:it->second),"resident alias or missing owner");
            if(slot!=~0u) check(words.at(words[1]/4+slot)==preview.at(slot),"wrong slot preview");
        }
    }
};

void churn(U edge,U mib) {
    constexpr U count=256;
    Oracle t(count,edge,mib);
    std::vector<Key> keys;
    for(int i=0;i<512;++i) {
        int p=i/2-128;
        int n=int(edge);
        keys.push_back({p*n+i%2,(p%5)*n-1,-1-(p%9)*n,p%13<0?p%13+9:p%13-4});
    }
    for(U i=0;i<count;++i)t.insert(keys[i],i,100+i);
    t.apply(true);
    std::mt19937 rng(54321);
    for(U tick=1;tick<=320;++tick) {
        std::shuffle(keys.begin(),keys.end(),rng);
        std::vector<U> slots;
        for(auto k:keys) {
            if(!t.owners.count(k)) continue;
            t.removed.push_back(k);
            slots.push_back(t.owners.at(k));
            if(slots.size()==29) break;
        }
        for(auto k:keys) {
            if(t.owners.count(k)) continue;
            t.insert(k,slots.back(),tick*1000+slots.back());
            slots.pop_back();
            if(slots.empty()) break;
        }
        t.apply();
    }
    auto [key,slot]=*t.owners.begin();
    t.removed.push_back(key);
    t.insert(key,slot,114);
    t.apply();
    t.apply();
    check(t.index.clears.empty() && t.index.patches.empty(),"unchanged frame traffic");
    t.insert({-1,-1,-1,8},3,77);
    t.apply(true);
    t.apply(true);
    check(!t.index.chunkCount() && !t.index.spillChunks() && !t.index.spillPages(),
          "stale revision owners");
    std::cout<<"PASS edge="<<edge<<" MiB="<<mib<<" frames=320 peak spill="<<t.peakSpills
             <<" clears="<<t.cleared<<" patches="<<t.patches<<" probes="<<t.probes<<"\n";
}

void fullChain() {
    Oracle t(4096,16,0);
    for(U i=0;i<4096;++i)t.insert({int(i%16)-16,int((i/16)%16)-16,int(i/256)-16,8},i,i+7);
    t.apply(true);
    check(t.maxChain==4096 && t.index.spillChunks()==1,"full-chain depth");
    for(auto [k,slot]:t.owners) if(slot%3==0)t.removed.push_back(k);
    t.apply();
    for(auto [k,slot]:t.owners)t.removed.push_back(k);
    t.apply();
    check(!t.index.spillPages(),"chain retained");
    std::cout<<"PASS negative full spill chain="<<t.maxChain<<" links, LOD code 12\n";
}
}
int main() {
    try {
        for(U edge:{4u,8u,16u}) {
            churn(edge,1);
            churn(edge,0);
        }
        fullChain();
    } catch(const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
