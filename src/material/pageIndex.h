#pragma once
#include "material/frontier.h"
#include <algorithm>
#include <unordered_map>
#include <vector>

namespace wave6 {
// Sparse host mirror. Publish only changed buckets, including those moved
// by backward-shift deletion. No tombstones accumulate under cache churn.
class PageIndex {
    struct Owner { Key key; U slot; };
    std::unordered_map<U,Owner> rows;
    std::vector<U> dirty;
    U mask=0;
    U locate(Key key) const {
        U b=Hash{}(key)&mask;
        for(;;b=(b+1)&mask) {
            auto it=rows.find(b);
            if(it==rows.end() || it->second.key==key) return b;
        }
    }
public:
    struct Patch { U bucket,x,y,z,tag,preview; };
    static_assert(sizeof(Patch)==24);
    std::vector<Patch> patches;
    U init(U capacity) {
        U count=1;
        while(count<2*capacity) count*=2;
        mask=count-1;
        return 16+count*16+capacity*4;
    }
    U buckets() const { return mask+1; }
    size_t metadataBytes() const {
        return rows.bucket_count()*sizeof(void*)+rows.size()*(sizeof(Owner)+sizeof(U)+2*sizeof(void*))
            +dirty.capacity()*sizeof(U)+patches.capacity()*sizeof(Patch);
    }
    void erase(Key key) {
        U hole=locate(key);
        if(!rows.erase(hole)) return;
        dirty.push_back(hole);
        for(U i=(hole+1)&mask;;i=(i+1)&mask) {
            auto it=rows.find(i);
            if(it==rows.end()) break;
            auto home=Hash{}(it->second.key)&mask;
            if(((hole-home)&mask)>=((i-home)&mask)) continue;
            auto row=it->second;
            rows.erase(it);
            rows.emplace(hole,row);
            hole=i;
            dirty.push_back(hole);
        }
    }
    void update(bool clear,const std::vector<Key>& removed,const std::vector<Job>& jobs,
                const std::vector<U>& preview) {
        dirty.clear();
        patches.clear();
        if(clear) rows.clear();
        else for(auto key:removed) erase(key);
        for(const auto& j:jobs) {
            U b=locate(j.key);
            rows[b]={j.key,j.slot};
            dirty.push_back(b);
        }
        std::sort(dirty.begin(),dirty.end());
        dirty.erase(std::unique(dirty.begin(),dirty.end()),dirty.end());
        for(U b:dirty) {
            auto it=rows.find(b);
            if(it==rows.end()) { patches.push_back({b}); continue; }
            auto [key,slot]=it->second;
            patches.push_back({b,U(key.x),U(key.y),U(key.z),((slot+1)<<4)|U(key.lod+4),preview[slot]});
        }
    }
};
}
