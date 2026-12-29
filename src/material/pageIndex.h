#pragma once
#include "material/frontier.h"
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace wave6 {
// One hash row per signed chunk and LOD, or per owner in flat mode.
// The dense pool is independent of the atlas. If all translations are
// occupied, a new chunk uses a chain indexed by physical slot. Its length
// cannot exceed the number of cells in one chunk. No parent is required.
class PageIndex {
    struct Owner {
        Key key;
        U location; // flat slot, aligned dense byte address, or tagged spill head
        U live=0;
    };
    struct Link { U cell,next; }; // next physical slot + 1, zero ends the chain
    std::unordered_map<U,Owner> rows;
    std::unordered_map<U,Link> links;
    std::vector<U> dirty,freeChunks;
    // Last writer per fine address. A removal and a replacement in the same
    // submission must never race in the GPU scatter dispatch.
    std::unordered_map<U,U> changed;
    U mask=0,shift=0,limit=0,allocated=0,overflow=0,slots=0,cellBytes=0;
    static constexpr U spill=0x80000000u;
    U directoryEnd() const { return 16+16*buckets(); }
    U denseStart() const { return (directoryEnd()+spillBytes()+15)&~15u; }
    U linkAddress(U slot) const { return directoryEnd()+8*slot; }
    Key chunk(Key k) const { return {k.x>>shift,k.y>>shift,k.z>>shift,k.lod}; }
    U cell(Key k) const {
        const U m=(1u<<shift)-1;
        return (U(k.x)&m) | ((U(k.y)&m)<<shift) | ((U(k.z)&m)<<(2*shift));
    }
    U locate(Key key) const {
        U b=Hash{}(key)&mask;
        for(;;b=(b+1)&mask) {
            auto it=rows.find(b);
            if(it==rows.end() || it->second.key==key) return b;
        }
    }
    // Backward shifts preserve lookup termination under arbitrary churn.
    void eraseRow(U hole) {
        rows.erase(hole);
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
    U newChunk() {
        U base;
        if(!freeChunks.empty()) {
            base=freeChunks.back();
            freeChunks.pop_back();
        } else if(allocated<limit) base=denseStart()+cellBytes*allocated++;
        else {
            ++overflow;
            return spill;
        }
        // The entire fine array is cleared before a recycled address
        // becomes reachable, including after a directory revision reset.
        clears.push_back(base);
        return base;
    }
    void insert(const Job& j) {
        if(j.slot>=slots || U(j.key.lod+4)>15) throw std::out_of_range("Material page address");
        const auto key=chunk(j.key);
        const U b=locate(key);
        if(!shift) {
            rows[b]={key,j.slot};
            dirty.push_back(b);
            return;
        }
        auto [it,added]=rows.try_emplace(b,Owner{key,0});
        auto& row=it->second;
        if(added) {
            row.location=newChunk();
            dirty.push_back(b);
        }
        const U local=cell(j.key);
        ++row.live;
        if(row.location&spill) {
            const U next=(row.location&~spill)>>4;
            links[j.slot]={local,next};
            row.location=spill|((j.slot+1)<<4);
            dirty.push_back(b);
            changed[linkAddress(j.slot)|1u]=j.slot+1;
        } else changed[row.location+4*local]=j.slot+1;
    }
    void remove(Key k) {
        U b=locate(chunk(k));
        auto it=rows.find(b);
        if(it==rows.end()) return;
        if(!shift) { eraseRow(b); return; }
        auto& row=it->second;
        const U local=cell(k);
        if(row.location&spill) {
            U prev=0,cur=(row.location&~spill)>>4;
            while(cur && links.at(cur-1).cell!=local) {
                prev=cur;
                cur=links.at(cur-1).next;
            }
            if(!cur) return;
            const U next=links.at(cur-1).next;
            if(prev) {
                links.at(prev-1).next=next;
                changed[linkAddress(prev-1)|1u]=prev;
            } else {
                row.location=spill|(next<<4);
                dirty.push_back(b);
            }
            links.erase(cur-1);
            changed.erase(linkAddress(cur-1)|1u);
        } else changed[row.location+4*local]=0;
        if(!--row.live) {
            if(row.location&spill) --overflow;
            else freeChunks.push_back(row.location);
            eraseRow(b);
        }
    }

public:
    // Flat patch ABI remains unchanged. Hierarchical patches have bit 31
    // set and the destination byte address in bits 2..30. The low two bits
    // select a dense cell (0), spill link (1), or directory entry (2).
    struct Patch { U bucket,x,y,z,tag,preview; };
    static_assert(sizeof(Patch)==24);
    std::vector<Patch> patches;
    std::vector<U> clears;
    U init(U capacity,U edge=0,U budgetMiB=64) {
        if(!capacity || capacity>(1u<<21) || (edge && edge!=4 && edge!=8 && edge!=16))
            throw std::invalid_argument("Invalid material index size");
        *this=PageIndex{};
        slots=capacity;
        U count=1;
        while(count<2*capacity) count*=2;
        mask=count-1;
        if(edge) {
            shift=edge==4?2:edge==8?3:4;
            cellBytes=4*edge*edge*edge;
            const uint64_t budget=uint64_t(budgetMiB)<<20;
            limit=U(std::min<uint64_t>(capacity,budget/cellBytes));
            if(uint64_t(denseStart())+uint64_t(limit)*cellBytes+4*slots>=spill)
                throw std::invalid_argument("Chunk pool exceeds 31-bit table addressing");
        }
        return previewOffset()+4*slots;
    }
    U buckets() const { return mask+1; }
    U chunkShift() const { return shift; }
    U chunkCapacity() const { return limit; }
    U chunkCount() const { return allocated-U(freeChunks.size()); }
    U chunkBytes() const { return limit*cellBytes; }
    U spillChunks() const { return overflow; }
    U spillPages() const { return U(links.size()); }
    U spillBytes() const { return shift?8*slots:0; }
    U previewOffset() const { return denseStart()+chunkBytes(); }
    size_t metadataBytes() const {
        auto bytes=[](const auto& map) {
            using Pair=typename std::decay_t<decltype(map)>::value_type;
            return map.bucket_count()*sizeof(void*)+map.size()*(sizeof(Pair)+2*sizeof(void*));
        };
        return bytes(rows)+bytes(links)+bytes(changed)+patches.capacity()*sizeof(Patch)
             +(dirty.capacity()+clears.capacity()+freeChunks.capacity())*sizeof(U);
    }
    // The atlas supplies one withdrawal per previously published key.
    // All removals precede inserts, including same-key refreshes.
    void update(bool clear,const std::vector<Key>& removed,const std::vector<Job>& jobs,
                const std::vector<U>& preview) {
        dirty.clear();
        patches.clear();
        clears.clear();
        changed.clear();
        if(clear) {
            rows.clear();
            links.clear();
            freeChunks.clear();
            allocated=overflow=0;
        } else for(auto key:removed) remove(key);
        for(const auto& j:jobs) insert(j);
        std::sort(dirty.begin(),dirty.end());
        dirty.erase(std::unique(dirty.begin(),dirty.end()),dirty.end());
        for(U b:dirty) {
            const U dst=shift?(spill|(16+b*16)|2u):b;
            auto it=rows.find(b);
            if(it==rows.end()) { patches.push_back({dst}); continue; }
            const auto& row=it->second;
            auto key=row.key;
            U tag=(shift?row.location:((row.location+1)<<4))|U(key.lod+4);
            patches.push_back({dst,U(key.x),U(key.y),U(key.z),tag,shift?0u:preview.at(row.location)});
        }
        for(const auto& [addr,owner]:changed) {
            const Link link=(addr&1)?links.at(owner-1):Link{};
            patches.push_back({spill|addr,link.cell,link.next,0,owner,owner?preview.at(owner-1):0u});
        }
    }
};
}
