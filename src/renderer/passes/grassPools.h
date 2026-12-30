#pragma once
#include "shaders/grassContracts.hlsli"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace renderer::grass {

struct PoolStats {
    uint32_t resident=0, requested=0, generated=0, evicted=0, denied=0, reused=0;
};

// One slot owns all 256 candidates in a spatial chunk at a single LOD.
// Slot numbers are local to each partition. No instance or geometry moves
// during compaction. The draw indirection selects the original lattice lane.
class GrassPools {
    static constexpr uint32_t missing=0xffffffffu;
    static constexpr uint32_t maxChunks=4096;
    struct Owner {
        uint32_t chunk=missing, identity=0, lastVisible=0;
    };
    struct Pool {
        std::vector<Owner> owners;

        void plan(std::vector<Chunk>& chunks,const uint32_t* feedback,
                  uint32_t frame,uint32_t lod,PoolStats& totals) {
            totals={};
            const auto capacity=uint32_t(owners.size());
            const uint32_t dirtyBit=2u<<lod;
            for(auto& c:chunks) c.slot[lod]=missing;
            for(uint32_t s=0;s<capacity;++s) {
                auto& owner=owners[s];
                if(!owner.identity) continue;
                // Keep the allocation, never the vertices or visibility votes.
                // Same-key replacements regenerate all mapped LODs this tick.
                if(owner.chunk<chunks.size()) {
                    const auto& c=chunks[owner.chunk];
                    if(c.pad0==owner.identity) {
                        if(!c.identity) continue; // pending, still evictable under pressure
                        if(c.dirty&1) owner.identity=c.identity;
                    }
                }
                // The toroidal instance cache can reuse a physical index
                // while old GPU feedback for a different coordinate is in flight.
                if(owner.chunk>=chunks.size() || chunks[owner.chunk].identity!=owner.identity) {
                    owner={};
                    ++totals.evicted;
                    continue;
                }
                chunks[owner.chunk].slot[lod]=s;
            }

            struct Request { uint32_t chunk,score; };
            std::array<Request,maxChunks> demand;
            // Votes are bounded by 256 candidates plus two warm bonus points.
            // A census yields the admission threshold in linear time.
            std::array<uint32_t,259> scores{};
            if(feedback) {
                for(uint32_t i=0;i<chunks.size();++i) {
                    const auto& c=chunks[i];
                    // LOD 0 also carries the volume empty-cube flag in bit 31.
                    const uint32_t count=feedback[4*i+1+lod]&0x7fffffffu;
                    if(!c.identity || feedback[4*i]!=c.identity || !count) continue;
                    // Retain a warm mapping across small fluctuations in coverage.
                    const uint32_t score=std::min(count,256u)+(c.slot[lod]!=missing ? 2u : 0u);
                    ++scores[score];
                    demand[totals.requested++]={i,score};
                }
            }
            uint32_t threshold=0, remaining=capacity;
            if(totals.requested>capacity) {
                totals.denied=totals.requested-capacity;
                threshold=uint32_t(scores.size()-1);
                while(scores[threshold]<remaining) remaining-=scores[threshold--];
            }

            // Input order breaks score ties by lower physical chunk index.
            // Compact cold winners in place and pin all admitted warm owners.
            std::array<bool,maxChunks> pinned{};
            uint32_t cold=0;
            for(uint32_t r=0;r<totals.requested;++r) {
                const auto vote=demand[r];
                if(vote.score<threshold) continue;
                if(vote.score==threshold) {
                    if(!remaining) continue;
                    --remaining;
                }
                const auto s=chunks[vote.chunk].slot[lod];
                if(s==missing) demand[cold++]=vote;
                else {
                    pinned[s]=true;
                    owners[s].lastVisible=frame;
                }
            }

            // Rank victims once, in O(capacity log capacity) worst case.
            // Free slots precede older owners. Equal ages evict lower slots.
            std::array<uint32_t,maxChunks> victims;
            uint32_t count=0;
            if(cold) {
                for(uint32_t s=0;s<capacity && count<cold;++s)
                    if(!owners[s].identity) victims[count++]=s;
                if(count<cold) {
                    const auto first=count;
                    for(uint32_t s=0;s<capacity;++s)
                        if(owners[s].identity && !pinned[s]) victims[count++]=s;
                    // Every cold winner has one unpinned slot by construction.
                    std::partial_sort(victims.begin()+first,victims.begin()+cold,victims.begin()+count,
                        [&](uint32_t a,uint32_t b) {
                            const auto ageA=frame-owners[a].lastVisible;
                            const auto ageB=frame-owners[b].lastVisible;
                            return ageA!=ageB ? ageA>ageB : a<b;
                        });
                }
            }
            for(uint32_t r=0;r<cold;++r) {
                const auto i=demand[r].chunk;
                auto& c=chunks[i];
                const auto victim=victims[r];
                auto& owner=owners[victim];
                if(owner.identity) {
                    chunks[owner.chunk].slot[lod]=missing;
                    ++totals.evicted;
                }
                owner={i,c.identity,frame};
                c.slot[lod]=victim;
                c.dirty|=dirtyBit;
            }
            // An edit keeps the address but refreshes every cached copy, even
            // invisible copies that could return before new feedback arrives.
            for(auto& c:chunks) {
                if(c.slot[lod]==missing) {
                    c.dirty&=~dirtyBit;
                    continue;
                }
                ++totals.resident;
                if(c.dirty&1u) c.dirty|=dirtyBit;
                if(c.dirty&dirtyBit) ++totals.generated;
                else ++totals.reused;
            }
        }
    };
    std::array<Pool,3> pools_;
    std::array<PoolStats,3> stats_{};
public:
    GrassPools() { configure({Slots[0],Slots[1],Slots[2]}); }

    // Initialize with the exact GPU partition capacities before the first
    // plan. Reconfiguration discards all addresses from the previous layout.
    void configure(const std::array<uint32_t,3>& capacities) {
        for(auto capacity:capacities)
            if(!capacity || capacity>maxChunks)
                throw std::invalid_argument("Grass geometry requires 1 to 4096 slots per LOD");
        for(uint32_t lod=0;lod<3;++lod)
            pools_[lod].owners.assign(capacities[lod],Owner{});
        stats_={};
    }
    void plan(std::vector<Chunk>& chunks,const uint32_t* feedback,uint32_t frame) {
        if(chunks.size()>maxChunks)
            throw std::invalid_argument("Grass geometry supports at most 4096 instance chunks");
        for(uint32_t lod=0;lod<3;++lod)
            pools_[lod].plan(chunks,feedback,frame,lod,stats_[lod]);
    }
    const std::array<PoolStats,3>& stats() const noexcept { return stats_; }
};

}
