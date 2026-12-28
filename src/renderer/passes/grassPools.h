#pragma once
#include "shaders/grassContracts.hlsli"
#include <algorithm>
#include <array>

namespace renderer::grass {

struct PoolStats {
    uint32_t resident=0, requested=0, generated=0, evicted=0, denied=0, reused=0;
};

// One slot owns all 256 candidates in a spatial chunk at a single LOD.
// Slot numbers are local to each partition. No instance or geometry moves
// during compaction. The draw indirection selects the original lattice lane.
class GrassPools {
    static constexpr uint32_t missing=0xffffffffu;
    struct Owner {
        uint32_t chunk=missing, identity=0, lastVisible=0;
    };
    template<uint32_t Capacity>
    struct Pool {
        std::array<Owner,Capacity> owners{};

        void plan(std::vector<Chunk>& chunks,const uint32_t* feedback,
                  uint32_t frame,uint32_t lod,PoolStats& totals) {
            totals={};
            const uint32_t dirtyBit=2u<<lod;
            for(auto& c:chunks) c.slot[lod]=missing;
            for(uint32_t s=0;s<Capacity;++s) {
                auto& owner=owners[s];
                if(!owner.identity) continue;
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
            std::array<Request,1024> demand;
            if(feedback) {
                for(uint32_t i=0;i<chunks.size() && i<demand.size();++i) {
                    const auto& c=chunks[i];
                    const uint32_t count=feedback[4*i+1+lod];
                    if(!c.identity || feedback[4*i]!=c.identity || !count) continue;
                    // Retain a warm mapping across small fluctuations in coverage.
                    demand[totals.requested++]={i,std::min(count,256u)+(c.slot[lod]!=missing ? 2u : 0u)};
                }
            }
            if(totals.requested>Capacity) {
                std::nth_element(demand.begin(),demand.begin()+Capacity,demand.begin()+totals.requested,
                    [](Request a,Request b) { return a.score!=b.score ? a.score>b.score : a.chunk<b.chunk; });
                totals.denied=totals.requested-Capacity;
            }
            const auto admitted=totals.requested-totals.denied;
            // Pin all winners before replacing any slot. Repeated votes cannot
            // evict another winner or cause a second write to the same address.
            std::array<bool,Capacity> pinned{};
            for(uint32_t r=0;r<admitted;++r) {
                const auto s=chunks[demand[r].chunk].slot[lod];
                if(s!=missing) {
                    pinned[s]=true;
                    owners[s].lastVisible=frame;
                }
            }
            for(uint32_t r=0;r<admitted;++r) {
                const auto i=demand[r].chunk;
                auto& c=chunks[i];
                if(c.slot[lod]!=missing) continue;
                uint32_t victim=missing;
                for(uint32_t s=0;s<Capacity;++s) {
                    if(pinned[s]) continue;
                    if(!owners[s].identity) { victim=s; break; }
                    if(victim==missing || frame-owners[s].lastVisible>frame-owners[victim].lastVisible)
                        victim=s;
                }
                auto& owner=owners[victim];
                if(owner.identity) {
                    chunks[owner.chunk].slot[lod]=missing;
                    ++totals.evicted;
                }
                owner={i,c.identity,frame};
                pinned[victim]=true;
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
    Pool<Slots[0]> near_;
    Pool<Slots[1]> middle_;
    Pool<Slots[2]> far_;
    std::array<PoolStats,3> stats_{};
public:
    void plan(std::vector<Chunk>& chunks,const uint32_t* feedback,uint32_t frame) {
        near_.plan(chunks,feedback,frame,0,stats_[0]);
        middle_.plan(chunks,feedback,frame,1,stats_[1]);
        far_.plan(chunks,feedback,frame,2,stats_[2]);
    }
    const std::array<PoolStats,3>& stats() const noexcept { return stats_; }
};

}
