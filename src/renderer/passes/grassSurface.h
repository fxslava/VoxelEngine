#pragma once
#include "renderer/passes/renderContext.h"
#include "core/graphicsOptions.h"
#include "compute/svo/csgCompiler.h"
#include "dxcompute/density.h"
#include "compute/svo/terrainStore.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace renderer::grass {
// L0 world page, never a draw page. A slot is only an address in this
// dispatch. Revision identifies the published contents for cache invalidation.
struct SurfacePage {
    int x,y,z;
    unsigned slot,revision;
};

class SurfaceDensity {
    using Key=std::array<int,3>;
    using Provider=compute::svo::VoxelDataProvider;
    using Bounds=compute::svo::WorldBounds;
    struct Entry {
        SurfacePage page;
        uint64_t input;
    };
    struct Candidate {
        Key key;
        float distance2;
    };
    dxcompute::Density source;
    std::weak_ptr<Provider> provider;
    Microsoft::WRL::ComPtr<ID3D12Resource> pool;
    std::map<Key,Entry> live;
    // A pending edit has no readable page slot. Cache consumers may keep
    // unaffected roots but must not project another candidate until ready.
    std::map<Key,SurfacePage> pending;
    std::vector<unsigned> freeSlots;
    std::vector<Candidate> wanted;
    std::vector<dxcompute::Page> jobs;
    uint64_t generation=0,legacyGeneration=0;
    unsigned publication=0;
    DirectX::XMFLOAT3 lastEye{};
    float lastRange=-1;
    bool initialized=false,bound=false;

    void allocate(ID3D12Device* device) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type=D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask=heap.VisibleNodeMask=1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width=capacity*bytesPerPage;
        desc.Height=desc.DepthOrArraySize=desc.MipLevels=desc.SampleDesc.Count=1;
        desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if(FAILED(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&desc,
                   D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&pool))))
            throw std::runtime_error("Cannot allocate vegetation density cache");
        pool->SetName(L"Vegetation L0 density and positive halos");
    }

    static dxcompute::Page request(Key k,unsigned slot=0) {
        return {k[0],k[1],k[2],0,slot,0};
    }
    static bool same(DirectX::XMFLOAT3 a,DirectX::XMFLOAT3 b) {
        return a.x==b.x && a.y==b.y && a.z==b.z;
    }
    // Use the same conservative broad phase as native Vista, independently
    // of the submitted draw partition, section visibility or page ID history.
    void discover(DirectX::XMFLOAT3 eye,float range) {
        const auto& grid=source.config();
        lastEye=eye;
        lastRange=range;
        wanted.clear();
        const float margin=.25f*pagePitch;
        const float radius=std::min(range+margin,scanRadius*pagePitch);
        rangeLimited=radius<range+margin;
        const auto bounds=[&](float p,float origin,unsigned size) {
            auto index=[&](float value) {
                return int(std::clamp(std::floor((value-origin)/pagePitch),-1.f,float(size)));
            };
            return std::pair<int,int>{std::max(0,index(p-radius)),std::min(int(size)-1,index(p+radius))};
        };
        auto [x0,x1]=bounds(eye.x,worldMin.x,grid.gridX);
        auto [y0,y1]=bounds(eye.y,worldMin.y,grid.gridY);
        auto [z0,z1]=bounds(eye.z,worldMin.z,grid.gridZ);
        auto square=[](float x){ return x*x; };
        auto axis=[&](float p,float origin,int cell) {
            return square(std::max(0.f,std::abs((p-origin)-(cell+.5f)*pagePitch)-.5f*pagePitch));
        };
        for(int y=y0;y<=y1;++y) for(int z=z0;z<=z1;++z) for(int x=x0;x<=x1;++x) {
            float distance2=axis(eye.x,worldMin.x,x)+axis(eye.y,worldMin.y,y)+axis(eye.z,worldMin.z,z);
            if(distance2>radius*radius) continue;
            ++tested;
            Key key{x,y,z};
            if(source.occupied(request(key))) wanted.push_back({key,distance2});
        }
        auto nearer=[](const Candidate& a,const Candidate& b) {
            return a.distance2==b.distance2 ? a.key<b.key : a.distance2<b.distance2;
        };
        candidates=unsigned(wanted.size());
        if(wanted.size()>capacity) {
            std::nth_element(wanted.begin(),wanted.begin()+capacity,wanted.end(),nearer);
            wanted.resize(capacity);
        }
        std::sort(wanted.begin(),wanted.end(),nearer);
    }

    void reconcile(bool reset,bool edited,const Bounds& dirty,const std::vector<Bounds>& regions) {
        using namespace compute::svo;
        // Remove invalid publications before any nonblocking I/O. Until every
        // contributing owner is ready, no consumer can see the old surface.
        std::map<Key,Entry> keep;
        std::vector<bool> used(capacity);
        std::map<Key,SurfacePage> waiting;
        if(!reset) for(const auto& candidate:wanted) {
            auto k=candidate.key;
            auto it=live.find(k);
            if(it==live.end()) {
                auto old=pending.find(k);
                if(old!=pending.end() && (localChange || (!edited && dirty.isEmpty())))
                    waiting.emplace(k,old->second);
                continue;
            }
            auto withdraw=[&] {
                if(!localChange) return;
                if(++publication==0) ++publication;
                waiting.emplace(k,SurfacePage{k[0],k[1],k[2],~0u,publication});
            };
            auto entry=it->second;
            if(edited) {
                const auto input=source.revision(request(k));
                if(input!=entry.input) {
                    // The owner stamp also changes for untouched neighbors.
                    // Advance their dependency only while this snapshot is current.
                    if(touches(k)) { withdraw(); continue; }
                    const auto owner=provider.lock();
                    if(!owner || owner->contentGeneration()!=generation) continue;
                    entry.input=input;
                }
            }
            if(!dirty.isEmpty()) {
                const auto query=csgCoarseQueryBounds(source.config(),k[0],k[1],k[2],0);
                if(boundsOverlap(query,dirty) && (regions.empty() ||
                   std::any_of(regions.begin(),regions.end(),
                               [&](const auto& region){ return boundsOverlap(query,region); }))) { withdraw(); continue; }
            }
            keep.emplace(k,entry);
            used[entry.page.slot]=true;
        }
        removed=unsigned(live.size()-keep.size());
        pending.swap(waiting);
        live.swap(keep);
        freeSlots.clear();
        for(unsigned i=capacity;i>0;--i) if(!used[i-1]) freeSlots.push_back(i-1);
    }

public:
    static constexpr unsigned bytesPerPage=33*33*33*sizeof(uint32_t);
    const unsigned capacity=core::graphicsOption("ISOLITH_GRASS_SURFACE_PAGES",256,1,2048);
    const unsigned budget=core::graphicsOption("ISOLITH_GRASS_PAGES_PER_FRAME",12,1,64);
    const unsigned scanRadius=core::graphicsOption("ISOLITH_GRASS_SCAN_PAGES",10,1,32);
    std::vector<SurfacePage> pages;
    DirectX::XMFLOAT3 worldMin{};
    float pagePitch=0;
    // tested, removed, submitted and deferred count this tick only.
    unsigned tested=0,candidates=0,removed=0,submitted=0,deferred=0;
    bool rangeLimited=false;
    std::optional<compute::svo::TerrainBounds> localChange;
    std::vector<compute::svo::TerrainBounds> additionalChanges;
    bool touches(const Key& k) const {
        if(!localChange) return true;
        if(localChange->low[0]>localChange->high[0]) return false;
        // The private page stores samples [0,32] including its positive halo.
        // Pad one lattice site for roundoff at a shared endpoint.
        const double origin[]={worldMin.x,worldMin.y,worldMin.z};
        for(int i=0;i<3;++i) {
            const double lower=origin[i]+double(k[i])*pagePitch;
            if(lower-pagePitch/32.>localChange->high[i] ||
               lower+pagePitch+pagePitch/32.<localChange->low[i]) return false;
        }
        return true;
    }

    void coldRebuild() {
        pending.clear();
        live.clear();
        lastRange=-1;
    }
    void prepare(const RenderContext& ctx,DirectX::XMFLOAT3 eye,float range) {
        localChange.reset();
        additionalChanges.clear();
        jobs.clear();
        tested=removed=submitted=deferred=0;
        auto* device=ctx.device->getNativeDevice();
        if(!pool) allocate(device);
        if(!ctx.registry || !std::isfinite(eye.x) || !std::isfinite(eye.y) ||
           !std::isfinite(eye.z) || !(range>0)) {
            pages.clear();
            return;
        }

        auto* handle=ctx.registry->ctx().find<std::shared_ptr<Provider>>();
        const auto edits=handle ? *handle : std::shared_ptr<Provider>{};
        bool reset=!initialized || bound!=bool(edits) || provider.lock()!=edits;
        Bounds dirty;
        std::vector<Bounds> regions;
        if(!initialized) {
            source.initialize(device,*ctx.registry);
            initialized=true;
        } else {
            auto before=source.config();
            dirty=source.refresh(*ctx.registry,&regions);
            const auto& after=source.config();
            reset|=before.gridX!=after.gridX || before.gridY!=after.gridY || before.gridZ!=after.gridZ ||
                   !same(before.worldMin,after.worldMin) || !same(before.worldMax,after.worldMax);
        }
        if(reset) {
            source.setProvider(edits.get());
            provider=edits;
            bound=bool(edits);
        }
        const auto& grid=source.config();
        worldMin=grid.worldMin;
        // Native density, CSG bounds and marching cubes all use uniform X pitch.
        pagePitch=32*grid.getVoxelSizeX();
        const uint64_t legacy=edits ? edits->generation() : 0;
        const uint64_t view=edits ? edits->terrain().viewGeneration() : 0;
        const auto current=legacy+view;
        if(edits && !reset && legacy==legacyGeneration && current==generation+1 && dirty.isEmpty())
            localChange=edits->terrain().voxelChange(view);
        legacyGeneration=legacy;
        reset|=current<generation;
        const bool edited=current!=generation;
        // A primitive and its procedural layer can both publish support
        // boxes. Never clear the space between disjoint changed operands.
        // Fall back to page dependencies for large or unbounded changes.
        if(!edited && !reset && !dirty.isEmpty() && !regions.empty() && regions.size()<=64) {
            const double pad=pagePitch/16.;
            for(const auto& r:regions) {
                compute::svo::TerrainBounds box{
                    {r.min.x-pad,r.min.y-pad,r.min.z-pad},
                    {r.max.x+pad,r.max.y+pad,r.max.z+pad}};
                if(!localChange) localChange=box;
                else if(box.low!=localChange->low || box.high!=localChange->high)
                    additionalChanges.push_back(box);
            }
            vgtrace::Scope bounds("Grass CSG bounds",regions.size());
        }
        generation=current;
        const float dx=eye.x-lastEye.x,dy=eye.y-lastEye.y,dz=eye.z-lastEye.z;
        if(reset || edited || !dirty.isEmpty() || range!=lastRange ||
           dx*dx+dy*dy+dz*dz>=.0625f*pagePitch*pagePitch) {
            discover(eye,range);
            reconcile(reset,edited,dirty,regions);
            if(localChange) {
                // Grant the closest edited pages first within the existing
                // stage budget. Keep all other requests in camera order.
                const double origin[]={worldMin.x,worldMin.y,worldMin.z};
                const auto score=[&](const Candidate& c) {
                    if(!touches(c.key)) return std::pair{1,double(c.distance2)};
                    double d=0;
                    for(int a=0;a<3;++a) {
                        double v=origin[a]+(c.key[a]+.5)*pagePitch-
                            .5*(localChange->low[a]+localChange->high[a]);
                        d+=v*v;
                    }
                    return std::pair{0,d};
                };
                std::sort(wanted.begin(),wanted.end(),[&](const Candidate& a,const Candidate& b){
                    auto x=score(a),y=score(b);
                    return x==y ? a.key<b.key : x<y;
                });
            }
        } else if(live.size()==wanted.size() && pages.size()==live.size()) {
            return; // The published list and every slot are still current.
        }

        pages.clear();
        // Keep retry pressure bounded as well as successful dispatches. A
        // sector or terrain owner still in flight never forces a CPU wait.
        for(const auto& candidate:wanted) {
            const auto k=candidate.key;
            auto it=live.find(k);
            if(it==live.end()) {
                auto waiting=pending.find(k);
                auto delay=[&] {
                    if(waiting!=pending.end()) pages.push_back(waiting->second);
                    ++deferred;
                };
                if(jobs.size()>=budget || deferred>=budget) { delay(); continue; }
                auto page=request(k,freeSlots.back());
                uint64_t input=0;
                if(!source.stage(page,input)) { delay(); continue; }
                freeSlots.pop_back();
                jobs.push_back(page);
                if(++publication==0) ++publication;
                Entry entry{{page.x,page.y,page.z,page.slot,publication},input};
                if(waiting!=pending.end()) {
                    entry.page.revision=waiting->second.revision;
                    pending.erase(waiting);
                }
                it=live.emplace(k,entry).first;
            }
            pages.push_back(it->second.page);
        }
        // A brush worker can publish between two valid stage() calls. Recheck
        // both new and retained owners if the scene advanced during planning.
        // Leave the generation watermark behind so discovery also runs next tick.
        if(edits && edits->contentGeneration()!=generation) {
            localChange.reset();
            pending.clear();
            // A promoted pending slot may already contain the NEXT edit.
            // Its earlier local footprint cannot certify those samples.
            for(auto& page:pages) if(std::any_of(jobs.begin(),jobs.end(),
                [&](const auto& j) { return j.slot==page.slot; })) {
                if(++publication==0) ++publication;
                page.revision=publication;
                live.at({page.x,page.y,page.z}).page=page;
            }
            auto stale=[&](const SurfacePage& p) {
                const Key k{p.x,p.y,p.z};
                auto it=live.find(k);
                if(it==live.end()) return true;
                if(it->second.input==source.revision(request(k))) return false;
                freeSlots.push_back(p.slot);
                live.erase(it);
                ++removed;
                return true;
            };
            pages.erase(std::remove_if(pages.begin(),pages.end(),stale),pages.end());
            auto dropped=[&](const dxcompute::Page& p) { return !live.count(Key{p.x,p.y,p.z}); };
            jobs.erase(std::remove_if(jobs.begin(),jobs.end(),dropped),jobs.end());
        }
        submitted=unsigned(jobs.size());
    }

    // Record on the direct queue before the grass signature and renderer heap
    // are bound. The next grass dispatch reads exactly the published slots.
    // Frame-indexed descriptors/uploads recycle only at the renderer's fence.
    D3D12_GPU_VIRTUAL_ADDRESS record(ID3D12GraphicsCommandList* cmd,unsigned frameIndex) {
        if(jobs.empty()) {
            if(initialized) source.record(cmd,jobs,frameIndex,pool.Get());
        } else {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Transition={pool.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            cmd->ResourceBarrier(1,&barrier);
            source.record(cmd,jobs,frameIndex,pool.Get());
            std::swap(barrier.Transition.StateBefore,barrier.Transition.StateAfter);
            cmd->ResourceBarrier(1,&barrier);
            // Buffers promote implicitly from COMMON on SRV access and decay
            // at the direct queue's ExecuteCommandLists boundary.
        }
        return pool->GetGPUVirtualAddress();
    }
};
}
