#pragma once
#include "renderer/passes/fieldAtlas.h"
#include "dxcompute/sectionClip.h"
#include <chrono>
#include <fstream>
#include <future>
#include <map>
#include <unordered_map>

namespace renderer {
namespace field = core::fields;

// The GPU directory describes just the admitted working set. Its size, the
// physical tile count and the number of outstanding reads are all bounded.
class FieldStream {
    using U=uint32_t;
    using Clock=std::chrono::steady_clock;
    static int64_t micros(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    }
    struct Hash {
        U operator()(field::Key k) const {
            U h=U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u;
            return h^(h>>16);
        }
    };
    struct Record {
        field::Entry target;
        U slot=FieldAtlas::empty;
        bool ready=false;
    };
    using Owners=std::unordered_map<field::Key,Record,Hash>;
    Owners owners;
    std::vector<field::Key> waiting;
    std::vector<field::Key> urgent;
    size_t next=0;
    uint64_t revision=0;
    DirectX::XMFLOAT3 lastEye{},lastDirection{};
    field::Overlay lastOverlay;
    struct Batch {
        std::vector<field::Entry> entries;
        std::vector<FieldAtlas::Tile> tiles;
        int64_t encodeUs=0;
    };
    std::future<Batch> work;
    std::vector<FieldAtlas::Bucket> table;
    U limit;
    field::Format format;
    bool srgb;
    static U rounded(U n) {
        U size=1;
        while(size<n) size*=2;
        return size;
    }
    bool moved(const RenderContext& ctx,const field::Desc& desc,const field::Overlay& view) const {
        using namespace DirectX;
        const auto& a=lastOverlay.box;
        const auto& b=view.box;
        if(a.enabled!=b.enabled || (b.enabled && (a.inverted!=b.inverted ||
           a.bounds.lo!=b.bounds.lo || a.bounds.hi!=b.bounds.hi))) return true;
        if(lastOverlay.section!=view.section || lastOverlay.fieldOnly!=view.fieldOnly ||
           (view.section && (lastOverlay.axis!=view.axis || lastOverlay.plane!=view.plane))) return true;
        const auto inverse=XMMatrixInverse(nullptr,ctx.viewMatrix);
        const float delta=4*desc.pitch();
        return XMVectorGetX(XMVector3LengthSq(inverse.r[3]-XMLoadFloat3(&lastEye)))>=delta*delta ||
               XMVectorGetX(XMVector3Dot(inverse.r[2],XMLoadFloat3(&lastDirection)))<.995f;
    }

    // Select before allocating any physical tiles. Near visible pages win,
    // with an additional preference for support intersecting the section.
    void plan(const RenderContext& ctx,const field::Desc& desc,const field::Overlay& view) {
        using namespace DirectX;
        const auto inverse=XMMatrixInverse(nullptr,ctx.viewMatrix);
        XMStoreFloat3(&lastEye,inverse.r[3]);
        auto entries=field::library().nearby(desc.id,{lastEye.x,lastEye.y,lastEye.z},24);
        XMStoreFloat3(&lastDirection,inverse.r[2]);
        lastOverlay=view;
        const auto vp=ctx.viewMatrix*ctx.projMatrix;
        const float edge=4*desc.pitch();
        const auto boxSign=dxcompute::BoxClip(view.box).lo.w;
        struct Ranked { float priority; U index; bool edited; };
        std::vector<Ranked> order;
        order.reserve(entries.size());
        const bool interactive=revision || entries.size()<=FieldAtlas::batchSize || field::painter().active();
        for(U i=0;i<entries.size();++i) {
            const auto key=entries[i].key;
            const float p[3]={desc.origin[0]+(float(key.x)+.5f)*edge,
                              desc.origin[1]+(float(key.y)+.5f)*edge,
                              desc.origin[2]+(float(key.z)+.5f)*edge};
            const auto center=XMVectorSet(p[0],p[1],p[2],1);
            XMFLOAT4 clip;
            XMStoreFloat4(&clip,XMVector4Transform(center,vp));
            const bool visible=clip.w>0 && std::abs(clip.x)<clip.w+edge && std::abs(clip.y)<clip.w+edge;
            float priority=XMVectorGetX(XMVector3LengthSq(center-inverse.r[3]))*(visible ? 1.f : 16.f);
            // A trilinear tap can reach half a cell past the page. Rank all
            // finite cap support alongside section support, even for inverted
            // cuts where neighbouring pages beyond the box supply samples.
            const float radius=edge*.625f;
            bool cap=false;
            if(boxSign) {
                bool outside=false, inside=true;
                for(int axis=0;axis<3;++axis) {
                    const float lo=view.box.bounds.lo[axis], hi=view.box.bounds.hi[axis];
                    outside |= p[axis]+radius<lo || p[axis]-radius>hi;
                    inside &= p[axis]-radius>lo && p[axis]+radius<hi;
                }
                if((boxSign>0 ? outside : inside) && entries.size()>limit) continue;
                cap=!outside && !inside && !(view.section && view.fieldOnly);
                if(view.clips() && view.clipSign()*(p[view.axis]-view.plane)<-radius &&
                   entries.size()>limit) continue;
            }
            if(view.section && !cap) {
                if(std::abs(p[view.axis]-view.plane)>radius) priority+=1.e20f;
                else {
                    // Rank the two tap owners at equal projected distance. A
                    // distant camera otherwise fills the pool with only the
                    // front slice, leaving dark holes in the back slice.
                    const auto projected=XMVectorSetByIndex(center,view.plane,view.axis);
                    priority=XMVectorGetX(XMVector3LengthSq(projected-inverse.r[3]))*(visible ? 1.f : 16.f);
                }
            }
            if(boxSign && !view.section && !cap) priority+=1.e18f;
            const bool edited=interactive && entries[i].revision>revision;
            // Do not let a camera-near page outside the brush monopolize a
            // small pool. Section support outranks non-intersecting edits.
            if(edited && visible && priority<1.e18f) priority=-1.f/(1.f+priority);
            order.push_back({priority,i,edited});
        }
        auto closer=[](Ranked a,Ranked b) {
            return a.priority==b.priority ? a.index<b.index : a.priority<b.priority;
        };
        if(order.size()>limit) {
            std::nth_element(order.begin(),order.begin()+limit,order.end(),closer);
            order.resize(limit);
        }
        std::partial_sort(order.begin(),order.begin()+std::min<size_t>(order.size(),FieldAtlas::batchSize),
                          order.end(),closer);

        Owners admitted;
        admitted.reserve(order.size());
        std::vector<bool> used(atlas->capacity);
        waiting.clear();
        urgent.clear();
        next=0;
        for(auto item:order) {
            const auto& entry=entries[item.index];
            Record record{entry};
            auto old=owners.find(entry.key);
            if(entry.constant) {
                record.slot=FieldAtlas::constant;
                record.ready=true;
            } else {
                if(old!=owners.end() && old->second.slot<atlas->capacity) {
                    const auto& prior=old->second;
                    record.slot=prior.slot;
                    used[record.slot]=true;
                    record.ready=prior.ready && prior.target.revision==entry.revision;
                }
                if(!record.ready) {
                    waiting.push_back(entry.key);
                    if(item.edited) urgent.push_back(entry.key);
                }
            }
            if(old!=owners.end()) owners.erase(old);
            admitted.emplace(entry.key,record);
        }
        counters.evictions+=owners.size();
        owners.swap(admitted);
        U slot=0;
        for(auto k:waiting) {
            auto& record=owners.at(k);
            if(record.slot!=FieldAtlas::empty) continue;
            while(slot<used.size() && used[slot]) ++slot;
            if(slot>=atlas->capacity) throw std::logic_error("Insufficient field slots");
            record.slot=slot++;
        }
    }

    void request(const field::Desc& desc) {
        if(work.valid() || next>=waiting.size()) return;
        std::vector<field::Entry> jobs;
        while(next<waiting.size() && jobs.size()<FieldAtlas::batchSize) {
            const auto& record=owners.at(waiting[next++]);
            if(!record.ready) jobs.push_back(record.target);
        }
        if(jobs.empty()) return;
        work=std::async(std::launch::async,[source=field::library(),desc,jobs=std::move(jobs)] {
            const auto start=Clock::now();
            Batch batch;
            batch.entries.reserve(jobs.size());
            batch.tiles.reserve(jobs.size());
            field::Page page;
            for(const auto& entry:jobs) {
                if(!source.readRevision(desc.id,entry,page)) continue;
                batch.entries.push_back(entry);
                field::encodePage(desc,page,batch.tiles.emplace_back().encoded.data());
            }
            batch.encodeUs=micros(start);
            return batch;
        });
    }

    // Refresh a bounded batch of just-authored tiles on the editor thread,
    // before waiting for any cold asynchronous batch. Never read the GPU.
    void refresh(const field::Desc& desc,Batch& batch) {
        field::Page page;
        for(auto key:urgent) {
            if(batch.tiles.size()==FieldAtlas::batchSize) break;
            auto& record=owners.at(key);
            if(record.ready || !field::library().readRevision(desc.id,record.target,page)) continue;
            auto& tile=batch.tiles.emplace_back();
            tile.slot=record.slot;
            field::encodePage(desc,page,tile.encoded.data());
            record.ready=true;
        }
        urgent.clear();
    }

    void publish(ID3D12GraphicsCommandList* cmd,U frame,const std::vector<FieldAtlas::Tile>& tiles) {
        table.assign(atlas->buckets,{});
        counters.resident=0;
        counters.pending=0;
        for(const auto& pair:owners) {
            const auto& record=pair.second;
            if(!record.ready) { ++counters.pending; continue; }
            ++counters.resident;
            U hash=Hash{}(pair.first)&(atlas->buckets-1);
            while(table[hash].slot!=FieldAtlas::empty) hash=(hash+1)&(atlas->buckets-1);
            auto value=record.target.value;
            if(format==field::Format::BC1) {
                if(value[3]<.5f) value={};
                else value[3]=1;
            }
            table[hash]={pair.first,record.slot,value};
        }
        counters.uploads+=tiles.size();
        atlas->publish(cmd,frame,table,tiles);
    }
public:
    std::shared_ptr<FieldAtlas> atlas;
    field::Residency counters;

    // Grow geometrically, preserving the previous atlas in its fenced frame.
    // Constant-only fields allocate no physical texture.
    bool fits(const field::Desc& desc,const field::Stats& stats,U budget) const {
        return atlas && limit==budget && format==desc.format && srgb==desc.srgb &&
               std::min(limit,stats.pages)*2<=atlas->buckets &&
               std::min(limit,stats.pages-stats.constants)<=atlas->capacity &&
               (stats.pages!=stats.constants || !atlas->capacity);
    }

    bool inherit(ID3D12GraphicsCommandList* cmd,FieldStream& previous) {
        if(limit!=previous.limit || format!=previous.format || srgb!=previous.srgb ||
           atlas->capacity<previous.atlas->capacity) return false;
        atlas->inherit(cmd,*previous.atlas);
        owners=std::move(previous.owners);
        work=std::move(previous.work);
        revision=previous.revision;
        counters.uploads=previous.counters.uploads;
        counters.evictions=previous.counters.evictions;
        return true;
    }

    FieldStream(graphicsDevice* device,const field::Desc& desc,const field::Stats& stats,U budget)
        : limit(budget),format(desc.format),srgb(desc.srgb) {
        const U explicitPages=stats.pages-stats.constants;
        const U tiles=explicitPages ? std::min(limit,rounded(std::max(256u,explicitPages))) : 0;
        const U buckets=2*rounded(std::min(limit,std::max(256u,stats.pages)));
        atlas=std::make_shared<FieldAtlas>(device,desc,tiles,buckets);
        counters.gpuBytes=atlas->gpuBytes+atlas->stagingBytes;
    }

    void stream(const RenderContext& ctx,ID3D12GraphicsCommandList* cmd,const field::Desc& desc,
                const field::Stats& stats,const field::Overlay& view,std::ofstream& trace) {
        using namespace std::chrono_literals;
        const auto start=Clock::now();
        bool changed=table.empty() || stats.revision!=revision ||
                     (stats.pages>limit && moved(ctx,desc,view));
        if(changed) {
            plan(ctx,desc,view);
            revision=stats.revision;
        }
        const int64_t planUs=changed ? micros(start) : 0;
        Batch ready;
        refresh(desc,ready);
        if(work.valid() && work.wait_for(0s)==std::future_status::ready) {
            auto cold=work.get();
            ready.encodeUs=cold.encodeUs;
            for(size_t i=0;i<cold.entries.size();++i) {
                const auto& entry=cold.entries[i];
                auto it=owners.find(entry.key);
                // Old async results cannot claim recycled slots or overwrite
                // new edits, including undo/redo of the same coordinate.
                if(it==owners.end() || it->second.target.revision!=entry.revision ||
                   it->second.target.constant) continue;
                auto& record=it->second;
                if(record.ready) continue;
                if(ready.tiles.size()==FieldAtlas::batchSize) {
                    waiting.push_back(entry.key);
                    continue;
                }
                record.ready=true;
                ready.tiles.push_back(cold.tiles[i]);
                ready.tiles.back().slot=record.slot;
            }
        }
        if(changed || !ready.tiles.empty()) publish(cmd,ctx.frameIndex,ready.tiles);
        request(desc);
        if(trace.is_open())
            trace<<ctx.absoluteFrameCount<<','<<desc.id<<','<<revision<<','<<atlas->gpuBytes<<','
                 <<atlas->stagingBytes<<','<<counters.resident<<','<<counters.pending<<','<<counters.uploads<<','
                 <<counters.evictions<<','<<ready.tiles.size()<<','<<ready.encodeUs<<','<<planUs<<','<<micros(start)<<'\n';
    }
};
class FieldPass {
    using U=uint32_t;
    struct Params {
        field::Point origin;
        float pitch;
        U world,table,atlas,mask;
        U display,interpolate,channels,columns;
        float opacity;
        U axis;
        float plane;
        U flags;
        field::Value fallback;
        DirectX::XMFLOAT4 eye,forward,right,up;
        dxcompute::BoxClip box;
    };
    static_assert(sizeof(Params)==176);
    ID3D12RootSignature* root;
    rhi::PipelineManager* manager;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
    std::map<field::Id,std::shared_ptr<FieldStream>> active;
    std::vector<std::vector<std::shared_ptr<FieldAtlas>>> frames;
    std::ofstream trace;

    void draw(const RenderContext& ctx,d3d12CommandList& list,U world,const field::Desc& desc,
              const field::Overlay& view,const FieldAtlas& atlas) {
        using namespace DirectX;
        rhi::GraphicsDetail time(list.getGraphicsCommandList(),"Field sampling");
        const auto inverse=XMMatrixInverse(nullptr,ctx.viewMatrix);
        const auto channels=U(field::channels(desc.role));
        const auto display=view.channel(desc);
        const bool coverage=desc.role==field::Role::Color || desc.role==field::Role::Colormap;
        const dxcompute::BoxClip box(view.box);
        const bool boxCaps=box.lo.w!=0 && !view.section;
        // Composite uses all visible fields in library order. Selection is a
        // paint target, so it must not reorder or recolor this image.
        const bool scalarUnderlay=!view.isolate && channels==1;
        const U flags=(view.isolate && !view.clips() && !boxCaps ? 1u : coverage ? 2u : 0u)
                      | (view.clips() ? 4u : 0u) | (scalarUnderlay ? 8u : 0u) | (boxCaps ? 16u : 0u);
        Params params{desc.origin,desc.pitch(),world,atlas.tableIndex(),atlas.textureIndex(world),atlas.buckets-1,
                      U(display),U(desc.filter==field::Filter::Linear),channels,FieldAtlas::columns,
                      view.opacity,view.section ? U(view.axis) : 3u,view.plane,flags,desc.fallback};
        params.box=box;
        XMStoreFloat4(&params.eye,inverse.r[3]);
        XMStoreFloat4(&params.forward,inverse.r[2]);
        XMStoreFloat4(&params.right,inverse.r[0]/XMVectorGetX(ctx.projMatrix.r[0]));
        XMStoreFloat4(&params.up,inverse.r[1]/XMVectorGetY(ctx.projMatrix.r[1]));
        ctx.bindLightingData(list,params);
        list.drawInstanced(3,1,0,0);
    }
public:
    // The editor and output pass share a single thread, like overlay().
    inline static std::map<field::Id,field::Residency> diagnostics;
    FieldPass(graphicsDevice* device,ID3D12RootSignature* rs,rhi::PipelineManager* pipelines)
        : root(rs),manager(pipelines),frames(device->getSettings().frameCount) {
        if(auto path=std::getenv("ISOLITH_FIELD_TRACE")) {
            trace.open(path);
            trace<<"frame,id,revision,gpu_bytes,staging_bytes,resident,pending,uploads,evictions,"
                   "encoded,read_encode_us,plan_us,record_us\n";
        }
    }

    void add(renderGraph& graph,const RenderContext& ctx) {
        frames[ctx.frameIndex].clear();
        auto view=field::overlay();
        diagnostics.clear();
        if(view.display==field::Display::Off || view.opacity<=0) {
            active.clear();
            return;
        }
        view.axis=std::clamp(view.axis,0,2);
        auto visible=field::library().list();
        visible.erase(std::remove_if(visible.begin(),visible.end(),[&](const field::Desc& desc) {
            return !desc.visible || (view.isolate && desc.id!=view.selected);
        }),visible.end());
        if(visible.empty()) {
            active.clear();
            return;
        }
        if(!pipeline) {
            const auto shader=core::getAssetFullPath(L"shaders/fieldOverlay.hlsl");
            pipeline=manager->getGraphicsPSO("VolumetricFieldOverlay",
                {shader,L"VSMain",L"vs_6_2",{}},{shader,L"PSMain",L"ps_6_2",{}},{},
                {DXGI_FORMAT_R8G8B8A8_UNORM},DXGI_FORMAT_UNKNOWN,rhi::RenderStateDesc::AlphaBlendNoDepth());
        }
        struct Data { rgResourceHandle world; };
        graph.addPass<Data>("VolumetricFields",
            [](rgBuilder& builder,Data& data) {
                data.world=builder.getTexture("GBuffer_WorldPos");
                builder.read(data.world);
                builder.writeRenderTarget(builder.getTexture("BackBuffer"),false);
            },
            [this,ctx,view,visible=std::move(visible)](const Data& data,rgExecutionContext& resources,
                                                      d3d12CommandList& list) {
                auto* cmd=list.getGraphicsCommandList();
                cmd->SetGraphicsRootSignature(root);
                list.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());
                D3D12_VIEWPORT vp{0,0,float(ctx.displayWidth),float(ctx.displayHeight),0,1};
                D3D12_RECT rect{0,0,LONG(ctx.displayWidth),LONG(ctx.displayHeight)};
                cmd->RSSetViewports(1,&vp);
                cmd->RSSetScissorRects(1,&rect);
                list.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.setPipelineState(pipeline.Get());
                // Hard ceiling of 262144 working pages across visible fields
                // (64 MiB payload in the largest format, before alignment).
                const U share=std::max(1u,262144u/U(visible.size()));
                std::map<field::Id,std::shared_ptr<FieldStream>> current;
                for(const auto& desc:visible) {
                    auto& stream=current[desc.id];
                    stream=std::move(active[desc.id]);
                    auto stats=field::library().stats(desc.id);
                    const U budget=std::min(share,desc.gpuPages);
                    // The implicit sheet does not enumerate its entire 3D
                    // support. Reserve bounded atlas tiles for the local plan.
                    if(auto base=field::library().heightfield(desc.id);base && base->grid)
                        stats.pages=stats.constants+budget+1;
                    if(!stream || !stream->fits(desc,stats,budget)) {
                        auto previous=std::move(stream);
                        stream=std::make_shared<FieldStream>(ctx.device,desc,stats,budget);
                        if(previous && stream->inherit(cmd,*previous))
                            frames[ctx.frameIndex].push_back(previous->atlas);
                    }
                    frames[ctx.frameIndex].push_back(stream->atlas);
                    stream->stream(ctx,cmd,desc,stats,view,trace);
                    diagnostics[desc.id]=stream->counters;
                    draw(ctx,list,resources.getSrvIndex(data.world),desc,view,*stream->atlas);
                }
                active.swap(current);
            });
    }
};
}
