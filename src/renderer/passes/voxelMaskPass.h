#pragma once
#include "core/graphicsOptions.h"
#include "core/voxelMasks.h"
#include "renderer/passes/iRenderPass.h"
#include "renderer/passes/voxelColorAtlas.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <vector>

namespace renderer {
// Each instance owns exactly one dataset. The colormap and vegetation never
// share page addresses or residency budgets. The disk index is immutable,
// the pool is owned by the direct queue, and slot publication and replacement
// happen in command-list order. A frame retains its descriptors until retirement.
class VoxelMaskPass {
    using U = uint32_t;
    using Store = core::masks::Store;
    using Key = core::masks::Key;
    using Page = core::masks::Page;
    static constexpr U absent=0xffffffffu, pending=0xfffffffeu;
    static constexpr U batchSize=4096;
    struct Bucket { int x,y,z; U slot=absent; };
    static_assert(sizeof(Bucket)==16);
    struct Batch {
        std::vector<U> ids;
        std::vector<uint8_t> bytes;
    };
    struct Pool {
        std::shared_ptr<Store> store;
        U group, stride, capacity, tableBytes=0, publication=0;
        bool color;
        rhi::bindlessRegistry* registry;
        rhi::bindlessIndex srv;
        rhi::gpuBuffer gpu;
        std::vector<std::unique_ptr<rhi::gpuBuffer>> staging;
        std::vector<Bucket> table;
        std::vector<U> buckets, owners, freeSlots, demand;
        core::masks::Counters counters{};
        DirectX::XMFLOAT3 lastEye{},lastDirection{};
        bool dirty=true, planned=false;
        size_t next=0;
        std::future<std::vector<U>> order;
        std::future<Batch> reads;
        VoxelColorAtlas atlas;
        uint64_t bufferAllocation=0,stageAllocation=0;
        size_t managementBytes() const {
            return table.capacity()*sizeof(Bucket)+sizeof(U)*
                (buckets.capacity()+owners.capacity()+freeSlots.capacity()+demand.capacity());
        }

        Pool(graphicsDevice* device, std::shared_ptr<Store> source, U channelGroup, bool isColor)
            : store(std::move(source)), group(channelGroup), color(isColor), registry(device->getRegistry()) {
            const auto& directory=store->index();
            const auto count=U(std::count_if(directory.begin(),directory.end(),
                [this](const auto& entry){return entry.key.group==group;}));
            capacity=std::min(count,color
                ? core::graphicsOption("ISOLITH_COLORMAP_CAPACITY",count,1,4194304)
                : core::graphicsOption("ISOLITH_MASK_CAPACITY",131072,1,1048576));
            counters.capacity=capacity;
            stride=store->header().codec ? 104 : 296;
            if(!capacity) return;
            // Keep at least as many empty buckets as populated ones. Pending
            // keys remain addressable to distinguish misses from sparse holes.
            if(count>4194304) throw std::runtime_error("Mask group exceeds DX12 directory budget");
            U slots=2;
            while(slots<2u*count) slots*=2;
            table.resize(slots);
            tableBytes=U(table.size()*sizeof(Bucket));
            buckets.reserve(count);
            const U mask=U(table.size()-1);
            for(const auto& item:directory) {
                const auto& k=item.key;
                if(k.group!=group) continue;
                U h=U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u;
                h=(h^(h>>16))&mask;
                while(table[h].slot!=absent) h=(h+1)&mask;
                table[h]={k.x,k.y,k.z,pending};
                buckets.push_back(h);
            }
            owners.assign(capacity,absent);
            auto* native=device->getNativeDevice();
            const auto batch=std::min(capacity,batchSize);
            U stageSize=tableBytes+batch*stride;
            if(color && store->header().codec && !core::graphicsOption("ISOLITH_COLORMAP_SOFTWARE",0,0,1)
               && atlas.create(native,registry,capacity,batch,tableBytes+batch*40)) {
                stride=40;
                stageSize=atlas.uploadOffset+atlas.uploadBytes;
            }
            const auto size=tableBytes+capacity*stride;
            if(!gpu.create(device->getAllocator(),size,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COMMON))
                throw std::runtime_error("Voxel mask allocation failed");
            gpu.setName(color ? "Voxel colormap directory and physical pages" : "Voxel mask directory and physical pages");
            const auto desc=gpu.getNative()->GetDesc();
            bufferAllocation=native->GetResourceAllocationInfo(0,1,&desc).SizeInBytes;
            counters.gpuBytes=size+atlas.textureBytes;
            for(U i=0;i<device->getSettings().frameCount;++i) {
                auto& stage=*staging.emplace_back(std::make_unique<rhi::gpuBuffer>());
                if(!stage.create(device->getAllocator(),stageSize,
                                 D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ))
                    throw std::runtime_error("Voxel mask upload allocation failed");
                stage.setName("Voxel mask frame uploads");
                const auto sd=stage.getNative()->GetDesc();
                stageAllocation+=native->GetResourceAllocationInfo(0,1,&sd).SizeInBytes;
            }
            srv=registry->allocate();
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.ViewDimension=D3D12_SRV_DIMENSION_BUFFER;
            d.Format=DXGI_FORMAT_R32_TYPELESS;
            d.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Buffer.NumElements=size/4;
            d.Buffer.Flags=D3D12_BUFFER_SRV_FLAG_RAW;
            device->getNativeDevice()->CreateShaderResourceView(gpu.getNative(),&d,registry->getCpuHandle(srv));
        }
        ~Pool() { if(srv.isValid()) registry->free(srv); }

        // Camera selection only controls admission. Sampling never changes
        // resolution with the mesh, and no store I/O runs on the render thread.
        void plan(const RenderContext& ctx) {
            using namespace DirectX;
            const auto inv=XMMatrixInverse(nullptr,ctx.viewMatrix);
            const float edge=4*store->header().pitch;
            auto movement=inv.r[3]-XMLoadFloat3(&lastEye);
            if(color) movement=XMVectorSetY(movement,0);
            if(planned && (capacity==buckets.size() ||
                (XMVectorGetX(XMVector3LengthSq(movement))<edge*edge &&
                 (color || XMVectorGetX(XMVector3Dot(inv.r[2],XMLoadFloat3(&lastDirection)))>.995f)))) return;
            planned=true;
            XMStoreFloat3(&lastEye,inv.r[3]);
            XMStoreFloat3(&lastDirection,inv.r[2]);
            const auto matrix=ctx.viewMatrix*ctx.projMatrix;
            order=std::async(std::launch::async,[this,matrix,eye=lastEye,edge]{
                const auto h=store->header();
                std::vector<std::pair<float,U>> priority;
                priority.reserve(buckets.size());
                for(const U id:buckets) {
                    const auto& b=table[id];
                    float x=h.origin[0]+(float(b.x)+.5f)*edge;
                    float y=h.origin[1]+(float(b.y)+.5f)*edge;
                    float z=h.origin[2]+(float(b.z)+.5f)*edge;
                    if(color) {
                        // Offscreen roots are equally valid. Camera pitch, yaw
                        // and height must not reorder the color working set.
                        x-=eye.x;
                        z-=eye.z;
                        priority.emplace_back(x*x+z*z,id);
                        continue;
                    }
                    XMFLOAT4 p{};
                    XMStoreFloat4(&p,XMVector4Transform(XMVectorSet(x,y,z,1),matrix));
                    bool visible=p.w>0 && std::abs(p.x)<p.w*1.1f+edge && std::abs(p.y)<p.w*1.1f+edge;
                    x-=eye.x; y-=eye.y; z-=eye.z;
                    priority.emplace_back((x*x+y*y+z*z)*(visible?1.f:16.f),id);
                }
                if(priority.size()>capacity) {
                    std::nth_element(priority.begin(),priority.begin()+capacity,priority.end());
                    priority.resize(capacity);
                }
                std::sort(priority.begin(),priority.end());
                std::vector<U> ids;
                ids.reserve(priority.size());
                for(const auto& item:priority) ids.push_back(item.second);
                return ids;
            });
        }
        void acceptOrder() {
            demand=order.get();
            next=0;
            std::vector<bool> keep(capacity);
            for(const U id:demand)
                if(table[id].slot<capacity) keep[table[id].slot]=true;
            freeSlots.clear();
            for(U i=capacity;i>0;--i)
                if(!keep[i-1]) freeSlots.push_back(i-1);
        }
        void request() {
            std::vector<std::pair<U,Key>> jobs;
            while(next<demand.size() && jobs.size()<batchSize) {
                const U id=demand[next++];
                const auto& b=table[id];
                if(b.slot==pending) jobs.emplace_back(id,Key{b.x,b.y,b.z,group});
            }
            if(jobs.empty()) return;
            counters.misses+=jobs.size();
            reads=std::async(std::launch::async,[source=store,jobs=std::move(jobs)]{
                Batch result;
                const U bytes=source->header().codec ? 104 : 296;
                result.ids.reserve(jobs.size());
                result.bytes.reserve(jobs.size()*bytes);
                for(const auto& [id,key]:jobs) {
                    Page page;
                    if(!source->read(key,page)) continue;
                    result.ids.push_back(id);
                    auto* data=reinterpret_cast<const uint8_t*>(&page);
                    result.bytes.insert(result.bytes.end(),data,data+bytes);
                }
                return result;
            });
        }

        void publish(const RenderContext& ctx, ID3D12GraphicsCommandList* cmd, const Batch& ready) {
            rhi::GraphicsDetail timing(cmd,color ? "Colormap publication" : "Mask publication");
            auto& stage=*staging[ctx.frameIndex];
            auto* data=static_cast<uint8_t*>(stage.map());
            struct Copy { U first,count; };
            std::vector<Copy> copies;
            U offset=tableBytes;
            const auto* page=ready.bytes.data();
            U pixels=atlas.uploadOffset;
            for(U bucket:ready.ids) {
                const U slot=freeSlots.back();
                freeSlots.pop_back();
                if(owners[slot]!=absent) {
                    table[owners[slot]].slot=pending;
                    ++counters.evictions;
                } else ++counters.resident;
                ++counters.uploads;
                owners[slot]=bucket;
                table[bucket].slot=slot;
                std::memcpy(data+offset,page,stride);
                page+=stride;
                if(atlas.srv.isValid()) {
                    std::memcpy(data+pixels,page,64);
                    pixels+=64;
                    page+=64;
                }
                offset+=stride;
                if(!copies.empty() && copies.back().first+copies.back().count==slot) ++copies.back().count;
                else copies.push_back({slot,1});
            }
            std::memcpy(data,table.data(),tableBytes);
            stage.unmap();
            // Buffers decay to COMMON between direct queue submissions. An
            // initial copy promotes to COPY_DEST, then the SRV transition
            // orders publication of both the directory and all page writes.
            cmd->CopyBufferRegion(gpu.getNative(),0,stage.getNative(),0,tableBytes);
            offset=tableBytes;
            for(auto [first,count]:copies) {
                cmd->CopyBufferRegion(gpu.getNative(),tableBytes+first*stride,stage.getNative(),offset,count*stride);
                if(atlas.srv.isValid()) atlas.copy(cmd,stage.getNative(),(offset-tableBytes)/stride,first,count);
                offset+=count*stride;
            }
            if(atlas.srv.isValid()) atlas.finish(cmd);
            D3D12_RESOURCE_BARRIER b{};
            b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition={gpu.getNative(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                          D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE};
            cmd->ResourceBarrier(1,&b);
            dirty=false;
            ++publication;
        }
        void stream(const RenderContext& ctx, ID3D12GraphicsCommandList* cmd) {
            if(!capacity) return;
            using namespace std::chrono_literals;
            if(dirty) publish(ctx,cmd,{});
            if(reads.valid()) {
                if(reads.wait_for(0s)!=std::future_status::ready) return;
                auto ready=reads.get();
                if(!ready.ids.empty()) publish(ctx,cmd,ready);
            }
            if(!order.valid()) plan(ctx);
            if(order.valid()) {
                if(order.wait_for(0s)!=std::future_status::ready) return;
                acceptOrder();
            }
            request();
        }
    };
    ID3D12RootSignature* root;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
    std::shared_ptr<Pool> active;
    std::vector<std::shared_ptr<Pool>> frames;
    std::ofstream trace;
    bool color;
    U revision=0;
    float lastTolerance=0;
    std::array<float,3> lastFallback{};
    void report(core::masks::Counters counters) const {
        if(color) core::masks::reportColor(counters);
        else core::masks::report(counters);
    }
public:
    VoxelMaskPass(graphicsDevice* device,ID3D12RootSignature* rs,rhi::PipelineManager* manager,bool isColor=false)
        : root(rs), frames(device->getSettings().frameCount), color(isColor) {
        const auto shader=core::getAssetFullPath(L"shaders/voxelMask.hlsl");
        pipeline=manager->getGraphicsPSO("VirtualVoxelMaskPSO",
            {shader,L"VSMain",L"vs_6_2",{}},{shader,L"PSMain",L"ps_6_2",{}},{},
            {DXGI_FORMAT_R8G8B8A8_UNORM},DXGI_FORMAT_UNKNOWN,rhi::RenderStateDesc::AlphaBlendNoDepth());
        if(auto path=std::getenv(color ? "ISOLITH_COLORMAP_TRACE" : "ISOLITH_MASK_TRACE")) {
            trace.open(path);
            trace<<"frame,lod,channel,capacity,resident,uploads,evictions,misses,gpu_bytes,staging_bytes,index_bytes,cache_bytes,cache_reads,cache_hits,cache_evictions,errors";
            if(color) trace<<",publication,revision,codec,hardware_bc7,directory_bytes,page_stride,atlas_bytes,atlas_allocation,buffer_allocation,upload_allocation,management_bytes";
            trace<<'\n';
        }
    }
    struct Binding {
        D3D12_GPU_VIRTUAL_ADDRESS address=0;
        U buckets=0,stride=0;
        // Observed when recording the consuming pass, after stream() has
        // published this frame's pages on the same direct queue.
        std::shared_ptr<const U> publication;
        U revision=0;
        rhi::bindlessIndex atlas;
    };
    Binding channelZero() const {
        if(!active || active->group || !active->capacity) return {};
        return {active->gpu.getGpuAddress(),U(active->table.size()),active->stride,
                std::shared_ptr<const U>(active,&active->publication),revision,active->atlas.srv};
    }
    void add(renderGraph& graph, const RenderContext& ctx, const core::masks::View& view,bool consumer=false,bool hdr=false) {
        frames[ctx.frameIndex].reset();
        const auto& store=color ? view.colormap : view.store;
        auto options=view.options;
        if(color!=(options.mode>=core::masks::Mode::Color)) options.mode=core::masks::Mode::Off;
        if(color) options.channel=0;
        if(!store || (!consumer && options.mode==core::masks::Mode::Off)) {
            if(active) {
                active.reset();
                report({});
            }
            return;
        }
        const U group=options.channel/4;
        const bool changed=!active || active->store!=store || active->group!=group;
        if(changed) active=std::make_shared<Pool>(ctx.device,store,group,color);
        if(changed || (color && (lastTolerance!=options.tolerance || lastFallback!=view.fallback))) {
            ++revision;
            lastTolerance=options.tolerance;
            lastFallback=view.fallback;
        }
        frames[ctx.frameIndex]=active;
        struct Data { rgResourceHandle world,output; };
        graph.addPass<Data>(color ? "VoxelColormap_Overlay" : "VoxelMask_Overlay",
            [&](rgBuilder& builder, Data& data) {
                data.world=builder.getTexture("GBuffer_WorldPos");
                // The HDR consumer requests streaming only. Mask visualization
                // continues to use the display target after tone mapping.
                builder.read(data.world);
                if(!hdr) {
                    data.output=builder.getTexture("BackBuffer");
                    builder.writeRenderTarget(data.output,false);
                }
            },
            [this,ctx,options,fallback=view.fallback,pool=active](const Data& data,rgExecutionContext& resources,d3d12CommandList& list) {
                auto* cmd=list.getGraphicsCommandList();
                pool->stream(ctx,cmd);
                auto& count=pool->counters;
                report(count);
                const auto h=pool->store->header();
                if(trace.is_open()) {
                    auto s=pool->store->stats();
                    const auto staging=pool->staging.empty()?0:pool->staging.front()->getSize()*frames.size();
                    trace<<ctx.absoluteFrameCount<<','<<h.lod<<','<<options.channel<<','<<count.capacity<<','
                         <<count.resident<<','<<count.uploads<<','<<count.evictions<<','<<count.misses<<','
                         <<count.gpuBytes<<','<<staging<<','<<s.index<<','<<s.ram<<','<<s.reads<<','
                         <<s.hits<<','<<s.evictions<<','<<s.errors;
                    if(color) trace<<','<<pool->publication<<','<<revision<<','<<h.codec<<','<<pool->atlas.srv.isValid()
                        <<','<<pool->tableBytes<<','<<pool->stride<<','<<pool->atlas.textureBytes
                        <<','<<pool->atlas.allocationBytes<<','<<pool->bufferAllocation<<','<<pool->stageAllocation
                        <<','<<pool->managementBytes();
                    trace<<'\n';
                }
                if(options.mode==core::masks::Mode::Off) return;
                rhi::GraphicsDetail timing(cmd,color ? "Colormap sampling and overlay" : "Mask sampling and overlay");
                cmd->SetGraphicsRootSignature(root);
                list.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());
                D3D12_VIEWPORT vp{0,0,float(ctx.displayWidth),float(ctx.displayHeight),0,1};
                D3D12_RECT rect{0,0,LONG(ctx.displayWidth),LONG(ctx.displayHeight)};
                cmd->RSSetViewports(1,&vp);
                cmd->RSSetScissorRects(1,&rect);
                list.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.setPipelineState(pipeline.Get());
                struct Params {
                    float x,y,z,pitch;
                    U world,srv,buckets,stride;
                    U mode,channel,surface;
                    float tolerance;
                    float fallback[3]; U atlasIndex;
                } params{h.origin[0],h.origin[1],h.origin[2],h.pitch,
                         resources.getSrvIndex(data.world),pool->srv.index,U(pool->table.size()),pool->stride,
                         U(options.mode),options.channel%4,h.surface,options.tolerance,
                         {fallback[0],fallback[1],fallback[2]},
                         pool->atlas.srv.isValid() ? pool->atlas.srv.index : resources.getSrvIndex(data.world)};
                ctx.bindLightingData(list,params);
                list.drawInstanced(3,1,0,0);
            });
    }
};
}
