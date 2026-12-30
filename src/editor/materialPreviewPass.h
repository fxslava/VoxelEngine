#pragma once
#include "editor/materialPreview.h"
#include "material/contract.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/pipeline/pipelineManager.h"
#include "rhi/resources/gpuTexture.h"
#include "core/logger.h"
#include <cstdlib>
#include <cstring>

namespace editor::materialPreview {
// Matches PreviewData in geoPreview.hlsl. The asset property list is the
// canonical order of the four tuning vectors and three shading multipliers.
struct BakeData {
    std::array<float,19> params;
    unsigned preset;
    std::array<unsigned,4> palette;
    std::array<float,4> probability;
    std::array<float,4> global;
    unsigned seed, octaves;
    float radius, atlasSize;
};
struct Constants {
    BakeData bake;
    Camera view;
    float w,h;
};
static_assert(sizeof(BakeData)==144 && sizeof(Constants)==168);
inline BakeData snapshot() {
    const auto& s=wave6::settings;
    const auto& a=request.asset;
    BakeData data{{},a.preset,a.palette,a.probability,s.params,
                  unsigned(s.seed),unsigned(s.octaves),request.radius,float(atlas)};
    static_assert(std::size(isolith::materials::properties)==19);
    size_t i=0;
    for(const auto& item:isolith::materials::properties)
        data.params[i++]=a.params.*item.member;
    return data;
}

class PreviewPass {
    rhi::gpuTexture volume,output;
    BakeData target{};
    Camera shown{};
    bool p7a=false;
    ID3D12PipelineState *bake=nullptr,*light=nullptr;

    void record(rhi::graphicsDevice& device,rhi::PipelineManager& manager,
                rhi::dynamicBufferManager& buffers,rhi::d3d12CommandList& list,unsigned frame) {
        auto& q=request;
        const auto& s=wave6::settings;
        const char* env=std::getenv("ISOLITH_GEO_GENERATOR");
        const bool nextP7=s.generator==2 || (!s.generator && env && std::strcmp(env,"P7a")==0);
        const auto data=snapshot();
        if(!bake || p7a!=nextP7 || std::memcmp(&data,&target,sizeof data)!=0) {
            // A new draft cancels every unfinished strip. The previous fully
            // lit image stays visible under a progress indicator until swap.
            q.rows=0;
            target=data;
        }
        if(q.rows==atlas && shown==q.camera) return;
        if(!volume.isValid()) {
            auto create=[&](rhi::gpuTexture& image,int w,int h,DXGI_FORMAT format,const char* name) {
                if(!image.createTexture2DWithViews(device.getNativeDevice(),device.getAllocator(),
                    device.getRegistry(),nullptr,w,h,format,true))
                    throw std::runtime_error("Preview texture allocation failed");
                image.setName(name);
            };
            create(volume,atlas,atlas,DXGI_FORMAT_R16G16B16A16_FLOAT,"Material preview samples");
            create(output,width,height,DXGI_FORMAT_R8G8B8A8_UNORM,"Material preview lighting");
        }
        if(!bake || p7a!=nextP7) {
            p7a=nextP7;
            const auto path=core::getAssetFullPath(L"shaders/geoPreview.hlsl");
            rhi::ShaderDesc desc{path,L"BakeSample",L"cs_6_2",{{L"PREVIEW_BAKE",L"1"}}};
            if(p7a) desc.defines.push_back({L"PREVIEW_P7A",L"1"});
            bake=manager.getComputePSO(p7a?"PreviewP7a":"PreviewP14b",desc);
            light=manager.getComputePSO("PreviewLight",{path,L"LightSample",L"cs_6_2",{}});
        }
        const Constants dataAndView{data,q.camera,float(width),float(height)};
        auto cb=buffers.allocate(frame,sizeof dataAndView);
        std::memcpy(cb.cpuAddress,&dataAndView,sizeof dataAndView);
        auto* cmd=list.getGraphicsCommandList();
        cmd->SetComputeRootSignature(manager.getGlobalRootSignature());
        list.bindComputeBindlessHeaps(device.getRegistry()->getHeap());
        list.setComputeRootConstantBufferView(4,cb.gpuAddress);
        if(q.rows<atlas) {
            // Bounded work on the editor queue. No CPU readback or waits,
            // no requests in the terrain streaming queue.
            constexpr unsigned stripRows=16;
            static_assert(atlas%stripRows==0);
            list.transitionBarrier(&volume,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.setPipelineState(bake);
            const unsigned inputs[]={0,0,volume.getUav().index,unsigned(q.rows)};
            list.pushComputeConstants(inputs);
            list.dispatch(atlas/8,stripRows/8,1);
            q.rows+=stripRows;
            if(q.rows<atlas) return;
            list.transitionBarrier(&volume,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            LOG_INFO("[Material preview] {} {} octaves={} radius={} frame={} x={} y={} width={}",
                q.asset.name,p7a?"P7a":"P14b",target.octaves,target.radius,q.frame,q.x,q.y,q.widthPixels);
        }
        list.transitionBarrier(&output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list.setPipelineState(light);
        const unsigned inputs[]={volume.getSrv().index,0,output.getUav().index,0};
        list.pushComputeConstants(inputs);
        list.dispatch(width/8,height/8,1);
        list.transitionBarrier(&output,D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        q.image=static_cast<ImTextureID>(device.getRegistry()->getGpuHandle(output.getSrv()).ptr);
        shown=q.camera;
    }
public:
    void render(rhi::graphicsDevice& device,rhi::PipelineManager& manager,
                rhi::dynamicBufferManager& buffers,rhi::d3d12CommandList& list,unsigned frame) {
        if(!request.submitted || request.failed) return;
        request.submitted=false;
        try {
            record(device,manager,buffers,list,frame);
        } catch(const std::exception& e) {
            LOG_ERROR("[Material preview] {}",e.what());
            request.failed=true;
        }
    }
    void destroy() {
        output.destroy();
        volume.destroy();
        bake=light=nullptr;
        request={};
    }
};
}
