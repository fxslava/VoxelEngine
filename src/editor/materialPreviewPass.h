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
    isolith::materials::PreviewPalette palette;
    std::array<float,4> global;
    unsigned seed, octaves;
    float radius;
    unsigned shape;
    std::array<float,4> deposits;
};
struct Constants {
    BakeData bake;
    Camera view;
    float w,h,atlasSize;
};
static_assert(sizeof(BakeData)==1168 && sizeof(Constants)==1204);
inline BakeData snapshot() {
    const auto& s=wave6::settings;
    const auto& a=request.asset;
    BakeData data{{},a.preset,isolith::materials::previewPalette(a),s.params,
                  unsigned(s.seed),std::min(unsigned(s.octaves),a.octaves),request.radius,request.camera.shape};
    static_assert(std::size(isolith::materials::properties)==19);
    size_t i=0;
    for(const auto& item:isolith::materials::properties)
        data.params[i++]=a.params.*item.member;
    for(int j=0;j<3;j++) data.deposits[j]=a.deposits[j]?1.f:0.f;
    return data;
}

class PreviewPass {
    rhi::gpuTexture volume,interactive,output;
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
        const bool changed=!bake || p7a!=nextP7 || std::memcmp(&data,&target,sizeof data)!=0;
        if(changed) {
            // A new revision always shades a complete low-resolution atlas in
            // this command list. Never publish strips from superseded drafts.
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
            create(interactive,quick,quick,DXGI_FORMAT_R16G16B16A16_FLOAT,"Interactive material draft");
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
        constexpr int strip=atlas/4;
        static_assert(strip%8==0 && quick%8==0 && strip*atlas==quick*quick);
        const bool refine=!changed && q.rows<atlas;
        const bool full=!changed && q.rows+strip>=atlas;
        const Constants dataAndView{data,q.camera,float(width),float(height),float(changed?quick:atlas)};
        auto cb=buffers.allocate(frame,sizeof dataAndView);
        std::memcpy(cb.cpuAddress,&dataAndView,sizeof dataAndView);
        auto* cmd=list.getGraphicsCommandList();
        cmd->SetComputeRootSignature(manager.getGlobalRootSignature());
        list.bindComputeBindlessHeaps(device.getRegistry()->getHeap());
        list.setComputeRootConstantBufferView(4,cb.gpuAddress);
        if(changed || refine) {
            auto& samples=changed?interactive:volume;
            list.transitionBarrier(&samples,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.setMarker(90,190,170,"Geology preview sample");
            list.setPipelineState(bake);
            const unsigned inputs[]={0,0,samples.getUav().index,unsigned(q.rows)};
            list.pushComputeConstants(inputs);
            list.dispatch((changed?quick:atlas)/8,(changed?quick:strip)/8,1);
            if(refine) q.rows+=strip;
            list.transitionBarrier(&samples,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if(refine && !full) {
                if(shown==q.camera) return;
                // The partially refined atlas stays private until complete.
                Constants coarse=dataAndView;
                coarse.atlasSize=float(quick);
                auto lightCB=buffers.allocate(frame,sizeof coarse);
                std::memcpy(lightCB.cpuAddress,&coarse,sizeof coarse);
                list.setComputeRootConstantBufferView(4,lightCB.gpuAddress);
            }
            if(full) LOG_INFO("[Material preview] {} {} octaves={} radius={} frame={} x={} y={} width={}",
                q.asset.name,p7a?"P7a":"P14b",target.octaves,target.radius,q.frame,q.x,q.y,q.widthPixels);
        }
        list.transitionBarrier(&output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list.setPipelineState(light);
        const unsigned inputs[]={(full?volume:interactive).getSrv().index,0,output.getUav().index,0};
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
        interactive.destroy();
        bake=light=nullptr;
        request={};
    }
};
}
