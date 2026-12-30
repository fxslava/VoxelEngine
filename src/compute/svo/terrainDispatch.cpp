#include "core/vgTrace.h"
#include "compute/svo/terrainTiming.h"
#include "compute/svo/terrainAuthoring.h"
#include "kernels/terrainBrushParams.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#ifdef VOXEL_DX12_ONLY
#include <d3d12.h>
#include "core/resourceTrace.h"
#include <d3dcompiler.h>
#include "dxcompute/workerTimestamps.h"
#include "core/graphicsOptions.h"
#include <wrl/client.h>
#ifdef ISOLITH_BUILT_BRUSH
#include "terrainHeight.inc"
#include "terrainBrush.inc"
#endif
#else
#include "compute/cudaManager.h"
#endif

namespace compute::svo {
namespace {
constexpr unsigned brick=32768, outputCapacity=brick*(1+sizeof(float));
// A one-cell stencil reads six faces, not six complete neighbors. Keep
// Clay's byte and residual layout and append faces for both surface sweeps.
constexpr unsigned face=32*32, inputCapacity=outputCapacity+6*face;
static_assert(inputCapacity<=7*brick);
using Parameters=TerrainBrushParams;
static_assert(unsigned(TerrainTool::Smooth)==2 && unsigned(TerrainTool::Stamp)==7 &&
              unsigned(TerrainTool::Add)==8 && unsigned(TerrainTool::Deflate)==11 &&
              unsigned(TerrainTool::ClayBuild)==12);

void pack(uint8_t* dst,const TerrainKernelInput& cmd,unsigned size) {
    if(size<outputCapacity) {
        std::memcpy(dst,cmd.input,size);
        return;
    }
    std::memcpy(dst,cmd.input,brick);
    if(cmd.residual) std::memcpy(dst+brick,cmd.residual,brick*sizeof(float));
    else std::memset(dst+brick,0,brick*sizeof(float));
    if(size==inputCapacity) for(unsigned f=0;f<6;++f) {
        auto* halo=dst+outputCapacity+face*f;
        if(!(cmd.neighbors&(1u<<f))) {
            std::memset(halo,0,face);
            continue;
        }
        const auto* neighbor=cmd.input+brick*(1+f);
        const unsigned edge=(f&1)?0:31;
        for(unsigned j=0;j<face;++j) {
            const unsigned index=f<2 ? edge+32*j : f<4 ? j+1024*edge :
                j%32+32*edge+1024*(j/32);
            halo[j]=neighbor[index];
        }
    }
}
void unpack(const TerrainKernelInput& cmd,const uint8_t* src,unsigned size) {
    if(size==outputCapacity && cmd.residual) std::memcpy(cmd.residual,src+brick,brick*sizeof(float));
    std::memcpy(cmd.output,src,(std::min)(size,brick));
}

#ifdef VOXEL_DX12_ONLY
using Microsoft::WRL::ComPtr;
struct Worker {
    explicit Worker(void* native):device(static_cast<ID3D12Device*>(native)){}
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> program[2];
    ComPtr<ID3D12Resource> input,output,readback;
    ComPtr<ID3D12DescriptorHeap> heap;
    ComPtr<ID3D12Resource> texture;
    ComPtr<ID3D12Fence> fence;
    uint64_t signal=0;
    dxcompute::WorkerTimestamps timestamps;
    unsigned batchLimit=1;
    bool buffer(ComPtr<ID3D12Resource>& resource,D3D12_HEAP_TYPE type,unsigned size,
                D3D12_RESOURCE_STATES state,D3D12_RESOURCE_FLAGS flags=D3D12_RESOURCE_FLAG_NONE) {
        D3D12_HEAP_PROPERTIES properties{};
        properties.Type=type;
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width=size;
        d.Height=d.SampleDesc.Count=d.DepthOrArraySize=d.MipLevels=1;
        d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        d.Flags=flags;
        const bool ok = SUCCEEDED(device->CreateCommittedResource(&properties,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,
                                                        IID_PPV_ARGS(&resource)));
        if (ok) resourceTrace::track(resource.Get(), "Brush");
        return ok;
    }
    bool init() {
        vgtrace::Scope allocation("Brush queue and resources");
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type=D3D12_COMMAND_LIST_TYPE_COMPUTE;
        if(FAILED(device->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue))) ||
           FAILED(device->CreateCommandAllocator(desc.Type,IID_PPV_ARGS(&allocator))) ||
           FAILED(device->CreateCommandList(0,desc.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&list))) ||
           FAILED(list->Close()) || FAILED(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence))) ||
           !buffer(input,D3D12_HEAP_TYPE_UPLOAD,inputCapacity*batchLimit,D3D12_RESOURCE_STATE_GENERIC_READ) ||
           !buffer(output,D3D12_HEAP_TYPE_DEFAULT,outputCapacity*batchLimit,D3D12_RESOURCE_STATE_COMMON,
                   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
           !buffer(readback,D3D12_HEAP_TYPE_READBACK,outputCapacity*batchLimit,D3D12_RESOURCE_STATE_COPY_DEST)) return false;
        D3D12_DESCRIPTOR_HEAP_DESC info{};
        info.Type=D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        info.NumDescriptors=1;
        info.Flags=D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if(FAILED(device->CreateDescriptorHeap(&info,IID_PPV_ARGS(&heap)))) return false;
        bindTexture(); // valid null SRV for an unmasked dispatch
        D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV,1,1,0,0};
        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues=sizeof(Parameters)/4;
        params[1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[3].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[3].DescriptorTable={1,&range};
        D3D12_ROOT_SIGNATURE_DESC signature{};
        signature.NumParameters=4;
        signature.pParameters=params;
        ComPtr<ID3DBlob> blob;
        return SUCCEEDED(D3D12SerializeRootSignature(&signature,D3D_ROOT_SIGNATURE_VERSION_1,&blob,nullptr)) &&
               SUCCEEDED(device->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
    }
    void bindTexture() {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format=DXGI_FORMAT_R16_UNORM;
        srv.ViewDimension=D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels=1;
        device->CreateShaderResourceView(texture.Get(),&srv,heap->GetCPUDescriptorHandleForHeapStart());
    }
    bool upload(const AlphaMask& mask,ComPtr<ID3D12Resource>& staging) {
        texture.Reset();
        D3D12_HEAP_PROPERTIES properties{};
        properties.Type=D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width=mask.width;
        d.Height=mask.height;
        d.SampleDesc.Count=d.DepthOrArraySize=d.MipLevels=1;
        d.Format=DXGI_FORMAT_R16_UNORM;
        if(FAILED(device->CreateCommittedResource(&properties,D3D12_HEAP_FLAG_NONE,&d,
                  D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&texture)))) return false;
        resourceTrace::track(texture.Get(), "Brush mask");
        D3D12_TEXTURE_COPY_LOCATION src{},dst{};
        src.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        UINT64 bytes=0;
        device->GetCopyableFootprints(&d,0,1,0,&src.PlacedFootprint,nullptr,nullptr,&bytes);
        if(!buffer(staging,D3D12_HEAP_TYPE_UPLOAD,unsigned(bytes),D3D12_RESOURCE_STATE_GENERIC_READ)) return false;
        void* data=nullptr;
        D3D12_RANGE empty{};
        if(FAILED(staging->Map(0,&empty,&data))) return false;
        for(unsigned row=0;row<mask.height;++row)
            std::memcpy(static_cast<uint8_t*>(data)+row*src.PlacedFootprint.Footprint.RowPitch,
                        mask.pixels.data()+row*mask.width,mask.width*sizeof(uint16_t));
        staging->Unmap(0,nullptr);
        src.pResource=staging.Get();
        dst.pResource=texture.Get();
        dst.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        list->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition={texture.Get(),0,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        list->ResourceBarrier(1,&barrier);
        bindTexture();
        return true;
    }
    bool compile(bool height) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature=root.Get();
#ifdef ISOLITH_BUILT_BRUSH
        if(height) pso.CS={terrainHeightBytecode,sizeof(terrainHeightBytecode)};
        else pso.CS={terrainBrushBytecode,sizeof(terrainBrushBytecode)};
#else
        vgtrace::Scope compiler("Brush HLSL compile",height);
        wchar_t exe[32768];
        auto len=GetModuleFileNameW(nullptr,exe,32768);
        if(!len || len>=32768) return false;
        auto path=std::filesystem::path(exe).parent_path()/"shaders"/(height?"terrainHeight.hlsl":"terrainBrush.hlsl");
        ComPtr<ID3DBlob> blob,errors;
        if(FAILED(D3DCompileFromFile(path.c_str(),nullptr,D3D_COMPILE_STANDARD_FILE_INCLUDE,
                  height?"terrain_height_brush":"terrain_voxel_brush","cs_5_1",
                  D3DCOMPILE_ENABLE_STRICTNESS,0,&blob,&errors))) {
            if(errors) OutputDebugStringA(static_cast<const char*>(errors->GetBufferPointer()));
            return false;
        }
        compiler.finish();
        pso.CS={blob->GetBufferPointer(),blob->GetBufferSize()};
#endif
        vgtrace::Scope pipeline("Brush pipeline creation");
        return SUCCEEDED(device->CreateComputePipelineState(&pso,IID_PPV_ARGS(&program[height])));
    }
    bool run(const TerrainKernelInput* cmds,unsigned count,Parameters p,unsigned bytesIn,unsigned bytesOut) {
        const auto& cmd=cmds[0];
        if((!root && !init()) || (!program[cmd.height] && !compile(cmd.height))) return false;
        void* data=nullptr;
        D3D12_RANGE empty{};
        vgtrace::Scope uploadSpan("Brush upload",bytesIn*count);
        if(FAILED(input->Map(0,&empty,&data))) return false;
        for(unsigned i=0;i<count;++i)
            pack(static_cast<uint8_t*>(data)+i*bytesIn,cmds[i],bytesIn);
        D3D12_RANGE written{0,bytesIn*count};
        input->Unmap(0,&written);
        uploadSpan.finish();
        if(FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(),program[cmd.height].Get()))) return false;
        ComPtr<ID3D12Resource> staging; // retain upload through the fence below
        const auto& alpha=cmd.dab.projection.alpha;
        if(alpha && cached.lock()!=alpha) {
            if(!upload(*alpha,staging)) return false;
            cached=alpha;
        }
        ID3D12DescriptorHeap* heaps[]={heap.Get()};
        list->SetDescriptorHeaps(1,heaps);
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRootDescriptorTable(3,heap->GetGPUDescriptorHandleForHeapStart());
        // One dab, one alpha, disjoint brick ranges. The transition after
        // the last dispatch orders all writes before a single readback.
        timestamps.begin(queue.Get(),list.Get());
        for(unsigned i=0;i<count;++i) {
            const auto& c=cmds[i];
            p.ox=c.origin.x; p.oy=c.origin.y; p.oz=c.origin.z;
            p.neighbors=c.neighbors; p.bottom=c.bottom;
            list->SetComputeRoot32BitConstants(0,sizeof(p)/4,&p,0);
            list->SetComputeRootShaderResourceView(1,input->GetGPUVirtualAddress()+i*bytesIn);
            list->SetComputeRootUnorderedAccessView(2,output->GetGPUVirtualAddress()+i*bytesOut);
            list->Dispatch(cmd.height?4:32,1,1);
        }
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition={output.Get(),0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1,&barrier);
        list->CopyBufferRegion(readback.Get(),0,output.Get(),0,bytesOut*count);
        timestamps.resolve(list.Get());
        if(FAILED(list->Close())) return false;
        ID3D12CommandList* batch[]{list.Get()};
        vgtrace::mark("Brush bricks",count);
        vgtrace::mark("Brush submit",signal+1);
        queue->ExecuteCommandLists(1,batch);
        if(FAILED(queue->Signal(fence.Get(),++signal))) return false;
        {
            TerrainStageTimer timer(terrainTiming.dispatchWait);
            vgtrace::Scope wait("Brush fence",signal);
            if(FAILED(fence->SetEventOnCompletion(signal,nullptr)) || fence->GetCompletedValue()!=signal) return false;
        }
        timestamps.retire("GPU Brush",cmd.height?"Height kernel + copy":"Voxel kernel + copy",signal);
        D3D12_RANGE read{0,bytesOut*count};
        vgtrace::Scope download("Brush readback",bytesOut*count);
        if(FAILED(readback->Map(0,&read,&data))) return false;
        for(unsigned i=0;i<count;++i)
            unpack(cmds[i],static_cast<const uint8_t*>(data)+i*bytesOut,bytesOut);
        readback->Unmap(0,&empty);
        return true;
    }
#else
struct Current {
    bool active;
    explicit Current(CUcontext c):active(c && cuCtxPushCurrent(c)==CUDA_SUCCESS){}
    ~Current() { if(active) { CUcontext ignored; cuCtxPopCurrent(&ignored); } }
};
struct Worker {
    CudaManager* manager;
    CUcontext context;
    CUstream stream=nullptr;
    CUfunction kernel[2]{};
    CUdeviceptr input=0;
    CUarray texture=nullptr;
    CUtexObject view=0;
    void* staging=nullptr;
    explicit Worker(void* native):manager(static_cast<CudaManager*>(native)),context(manager->getContext()){}
    ~Worker() {
        Current ctx(context);
        if(!ctx.active) return;
        if(stream) cuStreamSynchronize(stream);
        releaseTexture();
        if(staging) cuMemFreeHost(staging);
        if(input) cuMemFree(input);
        if(stream) cuStreamDestroy(stream);
    }
    void releaseTexture() {
        if(view) cuTexObjectDestroy(view);
        if(texture) cuArrayDestroy(texture);
        view=0;
        texture=nullptr;
    }
    bool upload(const AlphaMask& mask) {
        releaseTexture();
        CUDA_ARRAY_DESCRIPTOR d{};
        d.Width=mask.width;
        d.Height=mask.height;
        d.Format=CU_AD_FORMAT_UNSIGNED_INT16;
        d.NumChannels=1;
        if(cuArrayCreate(&texture,&d)!=CUDA_SUCCESS) return false;
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType=CU_MEMORYTYPE_HOST;
        copy.srcHost=mask.pixels.data();
        copy.srcPitch=copy.WidthInBytes=mask.width*sizeof(uint16_t);
        copy.Height=mask.height;
        copy.dstMemoryType=CU_MEMORYTYPE_ARRAY;
        copy.dstArray=texture;
        if(cuMemcpy2D(&copy)!=CUDA_SUCCESS) return false;
        CUDA_RESOURCE_DESC resource{};
        resource.resType=CU_RESOURCE_TYPE_ARRAY;
        resource.res.array.hArray=texture;
        CUDA_TEXTURE_DESC sampler{};
        sampler.addressMode[0]=sampler.addressMode[1]=CU_TR_ADDRESS_MODE_CLAMP;
        sampler.filterMode=CU_TR_FILTER_MODE_POINT;
        return cuTexObjectCreate(&view,&resource,&sampler,nullptr)==CUDA_SUCCESS;
    }
    bool run(const TerrainKernelInput& cmd,Parameters p,unsigned bytesIn,unsigned bytesOut) {
        Current ctx(context);
        if(!ctx.active) return false;
        auto& fn=kernel[cmd.height];
        if(!fn) {
            auto module=manager->loadFatbin("shaders/composite.ptx");
            if(!module) return false;
            fn=manager->getKernel(module,cmd.height?"terrain_height_brush":"terrain_voxel_brush");
            if(!fn) return false;
        }
        if(!stream && (cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING)!=CUDA_SUCCESS ||
           cuMemAlloc(&input,inputCapacity+outputCapacity)!=CUDA_SUCCESS ||
           cuMemAllocHost(&staging,inputCapacity+outputCapacity)!=CUDA_SUCCESS)) return false;
        auto output=input+inputCapacity;
        auto* host=static_cast<uint8_t*>(staging)+inputCapacity;
        const auto& alpha=cmd.dab.projection.alpha;
        if(alpha && cached.lock()!=alpha) {
            if(!upload(*alpha)) return false;
            cached=alpha;
        }
        pack(static_cast<uint8_t*>(staging),cmd,bytesIn);
        void* args[]={&input,&output,&p,&view};
        if(cuMemcpyHtoDAsync(input,staging,bytesIn,stream)!=CUDA_SUCCESS ||
           cuLaunchKernel(fn,cmd.height?4:128,1,1,256,1,1,0,stream,args,nullptr)!=CUDA_SUCCESS ||
           cuMemcpyDtoHAsync(host,output,bytesOut,stream)!=CUDA_SUCCESS) return false;
        {
            TerrainStageTimer timer(terrainTiming.dispatchWait);
            if(cuStreamSynchronize(stream)!=CUDA_SUCCESS) return false;
        }
        unpack(cmd,host,bytesOut);
        return true;
    }
#endif
    // A worker serializes all dabs and waits on its own queue. One immutable
    // resident texture is enough, independent of the number of library entries.
    std::weak_ptr<const AlphaMask> cached;
    std::mutex guard;
    bool failed=false;
    bool execute(const TerrainKernelInput* cmds,unsigned count) {
        if(!cmds || !count) return false;
        const auto& cmd=cmds[0];
        terrainTiming.dispatches+=count;
        vgtrace::Scope dispatchSpan("Brush dispatch",count);
        TerrainStageTimer timer(terrainTiming.dispatch);
        std::lock_guard lock(guard);
        if(failed || !(cmd.pitch>0)) return false;
#ifdef VOXEL_DX12_ONLY
        if(count>batchLimit) return false;
#endif
        for(unsigned i=0;i<count;++i) {
            const auto& c=cmds[i];
            if(!c.input || !c.output || c.height!=cmd.height || c.pitch!=cmd.pitch ||
               c.dab.tool!=cmd.dab.tool || c.dab.surfaceClay!=cmd.dab.surfaceClay ||
               c.dab.projection.alpha!=cmd.dab.projection.alpha) return false;
        }
        const auto& d=cmd.dab;
        const auto& o=cmd.origin;
        const auto& a=d.projection;
        const bool clay=d.tool==TerrainTool::ClayBuild;
        const bool ellipsoid=!cmd.height && a.ellipsoid;
        if(!(d.radius>0) || (clay && cmd.height) || ((ellipsoid || a.alpha) && !(a.depth>0))) return false;
        Parameters p{};
        p.ox=o.x; p.oy=o.y; p.oz=o.z; p.pitch=cmd.pitch;
        p.cx=d.center.x; p.cy=d.center.y; p.cz=d.center.z; p.radius=d.radius;
        p.strength=(cmd.height || clay) ? std::abs(d.strength) : (std::min)(1.f,std::abs(d.strength));
        p.hardness=d.hardness; p.falloff=d.falloff;
        p.reference=d.reference; p.frequency=d.frequency;
        p.polarity=(d.invert!=(d.strength<0))?-1.f:1.f;
        // Opcode 13 is private to the kernels. The persisted tool remains ClayBuild.
        const bool surface=clay && d.surfaceClay;
        p.tool=surface ? 13u : uint32_t(d.tool); p.square=d.square && !ellipsoid;
        p.neighbors=cmd.neighbors; p.bottom=cmd.bottom;
        p.invRadiusSq=1.f/(d.radius*d.radius);
        if(ellipsoid || a.alpha) {
            p.nx=a.normal.x; p.ny=a.normal.y; p.nz=a.normal.z;
            p.depth=d.radius*a.depth;
            if(ellipsoid) p.axialWarp=1.f/(a.depth*a.depth)-1.f;
        }
        if(a.alpha) {
            p.width=a.alpha->width; p.height=a.alpha->height;
            if(!p.width || !p.height || p.width>2048 || p.height>2048 ||
               p.width*p.height!=a.alpha->pixels.size() || !(a.scale>0)) return false;
            float angle=a.rotation*(3.141592653589793f/180.f);
            if(!a.mapping.valid() || !std::isfinite(a.rotation)) return false;
            float uv=.5f/(a.scale*(a.mapping.world?1.f:d.radius));
            p.cosScale=uv*std::cos(angle); p.sinScale=uv*std::sin(angle);
            TerrainPoint u,v;
            a.axes(u,v);
            p.tx=u.x; p.ty=u.y; p.tz=u.z;
            p.bx=v.x; p.by=v.y; p.bz=v.z;
            if(a.mapping.world) {
                p.worldMapping=1;
                p.offsetU=a.mapping.offset[0];
                p.offsetV=a.mapping.offset[1];
            }
            p.gain=a.inverted ? -a.intensity : a.intensity;
            p.bias=a.inverted ? a.intensity : 0.f;
        }
        // A failed command never switches to a software path or reuses in-flight scratch.
        failed=true;
        const bool smooth=d.tool==TerrainTool::Smooth;
        const unsigned bytesOut=cmd.height?1024*4:((clay || smooth)?outputCapacity:brick);
        const unsigned bytesIn=cmd.height?1152*4:((smooth || surface)?inputCapacity:bytesOut);
#ifdef VOXEL_DX12_ONLY
        if(!run(cmds,count,p,bytesIn,bytesOut)) return false;
#else
        if(!run(cmd,p,bytesIn,bytesOut)) return false;
#endif
        failed=false;
        return true;
    }
};
}
TerrainDispatch makeTerrainDispatch(void* device, bool integratedProfile) {
    if(!device) return [](const TerrainKernelInput&){return false;};
    auto worker=std::make_shared<Worker>(device);
#ifdef VOXEL_DX12_ONLY
    const auto limit=core::graphicsOption("ISOLITH_BRUSH_BATCH",integratedProfile?TerrainDabBatch::maxBricks:1u,
                                          1,TerrainDabBatch::maxBricks);
    const auto heightLimit=core::graphicsOption("ISOLITH_HEIGHT_BATCH",limit,1,TerrainDabBatch::maxBricks);
    worker->batchLimit=(std::max)(limit,heightLimit);
#ifdef ISOLITH_BUILT_BRUSH
    // At editor initialization, before a preview can depend on this queue.
    // This does not dispatch a dummy stroke or change the measurement start.
    if(!worker->init() || !worker->compile(false)) worker->failed=true;
#endif
    if(worker->batchLimit>1) return TerrainDabBatch{limit,[worker](const TerrainKernelInput* cmds,unsigned count) {
        return worker->execute(cmds,count);
    },heightLimit};
#else
    (void)integratedProfile;
#endif
    return [worker](const TerrainKernelInput& cmd) { return worker->execute(&cmd,1); };
}
} // namespace compute::svo
