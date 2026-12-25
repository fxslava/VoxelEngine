#include "compute/svo/terrainTiming.h"
#include "compute/svo/terrainAuthoring.h"
#include <cstring>
#include <mutex>
#ifdef VOXEL_DX12_ONLY
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#else
#include "compute/cudaManager.h"
#endif

namespace compute::svo {
namespace {
constexpr unsigned brick=32768, inputCapacity=7*brick;
// Matches both cs_5_1 root constants and the PTX by-value argument.
struct Parameters {
    float ox,oy,oz,pitch,cx,cy,cz,radius,strength,hardness,falloff,reference,frequency,polarity;
    uint32_t tool,square,neighbors;
    float bottom;
};
static_assert(sizeof(Parameters)==18*4);
static_assert(unsigned(TerrainTool::Smooth)==2 && unsigned(TerrainTool::Stamp)==7 &&
              unsigned(TerrainTool::Add)==8 && unsigned(TerrainTool::Deflate)==11);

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
    ComPtr<ID3D12Fence> fence;
    uint64_t signal=0;
    bool buffer(ComPtr<ID3D12Resource>& resource,D3D12_HEAP_TYPE type,unsigned size,
                D3D12_RESOURCE_STATES state,D3D12_RESOURCE_FLAGS flags=D3D12_RESOURCE_FLAG_NONE) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type=type;
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width=size;
        d.Height=d.SampleDesc.Count=d.DepthOrArraySize=d.MipLevels=1;
        d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        d.Flags=flags;
        return SUCCEEDED(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,
                                                        IID_PPV_ARGS(&resource)));
    }
    bool init() {
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type=D3D12_COMMAND_LIST_TYPE_COMPUTE;
        if(FAILED(device->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue))) ||
           FAILED(device->CreateCommandAllocator(desc.Type,IID_PPV_ARGS(&allocator))) ||
           FAILED(device->CreateCommandList(0,desc.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&list))) ||
           FAILED(list->Close()) || FAILED(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence))) ||
           !buffer(input,D3D12_HEAP_TYPE_UPLOAD,inputCapacity,D3D12_RESOURCE_STATE_GENERIC_READ) ||
           !buffer(output,D3D12_HEAP_TYPE_DEFAULT,brick,D3D12_RESOURCE_STATE_COMMON,
                   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
           !buffer(readback,D3D12_HEAP_TYPE_READBACK,brick,D3D12_RESOURCE_STATE_COPY_DEST)) return false;
        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues=18;
        params[1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
        D3D12_ROOT_SIGNATURE_DESC signature{};
        signature.NumParameters=3;
        signature.pParameters=params;
        ComPtr<ID3DBlob> blob;
        return SUCCEEDED(D3D12SerializeRootSignature(&signature,D3D_ROOT_SIGNATURE_VERSION_1,&blob,nullptr)) &&
               SUCCEEDED(device->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
    }
    bool compile(bool height) {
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
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature=root.Get();
        pso.CS={blob->GetBufferPointer(),blob->GetBufferSize()};
        return SUCCEEDED(device->CreateComputePipelineState(&pso,IID_PPV_ARGS(&program[height])));
    }
    bool run(const TerrainKernelInput& cmd,Parameters p,unsigned bytesIn,unsigned bytesOut) {
        if((!root && !init()) || (!program[cmd.height] && !compile(cmd.height))) return false;
        void* data=nullptr;
        D3D12_RANGE empty{};
        if(FAILED(input->Map(0,&empty,&data))) return false;
        std::memcpy(data,cmd.input,bytesIn);
        D3D12_RANGE written{0,bytesIn};
        input->Unmap(0,&written);
        if(FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(),program[cmd.height].Get()))) return false;
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRoot32BitConstants(0,18,&p,0);
        list->SetComputeRootShaderResourceView(1,input->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(2,output->GetGPUVirtualAddress());
        // A buffer decays back to COMMON after completion. This dispatch promotes
        // it to UAV, then a transition orders all writes before the readback copy.
        list->Dispatch(cmd.height?4:32,1,1);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition={output.Get(),0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1,&barrier);
        list->CopyBufferRegion(readback.Get(),0,output.Get(),0,bytesOut);
        if(FAILED(list->Close())) return false;
        ID3D12CommandList* batch[]{list.Get()};
        queue->ExecuteCommandLists(1,batch);
        if(FAILED(queue->Signal(fence.Get(),++signal))) return false;
        {
            TerrainStageTimer timer(terrainTiming.dispatchWait);
            if(FAILED(fence->SetEventOnCompletion(signal,nullptr)) || fence->GetCompletedValue()!=signal) return false;
        }
        D3D12_RANGE read{0,bytesOut};
        if(FAILED(readback->Map(0,&read,&data))) return false;
        std::memcpy(cmd.output,data,bytesOut);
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
    void* staging=nullptr;
    explicit Worker(void* native):manager(static_cast<CudaManager*>(native)),context(manager->getContext()){}
    ~Worker() {
        Current ctx(context);
        if(!ctx.active) return;
        if(stream) cuStreamSynchronize(stream);
        if(staging) cuMemFreeHost(staging);
        if(input) cuMemFree(input);
        if(stream) cuStreamDestroy(stream);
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
           cuMemAlloc(&input,inputCapacity+brick)!=CUDA_SUCCESS ||
           cuMemAllocHost(&staging,inputCapacity+brick)!=CUDA_SUCCESS)) return false;
        auto output=input+inputCapacity;
        auto* host=static_cast<uint8_t*>(staging)+inputCapacity;
        std::memcpy(staging,cmd.input,bytesIn);
        void* args[]={&input,&output,&p};
        if(cuMemcpyHtoDAsync(input,staging,bytesIn,stream)!=CUDA_SUCCESS ||
           cuLaunchKernel(fn,cmd.height?4:128,1,1,256,1,1,0,stream,args,nullptr)!=CUDA_SUCCESS ||
           cuMemcpyDtoHAsync(host,output,bytesOut,stream)!=CUDA_SUCCESS) return false;
        {
            TerrainStageTimer timer(terrainTiming.dispatchWait);
            if(cuStreamSynchronize(stream)!=CUDA_SUCCESS) return false;
        }
        std::memcpy(cmd.output,host,bytesOut);
        return true;
    }
#endif
    std::mutex guard;
    bool failed=false;
    bool execute(const TerrainKernelInput& cmd) {
        ++terrainTiming.dispatches;
        TerrainStageTimer timer(terrainTiming.dispatch);
        std::lock_guard lock(guard);
        if(failed || !cmd.input || !cmd.output || !(cmd.pitch>0)) return false;
        const auto& d=cmd.dab;
        const auto& o=cmd.origin;
        Parameters p{o.x,o.y,o.z,cmd.pitch,d.center.x,d.center.y,d.center.z,d.radius,
            cmd.height?std::abs(d.strength):(std::min)(1.f,std::abs(d.strength)),
            d.hardness,d.falloff,d.reference,d.frequency,(d.invert!=(d.strength<0))?-1.f:1.f,
            uint32_t(d.tool),uint32_t(d.square),cmd.neighbors,cmd.bottom};
        // A failed command never switches to a software path or reuses in-flight scratch.
        failed=true;
        const unsigned bytesIn=cmd.height?1152*4:(d.tool==TerrainTool::Smooth?inputCapacity:brick);
        if(!run(cmd,p,bytesIn,cmd.height?1024*4:brick)) return false;
        failed=false;
        return true;
    }
};
}
TerrainDispatch makeTerrainDispatch(void* device) {
    if(!device) return [](const TerrainKernelInput&){return false;};
    return [worker=std::make_shared<Worker>(device)](const TerrainKernelInput& cmd) { return worker->execute(cmd); };
}
} // namespace compute::svo
