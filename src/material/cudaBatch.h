#pragma once
#include "contract.h"
#include "rhi/dxHelper.h"
#include <cuda.h>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace wave6 {
// One persistent decoder per editor CUDA context. D3D12 publication is owned by
// the caller. Compact output is in job order, independently of physical slots.
class CudaBatch {
    CUcontext context{};
    CUmodule module{};
    CUfunction decode{};
    CUstream stream{};
    CUevent start{}, stop{};
    CUdeviceptr atlas{}, jobs{}, output{};
    size_t atlasBytes{}, jobBytes{}, outputBytes{};
    std::vector<Update> ranges;

    static void check(CUresult rc, const char* stage) {
        if (rc==CUDA_SUCCESS) return;
        const char* msg=nullptr;
        cuGetErrorString(rc,&msg);
        throw std::runtime_error(std::string("Wave 6 CUDA ")+stage+": "+(msg?msg:"unknown driver error"));
    }
    void initialize() {
        CUcontext current{};
        check(cuCtxGetCurrent(&current),"current context");
        if (!current || (context && context!=current))
            throw std::runtime_error("Wave 6 requires its editor CUDA context");
        context=current;
        if (!module) {
            auto path=std::filesystem::path(core::getAssetFullPath(L"shaders/w6Material.ptx"));
            check(cuModuleLoad(&module,path.string().c_str()),"load w6Material.ptx");
        }
        if (!decode) check(cuModuleGetFunction(&decode,module,"w6_material"),"find kernel");
        if (!stream) check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create stream");
        if (!start) check(cuEventCreate(&start,CU_EVENT_DEFAULT),"create start");
        if (!stop) check(cuEventCreate(&stop,CU_EVENT_DEFAULT),"create stop");
    }
    static void resize(CUdeviceptr& p, size_t& allocated, size_t required) {
        if (allocated==required) return;
        if (p) check(cuMemFree(p),"release buffer");
        p=0; allocated=0;
        check(cuMemAlloc(&p,required),"reserve buffer");
        allocated=required;
    }
    void upload(const Batch& b) {
        if (!b.features || !b.halfCapacity || (b.updateCount && !b.updates))
            throw std::invalid_argument("Invalid latent atlas");
        size_t bytes=size_t(b.halfCapacity)*2;
        if (bytes!=atlasBytes) {
            resize(atlas,atlasBytes,bytes);
            // A new context can receive a partially warm host mirror.
            check(cuMemcpyHtoDAsync(atlas,b.features,bytes,stream),"initialize latent mirror");
            return;
        }
        if (!b.updateCount) return;
        ranges.assign(b.updates,b.updates+b.updateCount);
        std::sort(ranges.begin(),ranges.end(),[](Update a,Update b){return a.first<b.first;});
        for (size_t i=0;i<ranges.size();) {
            U first=ranges[i].first, end=first;
            do {
                Update u=ranges[i++];
                if (u.first>b.halfCapacity || u.count>b.halfCapacity-u.first)
                    throw std::out_of_range("Wave 6 latent update outside mirror");
                end=(std::max)(end,u.first+u.count);
            } while(i<ranges.size() && ranges[i].first<=end);
            if(end>first) check(cuMemcpyHtoDAsync(atlas+size_t(first)*2,b.features+first,
                                                  size_t(end-first)*2,stream),"patch latent mirror");
        }
    }
public:
    CudaBatch()=default;
    CudaBatch(const CudaBatch&)=delete;
    CudaBatch& operator=(const CudaBatch&)=delete;
    ~CudaBatch() {
        // A destroyed context has already reclaimed all of its allocations.
        if (!context || cuCtxPushCurrent(context)!=CUDA_SUCCESS) return;
        if (stream) cuStreamSynchronize(stream);
        if (jobs) cuMemFree(jobs);
        if (output) cuMemFree(output);
        if (atlas) cuMemFree(atlas);
        if (start) cuEventDestroy(start);
        if (stop) cuEventDestroy(stop);
        if (stream) cuStreamDestroy(stream);
        if (module) cuModuleUnload(module);
        CUcontext ignored{};
        cuCtxPopCurrent(&ignored);
    }
    size_t physicalBytes() const { return atlasBytes+jobBytes+outputBytes; }
    float run(const Batch& b, Sample* compactOutput) {
        if (!b.count && !b.updateCount) return 0.f;
        if (b.count && (!b.jobs || !compactOutput)) throw std::invalid_argument("Missing CUDA batch storage");
        for (U i=0;i<b.count;++i) {
            const Job& j=b.jobs[i];
            if (j.key.lod<-4 || j.key.lod>3 || j.latentLod<5 || j.latentLod>7 ||
                (j.components!=32 && j.components!=256)) throw std::invalid_argument("Invalid CUDA job");
            const auto capacity=b.halfCapacity/j.components;
            for (auto v:j.surface) if(v>=capacity) throw std::out_of_range("CUDA surface corner");
            for (auto v:j.solid) if(v>=capacity) throw std::out_of_range("CUDA solid corner");
        }
        initialize();
        // Keep input/output scratch to a high water mark rounded to 256 jobs.
        const size_t capacity=(size_t(b.count)+255)&~size_t(255);
        if (capacity*sizeof(Job)>jobBytes) resize(jobs,jobBytes,capacity*sizeof(Job));
        if (capacity*1024>outputBytes) resize(output,outputBytes,capacity*1024);
        try {
            upload(b);
            if (!b.count) {
                check(cuStreamSynchronize(stream),"retire updates");
                return 0.f;
            }
            check(cuMemcpyHtoDAsync(jobs,b.jobs,b.count*sizeof(Job),stream),"upload jobs");
            void* args[]={&jobs,&atlas,&output};
            check(cuEventRecord(start,stream),"begin timing");
            check(cuLaunchKernel(decode,b.count,1,1,64,1,1,0,stream,args,nullptr),"decode");
            check(cuEventRecord(stop,stream),"end timing");
            check(cuMemcpyDtoHAsync(compactOutput,output,size_t(b.count)*1024,stream),"read compact bricks");
            check(cuStreamSynchronize(stream),"retire batch");
            float ms=0;
            check(cuEventElapsedTime(&ms,start,stop),"decode timing");
            return ms*1000.f;
        } catch (...) {
            cuStreamSynchronize(stream);
            throw;
        }
    }
};
}
