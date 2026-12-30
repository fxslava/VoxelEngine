#include "core/vgTrace.h"
#include "core/resourceTrace.h"
#include "compute/svo/terrainTiming.h"
#include "dxcompute/terrainSampler.h"
#include "dxcompute/workerTimestamps.h"
#include "dxcompute/density.h"
#include "core/logger.h"
#include <stdexcept>
#include <mutex>

namespace dxcompute {
namespace {
    using Microsoft::WRL::ComPtr;
    constexpr UINT64 stride = 33 * 33 * 33 * sizeof(uint32_t);
    void check(HRESULT hr, const char* operation) {
        if (FAILED(hr)) throw std::runtime_error("DX12 terrain sampler failure " + std::to_string(hr) +
            " at " + operation);
    }

}

class SamplerQueue {
    std::once_flag created;
    ComPtr<ID3D12CommandQueue> queue;
public:
    ID3D12CommandQueue* get(ID3D12Device* device) {
        std::call_once(created,[&] {
            D3D12_COMMAND_QUEUE_DESC desc{};
            desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            check(device->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue)),"CreateCommandQueue");
            queue->SetName(L"Private terrain sampler");
            LOG_INFO("[DX12] Created terrain sampler queue");
        });
        return queue.Get();
    }
};

ID3D12CommandQueue* submissionQueue(SamplerQueue& owner, ID3D12Device* device) {
    return owner.get(device);
}

std::shared_ptr<SamplerQueue> makeSamplerQueue() {
    return std::make_shared<SamplerQueue>();
}

namespace {
    struct Sampler {
        Density source;
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        ComPtr<ID3D12Fence> fence;
        ComPtr<ID3D12Resource> scratch, readback;
        UINT64 signal = 0;
        WorkerTimestamps timestamps;
        bool inFlight = false;

        void initialize(ID3D12Device* device, SamplerQueue& shared) {
            vgtrace::Scope allocation("Sampler queue and resources");
            queue = shared.get(device);
            const auto type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            check(device->CreateCommandAllocator(type,IID_PPV_ARGS(&allocator)),"CreateCommandAllocator");
            check(device->CreateCommandList(0,type,allocator.Get(),nullptr,IID_PPV_ARGS(&list)),"CreateCommandList");
            list->SetName(L"Private terrain density");
            check(list->Close(),"Close");
            check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"CreateFence");
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC d{};
            d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            d.Width = stride;
            d.Height = d.SampleDesc.Count = 1;
            d.DepthOrArraySize = d.MipLevels = 1;
            d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            check(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&d,
                  D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&scratch)),"CreateCommittedResource");
            heap.Type = D3D12_HEAP_TYPE_READBACK;
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            check(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&d,
                  D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&readback)),"CreateCommittedResource");
            resourceTrace::track(scratch.Get(), "Terrain sampler");
            resourceTrace::track(readback.Get(), "Terrain sampler");
        }

        bool sample(compute::svo::VoxelChunkKey key, uint8_t* dst, bool terrain, bool halo = false,
                    const uint8_t* overrideBase = nullptr) {
            // A failed Signal or wait leaves the submission unretired. A
            // queued request must never reset its allocator or remap its upload.
            if (inFlight || !dst || key.lod >= compute::svo::SVO_MAX_LODS) return false;
            vgtrace::Scope total("Sampler total",key.lod);
            vgtrace::Scope stage("Sampler stage",key.lod);
            const Page p{key.x,key.y,key.z,key.lod,0,0};
            uint64_t version;
            if (overrideBase) source.stageBakeBase(p,overrideBase);
            else if (!source.stage(p,version,halo,true,terrain)) return false;
            stage.finish();
            vgtrace::Scope record("Sampler record",key.lod);
            check(allocator->Reset(),"Reset");
            check(list->Reset(allocator.Get(),nullptr),"Reset");
            timestamps.begin(queue.Get(),list.Get());
            source.record(list.Get(), {p}, 0, scratch.Get());
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {scratch.Get(),0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_COPY_SOURCE};
            list->ResourceBarrier(1,&barrier);
            list->CopyResource(readback.Get(),scratch.Get());
            timestamps.resolve(list.Get());
            check(list->Close(),"Close");
            ID3D12CommandList* lists[]{list.Get()};
            record.finish();
            vgtrace::mark("Sampler submit",signal+1);
            inFlight = true;
            queue->ExecuteCommandLists(1,lists);
            check(queue->Signal(fence.Get(),++signal),"Signal");
            {
                ++compute::svo::terrainTiming.samples;
                compute::svo::TerrainStageTimer timer(compute::svo::terrainTiming.sampleWait);
                vgtrace::Scope wait("Sampler fence",signal);
                check(fence->SetEventOnCompletion(signal,nullptr),"SetEventOnCompletion");
            }
            if (fence->GetCompletedValue() != signal) throw std::runtime_error("DX12 sampler fence failed");
            inFlight = false;
            timestamps.retire("GPU Sampler","Density sample + copy",signal);
            void* mapped;
            vgtrace::Scope copy("Sampler readback",stride);
            check(readback->Map(0,nullptr,&mapped),"Map");
            auto* src = static_cast<const uint32_t*>(mapped);
            const unsigned edge=halo ? 33 : 32;
            for (unsigned y=0; y<edge; ++y)
                for (unsigned z=0; z<edge; ++z)
                    for (unsigned x=0; x<edge; ++x)
                        dst[x+edge*(z+edge*y)] = uint8_t(src[x+33*z+1089*y]);
            const D3D12_RANGE noWrites{};
            readback->Unmap(0,&noWrites);
            return true;
        }
    };
}

HaloSampler captureHaloSampler(const std::shared_ptr<SamplerQueue>& queue, ID3D12Device* device,
                                const entt::registry& scene, compute::svo::VoxelDataProvider* provider,
                                const compute::svo::CsgTree* model) {
    if (!device || !queue || !provider) return {};
    auto sampler = std::make_shared<Sampler>();
    sampler->source.captureContact(scene,model);
    sampler->source.setProvider(provider);
    return [sampler, queue, gpu=ComPtr<ID3D12Device>(device)](auto key, auto& samples) {
        if (!sampler->readback) {
            sampler->source.prepareContact(gpu.Get());
            sampler->initialize(gpu.Get(),*queue);
        }
        return sampler->sample(key,samples.data(),true,true);
    };
}

BakeCheck captureBakeCheck(const std::shared_ptr<SamplerQueue>& queue, ID3D12Device* device,
                           const entt::registry& scene, compute::svo::VoxelDataProvider* provider,
                           const compute::svo::CsgTree& remaining) {
    if (!device || !queue || !provider) return {};
    auto full=captureSampler(queue,device,scene,provider);
    auto after=std::make_shared<Sampler>();
    after->source.captureContact(scene,&remaining);
    return [full,after,queue,gpu=ComPtr<ID3D12Device>(device)](auto key,const uint8_t* baked) {
        if (!after->readback) {
            after->source.prepareContact(gpu.Get());
            after->initialize(gpu.Get(),*queue);
        }
        constexpr auto bytes=compute::svo::VoxelDataProvider::pageBytes;
        std::array<uint8_t,bytes> expected, actual;
        if(!full(key,expected.data()) || !after->sample(key,actual.data(),false,false,baked))
            throw std::runtime_error("Cannot validate the tentative bake against live density");
        for(size_t i=0;i<bytes;++i) if(expected[i]!=actual[i]) {
            LOG_INFO("[Bake] Split changes L{} page ({},{},{}) sample ({},{},{}) from {} to {}",
                     key.lod,key.x,key.y,key.z,i%32,i/1024,(i/32)%32,int(expected[i]),int(actual[i]));
            return false;
        }
        return true;
    };
}

TerrainSampler captureSampler(const std::shared_ptr<SamplerQueue>& queue, ID3D12Device* device,
                              const entt::registry& scene,
                              compute::svo::VoxelDataProvider* provider, bool includeTerrain,
                              bool includeProcedural, const compute::svo::CsgTree* bakeTree) {
    if (!device || !queue) return {};
    auto sampler = std::make_shared<Sampler>();
    sampler->source.initialize(device,scene);
    sampler->source.setProvider(provider);
    sampler->source.setIncludeProcedural(includeProcedural);
    if (bakeTree) sampler->source.setBakeTree(*bakeTree);
    // Lazy allocation. A cancelled or unused query needs no private queue.
    return [sampler, queue, gpu=ComPtr<ID3D12Device>(device), includeTerrain](auto key, uint8_t* dst) {
        if (!sampler->readback) sampler->initialize(gpu.Get(),*queue);
        return sampler->sample(key,dst,includeTerrain);
    };
}
}
