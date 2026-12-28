// Fixed descriptors and complete GPU stages, independent of Vista and raster.
// Wait once per trial after emission. The comparison readback is outside timing.
#include "dxcompute/density.h"
#include "dxcompute/mesh.h"
#include "core/logger.h"
#include "core/terrainVertex.h"
#include <chrono>
#include <fstream>
#include <filesystem>
#include <cstdio>

using namespace dxcompute;
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;
namespace {
void check(HRESULT hr) {
    if (FAILED(hr)) throw std::runtime_error("D3D12 HRESULT " + std::to_string(hr));
}
constexpr unsigned N = 64, capacity = 1200000, trials = 12;
constexpr uint64_t volume = N * 33ull * 33 * 33 * 4;
constexpr uint64_t argsBytes = N * sizeof(D3D12_DRAW_ARGUMENTS);

ComPtr<ID3D12Resource> buffer(ID3D12Device* d, UINT64 size, bool read = false) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = read ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (!read) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> result;
    check(d->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&desc,
          read ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON,
          nullptr,IID_PPV_ARGS(&result)));
    return result;
}
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("VgBench <new-output-directory>");
    const fs::path out(argv[1]);
    if (!fs::create_directories(out)) throw std::runtime_error("Use a fresh output directory");
    core::Logger::init();
    const auto scene = out / "fixture.scene";
    std::ofstream(scene) << R"({
      "format":"dx12engine.scene","version":1,"name":"Fixed 64",
      "voxelWorld":{"worldMin":[0,0,0],"worldMax":[256,32,256],"gridX":8,"gridY":1,"gridZ":8},
      "entities":[{"uuid":"1000000000000001","name":"Sphere","voxelNode":{"enabled":true},
        "transform":{"position":[128,-220,128]},"voxelPrimitive":{"kind":0},"voxelSphere":{"radius":251.25}}]})";
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(nullptr,D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&device)));
    auto* d = device.Get();
    ComPtr<ID3D12CommandQueue> queue;
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    check(d->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue)));
    ComPtr<ID3D12CommandAllocator> allocator;
    check(d->CreateCommandAllocator(desc.Type,IID_PPV_ARGS(&allocator)));
    ComPtr<ID3D12GraphicsCommandList> list;
    check(d->CreateCommandList(0,desc.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&list)));
    ComPtr<ID3D12Fence> fence;
    check(d->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));
    ComPtr<ID3D12QueryHeap> heap;
    D3D12_QUERY_HEAP_DESC q{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, MeshTimestamps::Limit,0};
    check(d->CreateQueryHeap(&q,IID_PPV_ARGS(&heap)));
    UINT64 hz;
    check(queue->GetTimestampFrequency(&hz));
    Density source;
    source.initialize(d,scene);
    Mesh mesh;
    const unsigned stride=core::terrainVertexBytes();
    if (core::graphicsOption("ISOLITH_VG_ALLOCATOR",0,0,2))
        throw std::invalid_argument("Fingerprint fixture requires exact contiguous packing");
    mesh.initialize(d,N,N,capacity,true,stride);
    auto pool = buffer(d,volume), args = buffer(d,argsBytes);
    auto a = buffer(d,stride*capacity), b = buffer(d,stride*capacity);
    auto times = buffer(d,8ull*q.Count,true);
    auto proof = buffer(d,volume+argsBytes+stride*capacity,true);
    std::vector<Page> jobs;
    for (unsigned i=0; i<N; ++i)
        jobs.push_back({int(i%8),0,int(i/8),0,(17*i)%N,1});
    std::ofstream csv(out/"stages.csv");
    csv << "trial,stage,us,vertices,scratch,upload,record_us,submit_us,stride\n";
    for (unsigned i=0; i<trials; ++i) {
        if (i) {
            check(allocator->Reset());
            check(list->Reset(allocator.Get(),nullptr));
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        for (auto& page : jobs) {
            uint64_t revision;
            if (!source.stage(page,revision,true,true)) throw std::runtime_error("Staging failed");
        }
        MeshTimestamps t{heap.Get()};
        t.mark(list.Get(),nullptr);
        source.record(list.Get(),jobs,0,pool.Get());
        t.mark(list.Get(),"density");
        mesh.record(list.Get(),jobs,{},0,pool.Get(),a.Get(),args.Get(),b.Get(),false,&t);
        t.mark(list.Get(),"diagnostics");
        list->ResolveQueryData(heap.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,t.used,times.Get(),0);
        const bool verify = i+1 == trials;
        if (verify) {
            uint64_t offset = 0;
            for (auto* r : {pool.Get(),args.Get(),a.Get()}) {
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Transition = {r,0,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
                list->ResourceBarrier(1,&barrier);
                list->CopyBufferRegion(proof.Get(),offset,r,0,r->GetDesc().Width);
                offset += r->GetDesc().Width;
            }
        }
        check(list->Close());
        const auto recorded = Clock::now();
        ID3D12CommandList* commands[] = {list.Get()};
        queue->ExecuteCommandLists(1,commands);
        check(queue->Signal(fence.Get(),i+1));
        const auto submitted = Clock::now();
        check(fence->SetEventOnCompletion(i+1,nullptr));
        check(d->GetDeviceRemovedReason());
        auto stats = mesh.stats(0);
        if (!stats.emittedVertices || stats.emittedVertices != stats.requiredVertices || stats.uncoveredPages)
            throw std::runtime_error("Empty or incomplete benchmark mesh");
        void* data;
        check(times->Map(0,nullptr,&data));
        const auto* ticks = static_cast<const UINT64*>(data);
        for (unsigned j=1; j<t.used; ++j)
            csv << i << ',' << t.names[j] << ',' << (ticks[j]-ticks[j-1])*1.e6/hz << ','
                << stats.emittedVertices << ',' << mesh.scratchBytes() << ',' << source.uploadBytes() << ','
                << std::chrono::duration<double,std::micro>(recorded-start).count() << ','
                << std::chrono::duration<double,std::micro>(submitted-recorded).count() << ',' << stride << '\n';
        times->Unmap(0,nullptr);
        if (verify) {
            check(proof->Map(0,nullptr,&data));
            std::ofstream checkFile(out/"proof.txt");
            auto* p = static_cast<const unsigned char*>(data);
            for (uint64_t size : std::array<uint64_t,3>{volume,argsBytes,uint64_t(stride)*stats.emittedVertices}) {
                uint64_t hash = 14695981039346656037ull;
                for (uint64_t n=0; n<size; ++n) hash = (hash ^ *p++) * 1099511628211ull;
                checkFile << size << ' ' << hash << '\n';
            }
            // The common FP32 position stream must match at every stride.
            const auto* positions = static_cast<const unsigned char*>(data) + volume + argsBytes;
            uint64_t positionHash = 14695981039346656037ull;
            for (unsigned v=0; v<stats.emittedVertices; ++v)
                for (unsigned j=0; j<12; ++j)
                    positionHash = (positionHash ^ positions[v*stride+j])*1099511628211ull;
            checkFile << "positions " << positionHash << '\n';
            proof->Unmap(0,nullptr);
            if (!checkFile) throw std::runtime_error("Proof write failed");
        }
        std::swap(a,b);
    }
    return csv.good() ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
