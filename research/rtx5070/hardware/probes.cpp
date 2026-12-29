// Standalone native D3D12 diagnostic. Run only under the slot's benchmark lock.
#define NOMINMAX
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using namespace std;

static void check(HRESULT hr) {
    if (FAILED(hr)) {
        fprintf(stderr, "D3D12 error %08lx\n", hr);
        throw runtime_error("D3D12 call failed");
    }
}

static constexpr UINT slice = 65536;  // 1 MiB of float4
static constexpr UINT slices = 128;
static constexpr UINT threads = 128;
static constexpr UINT arithmeticSlices = 16;

struct Probe {
    const char* name;
    const char* shader;
    UINT span;
    UINT repetitions;
    UINT ring;
    ComPtr<ID3D12PipelineState> pso;
};

int main() try {
    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> gpu;
    ComPtr<ID3D12Device> device;
    for (UINT i = 0; ; ++i) {
        check(factory->EnumAdapters1(i, gpu.ReleaseAndGetAddressOf()));
        DXGI_ADAPTER_DESC1 desc{};
        check(gpu->GetDesc1(&desc));
        if (desc.VendorId != 0x10de || !wcsstr(desc.Description, L"RTX 5070")) continue;
        check(D3D12CreateDevice(gpu.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)));
        fprintf(stderr, "Adapter %ls\n", desc.Description);
        break;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 opts{};
    check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &opts, sizeof(opts)));
    if (!opts.Native16BitShaderOpsSupported) throw runtime_error("Native 16-bit ops unavailable");
    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = 1;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    D3D12_ROOT_SIGNATURE_DESC rootDesc{3, params};
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&rootDesc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr));
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));

    Probe probes[] = {
        {"initialize", "initialize", 64, 2, slices},
        {"hot", "copy", 1, slices, 1},
        {"stream", "copy", 1, slices, slices},
        {"fp32_vector", "fp32_vector", arithmeticSlices, 1, 1},
        {"fp32_scalar", "fp32_scalar", arithmeticSlices, 1, 1},
        {"fp16_vector", "fp16_vector", arithmeticSlices, 1, 1},
        {"fp16_scalar", "fp16_scalar", arithmeticSlices, 1, 1},
        {"wave_split", "wave_split", arithmeticSlices, 1, 1},
        {"lane_split", "lane_split", arithmeticSlices, 1, 1},
    };
    for (auto& probe : probes) {
        ifstream file(string(probe.shader) + ".dxil", ios::binary);
        if (!file) throw runtime_error("Missing diagnostic DXIL");
        vector<char> code((istreambuf_iterator<char>(file)), istreambuf_iterator<char>());
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = root.Get();
        desc.CS = {code.data(), code.size()};
        check(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&probe.pso)));
    }

    auto buffer = [&](UINT64 bytes, bool readback = false) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (!readback) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> resource;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
            readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            nullptr, IID_PPV_ARGS(&resource)));
        return resource;
    };
    auto src = buffer(16 * slice * slices);
    auto dst = buffer(16 * slice * slices);
    constexpr UINT sampleBytes = 16 * slice;
    auto readback = buffer(16 + sampleBytes, true);

    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)));
    UINT64 frequency;
    check(queue->GetTimestampFrequency(&frequency));
    D3D12_QUERY_HEAP_DESC queryDesc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2};
    ComPtr<ID3D12QueryHeap> queries;
    check(device->CreateQueryHeap(&queryDesc, IID_PPV_ARGS(&queries)));
    ComPtr<ID3D12CommandAllocator> allocator;
    check(device->CreateCommandAllocator(queueDesc.Type, IID_PPV_ARGS(&allocator)));
    ComPtr<ID3D12GraphicsCommandList> list;
    check(device->CreateCommandList(0, queueDesc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
    check(list->Close());
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    UINT64 serial = 0;
    auto transition = [&](ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        list->ResourceBarrier(1, &barrier);
    };

    auto run = [&](const Probe& p, int round, int order) {
        const bool init = &p == probes;
        auto out = init ? src.Get() : dst.Get();
        check(allocator->Reset());
        check(list->Reset(allocator.Get(), p.pso.Get()));
        list->SetComputeRootSignature(root.Get());
        if (!init) list->SetComputeRootShaderResourceView(1, src->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(2, out->GetGPUVirtualAddress());
        list->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = out;
        for (UINT i = 0; i < p.repetitions; ++i) {
            list->SetComputeRoot32BitConstant(0, (i * p.span % p.ring) * slice, 0);
            list->Dispatch(p.span * slice / threads, 1, 1);
            list->ResourceBarrier(1, &barrier);
        }
        list->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        list->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, readback.Get(), 0);
        transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readback.Get(), 16, out, 0, sampleBytes);
        transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE,
            init ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        check(list->Close());
        ID3D12CommandList* batch[] = {list.Get()};
        queue->ExecuteCommandLists(1, batch);
        check(queue->Signal(fence.Get(), ++serial));
        check(fence->SetEventOnCompletion(serial, nullptr));
        check(device->GetDeviceRemovedReason());
        void* address{};
        check(readback->Map(0, nullptr, &address));
        auto ticks = static_cast<UINT64*>(address);
        if (ticks[1] <= ticks[0]) throw runtime_error("Invalid timestamps");
        auto values = static_cast<const float*>(address) + 4;
        double checksum = 0;
        for (UINT j = 0; j < sampleBytes / 4; ++j) checksum += values[j];
        if (!isfinite(checksum)) throw runtime_error("Invalid output");
        if (round >= 0)
            printf("%d,%d,%s,%llu,%llu,%u,%.17g\n", round, order, p.name,
                   ticks[1] - ticks[0], frequency, p.span * slice * p.repetitions, checksum);
        D3D12_RANGE noWrites{};
        readback->Unmap(0, &noWrites);
    };
    run(probes[0], -1, 0);
    puts("round,order,probe,ticks,frequency,threads,first_mib_sum");
    array<int, size(probes) - 1> indices{};
    for (int i = 0; i < int(indices.size()); ++i) indices[i] = i + 1;
    mt19937 rng(5070);
    for (int round = -6; round < 41; ++round) {
        shuffle(indices.begin(), indices.end(), rng);
        int order = 0;
        for (auto index : indices) run(probes[index], round, order++);
    }
    return 0;
} catch (const exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
