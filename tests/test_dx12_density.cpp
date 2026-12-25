#include "dxcompute/density.h"
#include "compute/svo/rockContracts.h"
#include "core/logger.h"

#include <d3d12sdklayers.h>
#include <cstdio>
#include <stdexcept>

namespace {
    using Microsoft::WRL::ComPtr;
    using namespace dxcompute;
    using namespace compute::svo;
    namespace fs = std::filesystem;
    constexpr unsigned volume = 33 * 33 * 33;
    constexpr unsigned bytes = 2 * volume * sizeof(uint32_t);

    void check(HRESULT result) {
        if (FAILED(result)) throw std::runtime_error("D3D12 error " + std::to_string(result));
    }

    struct Fixture {
        fs::path directory = fs::temp_directory_path() /
            ("dx12-density-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetTickCount64()));
        fs::path scene = directory / "hybrid.scene";

        Fixture() {
            if (!fs::create_directory(directory)) throw std::runtime_error("Failed to create test directory");
            std::ofstream(scene) << R"({
                "format":"dx12engine.scene", "version":1, "name":"Density parity",
                "voxelWorld":{"worldMin":[0,0,0],"worldMax":[64,73,71],"gridX":2,"gridY":2,"gridZ":2},
                "entities":[
                    {"uuid":"1000000000000001","name":"Sphere","voxelNode":{"enabled":true},
                     "transform":{"position":[8,8,8]},"voxelPrimitive":{"kind":0},"voxelSphere":{"radius":5}},
                    {"uuid":"1000000000000002","name":"Layer","voxelLayer":{"source":1}}
                ]})";
            SvoWorldConfig grid{{0,0,0},{64,73,71},2,2,2};
            RawLayerWriter writer(directory / "hybrid.layers/1000000000000002.voxel",
                                  grid, 0x1000000000000002ull, "Layer");
            std::array<uint8_t, SVO_PAGE_BYTES> raw{};
            raw[1 + 3*32 + 2*1024] = 164;
            raw[13 + 8*32 + 8*1024] = 189;
            writer.add({0,0,0,0,0,0}, raw.data());
            for (int h = 1; h != 8; ++h) {
                raw.fill(static_cast<uint8_t>(190+h));
                writer.add({h&1,h>>2,(h>>1)&1,0,0,0}, raw.data());
            }
            for (unsigned lod = 1; lod < SVO_MAX_LODS; ++lod) {
                raw.fill(static_cast<uint8_t>(41 + lod));
                writer.add({0,0,0,lod,0,0}, raw.data());
            }
            writer.finish();

            RawLayer layer(directory / "hybrid.layers/1000000000000002.voxel", grid,
                           0x1000000000000002ull);
            if (!layer.occupied({0,0,0,0,0,0}))
                throw std::runtime_error("Missed finer surface");
            for (unsigned lod = 1; lod < SVO_MAX_LODS; ++lod) {
                const Page p{0,0,0,lod,0,0};
                const auto* stored = layer.data(p, 0);
                if (!stored || stored[0] != 41 + lod || layer.occupied(p))
                    throw std::runtime_error("RAW cascade indexing or occupancy mismatch");
            }
        }

        ~Fixture() {
            std::error_code ignored;
            fs::remove_all(directory, ignored);
        }
    };

    ComPtr<ID3D12Resource> buffer(ID3D12Device* device, bool readback) {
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
    }

    void validate(ID3D12Device* device) {
        Fixture fixture;
        Density density;
        density.initialize(device, fixture.scene);
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        ComPtr<ID3D12Fence> fence;
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)));
        check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)));
        check(device->CreateCommandList(0, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        auto pool = buffer(device, false);
        auto result = buffer(device, true);
        density.record(list.Get(), {{0,0,0,0,1,1}, {0,0,0,1,0,0}}, 0, pool.Get());
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {pool.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &barrier);
        list->CopyResource(result.Get(), pool.Get());
        check(list->Close());
        ID3D12CommandList* commands[] = {list.Get()};
        queue->ExecuteCommandLists(1, commands);
        check(queue->Signal(fence.Get(), 1));
        check(fence->SetEventOnCompletion(1, nullptr));
        check(device->GetDeviceRemovedReason());
        void* mapped;
        check(result->Map(0, nullptr, &mapped));
        const auto* samples = static_cast<const uint32_t*>(mapped);
        auto expect = [&](unsigned slot, int x, int y, int z, unsigned expected) {
            unsigned actual = samples[slot*volume + x + z*33 + y*33*33];
            if (actual != expected) {
                std::fprintf(stderr, "slot %u (%d,%d,%d): %u expected %u\n", slot,x,y,z,actual,expected);
                throw std::runtime_error("Unexpected GPU density");
            }
        };
        const auto scale = affineLipschitz(Affine3x4{});
        expect(1,8,8,8,255);
        expect(1,8,13,8,kDensityIsovalue);
        expect(1,8,8,14,densityFromDistance(scale,2));
        expect(1,13,8,8,189);
        expect(1,1,2,3,164);
        expect(0,16,16,16,42);
        expect(0,4,4,4,densityFromDistance(-5*scale,4));
        for (int h = 1; h != 8; ++h)
            expect(1, (h&1)?32:0, (h&4)?32:0, (h&2)?32:0, 190+h);
        result->Unmap(0, nullptr);
        std::puts("DX12 hybrid density: 14/14 samples passed (CSG, RAW, both LODs, all seven halo regions)");
    }
}

int main() try {
    core::Logger::init();
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) debug->EnableDebugLayer();
    ComPtr<ID3D12Device> device;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) return 77;
    validate(device.Get());
    if (debug) {
        ComPtr<ID3D12InfoQueue> info;
        check(device.As(&info));
        for (UINT64 i = 0; i != info->GetNumStoredMessages(); ++i) {
            SIZE_T size = 0;
            check(info->GetMessage(i, nullptr, &size));
            std::vector<uint8_t> bytes(size);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
            check(info->GetMessage(i, msg, &size));
            if (msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
                throw std::runtime_error(msg->pDescription);
        }
        std::puts("Debug layer reported no errors");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
