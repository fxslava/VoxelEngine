// Native GPU regression. A single submission includes an initial bake, a mixed
// replacement and a survivors-only frame. CPU inspection happens after all three.
#include "dxcompute/mesh.h"
#include "renderer/vertex.h"
#include <d3d12sdklayers.h>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>

using Microsoft::WRL::ComPtr;
using dxcompute::Page;
using Buffer = ComPtr<ID3D12Resource>;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(HRESULT hr) {
    if (FAILED(hr)) throw std::runtime_error("D3D12 HRESULT " + std::to_string(hr));
}

Buffer allocate(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.SampleDesc.Count = 1;
    desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (type == D3D12_HEAP_TYPE_DEFAULT) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    Buffer result;
    check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                         IID_PPV_ARGS(&result)));
    return result;
}

void run(ID3D12Device* device) {
    ComPtr<ID3D12CommandQueue> queue;
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)));
    ComPtr<ID3D12CommandAllocator> allocator;
    check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)));
    ComPtr<ID3D12GraphicsCommandList> list;
    check(device->CreateCommandList(0, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));

    const auto transition = [&](ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                                D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {resource, 0, before, after};
        list->ResourceBarrier(1, &barrier);
    };
    constexpr auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    constexpr auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    constexpr auto read = D3D12_RESOURCE_STATE_COPY_SOURCE;
    constexpr auto write = D3D12_RESOURCE_STATE_COPY_DEST;
    constexpr auto gpu = D3D12_HEAP_TYPE_DEFAULT;
    constexpr auto common = D3D12_RESOURCE_STATE_COMMON;
    // The last page tests the scan carry across a full 256-thread group.
    constexpr unsigned slots = 257, samples = 33 * 33 * 33, capacity = 6200;
    constexpr auto densityBytes = slots * samples * sizeof(unsigned);
    constexpr auto commandBytes = slots * sizeof(D3D12_DRAW_ARGUMENTS);
    constexpr auto vertexBytes = capacity * sizeof(renderer::vertex);
    auto density = allocate(device, densityBytes, gpu, common);
    auto upload = allocate(device, densityBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto commands = allocate(device, commandBytes, gpu, common);
    auto front = allocate(device, vertexBytes, gpu, common);
    auto back = allocate(device, vertexBytes, gpu, common);
    auto result = allocate(device, commandBytes + vertexBytes, D3D12_HEAP_TYPE_READBACK, write);

    void* data = nullptr;
    D3D12_RANGE empty{};
    check(upload->Map(0, &empty, &data));
    auto* p = static_cast<unsigned*>(data);
    std::memset(p, 0, densityBytes);
    // Two single-corner cases, one entirely on the positive halo.
    p[0] = p[samples - 1] = 255;
    // A plane with 32*32 cells emitting two triangles each. The rest of the
    // word must be ignored and exactly 127 must be outside the surface.
    for (unsigned i = 0; i < samples; ++i)
        p[(slots - 1) * samples + i] = i / (33 * 33) < 16 ? 0xabcd00ff : 0xabcd007f;
    // Eight cells share this interior sample.
    p[samples + samples / 2] = 255;
    upload->Unmap(0, nullptr);
    transition(front.Get(), common, srv);
    transition(back.Get(), common, uav);
    transition(commands.Get(), common, uav);
    list->CopyBufferRegion(density.Get(), 0, upload.Get(), 0, densityBytes);
    transition(density.Get(), write, uav);

    dxcompute::Mesh mesh;
    mesh.initialize(device, slots, slots, capacity);
    std::vector<Page> initial;
    for (unsigned i = 0; i < slots; ++i) initial.push_back({int(i),0,0,0,i,1});
    mesh.record(list.Get(), initial, {}, 0, density.Get(), back.Get(), commands.Get(), front.Get());
    transition(front.Get(), srv, uav);
    transition(back.Get(), uav, srv);
    Page hidden = initial.back();
    hidden.visible = 0;
    Page moved = initial[1];
    moved.x = -1;
    mesh.record(list.Get(), {moved}, {hidden, initial[0]}, 1, density.Get(),
                front.Get(), commands.Get(), back.Get());
    transition(back.Get(), srv, uav);
    transition(front.Get(), uav, srv);
    mesh.record(list.Get(), {}, {initial[0], moved, initial.back()}, 2, density.Get(),
                back.Get(), commands.Get(), front.Get());
    transition(commands.Get(), uav, read);
    transition(back.Get(), uav, read);
    list->CopyBufferRegion(result.Get(), 0, commands.Get(), 0, commandBytes);
    list->CopyBufferRegion(result.Get(), commandBytes, back.Get(), 0, vertexBytes);
    check(list->Close());
    ID3D12CommandList* submit[] = {list.Get()};
    queue->ExecuteCommandLists(1, submit);
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    check(queue->Signal(fence.Get(), 1));
    check(fence->SetEventOnCompletion(1, nullptr));
    check(device->GetDeviceRemovedReason());

    for (unsigned frame = 0; frame < 3; ++frame) {
        auto stats = mesh.stats(frame);
        std::printf("frame=%u active=%u vertices=%u visible=%u overflow=%u\n", frame,
                    stats.activePages, stats.emittedVertices, stats.visibleVertices, stats.overflowPages);
        require(stats.activePages == (frame ? 3u : slots), "live page count");
        require(!stats.overflowPages && stats.emittedVertices == 6174, "MC vertex count");
        require(stats.visibleVertices == (frame == 1 ? 30u : 6174u), "visibility changed residency");
    }
    check(result->Map(0, nullptr, &data));
    auto* args = static_cast<D3D12_DRAW_ARGUMENTS*>(data);
    auto* v = reinterpret_cast<renderer::vertex*>(args + slots);
    unsigned offset = 0, i = 0;
    for (unsigned n : {6u, 24u, 6144u}) {
        const auto& draw = args[i++];
        require(draw.StartVertexLocation == offset && draw.VertexCountPerInstance == n &&
                draw.InstanceCount == 1 && draw.StartInstanceLocation == 0, "indirect slice mismatch");
        offset += n;
    }
    require(std::abs(v[0].position.x - 128.f / 255.f) < 1e-5f && v[0].position.y == 0 &&
            v[0].position.z == 0, "case 1 interpolation");
    require(v[3].position.x >= 31 && v[3].position.y >= 31 && v[3].position.z >= 31, "halo missing");
    for (i = 6; i < 30; ++i) require(v[i].position.x < 0, "slot reused stale mesh");
    for (i = 30; i < offset; ++i)
        require(v[i].position.y == 16 && std::abs(v[i].normal.y) > 0.99f, "plane geometry");
    result->Unmap(0, &empty);
}
}

int main() try {
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) debug->EnableDebugLayer();
    ComPtr<ID3D12Device> device;
    const HRESULT created = D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
    if (created == DXGI_ERROR_UNSUPPORTED || created == DXGI_ERROR_NOT_FOUND) return 77;
    check(created);
    ComPtr<ID3D12InfoQueue> info;
    if (debug) check(device.As(&info));
    run(device.Get());
    if (info) {
        for (UINT64 i = 0; i < info->GetNumStoredMessages(); ++i) {
            SIZE_T size = 0;
            check(info->GetMessage(i, nullptr, &size));
            std::vector<unsigned char> storage(size);
            auto* msg = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
            check(info->GetMessage(i, msg, &size));
            if (msg->Severity <= D3D12_MESSAGE_SEVERITY_WARNING) throw std::runtime_error(msg->pDescription);
        }
    }
    std::printf("DX12 mesh passed (debug layer %s)\n", debug ? "on" : "unavailable");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
