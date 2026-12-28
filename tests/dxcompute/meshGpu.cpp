// Native GPU regression. A single submission includes an initial bake, a mixed
// replacement and a survivors-only frame. CPU inspection happens after all three.
#include "dxcompute/mesh.h"
#include "renderer/vertex.h"
#include <d3d12sdklayers.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <initializer_list>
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

// Each case is the first cell of a separate page. Adjacent cells can emit as
// well, so compare only the ordered first-cell vertices with the CUDA table.
constexpr unsigned corner[] = {0, 1, 3, 2, 4, 5, 7, 6};
constexpr unsigned slots = 260; // two individual probes, 256 cases, a solid and a plane

struct Sample {
    DirectX::XMFLOAT3 position, normal;
    unsigned projection;
};

struct VertexView {
    const unsigned char* bytes;
    unsigned stride;
    VertexView from(size_t i) const { return {bytes + i * stride, stride}; }
    Sample operator[](size_t i) const {
        const auto* src = bytes + i * stride;
        Sample v{};
        std::memcpy(&v.position, src, 12);
        auto& n = v.normal;
        if (stride != 16) {
            std::memcpy(&n, src + (stride >= 48 ? 36 : stride == 32 ? 20 : 12), 12);
            float x = std::abs(n.x), y = std::abs(n.y), z = std::abs(n.z);
            v.projection = x + y + z == 0 ? 3 : x >= (std::max)(y,z) ? 0 : y >= z ? 1 : 2;
        } else {
            unsigned bits;
            std::memcpy(&bits, src + 12, 4);
            v.projection = bits >> 30;
            if (v.projection != 3) {
                float x = (float(bits & 32767) - 16383) / 16383;
                float y = (float((bits >> 15) & 32767) - 16383) / 16383;
                float z = 1 - std::abs(x) - std::abs(y);
                if (z < 0) {
                    float oldX = x;
                    x = std::copysign(1 - std::abs(y), x);
                    y = std::copysign(1 - std::abs(oldX), y);
                }
                float length = std::sqrt(x*x + y*y + z*z);
                n = {x/length, y/length, z/length};
            }
        }
        return v;
    }
};

// Keep only the attributes consumed by G-buffer, probes and shadows. Compare
// all drawn body, transient face and copied vertices in these three frames.
// Walk the indirect stream because stable allocation may leave holes.
struct Reference {
    std::vector<Sample> frames[3];
    float maxError = 0;
    void compare(unsigned frame, VertexView view, const D3D12_DRAW_ARGUMENTS* draws,
                 unsigned pages, unsigned capacity, unsigned visible) {
        auto& ref = frames[frame];
        std::vector<bool> used(capacity);
        std::vector<Sample> samples;
        for (unsigned p = 0; p < pages; ++p) {
            const auto first = draws[p].StartVertexLocation;
            const auto count = draws[p].VertexCountPerInstance;
            require(count <= capacity && first <= capacity - count, "draw exceeds pool");
            for (unsigned j = first; j < first + count; ++j) {
                require(!used[j], "overlapping page draws");
                used[j] = true;
                samples.push_back(view[j]);
            }
        }
        require(samples.size() == visible, "visible count differs");
        if (view.stride == 60) {
            ref.swap(samples);
            return;
        }
        require(ref.size() == samples.size(), "compact vertex count differs");
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto& v = samples[i];
            require(!std::memcmp(&v.position, &ref[i].position, 12), "position bits changed");
            require(v.projection == ref[i].projection, "GI projection changed");
            const auto& a = ref[i].normal;
            const auto& b = v.normal;
            if (view.stride != 16) {
                require(!std::memcmp(&a, &b, 12), "normal bits changed");
            } else if (v.projection != 3) {
                const float length = std::sqrt(a.x*a.x + a.y*a.y + a.z*a.z);
                const float x = b.x - a.x/length, y = b.y - a.y/length, z = b.z - a.z/length;
                const float error = std::sqrt(x*x + y*y + z*z);
                require(error < .0002f, "octahedral normal error");
                maxError = (std::max)(maxError, error);
            }
        }
    }
};

void compareCases(const void* data, VertexView vertices) {
#ifdef VOXEL_SOURCE_DIR
    const auto source = std::filesystem::path(VOXEL_SOURCE_DIR);
#else
    const auto source = std::filesystem::absolute(__FILE__).parent_path().parent_path().parent_path();
#endif
    std::ifstream cuda(source / "src/kernels/mc.cu");
    std::string line;
    while (std::getline(cuda, line) && line.find("triTable[256][16]") == std::string::npos) {}
    require(cuda.good(), "CUDA Marching Cubes table missing");
    constexpr unsigned edgeStart[] = {0,1,2,3,4,5,6,7,0,1,2,3};
    constexpr unsigned edgeEnd[] = {1,2,3,0,5,6,7,4,4,5,6,7};
    const auto* draws = static_cast<const D3D12_DRAW_ARGUMENTS*>(data);
    for (unsigned cube = 0; cube < 256; ++cube) {
        const auto& draw = draws[cube + 2];
        require(bool(std::getline(cuda, line)), "truncated CUDA Marching Cubes table");
        for (auto& ch : line) if (ch == '{' || ch == ',' || ch == '}') ch = ' ';
        std::istringstream row(line);
        for (unsigned j = 0; j < 16; ++j) {
            int edge;
            require(bool(row >> edge), "invalid CUDA Marching Cubes case");
            if (edge < 0) break;
            require(edge < 12 && draw.VertexCountPerInstance > j, "missing triangle");
            const auto pos = vertices[draw.StartVertexLocation + j].position;
            const auto a = edgeStart[edge], b = edgeEnd[edge];
            const float t = (cube & (1u << a)) ? 128.f / 255.f : 127.f / 255.f;
            const auto interpolate = [&](unsigned bit) {
                return ((corner[a] & bit) ? 1.f - t : 0.f) + ((corner[b] & bit) ? t : 0.f);
            };
            require(std::abs(pos.x - interpolate(1)) < 1e-5f &&
                    std::abs(pos.y - interpolate(4)) < 1e-5f &&
                    std::abs(pos.z - interpolate(2)) < 1e-5f, "CUDA triangle mismatch");
        }
    }
    std::printf("256 GPU Marching Cubes cases match the CUDA table\n");
}

void run(ID3D12Device* device, unsigned stride, Reference& ref) {
    std::printf("DX12 mesh stride=%u\n", stride);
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
    constexpr unsigned samples = 33 * 33 * 33, capacity = 44000;
    constexpr auto densityBytes = slots * samples * sizeof(unsigned);
    constexpr auto commandBytes = slots * sizeof(D3D12_DRAW_ARGUMENTS);
    const auto vertexBytes = capacity * stride;
    auto density = allocate(device, densityBytes, gpu, common);
    auto upload = allocate(device, densityBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto commands = allocate(device, commandBytes, gpu, common);
    auto front = allocate(device, vertexBytes, gpu, common);
    auto back = allocate(device, vertexBytes, gpu, common);
    auto result = allocate(device, commandBytes + vertexBytes, D3D12_HEAP_TYPE_READBACK, write);

    auto cases = allocate(device, commandBytes + vertexBytes, D3D12_HEAP_TYPE_READBACK, write);
    auto caps = allocate(device, commandBytes + vertexBytes, D3D12_HEAP_TYPE_READBACK, write);
    void* data = nullptr;
    D3D12_RANGE empty{};
    check(upload->Map(0, &empty, &data));
    auto* p = static_cast<unsigned*>(data);
    std::memset(p, 0, densityBytes);
    // Two single-corner cases, one entirely on the positive halo.
    p[0] = p[samples - 1] = 255;
    for (unsigned i = 0; i < samples; ++i) p[(slots - 2) * samples + i] = 255;
    // A plane with 32*32 cells emitting two triangles each. The rest of the
    // word must be ignored and exactly 127 must be outside the surface.
    for (unsigned i = 0; i < samples; ++i)
        p[(slots - 1) * samples + i] = i / (33 * 33) < 16 ? 0xabcd00ff : 0xabcd007f;
    // Eight cells share this interior sample.
    p[samples + samples / 2] = 255;
    for (unsigned cube = 0; cube < 256; ++cube) {
        for (unsigned k = 0; k < 8; ++k) {
            unsigned c = corner[k];
            unsigned index = (c & 1) + ((c >> 1) & 1) * 33 + (c >> 2) * 33 * 33;
            if (cube & (1u << k)) p[(cube + 2) * samples + index] = 255;
        }
    }
    upload->Unmap(0, nullptr);
    transition(front.Get(), common, srv);
    transition(back.Get(), common, uav);
    transition(commands.Get(), common, uav);
    list->CopyBufferRegion(density.Get(), 0, upload.Get(), 0, densityBytes);
    transition(density.Get(), write, uav);

    dxcompute::Mesh mesh;
    mesh.initialize(device, slots, slots, capacity, false, stride);
    std::vector<Page> initial;
    for (unsigned i = 0; i < slots; ++i) initial.push_back({0,0,0,0,i,1});
    mesh.record(list.Get(), initial, {}, 0, density.Get(), back.Get(), commands.Get(), front.Get());
    transition(front.Get(), srv, uav);
    transition(back.Get(), uav, read);
    transition(commands.Get(), uav, read);
    list->CopyBufferRegion(cases.Get(), 0, commands.Get(), 0, commandBytes);
    list->CopyBufferRegion(cases.Get(), commandBytes, back.Get(), 0, vertexBytes);
    transition(back.Get(), read, srv);
    transition(commands.Get(), read, uav);
    Page hidden = initial.back();
    hidden.visible = 0;
    Page moved = initial[1];
    moved.x = -1;
    // Two opposite isolated corners exercise partial face contours. All six
    // faces on the uniform volume have caps without any MC body underneath.
    Page corners = initial[0], solid = initial[slots - 2];
    corners.visible = solid.visible = 127;
    mesh.record(list.Get(), {moved}, {hidden, corners, solid}, 1, density.Get(),
                front.Get(), commands.Get(), back.Get());
    transition(back.Get(), srv, uav);
    transition(front.Get(), uav, read);
    transition(commands.Get(), uav, read);
    list->CopyBufferRegion(caps.Get(), 0, commands.Get(), 0, commandBytes);
    list->CopyBufferRegion(caps.Get(), commandBytes, front.Get(), 0, vertexBytes);
    transition(front.Get(), read, srv);
    transition(commands.Get(), read, uav);
    mesh.record(list.Get(), {}, {initial[0], moved, initial.back(), initial[slots - 2]}, 2, density.Get(),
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

    check(cases->Map(0, nullptr, &data));
    VertexView first{static_cast<const unsigned char*>(data) + commandBytes, stride};
    ref.compare(0, first, static_cast<const D3D12_DRAW_ARGUMENTS*>(data),
                slots, capacity, mesh.stats(0).visibleVertices);
    compareCases(data, first);
    cases->Unmap(0, &empty);

    for (unsigned frame = 0; frame < 3; ++frame) {
        auto stats = mesh.stats(frame);
        std::printf("frame=%u active=%u vertices=%u visible=%u overflow=%u\n", frame,
                    stats.activePages, stats.emittedVertices, stats.visibleVertices, stats.overflowPages);
        require(stats.activePages == (frame ? 4u : slots), "live page count");
        const auto expected = 6174u + (frame == 0 ? 9468u : frame == 1 ? 36864u + 18u : 0u);
        require(!stats.overflowPages && stats.emittedVertices == expected, "MC vertex count");
        require(stats.visibleVertices == (frame == 1 ? expected - 6144u : expected), "visibility changed residency");
    }
    check(caps->Map(0, nullptr, &data));
    auto* capped = static_cast<D3D12_DRAW_ARGUMENTS*>(data);
    VertexView faces{static_cast<const unsigned char*>(data) + commandBytes, stride};
    ref.compare(1, faces, capped, 4, capacity, mesh.stats(1).visibleVertices);
    require(capped[2].VertexCountPerInstance == 24, "partial face MC count");
    require(capped[3].VertexCountPerInstance == 36864, "solid cap count");
    unsigned faceCounts[6]{};
    for (unsigned j = 0; j < capped[3].VertexCountPerInstance; ++j) {
        const auto& v = faces[capped[3].StartVertexLocation + j];
        float pos[] = {v.position.x, v.position.y, v.position.z};
        float n[] = {v.normal.x, v.normal.y, v.normal.z};
        for (unsigned axis = 0; axis < 3; ++axis) {
            if (n[axis] < -0.99f && pos[axis] == 0.f) ++faceCounts[2*axis];
            if (n[axis] >  0.99f && pos[axis] == 32.f) ++faceCounts[2*axis+1];
        }
    }
    for (auto count : faceCounts) require(count == 6144, "cap winding or position");
    caps->Unmap(0, &empty);
    check(result->Map(0, nullptr, &data));
    auto* args = static_cast<D3D12_DRAW_ARGUMENTS*>(data);
    VertexView v{static_cast<const unsigned char*>(data) + commandBytes, stride};
    ref.compare(2, v, args, 4, capacity, mesh.stats(2).visibleVertices);
    unsigned offset = 0, i = 0;
    for (unsigned n : {6u, 24u, 6144u}) {
        const auto& draw = args[i++];
        require((mesh.allocator() || draw.StartVertexLocation == offset) && draw.VertexCountPerInstance == n &&
                draw.InstanceCount == 1 && draw.StartInstanceLocation == 0, "indirect slice mismatch");
        offset += n;
    }
    const auto body = v.from(args[0].StartVertexLocation);
    require(std::abs(body[0].position.x - 128.f / 255.f) < 1e-5f && body[0].position.y == 0 &&
            body[0].position.z == 0, "case 1 interpolation");
    require(body[3].position.x >= 31 && body[3].position.y >= 31 && body[3].position.z >= 31, "halo missing");
    const auto movedBody = v.from(args[1].StartVertexLocation);
    for (i = 0; i < 24; ++i) require(movedBody[i].position.x < 0, "slot reused stale mesh");
    const auto plane = v.from(args[2].StartVertexLocation);
    for (i = 0; i < 6144; ++i)
        require(plane[i].position.y == 16 && std::abs(plane[i].normal.y) > 0.99f, "plane geometry");
    result->Unmap(0, &empty);

    // Exercise both halves of delayed feedback in one submission. Use real
    // 30-vertex resources, inspect the indirect buffer independently of
    // MeshStats, and keep the density and MC cases from the first test.
    constexpr unsigned limit = 30;
    const auto smallBytes = limit * stride;
    constexpr auto argsBytes = 3 * sizeof(D3D12_DRAW_ARGUMENTS);
    const auto snapshot = argsBytes + smallBytes;
    auto smallA = allocate(device, smallBytes, gpu, common);
    auto smallB = allocate(device, smallBytes, gpu, common);
    auto history = allocate(device, 3 * snapshot, D3D12_HEAP_TYPE_READBACK, write);
    dxcompute::Mesh tiny;
    tiny.initialize(device, 4, 3, limit, false, stride);
    const auto begin = [&] {
        check(allocator->Reset());
        check(list->Reset(allocator.Get(), nullptr));
        transition(density.Get(), common, uav);
        transition(commands.Get(), common, uav);
        transition(smallA.Get(), common, srv);
        transition(smallB.Get(), common, uav);
    };
    const auto bake = [&](unsigned index, const std::vector<Page>& batch, const std::vector<Page>& survivors,
                          bool reuse = false) {
        tiny.record(list.Get(), batch, survivors, index, density.Get(), smallB.Get(), commands.Get(),
                    smallA.Get(), reuse);
        transition(smallB.Get(), uav, read);
        transition(commands.Get(), uav, read);
        list->CopyBufferRegion(history.Get(), index * snapshot, commands.Get(), 0, argsBytes);
        list->CopyBufferRegion(history.Get(), index * snapshot + argsBytes, smallB.Get(), 0, smallBytes);
        transition(smallB.Get(), read, srv);
        transition(commands.Get(), read, uav);
        transition(smallA.Get(), srv, uav);
        smallA.Swap(smallB);
    };
    const auto complete = [&](UINT64 signal) {
        check(list->Close());
        queue->ExecuteCommandLists(1, submit);
        check(queue->Signal(fence.Get(), signal));
        check(fence->SetEventOnCompletion(signal, nullptr));
        check(device->GetDeviceRemovedReason());
        check(history->Map(0, nullptr, &data));
    };
    const auto verify = [&](unsigned index, unsigned required, unsigned emitted,
                            unsigned deferred, unsigned replaced, std::initializer_list<unsigned> draws) {
        auto stats = tiny.stats(index);
        require(!stats.overflowPages && !stats.uncoveredPages && stats.requiredVertices == required &&
                stats.emittedVertices == emitted && stats.deferredPages == deferred &&
                stats.deferredVisiblePages == replaced && stats.minimumLod == unsigned(replaced > 0),
                "pressure preflight counters");
        auto* raw = static_cast<const unsigned char*>(data) + index * snapshot;
        const auto* draw = reinterpret_cast<const D3D12_DRAW_ARGUMENTS*>(raw);
        unsigned visible = 0, drawCount = 0, firstDraw = 0;
        std::vector<bool> used(limit);
        const auto bound = tiny.allocator() ? limit : emitted;
        for (auto n : draws) {
            require(draw->VertexCountPerInstance == n && draw->InstanceCount == 1 &&
                    !draw->StartInstanceLocation && n <= bound && draw->StartVertexLocation <= bound - n &&
                    (tiny.allocator() || !n || draw->StartVertexLocation >= visible), "pressure indirect coverage");
            if (n && !drawCount) firstDraw = draw->StartVertexLocation;
            for (unsigned j = 0; j < n; ++j) {
                const auto slot = draw->StartVertexLocation + j;
                require(!used[slot], "pressure draw overlap");
                used[slot] = true;
            }
            visible += n;
            if (n) ++drawCount;
            ++draw;
        }
        require(stats.visibleVertices == visible && stats.visiblePages == drawCount &&
                stats.activePages == draws.size(), "pressure draw counters");
        return VertexView{raw + argsBytes, stride}.from(firstDraw);
    };
    constexpr unsigned childFlags = 1 | (Page::Available << 1);
    Page child{0,0,0,0,0,childFlags}, parent{0,0,0,1,1,Page::Cover};
    Page sibling{1,0,0,0,3,childFlags}; // case 1, one extra triangle
    begin();
    bake(0, {child, parent}, {});
    bake(1, {sibling}, {child, parent});
    bake(2, {}, {child, sibling, parent}); // feedback has not arrived yet
    complete(2);
    verify(0, 30, 30, 0, 0, {6, 0});
    for (unsigned frame : {1u, 2u}) {
        auto coarse = verify(frame, 33, 24, 2, 2, {0, 0, 24});
        for (unsigned j = 0; j < 24; ++j)
            require(std::abs(coarse[j].position.x - 16.f) < 1.f, "stale parent vertices");
    }
    history->Unmap(0, &empty);

    Page cappedChild = child;
    cappedChild.visible |= 126;
    begin();
    bake(0, {child}, {parent}); // re-admit the deferred body
    bake(1, {}, {cappedChild, parent}); // transient faces alone exceed capacity
    bake(2, {}, {child, parent}); // no new MC work required to recover
    complete(3);
    verify(0, 30, 30, 0, 0, {6, 0});
    verify(1, 48, 30, 0, 1, {0, 24});
    auto recovered = verify(2, 30, 30, 0, 0, {6, 0});
    require(recovered[0].position.x < 1 && recovered[3].position.x >= 31, "deferred body recovery");
    history->Unmap(0, &empty);

    // Replacing a child with its parent exposes a new cross-LOD seam.
    // The aligned boxes touch on X, so each isolated corner adds one cap.
    begin();
    bake(0, {{2,0,0,0,1,childFlags}, {1,0,0,1,0,Page::Cover}, {1,0,0,2,3,1}}, {});
    complete(4);
    verify(0, 33, 15, 1, 1, {0, 9, 6});
    history->Unmap(0, &empty);
    // A changed pool limit must take effect on that exact submission.
    // Rebuild every slot at each boundary, as the editor does on a resize.
    begin();
    tiny.setCapacity(27);
    bake(0, {child, parent}, {});
    tiny.setCapacity(30);
    bake(1, {child, parent}, {});
    tiny.setCapacity(27);
    bake(2, {child, parent}, {});
    complete(5);
    verify(0, 30, 24, 1, 1, {0, 24});
    verify(1, 30, 30, 0, 0, {6, 0});
    verify(2, 30, 24, 1, 1, {0, 24});
    history->Unmap(0, &empty);

    // An unfundable root has no valid substitute. Explicitly signal the
    // missing cover, publish no partial draw and recover on the next bake.
    Page root{0,0,0,10,0,1};
    begin();
    tiny.setCapacity(3);
    bake(0, {root}, {});
    tiny.setCapacity(6);
    bake(1, {root}, {});
    complete(6);
    const auto unavailable = tiny.stats(0);
    require(unavailable.requiredVertices == 6 && !unavailable.emittedVertices &&
            unavailable.uncoveredPages == 1 && !unavailable.overflowPages &&
            !static_cast<const D3D12_DRAW_ARGUMENTS*>(data)->VertexCountPerInstance,
            "unfundable root was silently accepted");
    verify(1, 6, 6, 0, 0, {6});
    history->Unmap(0, &empty);
    // A stationary survivor list can preserve both completed vertex buffers.
    // Read back the actual body and all six cap faces after skipping writes.
    tiny.setCapacity(limit);
    Page stationary{0,0,0,0,0,127};
    begin();
    bake(0, {stationary}, {});
    bake(1, {}, {stationary});
    bake(2, {}, {stationary}, true);
    complete(7);
    auto original = verify(0, 24, 24, 0, 0, {24});
    for (unsigned index : {1u, 2u}) {
        auto current = verify(index, 24, 24, 0, 0, {24});
        require(std::memcmp(original.bytes, current.bytes, 24 * stride) == 0,
                "stationary vertex or cap changed");
    }
    history->Unmap(0, &empty);
    std::printf("DX12 mesh exact fit, excess triangle, pressure seams and recovery passed\n");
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
    Reference ref;
    for (unsigned bytes : {60u, 48u, 32u, 24u, 16u}) run(device.Get(), bytes, ref);
    std::printf("DX12 strides agree, oct15 max angular error %.7f degrees\n",
                2 * std::asin(ref.maxError * .5) * 180 / 3.141592653589793);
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
