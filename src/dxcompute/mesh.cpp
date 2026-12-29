#include "core/vgTrace.h"
#include "dxcompute/mesh.h"
#include "core/resourceTrace.h"
#include "dxcompute/dispatchPages.h"
#include "renderer/vertex.h"
#include "core/graphicsOptions.h"
#include "core/terrainVertex.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace dxcompute {
namespace {
using Microsoft::WRL::ComPtr;

constexpr unsigned Cells = 32 * 32 * 32;
constexpr unsigned Blocks = Cells / 256;
constexpr unsigned PackedCellWords = Cells / 2 + Cells / 16;
static_assert(sizeof(Page) == 24 && offsetof(Page, visible) == 20);
static_assert(sizeof(renderer::vertex) == 60);

void check(HRESULT result, const char* operation, ID3DBlob* diagnostics = nullptr) {
    if (SUCCEEDED(result)) return;
    std::string message = std::string(operation) + " failed (" + std::to_string(result) + ")";
    if (diagnostics)
        message.append(static_cast<const char*>(diagnostics->GetBufferPointer()), diagnostics->GetBufferSize());
    throw std::runtime_error(message);
}

ComPtr<ID3D12Resource> buffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE type,
                             const wchar_t* name) {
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
    const auto state = type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ :
                       type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST :
                       D3D12_RESOURCE_STATE_COMMON;
    ComPtr<ID3D12Resource> resource;
    check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                          IID_PPV_ARGS(&resource)), "Mesh buffer allocation");
    resource->SetName(name);
    if (resourceTrace::path())
        resourceTrace::track(resource.Get(), std::string(name, name + std::wcslen(name)).c_str());
    return resource;
}

D3D12_RESOURCE_BARRIER orderUav(ID3D12Resource* resource) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = resource;
    return barrier;
}

} // namespace

void Mesh::initialize(ID3D12Device* device, unsigned slots, unsigned maxBatch, unsigned maxVertices,
                      bool integratedProfile, unsigned vertexBytes, unsigned defaultAllocator) {
    if (!core::validTerrainVertexBytes(vertexBytes))
        throw std::invalid_argument("Invalid DX12 mesh stride");
    if (!device || !maxBatch || !maxVertices || !slots || slots > 65535 || maxBatch > 65535)
        throw std::invalid_argument("Invalid DX12 mesh limits");
    slots_ = slots;
    capacity_ = maxVertices;
    batchLimit_ = maxBatch;
    active_ = 0;

    D3D12_ROOT_PARAMETER params[10]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = 4;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    for (unsigned i = 0; i < 8; ++i) {
        params[i + 2].ParameterType = i == 1 ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[i + 2].Descriptor.ShaderRegister = i;
    }
    D3D12_ROOT_SIGNATURE_DESC signature{};
    signature.NumParameters = 10;
    signature.pParameters = params;
    ComPtr<ID3DBlob> blob, errors;
    const HRESULT serialized = D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1,
                                                           &blob, &errors);
    check(serialized, "Mesh root signature", errors.Get());
    check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                      IID_PPV_ARGS(&root_)), "CreateRootSignature");

    wchar_t exe[32768];
    const DWORD length = GetModuleFileNameW(nullptr, exe, 32768);
    if (!length || length >= 32768) throw std::runtime_error("Cannot locate mesh shaders");
    const auto shader = std::filesystem::path(exe).parent_path() / L"shaders" / L"computeMesh.hlsl";
    constexpr const char* entries[NumPasses] = { "Count", "ScanPages", "Preflight", "CountFallbackCaps", "Compact", "Emit", "CopySurvivors",
                                                "CountCaps", "EmitCaps", "CaptureSection" };
    const bool words = core::graphicsOption("ISOLITH_COPY_WORDS", integratedProfile, 0, 1) != 0;
    const auto stride = std::to_string(vertexBytes);
    const bool packCells = core::graphicsOption("ISOLITH_PACK_CELLS", 0, 0, 1) != 0;
    allocator_ = core::graphicsOption("ISOLITH_VG_ALLOCATOR", defaultAllocator, 0, 2);
    visits_.assign(allocator_ ? slots : 0, 0);
    const auto strategy = std::to_string(allocator_);
    const auto headroom = std::to_string(core::graphicsOption("ISOLITH_VG_HEADROOM", 0, 0, 4));
    const auto meshSlots = std::to_string(slots);
    for (unsigned i = 0; i < NumPasses; ++i) {
        D3D_SHADER_MACRO options[10]{};
        unsigned count = 0;
        if (words && i == CopySurvivors) options[count++] = {"ISOLITH_COPY_WORDS", "1"};
        if (flatGroups()) options[count++] = {"ISOLITH_FLAT_GROUPS", "1"};
        if (packCells) options[count++] = {"ISOLITH_PACK_CELLS", "1"};
        options[count++] = {"ISOLITH_VERTEX_BYTES", stride.c_str()};
        if (allocator_ && (i == Compact || i == CopySurvivors)) {
            options[count++] = {"ISOLITH_ALLOCATOR", strategy.c_str()};
            options[count++] = {"ISOLITH_HEADROOM", headroom.c_str()};
            options[count++] = {"ISOLITH_MESH_SLOTS", meshSlots.c_str()};
        }
        const auto* defines = options;
        const HRESULT compiled = D3DCompileFromFile(shader.c_str(), defines, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                                    entries[i], "cs_5_1", D3DCOMPILE_ENABLE_STRICTNESS,
                                                    0, &blob, &errors);
        check(compiled, entries[i], errors.Get());
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root_.Get();
        pso.CS = {blob->GetBufferPointer(), blob->GetBufferSize()};
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&pipelines_[i])), entries[i]);
    }

    for (unsigned i = 0; i < Frames; ++i) {
        submitted_[i] = false;
        pages_[i] = buffer(device, slots * sizeof(Page), D3D12_HEAP_TYPE_UPLOAD, L"Mesh pages");
        readback_[i] = buffer(device, sizeof(MeshStats), D3D12_HEAP_TYPE_READBACK, L"Mesh diagnostics");
    }
    for (auto& table : slices_)
        table = buffer(device, slots * (allocator_ ? 16ull : 8ull), D3D12_HEAP_TYPE_DEFAULT, L"Mesh handle table");
    const auto strideWords = (packCells ? PackedCellWords : Cells) + Blocks + 1;
    scratch_ = buffer(device, (maxBatch * strideWords + slots * 258ull + 8) * 4ull, D3D12_HEAP_TYPE_DEFAULT, L"MC scan");
    counters_ = buffer(device, sizeof(MeshStats), D3D12_HEAP_TYPE_DEFAULT, L"Mesh counters");
}

void Mesh::record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                  const std::vector<Page>& survivors, unsigned frameIndex,
                  ID3D12Resource* density, ID3D12Resource* vertices,
                  ID3D12Resource* commands, ID3D12Resource* prevVertices,
                bool verticesUnchanged, MeshTimestamps* timings) {
    const auto count = batch.size() + survivors.size();
    if (count > slots_ || batch.size() > batchLimit_ || frameIndex >= Frames ||
        prevVertices == vertices || (verticesUnchanged && !batch.empty()))
        throw std::invalid_argument("Invalid DX12 mesh frame");
    auto* const pages = pages_[frameIndex].Get();
    void* mapped = nullptr;
    D3D12_RANGE noReads{};
    check(pages->Map(0, &noReads, &mapped), "Map mesh pages");
    if (allocator_) {
        // The destination is two ticks old. A surviving body can be retained
        // only if neither intervening publication introduced a new bake.
        // Never carry these private bits into density evaluation or Vista.
        for (auto& visit : visits_) visit = static_cast<unsigned char>((visit << 2) & 60u);
        for (size_t i = 0; i < count; ++i) {
            const bool incomingPage = i < batch.size();
            Page page = incomingPage ? batch[i] : survivors[i - batch.size()];
            auto& history = visits_[page.slot];
            if (history & 48u) {
                page.visible |= 1u << 30;
                if (!incomingPage && (history & 8u)) page.visible |= 1u << 31;
            }
            history = static_cast<unsigned char>(history | (incomingPage ? 1u : 2u));
            static_cast<Page*>(mapped)[i] = page;
        }
    } else {
        if (!batch.empty()) std::memcpy(mapped, batch.data(), batch.size() * sizeof(Page));
        if (!survivors.empty())
            std::memcpy(static_cast<Page*>(mapped) + batch.size(), survivors.data(), survivors.size() * sizeof(Page));
    }
    const D3D12_RANGE written{0, count * sizeof(Page)};
    pages->Unmap(0, &written);

    const unsigned incoming = static_cast<unsigned>(batch.size());
    const unsigned constants[] = {incoming, static_cast<unsigned>(count), capacity_, 0};
    auto* const oldTable = slices_[active_].Get();
    auto* const newTable = slices_[1 - active_].Get();
    ID3D12Resource* resources[] = {density, prevVertices, vertices, oldTable, newTable,
                              scratch_.Get(), commands, counters_.Get()};
    list->SetComputeRootSignature(root_.Get());
    list->SetComputeRoot32BitConstants(0, 4, constants, 0);
    list->SetComputeRootShaderResourceView(1, pages->GetGPUVirtualAddress());
    for (unsigned i = 0; i < 8; ++i)
        if (i == 1) list->SetComputeRootShaderResourceView(2 + i, resources[i]->GetGPUVirtualAddress());
        else list->SetComputeRootUnorderedAccessView(2 + i, resources[i]->GetGPUVirtualAddress());

    static const unsigned width = core::graphicsOption("ISOLITH_MESH_BATCH", 0, 0, 64);
    const auto dispatch = [&](Pass pass, unsigned x, unsigned y) {
        list->SetPipelineState(pipelines_[pass].Get());
        if (pass == Count || pass == Emit) dispatchPages(list, 0, 3, y, x, width);
        else if (pass == ScanPages) dispatchPages(list, 0, 3, x, 1, width);
        else vgtrace::dispatch(list,x, y, 1);
        if (timings) {
            static constexpr const char* labels[NumPasses] = {
                "classify", "scan", "allocation", "fallback_caps", "compaction",
                "emission", "copy_survivors", "count_caps", "emit_caps", "capture_section"};
            timings->mark(list, labels[pass]);
        }
    };
    const auto hasMask = [](const Page& page) { return (page.visible & 1u) && (page.visible & 126u); };
    const bool caps = std::any_of(batch.begin(), batch.end(), hasMask) ||
                      std::any_of(survivors.begin(), survivors.end(), hasMask);
    const auto scratchBarrier = orderUav(scratch_.Get());
    if (incoming) {
        const auto generated = orderUav(density);
        vgtrace::barriers(list,1, &generated);
        dispatch(Count, Blocks, incoming);
        vgtrace::barriers(list,1, &scratchBarrier);
        dispatch(ScanPages, incoming, 1);
        vgtrace::barriers(list,1, &scratchBarrier);
    }
    if (caps) {
        dispatch(CountCaps, static_cast<unsigned>(count), 1);
        vgtrace::barriers(list,1, &scratchBarrier);
    }
    // Resolve capacity before publishing any slices. On the ordinary path
    // CountFallbackCaps exits uniformly without touching the density pool.
    dispatch(Preflight, 1, 1);
    vgtrace::barriers(list,1, &scratchBarrier);
    if (count) {
        dispatch(CountFallbackCaps, static_cast<unsigned>(count), 1);
        vgtrace::barriers(list,1, &scratchBarrier);
    }
    dispatch(Compact, 1, 1);
    const D3D12_RESOURCE_BARRIER published[] = {orderUav(newTable), scratchBarrier};
    vgtrace::barriers(list,2, published);
    // Head and tail are disjoint by construction. Neither dispatch waits for the other.
    if (incoming) dispatch(Emit, Blocks, incoming);
    if (!verticesUnchanged) {
        if (count) dispatch(EmitCaps, static_cast<unsigned>(count), 1);
        if (!survivors.empty()) dispatch(CopySurvivors, static_cast<unsigned>(survivors.size()), 1);
    }

    // Copy diagnostics to the frame's readback slot without a CPU or queue wait.
    D3D12_RESOURCE_BARRIER copy{};
    copy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    copy.Transition = {counters_.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COPY_SOURCE};
    vgtrace::barriers(list,1, &copy);
    list->CopyBufferRegion(readback_[frameIndex].Get(), 0, counters_.Get(), 0, sizeof(MeshStats));
    std::swap(copy.Transition.StateBefore, copy.Transition.StateAfter);
    const D3D12_RESOURCE_BARRIER finish[] = {copy, orderUav(oldTable), scratchBarrier,
                                              orderUav(density), orderUav(vertices), orderUav(commands)};
    vgtrace::barriers(list,6, finish);
    submitted_[frameIndex] = true;
    active_ = 1 - active_;
}

void Mesh::captureSection(ID3D12GraphicsCommandList* cmd, D3D12_GPU_VIRTUAL_ADDRESS jobs,
                          unsigned first, unsigned count, unsigned axis,
                          bool keepNegative, float plane, ID3D12Resource* destination) {
    // Reuse the MC root signature and bindings. The final UAV barriers in record()
    // make both the visibility decisions and newly sculpted densities available.
    // Redirect t0 to face jobs and u7 to snapshot storage after the statistics copy.
    cmd->SetComputeRootShaderResourceView(1, jobs);
    cmd->SetPipelineState(pipelines_[CaptureSection].Get());
    cmd->SetComputeRootUnorderedAccessView(9, destination->GetGPUVirtualAddress());
    unsigned bits;
    std::memcpy(&bits, &plane, sizeof(plane));
    const unsigned args[]{first, bits, axis | (keepNegative ? 4u : 0u)};
    cmd->SetComputeRoot32BitConstants(0, 3, args, 1);
    vgtrace::dispatch(cmd, count, 1, 1);
}

MeshStats Mesh::stats(unsigned frameIndex) const {
    if (frameIndex >= Frames || !submitted_[frameIndex]) return {};
    auto* const readback = readback_[frameIndex].Get();
    D3D12_RANGE reads{0, sizeof(MeshStats)}, noWrites{};
    void* mapped = nullptr;
    check(readback->Map(0, &reads, &mapped), "Map mesh diagnostics");
    MeshStats result{};
    std::memcpy(&result, mapped, sizeof(result));
    readback->Unmap(0, &noWrites);
    return result;
}

} // namespace dxcompute
