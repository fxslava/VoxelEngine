#pragma once

#include "dxcompute/page.h"
#include <d3d12.h>
#include <wrl/client.h>
#include <vector>
#include <stdexcept>

namespace dxcompute {

struct MeshStats {
    unsigned requiredVertices, emittedVertices, overflowPages, activePages;
    unsigned slot0Center, visibleVertices, visiblePages, densityHash;
    // Replaced descendants are covered, not rejected. Only uncoveredPages
    // indicates that even the coarsest available cover could not be funded.
    unsigned deferredPages, deferredVisiblePages, minimumLod, uncoveredPages;
};
static_assert(sizeof(MeshStats) == 48);

// One timestamp at each executed stage boundary. Missing dispatches have
// no row, as opposed to a measured zero-duration dispatch.
struct MeshTimestamps {
    static constexpr unsigned Limit = 16;
    ID3D12QueryHeap* heap = nullptr;
    unsigned base = 0, used = 0;
    const char* names[Limit]{};
    void mark(ID3D12GraphicsCommandList* list, const char* name) {
        if (used == Limit) throw std::logic_error("Geometry timestamp overflow");
        list->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, base + used);
        names[used++] = name;
    }
};

class Mesh {
public:
    void initialize(ID3D12Device* device, unsigned slots, unsigned maxBatch, unsigned maxVertices,
                    bool integratedProfile = false, unsigned vertexBytes = 60, unsigned defaultAllocator = 0);

    // Recorded into root constants. The first dispatch after a resize must
    // rebuild all live handles, with no survivors from the old vertex pool.
    void setCapacity(unsigned vertices) { capacity_ = vertices; visits_.assign(visits_.size(), 0); }
    unsigned allocator() const { return allocator_; }

    // Ordered on one compute queue. The caller fences each upload frame before reuse,
    // supplies unique live slots and owns density, vertex and indirect transitions.
    // prevVertices is a non-pixel SRV. Others are UAVs. Slots are mesh handles.
    // verticesUnchanged requires the same initialized destination layout,
    // including the transient caps, with no density writes since its last use.
    void record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                const std::vector<Page>& survivors, unsigned frameIndex,
                ID3D12Resource* density, ID3D12Resource* vertices,
                ID3D12Resource* commands, ID3D12Resource* prevVertices,
                bool verticesUnchanged = false, MeshTimestamps* timings = nullptr);
    // Immediately after record(), while t0/u0/u5 still name this publication.
    static constexpr unsigned SectionTableBytes = 256 * 8; // packed MC cases
    static constexpr unsigned SectionBytes = 2208; // header + 33x33 pairs, padded
    void captureSection(ID3D12GraphicsCommandList*, D3D12_GPU_VIRTUAL_ADDRESS jobs,
                        unsigned first, unsigned pageCount, unsigned axis,
                        bool keepNegative, float planeInVoxels, ID3D12Resource* destination);
    ID3D12Resource* currentSlices() const { return slices_[active_].Get(); }
    uint64_t scratchBytes() const { return scratch_->GetDesc().Width; }

    // Diagnostic only. Read a completed frame slot before recording its next use.
    MeshStats stats(unsigned frameIndex) const;

private:
    using Buffer = Microsoft::WRL::ComPtr<ID3D12Resource>;
    enum Pass { Count, ScanPages, Preflight, CountFallbackCaps, Compact, Emit, CopySurvivors, CountCaps, EmitCaps, CaptureSection, NumPasses };
    static constexpr unsigned Frames = 3;
    unsigned slots_ = 0, batchLimit_ = 0, capacity_ = 0;
    unsigned active_ = 0;
    unsigned allocator_ = 0;
    // Two-bit state per tick. No CPU dependency on GPU-generated offsets.
    std::vector<unsigned char> visits_;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipelines_[NumPasses];
    Buffer pages_[Frames], readback_[Frames], scratch_, slices_[2], counters_;
    bool submitted_[Frames]{};
};

} // namespace dxcompute
