#pragma once

#include "dxcompute/page.h"
#include <d3d12.h>
#include <wrl/client.h>
#include <vector>

namespace dxcompute {

struct MeshStats {
    unsigned requiredVertices, emittedVertices, overflowPages, activePages;
    unsigned slot0Center, visibleVertices, visiblePages, densityHash;
    // Replaced descendants are covered, not rejected. Only uncoveredPages
    // indicates that even the coarsest available cover could not be funded.
    unsigned deferredPages, deferredVisiblePages, minimumLod, uncoveredPages;
};
static_assert(sizeof(MeshStats) == 48);

class Mesh {
public:
    void initialize(ID3D12Device* device, unsigned slots, unsigned maxBatch, unsigned maxVertices);

    // Recorded into root constants. The first dispatch after a resize must
    // rebuild all live handles, with no survivors from the old vertex pool.
    void setCapacity(unsigned vertices) { capacity_ = vertices; }

    // Ordered on one compute queue. The caller fences each upload frame before reuse,
    // supplies unique live slots and owns density, vertex and indirect transitions.
    // prevVertices is a non-pixel SRV. Others are UAVs. Slots are mesh handles.
    // verticesUnchanged requires the same initialized destination layout,
    // including the transient caps, with no density writes since its last use.
    void record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                const std::vector<Page>& survivors, unsigned frameIndex,
                ID3D12Resource* density, ID3D12Resource* vertices,
                ID3D12Resource* commands, ID3D12Resource* prevVertices,
                bool verticesUnchanged = false);

    // Diagnostic only. Read a completed frame slot before recording its next use.
    MeshStats stats(unsigned frameIndex) const;

private:
    using Buffer = Microsoft::WRL::ComPtr<ID3D12Resource>;
    enum Pass { Count, ScanPages, Preflight, CountFallbackCaps, Compact, Emit, CopySurvivors, CountCaps, EmitCaps, NumPasses };
    static constexpr unsigned Frames = 3;
    unsigned slots_ = 0, batchLimit_ = 0, capacity_ = 0;
    unsigned active_ = 0;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipelines_[NumPasses];
    Buffer pages_[Frames], readback_[Frames], scratch_, slices_[2], counters_;
    bool submitted_[Frames]{};
};

} // namespace dxcompute
