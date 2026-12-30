#pragma once
#include "compute/svo/vistaManager.h"
#include "compute/svo/adaptiveResidency.h"
#include "dxcompute/density.h"
#include "dxcompute/mesh.h"
#include "dxcompute/geometryBudget.h"
#include "dxcompute/geometryTrace.h"
#include "dxcompute/renderPacket.h"
#include "dxcompute/residency.h"
#include "dxcompute/sectionClip.h"
#include <fstream>
#include "rhi/device/graphicsDevice.h"
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace core {
    struct DensityArenaMetrics;
    struct DensityArenaSlot;
}

namespace dxcompute {
    struct GeometryStats {
        uint64_t frame = 0, gpuFrame = 0;
        unsigned minimumLod = 0;
        unsigned requestedBudgetMB = 0, effectiveBudgetMB = 0, capacity = 0;
        HRESULT allocationResult = S_OK;
        unsigned requested = 0, resident = 0, admitted = 0, fallback = 0, uncovered = 0;
        std::array<unsigned, compute::svo::SVO_MAX_LODS> visible{};
        // Most recently completed diagnostics. Never force a readback for UI.
        MeshStats gpu{};
        uint64_t dirty = 0, refreshed = 0, temperatures = 0, transfers = 0, requests = 0;
        uint64_t refreshSlotChecks = 0, refreshSlotChanges = 0, refreshDeferred = 0;
        uint64_t densityBytes = 0, planningMicros = 0;
        unsigned vistaRoots = 0, feedbackIds = 0, splits = 0, dependencies = 0;
        std::array<unsigned, compute::svo::SVO_MAX_LODS> demands{};
    };

    // The CUDA manager's allocator and interop resources are CUDA-specific.
    // Drive the same four-phase frame, vista and queue policy with a DX12 sink.
    class VirtualGeometryManager final : private compute::svo::IGeometryPhaseSink {
        using Key = compute::svo::PageKey;
        using Ops = std::vector<compute::svo::GeometryOperation>;
        static constexpr unsigned Slots = Residency::Slots, Batch = compute::svo::kCameraAdmissionsPerFrame, Refresh = compute::svo::kRefreshesPerFrame, Frames = 2;
        struct Frame {
            rhi::gpuBuffer commands, elapsed, sectionJobs;
            struct Snapshot {
                rhi::gpuBuffer density;
                rhi::bindlessIndex srv;
            };
            std::array<Snapshot,7> sections;
            // Captured at submission, immutable through this frame's fence.
            struct Binding {
                Key key;
                unsigned slot;
                uint64_t revision;
                bool refresh;
            };
            std::vector<Binding> bindings, waiting;
            GeometryTrace::Slot trace;
            size_t incoming = 0;
            rhi::gpuBuffer indirectProof;
            uint64_t acknowledge = 0;
            uint64_t fence = 0;
            // Keep readback diagnostics paired with the submission, including
            // the two frames still in flight across an editor scene change.
            DirectX::XMFLOAT3 eye{};
            std::string scene;
            unsigned requestedMB = 0, effectiveMB = 0, capacity = 0;
            HRESULT allocationResult = S_OK;
        };
        struct RetiredMesh {
            std::unique_ptr<rhi::gpuBuffer[]> vertices;
            uint64_t lastUse;
        };
        rhi::graphicsDevice* device_ = nullptr;
        Frame frames_[Frames];
        std::unique_ptr<rhi::gpuBuffer[]> vertices_;
        std::deque<RetiredMesh> retired_;
        unsigned allocatedBudgetMB_ = 0, meshLimitMB_ = 0;
        rhi::gpuBuffer pool_;
        unsigned front_ = 0, capacity_ = 0;
        uint64_t tick_ = 0, firstFrame_ = 1;
        compute::svo::VistaManager vista_;
        compute::svo::VirtualGeometryFrame plan_;
        Residency residency_;
        compute::svo::AdaptiveResidency adaptive_;
        unsigned minimumLod_ = 0;
        unsigned splitPageLimit_ = UINT_MAX;
        uint64_t partitionStart_ = 0;
        GeometryStats stats_;
        Density source_;
        bool hadMeshSolid_ = false;
        compute::svo::VoxelDataProvider* edits_ = nullptr;
        uint64_t generation_ = 0;
        uint64_t pendingRevision_ = 0;
        std::vector<Key> protected_;
        struct Submitted {
            Key key;
            unsigned slot;
            bool refresh;
        };
        std::vector<Submitted> submitted_;
        unsigned vertexBytes_ = 60;
        Mesh mesh_;
        GeometryBudget grants_;
        const bool editCoverage_=core::graphicsOption("ISOLITH_GEO_EDIT_COVERAGE",1,0,1)!=0;
        Microsoft::WRL::ComPtr<ID3D12QueryHeap> elapsed_;
        uint64_t frequency_ = 0;
        std::unique_ptr<GeometryTrace> trace_;
        rhi::d3d12CommandList list_;
        rhi::d3d12CommandQueue queue_;
        Microsoft::WRL::ComPtr<ID3D12Fence> ready_;
        SectionPartition section_{};
        unsigned rejectedRoots_ = 0, rejectedChildren_ = 0;
        unsigned invalidIds_ = 0, clippedIds_ = 0;
        std::ofstream sectionTrace_;
        std::vector<compute::svo::NeededChunk> roots_, wanted_;
        void refineCoverage(DirectX::XMFLOAT3 eye);
        std::unordered_set<Key> visible_, previous_;
        std::vector<Page> batch_, survivors_, stableLayout_;
        unsigned stableFrames_ = 0;
        void initializeResources(rhi::graphicsDevice&);
        HRESULT tryAllocateMesh(unsigned budgetMB);
        unsigned requestedMeshMB() const;
        void configureMesh();
        void collectRetired();
        void invalidateMesh();
        void applyOperations(const Ops&) override;
        void flipTables() override;
        void meshOperations(const Ops&) override;
        void captureSections(Frame&, ID3D12GraphicsCommandList*);
        void inspect(unsigned index, uint64_t frame);
    public:
        compute::render::VoxelRenderManager packet;
        void initialize(rhi::graphicsDevice&, const std::filesystem::path&);
        void initialize(rhi::graphicsDevice&, const entt::registry&);
        void setProvider(compute::svo::VoxelDataProvider* provider) {
            edits_ = provider;
            source_.setProvider(provider);
            generation_ = 0;
            invalidateMesh();
            residency_.invalidate(packet.world, {}, true);
            vista_.invalidate();
        }
        // Keep separate accepted CSG footprints for material and vegetation.
        // A mask stack change can still require one world-sized region.
        std::vector<compute::svo::WorldBounds> refresh(const entt::registry&);
        const GeometryStats& stats() const { return stats_; }
        core::DensityArenaMetrics densityMetrics() const;
        unsigned densityCapacity() const { return residency_.capacity(); }
        void densitySlots(std::vector<core::DensityArenaSlot>& out) const;
        // The renderer must signal this value on the device's sim fence after
        // consuming the packet, even when the draw mask hides every cascade.
        uint64_t tick(DirectX::XMFLOAT3 eye, const std::string& scene);
        void finish();
        ~VirtualGeometryManager();
    };
}
