#pragma once

#include "dxcompute/density.h"
#include <deque>

namespace dxcompute {
    struct AuthoringStats {
        uint64_t gpuBytes = 0, stagingBytes = 0, transfers = 0, evictions = 0;
        uint64_t hits = 0, commits = 0, conflicts = 0, backpressure = 0;
        unsigned resident = 0, dirty = 0, queued = 0;
    };

    // Serial GPU transactions keep overlapping strokes in submission order.
    // Fine slots are an edit LRU. A private scratch slot per coarser level
    // stages the existing parent, whose changed octant is filtered on readback.
    class Authoring {
        using Key = compute::svo::VoxelChunkKey;
        using Provider = compute::svo::VoxelDataProvider;
        static constexpr unsigned Levels = compute::svo::SVO_MAX_LODS;
        static constexpr unsigned FineSlots = 32, MaxQueued = 64;
        static constexpr unsigned Scratch = FineSlots + Levels - 1;
        static constexpr size_t Stride = 33 * 33 * 33 * sizeof(uint32_t);
        struct Slot {
            Key key;
            uint64_t revision = 0, touched = 0;
        };
        struct Job {
            DensityDab dab;
            Key low, high, cursor;
        };

        using Face = std::array<uint8_t, 32 * 32>;
        std::vector<Face> frontier_;
        std::array<unsigned,3> faceIndices_{};
        std::array<Face,3> nextFaces_{};
        std::vector<std::pair<Key,uint64_t>> dependencies_;
        Provider* provider_ = nullptr;
        Density evaluator_;
        Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue_;
        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator_;
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list_;
        Microsoft::WRL::ComPtr<ID3D12Fence> fence_;
        Microsoft::WRL::ComPtr<ID3D12Resource> pool_, readback_;
        uint64_t serial_ = 0;
        std::array<Slot, FineSlots> slots_{};
        unsigned slot_ = 0;
        std::deque<Job> jobs_;
        std::array<compute::svo::VoxelEdit, Levels> edits_{};
        std::vector<uint8_t> result_;
        bool inFlight_ = false, staged_ = false, cancelled_ = false;
        AuthoringStats stats_;
        void create(ID3D12Device* device, Provider& provider);
        void submit();
        void publish();
        void advance();
    public:
        void initialize(ID3D12Device*, Provider&, const entt::registry&);
        void initialize(ID3D12Device*, Provider&, const std::filesystem::path&);
        bool enqueue(DensityDab dab);
        void update();
        bool idle() const { return jobs_.empty() && !inFlight_; }
        void cancel();
        bool flush();
        ~Authoring();
        AuthoringStats stats() const;
        void refresh(const entt::registry& scene);
    };
}
