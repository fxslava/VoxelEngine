#pragma once
#include "compute/svo/vistaManager.h"
#include "dxcompute/density.h"
#include "dxcompute/mesh.h"
#include "dxcompute/renderPacket.h"
#include "rhi/device/graphicsDevice.h"

namespace dxcompute {
    // The CUDA manager's allocator and interop resources are CUDA-specific.
    // Drive the same four-phase frame, vista and queue policy with a DX12 sink.
    class VirtualGeometryManager final : private compute::svo::IGeometryLedger,
                                         private compute::svo::IGeometryPhaseSink {
        using Key = compute::svo::PageKey;
        using Ops = std::vector<compute::svo::GeometryOperation>;
        struct Entry { unsigned slot; uint64_t lastVisible; };
        using Table = std::unordered_map<Key, Entry>;
        static constexpr unsigned Slots = 1536, Batch = 24, Frames = 2;
        struct Frame {
            Table pages;
            rhi::gpuBuffer vertices, commands;
            uint64_t fence = 0;
        };
        rhi::graphicsDevice* device_ = nullptr;
        Frame frames_[Frames];
        rhi::gpuBuffer pool_;
        unsigned front_ = 0, capacity_ = 0;
        uint64_t tick_ = 0;
        compute::svo::VistaManager vista_;
        compute::svo::VirtualGeometryFrame plan_;
        Density source_;
        Mesh mesh_;
        rhi::d3d12CommandList list_;
        rhi::d3d12CommandQueue queue_;
        Microsoft::WRL::ComPtr<ID3D12Fence> ready_;
        std::vector<compute::svo::NeededChunk> wanted_;
        std::unordered_set<Key> visible_, required_;
        std::vector<Key> retire_;
        std::vector<Page> batch_, survivors_;
        bool isResident(Key key) const override;
        void collectResidentPages(std::vector<compute::svo::ResidentPageView>&) const override;
        void applyOperations(const Ops&) override;
        void flipTables() override;
        void meshOperations(const Ops&) override;
        void inspect(unsigned index, uint64_t frame);
    public:
        compute::render::VoxelRenderManager packet;
        void initialize(rhi::graphicsDevice&, const std::filesystem::path&);
        uint64_t tick(DirectX::XMFLOAT3 eye);
        void finish();
        ~VirtualGeometryManager();
    };
}
