#pragma once

#include "compute/svo/voxelLayerFile.h"
#include "compute/svo/voxelDataProvider.h"
#include "dxcompute/page.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <unordered_map>

namespace dxcompute {
    // GPU imports arrive in sector order. Only the current sector and the directory
    // are staged in memory. The final path is published after the last complete sector.
    class RawLayerWriter {
    public:
        RawLayerWriter(const std::filesystem::path& target,
                       const compute::svo::SvoWorldConfig& config,
                       uint64_t uuid, const std::string& name);
        ~RawLayerWriter();
        void setBlend(core::VoxelBlendMode blend, float radius, int32_t order);
        void setFootprint(uint32_t x0, uint32_t y0, uint32_t z0,
                          uint32_t x1, uint32_t y1, uint32_t z1);
        void setStorage(compute::svo::VoxelStorageMode storage);
        void add(const Page& page, const uint8_t* bytes);
        void finish();

    private:
        void flushSector();

        std::filesystem::path target_, temp_;
        std::ofstream file_;
        compute::svo::VoxelLayerFileHeader header_;
        compute::svo::CascadeSectorSpace space_;
        std::vector<uint8_t> directory_, sector_;
        uint32_t key_ = compute::svo::kInvalidSector;
        uint64_t mask_ = 0;
    };

    // Legacy class name. Both RAW and CUDA v2 compressed files are immutable inputs.
    // read() never touches disk. Keep the snapshot through the upload copy.
    class RawLayer {
    public:
        using Snapshot = std::shared_ptr<const std::array<uint8_t, 32768>>;
        static constexpr size_t maxPages = 320, maxPending = 64;
        struct Stats {
            size_t resident = 0, pending = 0;
            uint64_t readBytes = 0, failures = 0, evictions = 0, backpressure = 0;
        };
        RawLayer(const std::filesystem::path& path, const compute::svo::SvoWorldConfig& config,
                 uint64_t uuid);
        ~RawLayer();
        const auto& header() const { return file_.header(); }
        uint64_t payloadBytes() const { return file_.payloadBytes(); }
        uint64_t chunks() const { return file_.chunks(); }
        compute::svo::VoxelRead read(const Page& page, unsigned halo, Snapshot& out) const;
        compute::svo::VoxelRead readBlocking(const Page& page, unsigned halo, Snapshot& out) const;
        Stats stats() const;
        // Optional loading-thread validation and sign summary. Never call in a frame.
        bool preflight();
        bool occupied(const Page& page, bool includeSolid = false) const;

    private:
        struct Reader;
        struct Summary;
        compute::svo::VoxelRead request(const Page&, unsigned halo, Snapshot&, bool wait) const;
        compute::svo::VoxelLayerFile file_;
        compute::svo::CascadeSectorSpace space_;
        std::shared_ptr<const Summary> summary_;
        std::unique_ptr<Reader> reader_;
    };
}
