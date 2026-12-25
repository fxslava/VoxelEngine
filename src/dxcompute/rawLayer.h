#pragma once

#include "compute/svo/voxelLayerFile.h"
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

    // Pointers are valid for the lifetime of the read-only mapping. No layer
    // payload is copied until the manager has actually granted a page.
    class RawLayer {
    public:
        RawLayer(const std::filesystem::path& path, const compute::svo::SvoWorldConfig& config,
                 uint64_t uuid);
        const auto& header() const { return file_.header(); }
        const uint8_t* data(const Page& page, unsigned halo) const;
        bool occupied(const Page& page) const;

    private:
        struct Chunk {
            const uint8_t* data;
            // Each entry summarizes one subset of the 32³ page. The high bit of
            // each sample is precisely the CUDA MC test (density > 127).
            std::array<uint8_t, 8> sides;
        };
        const Chunk* lookup(const Page& page, unsigned halo) const;
        compute::svo::VoxelLayerFile file_;
        compute::svo::CascadeSectorSpace space_;
        std::shared_ptr<const uint8_t> mapped_;
        std::unordered_map<uint32_t, Chunk> chunks_[compute::svo::SVO_MAX_LODS];
    };
}
