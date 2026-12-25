#pragma once

#include "compute/svo/bitstreamStore.h"
#include "compute/svo/sectorSpace.h"
#include "scene/sceneComponents.h"

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace compute::svo {
    class VoxelLayer;

    inline constexpr uint32_t kVoxelLayerMagic = 0x524C5856u;

    inline constexpr uint32_t kVoxelLayerVersion = 1u;

    inline constexpr uint32_t kVoxelLayerFlagRawStorage = 1u << 0;

    inline constexpr uint32_t voxelLayerFlagsFor(VoxelStorageMode mode) {
        return mode == VoxelStorageMode::Raw ? kVoxelLayerFlagRawStorage : 0u;
    }

    inline constexpr VoxelStorageMode voxelLayerStorageFrom(uint32_t flags) {
        return (flags & kVoxelLayerFlagRawStorage) ? VoxelStorageMode::Raw
                                                   : VoxelStorageMode::Compressed;
    }

    struct VoxelLayerFileEntry {
        uint32_t lod = 0;
        uint32_t sectorIndex = kInvalidSector;

        uint64_t occupancy = 0;

        uint64_t offset = 0;
        uint32_t bytes = 0;
    };

    struct VoxelLayerFileHeader {
        uint64_t uuid = 0;
        std::string name;

        core::VoxelBlendMode blend = core::VoxelBlendMode::Union;
        float blendRadius = 0.0f;
        int32_t order = 0;

        uint32_t minCx = 1, minCy = 1, minCz = 1;
        uint32_t maxCx = 0, maxCy = 0, maxCz = 0;

        uint32_t gridX = 0, gridY = 0, gridZ = 0;

        VoxelStorageMode storage = VoxelStorageMode::Compressed;
    };

    class VoxelLayerFile {
    public:
        VoxelLayerFile() = default;
        ~VoxelLayerFile() { close(); }

        VoxelLayerFile(const VoxelLayerFile&) = delete;
        VoxelLayerFile& operator=(const VoxelLayerFile&) = delete;

        static bool write(const VoxelLayer& layer, const std::string& path);

        // Both whole-layer saves and streaming imports use the same wire format.
        static constexpr uint32_t directoryEntryBytes = 32;
        static std::vector<uint8_t> encodeHeader(const VoxelLayerFileHeader& header,
                                                 uint32_t sectorCount);
        static void appendEntry(std::vector<uint8_t>& bytes, const VoxelLayerFileEntry& entry);

        bool open(const std::string& path);
        void close();

        bool isOpen() const { return m_file != nullptr; }

        const std::string& path() const { return m_path; }
        const VoxelLayerFileHeader& header() const { return m_header; }
        const std::vector<VoxelLayerFileEntry>& entries() const { return m_entries; }

        uint64_t payloadBytes() const { return m_payloadBytes; }
        uint64_t chunks() const { return m_chunks; }

        uint64_t occupancyOf(uint32_t lod, uint32_t sectorIndex) const;

        bool readSector(uint32_t lod, uint32_t sectorIndex, std::vector<uint8_t>& out) const;

        // Where a sector LIVES, without reading it. Pure: it touches nothing but the index
        // parsed at open(), so any number of I/O threads may ask at once -- which
        // readSector() cannot offer, because it seeks a single shared FILE handle.
        bool locate(uint32_t lod, uint32_t sectorIndex,
                    uint64_t& outOffset, uint32_t& outBytes, uint64_t& outOccupancy) const;

    private:
        size_t findEntry(uint32_t lod, uint32_t sectorIndex) const;

        uint64_t m_payloadBytes = 0, m_chunks = 0;
        std::string m_path;
        std::FILE*  m_file = nullptr;
        mutable std::mutex m_readMutex;

        VoxelLayerFileHeader m_header;
        std::vector<VoxelLayerFileEntry> m_entries;

        std::vector<std::pair<uint32_t, uint32_t>> m_index;
    };

}
