#pragma once
/**
 * @file voxelLayerFile.h
 * @brief The `.voxel` file: a VoxelLayer's bytes on disk, with a sector
 *        directory, so that a layer survives a reload AND can be read a sector
 *        at a time.
 *
 * ============================================================================
 * WHY THIS IS A DIRECTORY AND NOT JUST A DUMP
 * ============================================================================
 *
 * §0.15.5's item 3 said "a voxelized layer is still lost on reload", and the
 * obvious repair is to write the layer's containers out and read them all back
 * on load. That fixes persistence and makes the SECOND problem permanent: a
 * layer covering a real region of the editor's 128x20x128 world is hundreds of
 * megabytes of L2, and loading a scene would page every byte of it into RAM
 * before the first frame -- for a camera that can see a few thousand chunks.
 *
 * So the file carries a TOC of `(lod, sectorIndex, occupancy, offset, bytes)`
 * and nothing else is read until something asks for that sector. Which means
 * the file is not only the SAVE, it is the tier below L2:
 *
 *     radius streaming  ->  read sector from `.voxel`  ->  L2 (BitstreamArena)
 *     screen-space L1   ->  decode sector              ->  layer's unpack cache
 *
 * ⚠️ AND THAT IS WHAT MAKES L2 EVICTABLE AT ALL. A layer with no file behind it
 * files its sectors as `Voxelized`, which the arena is forbidden to drop,
 * because dropping them destroys the only copy. A file-backed layer files them
 * as `Warm` -- the bytes are on disk, so forgetting one costs a read. Radius
 * streaming into a tier that cannot forget is not streaming, it is loading.
 *
 * ============================================================================
 * THE LAYOUT
 * ============================================================================
 *
 * Little-endian throughout, which is not a portability claim -- this engine is
 * x64 Windows and the codec's containers are already host-endian byte blobs
 * (packetContainer.h). Stated so that a future reader knows it was a decision.
 *
 *   header      fixed, `kHeaderBytes`, starting with the magic and the version
 *   name        `nameBytes` of UTF-8, no terminator
 *   directory   `sectorCount` x `DiskEntry`, ascending by (lod, sectorIndex)
 *   payload     the containers, in directory order
 *
 * Offsets in the directory are ABSOLUTE file offsets, and every one is checked
 * against the real file length on open. A truncated file therefore refuses to
 * open rather than handing the decoder a short buffer -- which would produce
 * geometry in cells nobody authored, minutes later, with nothing pointing here.
 *
 * ============================================================================
 * DEVICE-FREE, AND ENGINE-FREE
 * ============================================================================
 *
 * No CUDA and no `VoxelLayer` in the reader: it is a file, a header and a
 * vector of directory entries, so the round-trip can be tested without a card
 * and the writer can be pointed at any container source. `VoxelLayer` owns the
 * policy (what class to file the bytes under, when to fault); this owns the
 * bytes.
 */

#include "compute/svo/sectorSpace.h"
#include "scene/sceneComponents.h"   // core::VoxelBlendMode

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace compute::svo {

    class VoxelLayer;

    /// 'V','X','L','R' -- "voxel layer, raw sectors".
    inline constexpr uint32_t kVoxelLayerMagic = 0x524C5856u;

    /// Bumped when the layout changes in a way a reader cannot absorb. The
    /// reader refuses anything it does not recognise rather than guessing, for
    /// the reason the whole file exists: a misread container is density in the
    /// wrong cell, and there is no version of that which is better than an
    /// error message.
    inline constexpr uint32_t kVoxelLayerVersion = 1u;

    /// What the reader knows about one stored sector without touching its bytes.
    struct VoxelLayerFileEntry {
        uint32_t lod = 0;
        uint32_t sectorIndex = kInvalidSector;

        /// Which of the sector's 64 slots the container carries. Mirrored here so
        /// that "does this layer hold chunk k" is answerable from the directory,
        /// with no read and no decode -- which is what `VoxelLayer::holds()` needs
        /// once the bytes themselves may have been evicted from L2.
        uint64_t occupancy = 0;

        uint64_t offset = 0;   ///< absolute, into the file
        uint32_t bytes = 0;
    };

    /// Everything about a layer the file carries that is not a container.
    struct VoxelLayerFileHeader {
        uint64_t uuid = 0;
        std::string name;

        core::VoxelBlendMode blend = core::VoxelBlendMode::Union;
        float blendRadius = 0.0f;
        int32_t order = 0;

        uint32_t minCx = 1, minCy = 1, minCz = 1;
        uint32_t maxCx = 0, maxCy = 0, maxCz = 0;

        /// The MACRO-CHUNK grid the layer was authored against. Kept because the
        /// sector indices in the directory are meaningless without it: a sector
        /// index is a cell of a grid derived from this, so reading a layer back
        /// into a differently-sized world would file every container under a cell
        /// of the world nobody authored. `VoxelLayer::openFile()` refuses the
        /// mismatch rather than resampling, exactly as `SculptLayerData` refuses a
        /// canvas-resolution change.
        uint32_t gridX = 0, gridY = 0, gridZ = 0;
    };

    /**
     * @brief An open `.voxel`, read lazily.
     *
     * Holds a `FILE*` for its lifetime, which is what makes a sector read a
     * seek and a fread rather than a re-open. Not thread-safe: driven from the
     * tick that owns the streamer, like everything else in this layer.
     */
    class VoxelLayerFile {
    public:
        VoxelLayerFile() = default;
        ~VoxelLayerFile() { close(); }

        VoxelLayerFile(const VoxelLayerFile&) = delete;
        VoxelLayerFile& operator=(const VoxelLayerFile&) = delete;

        /**
         * @brief Writes @p layer's whole store to @p path, atomically.
         *
         * Atomically meaning: written to `path + ".tmp"` and renamed over the
         * target once every byte is down. A layer's bytes are the ONLY copy of
         * that density (§0.15.2 is about the arena; the file is now the record),
         * so a crash halfway through a save must not leave a valid-looking header
         * over a truncated payload.
         *
         * Creates parent directories as needed. Logs its own failures.
         */
        static bool write(const VoxelLayer& layer, const std::string& path);

        /// Opens and reads the header and directory. The payload is NOT read.
        /// @return false when the file is missing, is not a `.voxel`, is of an
        ///         unknown version, or is shorter than its own directory claims.
        bool open(const std::string& path);
        void close();

        bool isOpen() const { return m_file != nullptr; }

        const std::string& path() const { return m_path; }
        const VoxelLayerFileHeader& header() const { return m_header; }
        const std::vector<VoxelLayerFileEntry>& entries() const { return m_entries; }

        /// Bytes of container payload the file holds. For the readout, and for
        /// the estimate a load shows before it streams anything.
        uint64_t payloadBytes() const;

        /// Which slots of @p sectorIndex the file carries; 0 when it has no such
        /// sector. The durable answer to "does this layer cover chunk k",
        /// unaffected by what L2 happens to be holding.
        uint64_t occupancyOf(uint32_t lod, uint32_t sectorIndex) const;

        /// Reads one sector's container. @p out is cleared first and is left
        /// empty on any failure.
        /// @return false when the sector is not in the directory or the read
        ///         came up short -- both of which are refusals rather than
        ///         partial answers, for the reason in the file header.
        bool readSector(uint32_t lod, uint32_t sectorIndex, std::vector<uint8_t>& out) const;

    private:
        /// Directory index of (lod, sectorIndex), or SIZE_MAX.
        size_t findEntry(uint32_t lod, uint32_t sectorIndex) const;

        std::string m_path;
        std::FILE*  m_file = nullptr;

        VoxelLayerFileHeader m_header;
        std::vector<VoxelLayerFileEntry> m_entries;

        /// Sector KEY -> index into m_entries. A layer covering a real region has
        /// thousands of sectors and `ensureSectorResident()` is called per chunk
        /// of the streaming queue, so the lookup may not be a linear scan.
        std::vector<std::pair<uint32_t, uint32_t>> m_index;   ///< sorted by key
    };

} // namespace compute::svo
