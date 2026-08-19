#include "compute/svo/voxelLayerFile.h"

#include "compute/streaming/packetContainer.h"
#include "compute/svo/voxelLayer.h"
#include "core/logger.h"

#include <algorithm>
#include <cstring>
#include <filesystem>

namespace compute::svo {

    namespace {

        // ====================================================================
        // THE ON-DISK RECORDS
        //
        // Written and read field by field through the helpers below rather than
        // by fwrite'ing a struct. A packed struct would be one line and would
        // make the format a property of the COMPILER'S layout rules -- and the
        // day somebody adds a member in the middle, every `.voxel` on every
        // user's disk becomes a file that reads without an error and decodes
        // into the wrong cells. Enumerating the fields is what makes an
        // incompatible change require a version bump to compile at all.
        // ====================================================================

        constexpr uint32_t kDirEntryBytes = 4 + 4 + 8 + 8 + 4 + 4;   // + 4 pad

        void putU32(std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(uint8_t(v & 0xFFu));
            out.push_back(uint8_t((v >> 8) & 0xFFu));
            out.push_back(uint8_t((v >> 16) & 0xFFu));
            out.push_back(uint8_t((v >> 24) & 0xFFu));
        }

        void putU64(std::vector<uint8_t>& out, uint64_t v) {
            putU32(out, uint32_t(v & 0xFFFFFFFFull));
            putU32(out, uint32_t(v >> 32));
        }

        void putI32(std::vector<uint8_t>& out, int32_t v) {
            putU32(out, static_cast<uint32_t>(v));
        }

        void putF32(std::vector<uint8_t>& out, float v) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            putU32(out, bits);
        }

        struct Reader {
            const uint8_t* data = nullptr;
            size_t bytes = 0;
            size_t at = 0;
            bool ok = true;

            bool need(size_t n) {
                if (!ok || at + n > bytes) { ok = false; return false; }
                return true;
            }
            uint32_t u32() {
                if (!need(4)) return 0;
                const uint32_t v = uint32_t(data[at]) | (uint32_t(data[at + 1]) << 8)
                                 | (uint32_t(data[at + 2]) << 16) | (uint32_t(data[at + 3]) << 24);
                at += 4;
                return v;
            }
            uint64_t u64() {
                const uint64_t lo = u32();
                const uint64_t hi = u32();
                return lo | (hi << 32);
            }
            int32_t i32() { return static_cast<int32_t>(u32()); }
            float f32() {
                const uint32_t bits = u32();
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(v));
                return v;
            }
        };

        /// Header bytes before the name. Fixed, so the name's offset is known
        /// without reading anything.
        constexpr size_t kFixedHeaderBytes =
            4 +          // magic
            4 +          // version
            4 +          // flags (reserved)
            8 +          // uuid
            4 +          // order
            4 +          // blend
            4 +          // blendRadius
            6 * 4 +      // footprint
            3 * 4 +      // grid
            4 +          // nameBytes
            4;           // sectorCount

    } // namespace

    // ═══════════════════════════════════════════════════════════════════════
    // WRITING
    // ═══════════════════════════════════════════════════════════════════════

    bool VoxelLayerFile::write(const VoxelLayer& layer, const std::string& path) {
        if (!layer.isReady()) {
            LOG_ERROR("[VoxelLayerFile] Refusing to write '{}': the layer never came up, so "
                      "there is nothing behind its footprint to save.", path);
            return false;
        }

        const VoxelLayerDesc& desc = layer.desc();
        const SectorBitstreamStore& store = layer.store();

        // ── What there is to write ──────────────────────────────────────────
        //
        // The store's own enumeration rather than a walk of the footprint: the
        // footprint is a conservative BOX and the store holds exactly the sectors
        // the voxelize pass actually filed, which at the edges is fewer. Writing
        // the box would mean writing sectors that do not exist.
        std::vector<uint32_t> keys;
        store.collectSectors(keys);

        // ⚠️ SORTED, AND BY THE KEY, so the directory is in (lod, sectorIndex)
        // order -- the key packs the cascade above the index (sectorSpace.h), so
        // one sort gives both. An unordered_map's iteration order differs between
        // runs of the same binary, and a file whose bytes depend on hash seeding
        // cannot be diffed, deduplicated or compared against a reference.
        std::sort(keys.begin(), keys.end());

        std::vector<uint8_t> head;
        head.reserve(kFixedHeaderBytes + desc.name.size() + keys.size() * kDirEntryBytes);

        putU32(head, kVoxelLayerMagic);
        putU32(head, kVoxelLayerVersion);
        putU32(head, 0u);                                  // flags, reserved
        putU64(head, desc.uuid);
        putI32(head, desc.order);
        putU32(head, static_cast<uint32_t>(desc.blend));
        putF32(head, desc.blendRadius);
        putU32(head, desc.minCx); putU32(head, desc.minCy); putU32(head, desc.minCz);
        putU32(head, desc.maxCx); putU32(head, desc.maxCy); putU32(head, desc.maxCz);

        uint32_t gridX = 0, gridY = 0, gridZ = 0;
        layer.authoredGrid(gridX, gridY, gridZ);
        putU32(head, gridX); putU32(head, gridY); putU32(head, gridZ);

        putU32(head, static_cast<uint32_t>(desc.name.size()));
        putU32(head, static_cast<uint32_t>(keys.size()));

        head.insert(head.end(), desc.name.begin(), desc.name.end());

        // ── The directory, and the payload it points at ─────────────────────
        //
        // Both are built in memory first. The containers total a few hundred MiB
        // at worst and the alternative is two passes over the store with a seek
        // between them -- and `getSector()` hands out a view into the pool's ONE
        // scratch vector, so the second pass would have to re-read every sector
        // anyway. One pass, one buffer, one write.
        const uint64_t dirOffset = uint64_t(head.size());
        const uint64_t payloadOffset = dirOffset + uint64_t(keys.size()) * kDirEntryBytes;

        std::vector<uint8_t> directory;
        directory.reserve(keys.size() * kDirEntryBytes);

        std::vector<uint8_t> payload;

        uint32_t written = 0;
        for (const uint32_t key : keys) {
            const uint32_t lod = sectorKeyLod(key);
            const uint32_t sectorIndex = sectorKeyIndex(key);

            const std::vector<uint8_t>* held = store.getSector(lod, sectorIndex);
            if (!held || held->empty()) {
                // The mirror named a sector the pool could not produce. Refuse the
                // whole save rather than writing a file that is silently missing a
                // region: a layer is the only copy of its density, and a partial
                // save that opens cleanly is worse than no save at all.
                LOG_ERROR("[VoxelLayerFile] Sector {} of LOD{} is in the store's directory and "
                          "not in its pool; refusing to write a partial '{}'.",
                          sectorIndex, lod, path);
                return false;
            }

            putU32(directory, lod);
            putU32(directory, sectorIndex);
            putU64(directory, compute::streaming::containerOccupancy(held->data(), held->size()));
            putU64(directory, payloadOffset + uint64_t(payload.size()));
            putU32(directory, static_cast<uint32_t>(held->size()));
            putU32(directory, 0u);   // pad, keeps the entry 8-byte aligned

            payload.insert(payload.end(), held->begin(), held->end());
            ++written;
        }

        // ── Down, and only then in place ────────────────────────────────────
        const std::filesystem::path target(path);
        std::error_code error;
        if (target.has_parent_path()) {
            std::filesystem::create_directories(target.parent_path(), error);
        }

        const std::filesystem::path temp = std::filesystem::path(path + ".tmp");

        {
            std::FILE* out = nullptr;
            if (fopen_s(&out, temp.string().c_str(), "wb") != 0 || !out) {
                LOG_ERROR("[VoxelLayerFile] Could not open '{}' for writing.", temp.string());
                return false;
            }

            const bool ok =
                std::fwrite(head.data(), 1, head.size(), out) == head.size()
                && (directory.empty()
                    || std::fwrite(directory.data(), 1, directory.size(), out) == directory.size())
                && (payload.empty()
                    || std::fwrite(payload.data(), 1, payload.size(), out) == payload.size());

            std::fclose(out);

            if (!ok) {
                LOG_ERROR("[VoxelLayerFile] Short write to '{}'; the layer was NOT saved.",
                          temp.string());
                std::filesystem::remove(temp, error);
                return false;
            }
        }

        std::filesystem::rename(temp, target, error);
        if (error) {
            // rename() over an existing file is fine on Windows through
            // std::filesystem, but a lock (a viewer, a sync client) is not. Say
            // which file and leave the .tmp for the user to recover from.
            LOG_ERROR("[VoxelLayerFile] Could not move '{}' into place at '{}': {}. The bytes "
                      "are in the .tmp.", temp.string(), path, error.message());
            return false;
        }

        LOG_INFO("[VoxelLayerFile] Wrote '{}': {} sector(s), {:.2f} MiB of containers, "
                 "layer '{}' (uuid {:016x}).",
                 path, written, payload.size() / (1024.0 * 1024.0), desc.name, desc.uuid);
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // READING
    // ═══════════════════════════════════════════════════════════════════════

    bool VoxelLayerFile::open(const std::string& path) {
        close();

        std::error_code error;
        const uintmax_t fileBytes = std::filesystem::file_size(path, error);
        if (error) {
            LOG_WARN("[VoxelLayerFile] '{}' cannot be sized ({}); not opening it.",
                     path, error.message());
            return false;
        }

        std::FILE* file = nullptr;
        if (fopen_s(&file, path.c_str(), "rb") != 0 || !file) {
            LOG_WARN("[VoxelLayerFile] Could not open '{}' for reading.", path);
            return false;
        }

        // The fixed header first, so the name and directory sizes are known
        // before anything is allocated from a number that came out of the file.
        std::vector<uint8_t> fixed(kFixedHeaderBytes);
        if (std::fread(fixed.data(), 1, fixed.size(), file) != fixed.size()) {
            LOG_ERROR("[VoxelLayerFile] '{}' is shorter than a header.", path);
            std::fclose(file);
            return false;
        }

        Reader r{ fixed.data(), fixed.size(), 0, true };

        const uint32_t magic = r.u32();
        if (magic != kVoxelLayerMagic) {
            LOG_ERROR("[VoxelLayerFile] '{}' is not a .voxel (magic {:#010x}).", path, magic);
            std::fclose(file);
            return false;
        }

        const uint32_t version = r.u32();
        if (version != kVoxelLayerVersion) {
            // Refused rather than guessed. See the header: a misread container is
            // density in the wrong cell of the world, which is not a failure mode
            // worth a best effort.
            LOG_ERROR("[VoxelLayerFile] '{}' is version {}; this build reads version {}.",
                      path, version, kVoxelLayerVersion);
            std::fclose(file);
            return false;
        }

        (void)r.u32();   // flags, reserved

        VoxelLayerFileHeader header;
        header.uuid        = r.u64();
        header.order       = r.i32();
        header.blend       = core::toVoxelBlendMode(r.u32());
        header.blendRadius = r.f32();
        header.minCx = r.u32(); header.minCy = r.u32(); header.minCz = r.u32();
        header.maxCx = r.u32(); header.maxCy = r.u32(); header.maxCz = r.u32();
        header.gridX = r.u32(); header.gridY = r.u32(); header.gridZ = r.u32();

        const uint32_t nameBytes   = r.u32();
        const uint32_t sectorCount = r.u32();

        if (!r.ok) {
            LOG_ERROR("[VoxelLayerFile] '{}' has a truncated header.", path);
            std::fclose(file);
            return false;
        }

        // ⚠️ CHECKED AGAINST THE REAL FILE LENGTH BEFORE ANYTHING IS ALLOCATED
        // FROM IT. `sectorCount` is a number out of a file that may be corrupt or
        // hostile, and reserving from it is how a bad four bytes becomes an
        // out-of-memory rather than an error message.
        const uint64_t tableBytes =
            uint64_t(nameBytes) + uint64_t(sectorCount) * kDirEntryBytes;
        if (kFixedHeaderBytes + tableBytes > fileBytes) {
            LOG_ERROR("[VoxelLayerFile] '{}' claims {} sector(s) and a {}-byte name, which is "
                      "more than the file's {} bytes.", path, sectorCount, nameBytes, fileBytes);
            std::fclose(file);
            return false;
        }

        std::vector<uint8_t> table(static_cast<size_t>(tableBytes));
        if (!table.empty()
            && std::fread(table.data(), 1, table.size(), file) != table.size()) {
            LOG_ERROR("[VoxelLayerFile] '{}' is shorter than its own directory.", path);
            std::fclose(file);
            return false;
        }

        header.name.assign(reinterpret_cast<const char*>(table.data()), nameBytes);

        Reader dir{ table.data() + nameBytes, table.size() - nameBytes, 0, true };

        std::vector<VoxelLayerFileEntry> entries;
        entries.reserve(sectorCount);

        for (uint32_t i = 0; i < sectorCount; ++i) {
            VoxelLayerFileEntry e;
            e.lod         = dir.u32();
            e.sectorIndex = dir.u32();
            e.occupancy   = dir.u64();
            e.offset      = dir.u64();
            e.bytes       = dir.u32();
            (void)dir.u32();   // pad

            if (!dir.ok) break;

            if (e.lod >= SVO_MAX_LODS || e.bytes == 0
                || e.offset + e.bytes > fileBytes) {
                LOG_ERROR("[VoxelLayerFile] '{}' entry {} names LOD{} sector {} at offset {} "
                          "for {} bytes, which does not fit in {} bytes of file.",
                          path, i, e.lod, e.sectorIndex, e.offset, e.bytes, fileBytes);
                std::fclose(file);
                return false;
            }

            entries.push_back(e);
        }

        if (!dir.ok || entries.size() != sectorCount) {
            LOG_ERROR("[VoxelLayerFile] '{}' has a truncated directory ({} of {} entries).",
                      path, entries.size(), sectorCount);
            std::fclose(file);
            return false;
        }

        m_path = path;
        m_file = file;
        m_header = std::move(header);
        m_entries = std::move(entries);

        m_index.clear();
        m_index.reserve(m_entries.size());
        for (uint32_t i = 0; i < m_entries.size(); ++i) {
            const uint32_t key = makeSectorKey(m_entries[i].lod, m_entries[i].sectorIndex);
            if (key == kInvalidSector) continue;
            m_index.emplace_back(key, i);
        }
        std::sort(m_index.begin(), m_index.end());

        LOG_INFO("[VoxelLayerFile] Opened '{}': layer '{}' (uuid {:016x}), {} sector(s), "
                 "{:.2f} MiB, grid {}x{}x{}.",
                 path, m_header.name, m_header.uuid, m_entries.size(),
                 payloadBytes() / (1024.0 * 1024.0),
                 m_header.gridX, m_header.gridY, m_header.gridZ);
        return true;
    }

    void VoxelLayerFile::close() {
        if (m_file) { std::fclose(m_file); m_file = nullptr; }
        m_path.clear();
        m_header = VoxelLayerFileHeader{};
        m_entries.clear();
        m_index.clear();
    }

    uint64_t VoxelLayerFile::payloadBytes() const {
        uint64_t total = 0;
        for (const VoxelLayerFileEntry& e : m_entries) total += e.bytes;
        return total;
    }

    size_t VoxelLayerFile::findEntry(uint32_t lod, uint32_t sectorIndex) const {
        const uint32_t key = makeSectorKey(lod, sectorIndex);
        if (key == kInvalidSector) return SIZE_MAX;

        const auto it = std::lower_bound(
            m_index.begin(), m_index.end(), key,
            [](const std::pair<uint32_t, uint32_t>& entry, uint32_t k) {
                return entry.first < k;
            });

        if (it == m_index.end() || it->first != key) return SIZE_MAX;
        return it->second;
    }

    uint64_t VoxelLayerFile::occupancyOf(uint32_t lod, uint32_t sectorIndex) const {
        const size_t at = findEntry(lod, sectorIndex);
        return at == SIZE_MAX ? 0ull : m_entries[at].occupancy;
    }

    bool VoxelLayerFile::readSector(uint32_t lod, uint32_t sectorIndex,
                                    std::vector<uint8_t>& out) const {
        out.clear();
        if (!m_file) return false;

        const size_t at = findEntry(lod, sectorIndex);
        if (at == SIZE_MAX) return false;

        const VoxelLayerFileEntry& e = m_entries[at];

        if (_fseeki64(m_file, static_cast<long long>(e.offset), SEEK_SET) != 0) {
            LOG_ERROR("[VoxelLayerFile] Could not seek to sector {} of LOD{} in '{}'.",
                      sectorIndex, lod, m_path);
            return false;
        }

        out.resize(e.bytes);
        if (std::fread(out.data(), 1, out.size(), m_file) != out.size()) {
            // Cleared, not left short. A short container parses as a container
            // with fewer chunks in it, so handing one back would file real bytes
            // under the wrong slots -- silently.
            LOG_ERROR("[VoxelLayerFile] Short read of sector {} of LOD{} from '{}' ({} bytes "
                      "wanted).", sectorIndex, lod, m_path, e.bytes);
            out.clear();
            return false;
        }

        return true;
    }

} // namespace compute::svo
