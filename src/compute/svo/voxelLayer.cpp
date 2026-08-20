#include "compute/svo/voxelLayer.h"

#include "core/logger.h"

#include <algorithm>
#include <filesystem>

namespace compute::svo {

    // ═══════════════════════════════════════════════════════════════════════
    // BRING-UP
    //
    // One private half shared by the two public entry points, because the
    // difference between "a layer the voxelize pass just produced" and "a layer
    // read off disk" is entirely in WHERE THE DESC CAME FROM. Everything after
    // that -- the pool, the sector space, the store, the cache and the two wires
    // between them -- is identical, and a second copy of it is a second place for
    // the eviction callback to be forgotten.
    // ═══════════════════════════════════════════════════════════════════════

    bool VoxelLayer::bringUp(CudaManager* cuda, const VoxelLayerDesc& desc,
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                             const BitstreamArenaConfig& poolConfig,
                             const VoxelLayerCacheConfig& cacheConfig) {
        m_cuda = cuda;
        m_desc = desc;
        m_grid[0] = gridX; m_grid[1] = gridY; m_grid[2] = gridZ;

        m_pool.initialize(poolConfig);

        if (!m_cascades.initialize(gridX, gridY, gridZ)) {
            LOG_ERROR("[VoxelLayer] '{}' could not address a {}x{}x{} grid.",
                      desc.name, gridX, gridY, gridZ);
            destroy();
            return false;
        }

        const SectorSpace* fine = m_cascades.cascade(0);
        if (!fine) { destroy(); return false; }
        m_space = *fine;

        if (!m_store.initialize(&m_pool, &m_cascades)) {
            LOG_ERROR("[VoxelLayer] '{}' could not bring up its sector store.", desc.name);
            destroy();
            return false;
        }

        // ── The two wires that make a BOUNDED L2 safe ───────────────────────
        //
        // Both exist because a file-backed layer's sectors are droppable, and a
        // drop that nothing hears about is a hole in the world:
        //
        //   pool -> store    the occupancy mirror has to forget what the budget
        //                    forgot, or hasPage() reports a page whose bytes are
        //                    gone and the decoder is handed a missing slot.
        //   cache -> file    an acquire that misses L2 has to be able to go
        //                    BELOW it, or the chunk composites to air the first
        //                    time the camera flies far enough for the budget to
        //                    bite.
        //
        // `this` is stable: a VoxelLayer is non-copyable, non-movable and held
        // through a unique_ptr by the registry.
        SectorBitstreamStore* store = &m_store;
        m_pool.setEvictionCallback([store](uint32_t key) { store->notePoolEvicted(key); });

        if (!m_cache.initialize(cuda, &m_store, &m_space, cacheConfig)) {
            LOG_ERROR("[VoxelLayer] '{}' could not bring up its unpack cache; it would hold "
                      "bytes it could never composite.", desc.name);
            destroy();
            return false;
        }

        VoxelLayer* self = this;
        m_cache.setSectorFaultHandler([self](uint32_t lod, uint32_t sectorIndex) {
            return self->ensureSectorResident(lod, sectorIndex);
        });

        return true;
    }

    bool VoxelLayer::initialize(CudaManager* cuda, const VoxelLayerDesc& desc,
                                uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                BitstreamArenaConfig poolConfig,
                                const VoxelLayerCacheConfig& cacheConfig) {
        if (!cuda) return false;

        if (desc.footprintEmpty()) {
            LOG_WARN("[VoxelLayer] '{}' has an empty footprint; refusing to create it. A layer "
                     "that covers nothing would composite nothing and would still hold a pool.",
                     desc.name);
            return false;
        }

        if (!bringUp(cuda, desc, gridX, gridY, gridZ, poolConfig, cacheConfig)) return false;

        LOG_INFO("[VoxelLayer] '{}' (uuid {:016x}) created: footprint {} chunk(s) "
                 "[{},{},{}]..[{},{},{}], blend {}, order {}.",
                 m_desc.name, m_desc.uuid, m_desc.chunkCount(),
                 m_desc.minCx, m_desc.minCy, m_desc.minCz,
                 m_desc.maxCx, m_desc.maxCy, m_desc.maxCz,
                 core::kVoxelBlendModeNames[static_cast<size_t>(m_desc.blend)],
                 m_desc.order);
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // OPENING A `.voxel`
    //
    // The whole point is what this does NOT do: it reads a header and a
    // directory and stops. A scene with a world-covering layer therefore loads at
    // the same speed as one without, and the containers arrive later through the
    // radius streamer, a sector at a time, into a tier that is allowed to forget
    // them again.
    // ═══════════════════════════════════════════════════════════════════════

    bool VoxelLayer::openFile(CudaManager* cuda, const std::string& path,
                              uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                              BitstreamArenaConfig poolConfig,
                              const VoxelLayerCacheConfig& cacheConfig) {
        if (!cuda) return false;

        VoxelLayerFile probe;
        if (!probe.open(path)) return false;

        const VoxelLayerFileHeader& header = probe.header();

        // ⚠️ REFUSED RATHER THAN RESAMPLED. A sector index names a cell of a grid
        // derived from these three numbers, so opening the layer into a world of a
        // different shape files every container under a cell nobody authored --
        // real density, wrong place, no error anywhere. The same stance
        // SculptLayerData takes on a canvas-resolution change, for the same
        // reason: there is no meaningful resampling of "this cell held rock".
        if (header.gridX != gridX || header.gridY != gridY || header.gridZ != gridZ) {
            LOG_ERROR("[VoxelLayer] '{}' was authored against a {}x{}x{} grid and this world is "
                      "{}x{}x{}. Refusing to open it -- every sector index in the file means a "
                      "different cell of this world.",
                      path, header.gridX, header.gridY, header.gridZ, gridX, gridY, gridZ);
            return false;
        }

        VoxelLayerDesc desc;
        desc.uuid        = header.uuid;
        desc.name        = header.name;
        desc.blend       = header.blend;
        desc.blendRadius = header.blendRadius;
        desc.order       = header.order;
        desc.minCx = header.minCx; desc.minCy = header.minCy; desc.minCz = header.minCz;
        desc.maxCx = header.maxCx; desc.maxCy = header.maxCy; desc.maxCz = header.maxCz;

        if (desc.footprintEmpty()) {
            LOG_WARN("[VoxelLayer] '{}' carries an empty footprint; refusing to open it.", path);
            return false;
        }

        if (!bringUp(cuda, desc, gridX, gridY, gridZ, poolConfig, cacheConfig)) return false;

        // AFTER bringUp(), because storageClass() reads it and bringUp() must not
        // see a half-attached file: a put issued during bring-up would be filed
        // Warm against a backing that is not yet answering reads.
        if (!m_file.open(path)) { destroy(); return false; }

        LOG_INFO("[VoxelLayer] '{}' (uuid {:016x}) opened from '{}': {} sector(s) on disk, "
                 "{:.2f} MiB, footprint {} chunk(s), blend {}, order {}. Nothing is resident "
                 "yet -- the streamer faults sectors in by radius.",
                 m_desc.name, m_desc.uuid, path, m_file.entries().size(),
                 m_file.payloadBytes() / (1024.0 * 1024.0), m_desc.chunkCount(),
                 core::kVoxelBlendModeNames[static_cast<size_t>(m_desc.blend)], m_desc.order);
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // SAVING
    // ═══════════════════════════════════════════════════════════════════════

    bool VoxelLayer::saveTo(const std::string& path) {
        if (!isReady()) return false;

        // ── Already on disk: copy the FILE, never re-serialise the store ─────
        //
        // A file-backed layer's L2 is a moving subset of it, so writing what the
        // store happens to hold would produce a `.voxel` containing whatever the
        // camera had recently flown past. The bytes on disk are the complete
        // record; a Save As is a copy of them.
        if (m_file.isOpen()) {
            std::error_code error;
            const std::filesystem::path from(m_file.path());
            const std::filesystem::path to(path);

            if (std::filesystem::equivalent(from, to, error) && !error) return true;

            if (to.has_parent_path()) std::filesystem::create_directories(to.parent_path(), error);

            error.clear();
            std::filesystem::copy_file(from, to,
                                       std::filesystem::copy_options::overwrite_existing, error);
            if (error) {
                LOG_ERROR("[VoxelLayer] Could not copy '{}' to '{}': {}. The layer is still "
                          "backed by the original and nothing has been lost.",
                          from.string(), path, error.message());
                return false;
            }

            // Re-point at the copy, so a later save of the same scene is a no-op
            // rather than another copy of a file that is now two places behind.
            m_file.close();
            if (!m_file.open(path)) {
                LOG_ERROR("[VoxelLayer] Copied '{}' to '{}' and then could not open the copy. "
                          "The layer has no backing and its resident sectors are now its only "
                          "copy.", from.string(), path);
                return false;
            }
            return true;
        }

        // ── In memory: write it, then stop being irreplaceable ──────────────
        if (!VoxelLayerFile::write(*this, path)) return false;

        if (!m_file.open(path)) {
            // The bytes are down and readable-in-principle; what failed is
            // adopting them. Left as Voxelized deliberately -- demoting to Warm
            // is a promise that something can produce them again, and this layer
            // has just demonstrated that it cannot reach the file.
            LOG_ERROR("[VoxelLayer] Wrote '{}' and could not re-open it. The layer keeps every "
                      "sector pinned in L2 rather than trusting a backing it cannot read.", path);
            return false;
        }

        // ⚠️ THE DEMOTION IS THE OTHER HALF OF THE SAVE. Until this line every
        // sector is Voxelized and the pool is forbidden to drop one, so L2 would
        // grow to the whole layer and stay there for the session. See
        // BitstreamArena::setClass() on why the promise is only safe here.
        m_store.reclassify(BitstreamClass::Warm);

        LOG_INFO("[VoxelLayer] '{}' saved to '{}' and adopted it: {} sector(s) are now warm, "
                 "i.e. droppable and re-readable, which is what makes L2 a cache again.",
                 m_desc.name, path, m_file.entries().size());
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // RESIDENCY
    // ═══════════════════════════════════════════════════════════════════════

    bool VoxelLayer::ensureSectorResident(uint32_t lod, uint32_t sectorIndex) {
        if (!m_store.isReady() || sectorIndex == kInvalidSector) return false;

        if (m_store.hasSector(lod, sectorIndex)) return true;
        if (!m_file.isOpen()) return false;

        // Not in the directory: the layer genuinely has nothing there. Normal at a
        // footprint's edge (the box is conservative and a sector straddling it
        // stores only what is inside), so it is not counted as a miss.
        const uint64_t occupancy = m_file.occupancyOf(lod, sectorIndex);
        if (occupancy == 0) return false;

        if (!m_file.readSector(lod, sectorIndex, m_faultBytes)) {
            // The directory says the bytes are there and the read disagreed.
            // Counted rather than logged per call: a failing disk would otherwise
            // produce a line per chunk of the streaming queue.
            ++m_counters.sectorMisses;
            return false;
        }

        if (!m_store.putSector(lod, sectorIndex, m_faultBytes.data(), m_faultBytes.size(),
                               BitstreamClass::Warm)) {
            ++m_counters.sectorMisses;
            return false;
        }

        ++m_counters.sectorFaults;
        return true;
    }

    // ⚠️ THE DIRECTORY IS THE RECORD AND L2 IS A VIEW OF IT. See the header;
    // the short version is that building a topology stamp out of the store would
    // describe the world as whatever the budget last happened to keep, and the
    // cells it missed would stay EMPTY -- which is invisible to discovery, which
    // is the exact bug the stamp exists to fix.
    void VoxelLayer::collectTopology(std::vector<VoxelLayerSectorRef>& out) const {
        out.clear();
        if (!m_cascades.isValid()) return;

        if (m_file.isOpen()) {
            const std::vector<VoxelLayerFileEntry>& entries = m_file.entries();
            out.reserve(entries.size());
            for (const VoxelLayerFileEntry& e : entries) {
                if (e.lod >= SVO_MAX_LODS || e.sectorIndex == kInvalidSector) continue;
                if (e.occupancy == 0) continue;   // a directory row carrying nothing
                out.push_back({ e.lod, e.sectorIndex, e.occupancy });
            }
            return;
        }

        // Never saved: the store holds every byte the layer has and is forbidden
        // to drop one (storageClass() files them Voxelized), so it is complete.
        std::vector<uint32_t> keys;
        m_store.collectSectors(keys);
        out.reserve(keys.size());
        for (const uint32_t key : keys) {
            if (!isSectorKey(key)) continue;
            const uint32_t lod = sectorKeyLod(key);
            const uint32_t sectorIndex = sectorKeyIndex(key);
            if (lod >= SVO_MAX_LODS) continue;

            const uint64_t occupancy = m_store.occupancyOf(lod, sectorIndex);
            if (occupancy == 0) continue;
            out.push_back({ lod, sectorIndex, occupancy });
        }
    }

    uint32_t VoxelLayer::cascadeMask() const {
        uint32_t mask = 0;

        if (m_file.isOpen()) {
            for (const VoxelLayerFileEntry& e : m_file.entries()) {
                if (e.lod < SVO_MAX_LODS && e.occupancy != 0) mask |= (1u << e.lod);
            }
            return mask;
        }

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (m_store.cascadeHasAny(lod)) mask |= (1u << lod);
        }
        return mask;
    }

    bool VoxelLayer::holds(uint32_t macroIdx) const {
        if (m_store.hasPage(0, macroIdx)) return true;

        // ⚠️ AND THEN THE DURABLE ANSWER. L2 is bounded, so "not resident" and
        // "not covered" stopped being the same statement the moment a layer could
        // be file-backed -- see the doc comment. Answered from the directory,
        // which costs a binary search and no read.
        if (!m_file.isOpen() || !m_space.isValid()) return false;

        const uint32_t sector = m_space.sectorOf(macroIdx);
        const uint32_t slot   = m_space.slotOf(macroIdx);
        if (sector == kInvalidSector || slot >= kPagesPerSector) return false;

        return (m_file.occupancyOf(0, sector) & (1ull << slot)) != 0;
    }

    void VoxelLayer::destroy() {
        // The cache first: it holds device memory and a decoder, and its store
        // pointer is about to stop being valid. Its fault handler goes with it --
        // it calls back into this object, and a live handler over a half-torn
        // layer is a fault path into a store that has already shut down.
        m_cache.setSectorFaultHandler(nullptr);
        m_cache.destroy();

        m_pool.setEvictionCallback(nullptr);
        m_store.shutdown();
        m_pool.shutdown();
        m_file.close();
        m_faultBytes.clear();
        m_faultBytes.shrink_to_fit();
        m_grid[0] = m_grid[1] = m_grid[2] = 0;
        m_cuda = nullptr;
    }

    VoxelLayerStats VoxelLayer::stats() const {
        VoxelLayerStats out = m_counters;
        const SectorStoreStats& s = m_store.stats();
        out.storedChunks = s.pages[0];
        out.sectors      = s.sectors[0];
        out.storedBytes  = m_pool.totalBytes();
        out.fileSectors  = static_cast<uint32_t>(m_file.entries().size());
        out.fileBytes    = m_file.payloadBytes();
        return out;
    }

    // ── The registry ────────────────────────────────────────────────────────

    VoxelLayer* VoxelLayerRegistry::add(std::unique_ptr<VoxelLayer> layer) {
        if (!layer || !layer->isReady()) return nullptr;

        // Replacing rather than duplicating. A re-voxelize of the same scene
        // entity produces the same uuid, and two layers under one uuid would
        // composite the region twice -- which for a Union is invisible and for a
        // Subtract removes what it should have kept.
        remove(layer->uuid());

        VoxelLayer* raw = layer.get();
        m_layers.push_back(std::move(layer));
        sortByOrder();
        return raw;
    }

    bool VoxelLayerRegistry::remove(uint64_t uuid) {
        const auto it = std::find_if(m_layers.begin(), m_layers.end(),
                                     [uuid](const std::unique_ptr<VoxelLayer>& l) {
                                         return l && l->uuid() == uuid;
                                     });
        if (it == m_layers.end()) return false;
        m_layers.erase(it);
        return true;
    }

    VoxelLayer* VoxelLayerRegistry::find(uint64_t uuid) {
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer && layer->uuid() == uuid) return layer.get();
        }
        return nullptr;
    }

    const VoxelLayer* VoxelLayerRegistry::find(uint64_t uuid) const {
        return const_cast<VoxelLayerRegistry*>(this)->find(uuid);
    }

    bool VoxelLayerRegistry::anyCovers(int32_t cx, int32_t cy, int32_t cz) const {
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer && layer->covers(cx, cy, cz)) return true;
        }
        return false;
    }

    size_t VoxelLayerRegistry::hostBytes() const {
        size_t total = 0;
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer) total += layer->hostBytes();
        }
        return total;
    }

    void VoxelLayerRegistry::sortByOrder() {
        std::stable_sort(m_layers.begin(), m_layers.end(),
                         [](const std::unique_ptr<VoxelLayer>& a,
                            const std::unique_ptr<VoxelLayer>& b) {
                             if (a->desc().order != b->desc().order) {
                                 return a->desc().order < b->desc().order;
                             }
                             return a->uuid() < b->uuid();
                         });
    }

} // namespace compute::svo
