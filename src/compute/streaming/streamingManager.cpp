#include "compute/streaming/streamingManager.h"

#include "compute/streaming/packetContainer.h"
#include "compute/svo/voxelLayer.h"
#include "core/logger.h"
#include "core/profiler.h"

#include <algorithm>
#include <cstring>

namespace compute::streaming {
    using compute::svo::kInvalidSector;
    using compute::svo::kPagesPerSector;
    using compute::svo::kSectorEdge;
    using compute::svo::SectorDecodeRequest;
    using compute::svo::SectorSpace;
    using compute::svo::SVO_MAX_LODS;
    using compute::svo::VoxelLayer;
    using compute::svo::VoxelLayerRegistry;

    namespace {
        // The window's placement rule lives in coarsePageSpace.h beside the vista's, so
        // that the SIZE relating them can be stated once -- see cascadeWindowOrigin() for
        // why the placement itself deliberately shares nothing with the box.

        uint64_t packSectorRef(uint64_t layerUuid, uint32_t lod, uint32_t sectorIndex) {
            return (layerUuid * 1099511628211ull)
                 ^ (uint64_t(compute::svo::makeSectorKey(lod, sectorIndex)) << 1)
                 ^ (layerUuid >> 17);
        }
    }

    // ---- LayerSectorStore -----------------------------------------------------------

    void StreamingManager::LayerSectorStore::reset() {
        std::lock_guard<std::mutex> lock(m_mutex);

        for (auto& entry : m_handles) {
            for (std::FILE* handle : entry.second) {
                if (handle) std::fclose(handle);
            }
        }
        m_handles.clear();
        m_ids.clear();
        m_refs.clear();
    }

    uint32_t StreamingManager::LayerSectorStore::idFor(const SectorRef& ref) {
        std::lock_guard<std::mutex> lock(m_mutex);

        const uint64_t packed = packSectorRef(ref.layerUuid, ref.lod, ref.sectorIndex);

        const auto it = m_ids.find(packed);
        if (it != m_ids.end()) {
            // A hash could fold two sectors onto one id, and the pool dedups by id -- so
            // one would answer the other's read. Confirm against the stored ref rather than
            // trusting the mix.
            const SectorRef& held = m_refs[it->second];
            if (held.layerUuid == ref.layerUuid && held.lod == ref.lod
                && held.sectorIndex == ref.sectorIndex) {
                return it->second;
            }
        }

        const uint32_t id = static_cast<uint32_t>(m_refs.size());
        m_refs.push_back(ref);
        m_ids[packed] = id;
        return id;
    }

    bool StreamingManager::LayerSectorStore::resolve(uint32_t packetIndex,
                                                     SectorRef& out) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (packetIndex >= m_refs.size()) return false;
        out = m_refs[packetIndex];
        return true;
    }

    std::FILE* StreamingManager::LayerSectorStore::checkout(const std::string& path) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            auto& pool = m_handles[path];
            if (!pool.empty()) {
                std::FILE* handle = pool.back();
                pool.pop_back();
                return handle;
            }
        }

        // OUTSIDE THE LOCK. Opening a file is a syscall, and holding the map's lock across
        // it would serialise every worker on the one thing this class exists to parallelise.
        std::FILE* opened = nullptr;
        if (fopen_s(&opened, path.c_str(), "rb") != 0) return nullptr;
        return opened;
    }

    void StreamingManager::LayerSectorStore::checkin(const std::string& path,
                                                     std::FILE* handle) {
        if (!handle) return;
        std::lock_guard<std::mutex> lock(m_mutex);
        m_handles[path].push_back(handle);
    }

    bool StreamingManager::LayerSectorStore::exists(uint32_t packetIndex) {
        SectorRef ref;
        if (!resolve(packetIndex, ref) || !m_layers) return false;

        const VoxelLayer* layer = m_layers->find(ref.layerUuid);
        if (!layer || !layer->isFileBacked()) return false;

        uint64_t offset = 0, occupancy = 0;
        uint32_t bytes = 0;
        return layer->file().locate(ref.lod, ref.sectorIndex, offset, bytes, occupancy);
    }

    bool StreamingManager::LayerSectorStore::read(uint32_t packetIndex,
                                                  std::vector<uint8_t>& outBlob) {
        outBlob.clear();

        SectorRef ref;
        if (!resolve(packetIndex, ref) || !m_layers) return false;

        // ⚠️ THE REGISTRY IS READ FROM AN I/O THREAD HERE. What is safe about it is that a
        // layer's FILE and its index are immutable between open() and close(), and the tick
        // does not close one while reads are outstanding -- invalidate() stops the pool
        // first. Nothing else about VoxelLayer may be touched from this thread.
        const VoxelLayer* layer = m_layers->find(ref.layerUuid);
        if (!layer || !layer->isFileBacked()) return false;

        uint64_t offset = 0, occupancy = 0;
        uint32_t bytes = 0;
        if (!layer->file().locate(ref.lod, ref.sectorIndex, offset, bytes, occupancy)) {
            return false;
        }

        const std::string& path = layer->filePath();

        std::FILE* handle = checkout(path);
        if (!handle) return false;

        bool ok = false;
        if (_fseeki64(handle, static_cast<long long>(offset), SEEK_SET) == 0) {
            outBlob.resize(bytes);
            ok = std::fread(outBlob.data(), 1, outBlob.size(), handle) == outBlob.size();
        }

        checkin(path, handle);

        if (!ok) { outBlob.clear(); return false; }

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_bytesRead += bytes;
            ++m_readCount;
        }
        return true;
    }

    // ---- bring-up -------------------------------------------------------------------

    bool StreamingManager::initialize(CudaManager* cuda, VoxelLayerRegistry* layers,
                                      const StreamingManagerConfig& config) {
        if (!cuda || !cuda->isAvailable()) return false;

        m_cuda   = cuda;
        m_layers = layers;
        m_config = config;
        m_stats  = StreamingManagerStats{};

        m_cascades = std::min<uint32_t>(config.cascades, SVO_MAX_LODS);
        if (m_cascades == 0) return false;

        // ITS OWN STREAM, AND NON-BLOCKING. A decode queued here must not serialise behind
        // -- or ahead of -- the geometry frame's work on the legacy default stream; the one
        // ordering that exists between them is the explicit event in fenceInto().
        if (cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            LOG_ERROR("[StreamingManager] Could not create a dedicated stream; refusing to "
                      "share the geometry frame's, which would put every disk-fed decode in "
                      "front of it.");
            m_cuda = nullptr;
            return false;
        }
        CUDA_CHECK(cuEventCreate(&m_fence, CU_EVENT_DISABLE_TIMING));

        // ⚠️ THE WINDOW MUST CONTAIN THE BOX THE VISTA DRAWS, and a dimension under
        // cascadeWindowMinDim() cannot: the box is up to 2*half+4 units wide and this cube
        // is what holds it. Under-covering is invisible at runtime -- every uncovered unit
        // reads as an ordinary hole -- so it is caught here instead of measured later.
        const uint32_t minDim =
            compute::svo::cascadeWindowMinDim(m_config.windowHalfExtentUnits);
        if (m_config.pageCubeDim < minDim) {
            LOG_WARN("[StreamingManager] pageCubeDim {} is under the {} a half-extent of {} "
                     "units needs; raising it. At {} the outermost ring of every cascade -- "
                     "which IS the far field -- would never be resident.",
                     m_config.pageCubeDim, minDim, m_config.windowHalfExtentUnits,
                     m_config.pageCubeDim);
            m_config.pageCubeDim = minDim;
        }

        compute::svo::ToroidalPageCacheConfig pageConfig;
        pageConfig.cascades    = m_cascades;
        pageConfig.pageCubeDim = m_config.pageCubeDim;
        pageConfig.worldGridX  = m_config.worldGridX;
        pageConfig.worldGridY  = m_config.worldGridY;
        pageConfig.worldGridZ  = m_config.worldGridZ;
        if (!m_pages.initialize(cuda, pageConfig)) {
            destroy();
            return false;
        }

        compute::svo::GpuBitstreamCacheConfig bitstreamConfig;
        bitstreamConfig.bytes    = config.bitstreamBytes;
        bitstreamConfig.cascades = m_cascades;
        // The WIDEST cascade, because one number sizes all eleven of its cubes and a cube
        // narrower than the page cube it mirrors would drop bindings the pages still hold.
        // Its cubes are indices, not storage, so over-sizing the shallow ones is free.
        bitstreamConfig.sectorCubeDim =
            std::max<uint32_t>(1u, m_pages.maxPageCubeDim() / kSectorEdge);
        bitstreamConfig.compactionBudgetBytes = config.compactionBudgetBytes;

        if (!m_bitstreams.initialize(cuda, bitstreamConfig)) {
            LOG_WARN("[StreamingManager] No VRAM bitstream ring; every sector will be staged "
                     "and decoded once per fill instead of once per window.");
        }

        if (!m_decoder.initialize(cuda)) {
            LOG_ERROR("[StreamingManager] The sector decoder would not initialise; nothing "
                      "could be unpacked and the whole world would read as holes.");
            destroy();
            return false;
        }

        if (cuMemHostAlloc(reinterpret_cast<void**>(&m_staging.base), config.stagingBytes,
                           CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
            LOG_ERROR("[StreamingManager] Could not pin {:.1f} MiB of staging. A pageable "
                      "upload is SYNCHRONOUS on the host side, so this would turn every "
                      "container into a tick-thread stall.",
                      config.stagingBytes / (1024.0 * 1024.0));
            destroy();
            return false;
        }
        m_staging.capacity = config.stagingBytes;
        m_staging.written  = 0;

        m_store.attach(layers);

        // RAW BLOBS. A `.voxel` sector is a VoxelBitstream container with its own header;
        // the pool's default packet validation rejects every one of them as BadMagic, which
        // reads in the log as a corrupt file rather than as a format mismatch.
        m_io.setBlobFormat(BlobFormat::Raw);

        if (!m_io.start(&m_store, std::max<uint32_t>(1u, config.ioThreads))) {
            LOG_ERROR("[StreamingManager] The I/O pool would not start; a read taken on the "
                      "tick thread instead is exactly the stall this class replaces.");
            destroy();
            return false;
        }

        // THE OCCUPANCY MIRROR FOLLOWS THE PAGE CUBE, cascade by cascade. Sizing it off one
        // shared dimension when the page cubes are not one size is how the two get shifted
        // apart, and a mirror one cascade wide of the truth serves another cascade's mask.
        m_occupancyCube.resize(m_cascades);
        m_occupancyBase.assign(m_cascades, 0u);
        m_awaitingDecode.assign(m_cascades, {});

        size_t occupancySlots = 0;
        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            const uint32_t sectorDim =
                std::max<uint32_t>(1u, m_pages.pageCubeDim(lod) / kSectorEdge);

            m_occupancyCube[lod].initialize(sectorDim, sectorDim, sectorDim);
            m_occupancyBase[lod] = static_cast<uint32_t>(occupancySlots);
            occupancySlots += (size_t)sectorDim * sectorDim * sectorDim;
        }
        m_occupancy.assign(occupancySlots, 0ull);

        LOG_INFO("[StreamingManager] Ready: {} cascade(s), windows up to {}^3 units centred "
                 "on the camera, holding a half-extent of {} plus the mesher's halo, "
                 "{:.1f} MiB decoded + {:.1f} MiB compressed, {} I/O thread(s). Disk, upload "
                 "and decode all live here now; the pagers only read.",
                 m_cascades, m_pages.maxPageCubeDim(), m_config.windowHalfExtentUnits,
                 m_pages.vramBytes() / (1024.0 * 1024.0),
                 m_bitstreams.capacityBytes() / (1024.0 * 1024.0),
                 m_io.threadCount());
        return true;
    }

    void StreamingManager::destroy() {
        // THE POOL FIRST. Its workers hold the layer files open and read them; stopping
        // after the tables were torn down would leave a completion arriving for a cube that
        // no longer exists.
        m_io.stop();
        m_store.reset();

        if (m_cuda && m_cuda->isAvailable() && m_stream) {
            CUDA_CHECK(cuStreamSynchronize(m_stream));
        }

        for (StagingRing::Region& region : m_staging.live) {
            if (region.done) cuEventDestroy(region.done);
        }
        m_staging.live.clear();
        for (CUevent event : m_staging.pool) {
            if (event) cuEventDestroy(event);
        }
        m_staging.pool.clear();

        if (m_staging.base) { cuMemFreeHost(m_staging.base); m_staging.base = nullptr; }
        m_staging.capacity = 0;
        m_staging.written  = 0;

        m_decoder.destroy();
        m_bitstreams.destroy();
        m_pages.destroy();

        if (m_fence)  { cuEventDestroy(m_fence);   m_fence = nullptr; }
        if (m_stream) { cuStreamDestroy(m_stream); m_stream = nullptr; }

        m_pending.clear();
        m_awaitingDecode.clear();
        m_completions.clear();
        m_layerTags.clear();
        m_occupancyCube.clear();
        m_occupancy.clear();
        m_occupancyBase.clear();
        m_dirty.clear();
        m_layers = nullptr;
        m_cuda   = nullptr;
        m_cascades = 0;
        m_inFlight = 0;
    }

    void StreamingManager::fenceInto(CUstream consumer) {
        if (!m_stream || !consumer || consumer == m_stream) return;

        CUDA_CHECK(cuEventRecord(m_fence, m_stream));
        CUDA_CHECK(cuStreamWaitEvent(consumer, m_fence, 0));
    }

    void StreamingManager::invalidate() {
        m_pages.invalidate();
        m_bitstreams.clear();

        // The payloads go with the cube they were destined for, so the keys must go too --
        // otherwise the cells they name stay invisible to the sweep and never refill.
        m_pending.clear();
        for (std::unordered_set<uint64_t>& landed : m_awaitingDecode) landed.clear();

        for (ToroidalTable& cube : m_occupancyCube) cube.clear();
        std::fill(m_occupancy.begin(), m_occupancy.end(), 0ull);

        m_windowDirty = true;
    }

    // ---- the window -----------------------------------------------------------------

    void StreamingManager::setCameraChunk(int32_t cx, int32_t cy, int32_t cz) {
        if (cx == m_cameraChunk[0] && cy == m_cameraChunk[1] && cz == m_cameraChunk[2]) return;

        m_cameraChunk[0] = cx;
        m_cameraChunk[1] = cy;
        m_cameraChunk[2] = cz;
        m_windowDirty = true;
    }

    void StreamingManager::shiftWindows() {
        if (!m_windowDirty) return;
        m_windowDirty = false;

        // SYMMETRIC ABOUT THE CAMERA, and placed from nothing else -- see
        // cascadeWindowOrigin(). The vista's box is not an input here; it is what the
        // window is SIZED to contain, checked once at bring-up against
        // cascadeWindowMinDim() rather than tracked per tick.
        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            // THIS CASCADE'S OWN DIMENSION, not the configured ceiling. A deep cascade
            // whose world is four units across is given a four-unit cube, and centring
            // that on `pageCubeDim` would place it as if it were sixteen -- off the world
            // entirely, to be dragged back by the clamp in setOrigin() every tick.
            const uint32_t dim = m_pages.pageCubeDim(lod);
            if (dim == 0) continue;

            const int32_t ux = compute::svo::cascadeWindowOrigin(m_cameraChunk[0], lod, dim);
            const int32_t uy = compute::svo::cascadeWindowOrigin(m_cameraChunk[1], lod, dim);
            const int32_t uz = compute::svo::cascadeWindowOrigin(m_cameraChunk[2], lod, dim);

            m_pages.setOrigin(lod, ux, uy, uz);

            // The compressed cube and the occupancy side-table follow, in SECTOR units, off
            // the origin the page cube actually settled on -- it snaps to a sector boundary,
            // and deriving the other two from the unsnapped request would shear them apart.
            const compute::streaming::ToroidalTable* cube = m_pages.cube(lod);
            if (!cube) continue;

            const int32_t sx = floorDiv(cube->originX(), (int32_t)kSectorEdge);
            const int32_t sy = floorDiv(cube->originY(), (int32_t)kSectorEdge);
            const int32_t sz = floorDiv(cube->originZ(), (int32_t)kSectorEdge);

            m_bitstreams.setSectorOrigin(lod, sx, sy, sz);

            const uint32_t base = m_occupancyBase[lod];
            m_occupancyCube[lod].setOrigin(
                sx, sy, sz,
                [&](uint32_t slot, uint64_t, int32_t, int32_t, int32_t) {
                    m_occupancy[base + slot] = 0ull;
                });
        }

        ++m_stats.originShifts;
    }

    void StreamingManager::rememberOccupancy(const SectorRef& ref, uint64_t occupancy) {
        if (ref.lod >= m_cascades) return;

        const uint32_t slot = m_occupancyCube[ref.lod].bind(ref.sx, ref.sy, ref.sz);
        if (slot == kInvalidToroidalSlot) return;

        m_occupancy[m_occupancyBase[ref.lod] + slot] = occupancy;
    }

    uint64_t StreamingManager::recallOccupancy(uint32_t lod, int32_t sx, int32_t sy,
                                               int32_t sz) const {
        if (lod >= m_cascades) return 0ull;

        const uint32_t slot = m_occupancyCube[lod].find(sx, sy, sz);
        if (slot == kInvalidToroidalSlot) return 0ull;

        return m_occupancy[m_occupancyBase[lod] + slot];
    }

    // ---- the debug snapshot ---------------------------------------------------------

    void StreamingManager::snapshotStreamingWindows(
            std::vector<StreamingWindowSnapshot>& outWindows,
            std::vector<StreamingCellSnapshot>& outCells) const {
        outWindows.clear();
        outCells.clear();
        if (!isReady()) return;

        // THE RING THROUGH ITS OWN SNAPSHOT, not through findSector(). findSector() counts
        // a spatial hit or miss, and a panel that is open would otherwise write itself into
        // the hit rate this class reports -- a debug view must not move the numbers it is
        // there to explain.
        std::vector<compute::svo::BitstreamWindowSnapshot> ringWindows;
        std::vector<compute::svo::BitstreamSectorSnapshot> ringCells;
        m_bitstreams.snapshotWindows(ringWindows, ringCells);

        std::vector<std::unordered_map<uint64_t, const compute::svo::BitstreamSectorSnapshot*>>
            byLod(m_cascades);
        for (const compute::svo::BitstreamSectorSnapshot& held : ringCells) {
            if (held.lod >= m_cascades) continue;
            byLod[held.lod][compute::streaming::toroidalCellKey(held.sx, held.sy, held.sz)]
                = &held;
        }

        const int32_t e = (int32_t)kSectorEdge;

        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            const compute::streaming::ToroidalTable* sectors = m_pages.sectorCube(lod);
            if (!sectors || !sectors->isValid()) continue;

            StreamingWindowSnapshot window;
            window.lod        = lod;
            window.originSx   = sectors->originX();
            window.originSy   = sectors->originY();
            window.originSz   = sectors->originZ();
            window.dimSectors = sectors->dimX();

            for (uint32_t ly = 0; ly < sectors->dimY(); ++ly) {
                for (uint32_t lz = 0; lz < sectors->dimZ(); ++lz) {
                    for (uint32_t lx = 0; lx < sectors->dimX(); ++lx) {
                        const int32_t sx = sectors->originX() + (int32_t)lx;
                        const int32_t sy = sectors->originY() + (int32_t)ly;
                        const int32_t sz = sectors->originZ() + (int32_t)lz;

                        StreamingCellSnapshot cell;
                        cell.lod = lod;
                        cell.sx  = sx; cell.sy = sy; cell.sz = sz;

                        cell.answered  = m_pages.sectorAnswered(lod, sx, sy, sz);
                        cell.occupancy = recallOccupancy(lod, sx, sy, sz);

                        // ONE BIT PER CHUNK, in the sector own 4x4x4 order -- x fastest,
                        // then z, then y, matching SectorSpace::pageAt and the order
                        // claimSector() binds in. Asked of the page cube directly, because
                        // "the container was decoded" and "the page is resident now" stop
                        // agreeing the moment the window moves.
                        for (uint32_t bit = 0; bit < kPagesPerSector; ++bit) {
                            const int32_t cx = sx * e + (int32_t)(bit % kSectorEdge);
                            const int32_t cz = sz * e + (int32_t)((bit / kSectorEdge) % kSectorEdge);
                            const int32_t cy = sy * e + (int32_t)(bit / (kSectorEdge * kSectorEdge));

                            if (m_pages.holds(lod, cx, cy, cz)) {
                                cell.residentChunks |= (1ull << bit);
                            }
                        }

                        const auto it =
                            byLod[lod].find(compute::streaming::toroidalCellKey(sx, sy, sz));
                        if (it != byLod[lod].end()) {
                            cell.hasContainer = true;
                            cell.key          = it->second->key;
                            cell.sectorIndex  = it->second->sectorIndex;
                            cell.bytes        = it->second->bytes;
                            cell.chunks       = it->second->chunks;
                        }

                        ++window.cells;
                        if (cell.answered) ++window.answered;
                        if (cell.residentChunks != 0) ++window.resident;
                        if (cell.hasContainer) {
                            ++window.withContainer;
                            window.bytes += cell.bytes;
                        }
                        window.residentChunks += (uint32_t)popcount64(cell.residentChunks);
                        window.bakedChunks    += (uint32_t)popcount64(cell.occupancy);

                        // A cell nothing has touched is reported as the ABSENCE of a row.
                        // Emitting all of them would draw an untouched window as a full one,
                        // which is the same conflation in the other direction.
                        if (cell.answered || cell.hasContainer || cell.residentChunks != 0) {
                            outCells.push_back(cell);
                        }
                    }
                }
            }

            outWindows.push_back(window);
        }
    }

    // ---- staging --------------------------------------------------------------------

    void StreamingManager::retireStaging(bool force) {
        while (!m_staging.live.empty()) {
            StagingRing::Region& oldest = m_staging.live.front();

            const CUresult state = cuEventQuery(oldest.done);
            if (state != CUDA_SUCCESS) {
                // NEVER WAITS. The caller that cannot fit is refused and its completion is
                // held over; blocking here would be the stall in a different coat.
                if (!force) return;
                CUDA_CHECK(cuEventSynchronize(oldest.done));
            }

            m_staging.pool.push_back(oldest.done);
            m_staging.live.pop_front();
        }
    }

    bool StreamingManager::claimStaging(size_t bytes, uint8_t*& outHost,
                                        uint64_t& outWrittenAt) {
        outHost = nullptr;
        outWrittenAt = 0;
        if (bytes == 0 || bytes > m_staging.capacity) return false;

        retireStaging(false);

        size_t offset = static_cast<size_t>(m_staging.written % m_staging.capacity);
        size_t padded = bytes;
        if (offset + bytes > m_staging.capacity) {
            padded += (m_staging.capacity - offset);
            offset = 0;
        }

        // Would this claim run over a region whose copies have not drained? The oldest live
        // region is the one the cursor reaches first, so one compare decides it.
        if (!m_staging.live.empty()) {
            const uint64_t oldest = m_staging.live.front().writtenAt;
            if ((m_staging.written + padded) - oldest > m_staging.capacity) return false;
        }

        // The region's NAME is where it starts, not where it ends. Naming it by the end
        // would let the next claim overwrite its head while the copy out of it is still
        // queued, which is the one corruption a pinned ring can produce.
        outWrittenAt = m_staging.written + (padded - bytes);
        m_staging.written += padded;

        outHost = m_staging.base + offset;
        return true;
    }

    uint32_t StreamingManager::layerStoreTag(uint64_t uuid) {
        const auto it = m_layerTags.find(uuid);
        if (it != m_layerTags.end()) return it->second;

        // 0 is reserved for the engine's own sector store, so layers start at 1.
        const uint32_t tag = static_cast<uint32_t>(m_layerTags.size()) + 1u;
        m_layerTags.emplace(uuid, tag);
        return tag;
    }

    // ---- decode ---------------------------------------------------------------------

    bool StreamingManager::decodeSector(const SectorRef& ref, const uint8_t* container,
                                        size_t bytes) {
        if (!container || bytes == 0 || ref.lod >= m_cascades) return false;

        const uint64_t occupancy = containerOccupancy(container, bytes);
        if (occupancy == 0) return false;

        if (!m_pages.claimSector(ref.lod, ref.sx, ref.sy, ref.sz, occupancy, m_claimScratch)) {
            return false;
        }

        const uint32_t chunks = static_cast<uint32_t>(popcount64(occupancy));

        SectorDecodeRequest request;
        request.chunkMask       = ~0ull;
        request.poolBase        = m_pages.poolBase();
        request.pageIndices     = m_claimScratch.data();
        request.count           = static_cast<uint32_t>(m_claimScratch.size());
        request.containerChunks = chunks;

        // THE BACKSTOP, not the routing decision. resolveSector() already refused every
        // sector of a RAW layer, so nothing should reach here with one -- but the format
        // lives in the container's own header and a layer whose declared mode disagreed
        // with its bytes would otherwise file something the device decode kernel cannot
        // parse under a key that says it can. Sniffed once per decode; it is a header read.
        const bool raw = containerFormat(container, bytes) == compute::VOXEL_FORMAT_RAW;
        if (raw) ++m_stats.rawContainersBypassed;

        CUdeviceptr device = 0;
        if (!raw && m_bitstreams.isReady()) {
            uint8_t* host = nullptr;
            uint64_t writtenAt = 0;
            if (claimStaging(bytes, host, writtenAt)) {
                std::memcpy(host, container, bytes);

                const uint64_t key = compute::svo::makeBitstreamCacheKey(
                    layerStoreTag(ref.layerUuid),
                    compute::svo::makeSectorKey(ref.lod, ref.sectorIndex));

                device = m_bitstreams.bindSector(ref.lod, ref.sx, ref.sy, ref.sz, key,
                                                 host, bytes, chunks, m_stream);

                CUevent done = nullptr;
                if (!m_staging.pool.empty()) {
                    done = m_staging.pool.back();
                    m_staging.pool.pop_back();
                } else {
                    CUDA_CHECK(cuEventCreate(&done, CU_EVENT_DISABLE_TIMING));
                }
                CUDA_CHECK(cuEventRecord(done, m_stream));
                m_staging.live.push_back({ writtenAt, done });
            } else {
                ++m_stats.stagingDeferrals;
            }
        }

        if (device != 0) {
            request.deviceContainer = device;
            request.bytes           = bytes;
        } else {
            // The host pointer is the caller's, and the decoder's own pinned ring copies out
            // of it before returning -- which is why this is safe with a payload that is
            // about to be freed.
            request.hostContainer = container;
            request.bytes         = bytes;
        }

        if (!m_decoder.decode(request, m_stream)) {
            m_pages.releaseSector(ref.lod, ref.sx, ref.sy, ref.sz, occupancy);
            ++m_stats.decodesRefused;
            return false;
        }

        rememberOccupancy(ref, occupancy);
        m_pages.noteFilled(1, static_cast<uint32_t>(m_claimScratch.size()));
        return true;
    }

    bool StreamingManager::decodeFromVram(const SectorRef& ref) {
        size_t   bytes = 0;
        uint32_t chunks = 0;
        const CUdeviceptr device =
            m_bitstreams.findSector(ref.lod, ref.sx, ref.sy, ref.sz, bytes, chunks);
        if (device == 0 || bytes == 0 || chunks == 0) return false;

        const uint64_t occupancy = recallOccupancy(ref.lod, ref.sx, ref.sy, ref.sz);
        if (occupancy == 0) return false;

        if (!m_pages.claimSector(ref.lod, ref.sx, ref.sy, ref.sz, occupancy, m_claimScratch)) {
            return false;
        }

        SectorDecodeRequest request;
        request.deviceContainer = device;
        request.bytes           = bytes;
        request.chunkMask       = ~0ull;
        request.poolBase        = m_pages.poolBase();
        request.pageIndices     = m_claimScratch.data();
        request.count           = static_cast<uint32_t>(m_claimScratch.size());
        request.containerChunks = chunks;

        if (!m_decoder.decode(request, m_stream)) {
            m_pages.releaseSector(ref.lod, ref.sx, ref.sy, ref.sz, occupancy);
            ++m_stats.decodesRefused;
            return false;
        }

        m_pages.noteFilled(1, static_cast<uint32_t>(m_claimScratch.size()));
        ++m_stats.decodesFromVram;
        return true;
    }

    // ---- the tick -------------------------------------------------------------------

    void StreamingManager::drainCompletions() {
        m_completions.clear();
        m_io.drainCompletions(m_completions);

        for (IoCompletion& completion : m_completions) {
            if (m_inFlight > 0) --m_inFlight;

            SectorRef ref;
            if (!m_store.resolve(completion.packetIndex, ref)) continue;

            if (!completion.ok || completion.payload.empty()) {
                ++m_stats.readsFailed;

                // Marked answered even on failure. A read that cannot succeed re-proposed
                // every tick is a queue that never drains and a log that never stops.
                m_pages.markSectorAbsent(ref.lod, ref.sx, ref.sy, ref.sz);
                continue;
            }

            ++m_stats.readsCompleted;

            // THE WINDOW MAY HAVE MOVED WHILE THIS WAS IN FLIGHT. Decoding it anyway would
            // write 64 pages into slots that now belong to somewhere else entirely.
            const compute::streaming::ToroidalTable* cube = m_pages.cube(ref.lod);
            if (!cube || !cube->covers(ref.sx * (int32_t)kSectorEdge,
                                       ref.sy * (int32_t)kSectorEdge,
                                       ref.sz * (int32_t)kSectorEdge)) {
                ++m_stats.completionsStale;
                continue;
            }

            // TAKEN OUT OF THE SWEEP'S REACH HERE, not at decode time. The cell stays a
            // hole in the sector cube until claimSector() runs, so without this the next
            // sweep -- later in this same update() -- proposes it again and files a second
            // read for bytes that are in m_pending.
            m_awaitingDecode[ref.lod].insert(
                compute::streaming::toroidalCellKey(ref.sx, ref.sy, ref.sz));

            m_pending.push_back({ ref, std::move(completion.payload) });
        }
    }

    void StreamingManager::serviceDecodes() {
        uint32_t queued = 0;

        // BOTH WAYS OUT OF THE QUEUE RELEASE THE CELL. A decode that ran answered it in the
        // sector cube; one dropped as stale did not, and leaving the key behind would hide
        // the cell from the sweep for as long as the manager lives.
        const auto release = [&](const SectorRef& ref) {
            m_awaitingDecode[ref.lod].erase(
                compute::streaming::toroidalCellKey(ref.sx, ref.sy, ref.sz));
        };

        while (!m_pending.empty() && queued < m_config.maxDecodesPerTick) {
            PendingDecode& next = m_pending.front();

            const compute::streaming::ToroidalTable* cube = m_pages.cube(next.ref.lod);
            if (!cube || !cube->covers(next.ref.sx * (int32_t)kSectorEdge,
                                       next.ref.sy * (int32_t)kSectorEdge,
                                       next.ref.sz * (int32_t)kSectorEdge)) {
                ++m_stats.completionsStale;
                release(next.ref);
                m_pending.pop_front();
                continue;
            }

            if (decodeSector(next.ref, next.payload.data(), next.payload.size())) {
                ++m_stats.decodesFromDisk;
            }

            release(next.ref);
            m_pending.pop_front();
            ++queued;
        }
    }

    bool StreamingManager::resolveSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                                         SectorRef& out, uint32_t& outBytes,
                                         uint64_t& outOccupancy) const {
        outBytes = 0;
        outOccupancy = 0;
        if (!m_layers || sx < 0 || sy < 0 || sz < 0) return false;

        for (const std::unique_ptr<VoxelLayer>& owned : m_layers->layers()) {
            const VoxelLayer* layer = owned.get();
            if (!layer || !layer->isReady()) continue;

            // PATH B IS NOT THIS PATH. A RAW layer is served by VoxelLayerCache, on demand,
            // through the compositor -- so refusing it here is what makes the sweep mark the
            // cell absent and stop proposing it, instead of filing a ticket every tick for
            // bytes that would bypass the ring on arrival anyway. The composer is told the
            // same thing by anyStreamedCovers(), which is why the cell is not merely dropped.
            if (!layer->streamsCompressed()) continue;

            const SectorSpace* space = layer->cascades().cascade(lod);
            if (!space || !space->isValid()) continue;

            const compute::svo::SectorGrid grid = space->sectorGrid();
            if ((uint32_t)sx >= grid.x || (uint32_t)sy >= grid.y || (uint32_t)sz >= grid.z) {
                continue;
            }

            const uint32_t sectorIndex = (uint32_t)sy * (grid.x * grid.z)
                                       + (uint32_t)sz * grid.x
                                       + (uint32_t)sx;

            uint64_t offset = 0, occupancy = 0;
            uint32_t bytes = 0;

            if (layer->isFileBacked()
                && layer->file().locate(lod, sectorIndex, offset, bytes, occupancy)) {
                out = SectorRef{ layer->uuid(), lod, sectorIndex, sx, sy, sz };
                outBytes = bytes;
                outOccupancy = occupancy;
                return true;
            }

            // Not saved yet. A layer baked this session lives in host RAM, and the sweep
            // reads it straight through rather than filing an I/O ticket nobody could
            // service -- otherwise everything just voxelized would read as holes.
            if (layer->store().hasSector(lod, sectorIndex)) {
                out = SectorRef{ layer->uuid(), lod, sectorIndex, sx, sy, sz };
                outBytes = 0;
                outOccupancy = 0;
                return true;
            }
        }
        return false;
    }

    void StreamingManager::sweepDirtyZones() {
        m_dirty.clear();
        m_additionKeys.clear();

        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            const compute::streaming::ToroidalTable* cube = m_pages.cube(lod);
            if (!cube) continue;

            // THE CAMERA'S OWN SECTOR CELL AT THIS CASCADE, not the window's centre. The
            // origin snap moves the window down by 0..3 units, so its centre lags the
            // camera by up to a sector -- which on a one-sector-wide deep cascade is the
            // whole window, and would rank the cell the camera is standing in as the
            // furthest one in it.
            const int32_t span = (int32_t)compute::svo::coarseGroupSpan(lod);
            const int32_t camSx = floorDiv(compute::svo::clipFloorTo(m_cameraChunk[0], span) / span,
                                           (int32_t)kSectorEdge);
            const int32_t camSy = floorDiv(compute::svo::clipFloorTo(m_cameraChunk[1], span) / span,
                                           (int32_t)kSectorEdge);
            const int32_t camSz = floorDiv(compute::svo::clipFloorTo(m_cameraChunk[2], span) / span,
                                           (int32_t)kSectorEdge);

            const std::unordered_set<uint64_t>& landed = m_awaitingDecode[lod];

            m_pages.forEachDirtySector(lod, [&](int32_t sx, int32_t sy, int32_t sz) {
                // ALREADY OFF THE DISK, waiting on the decode budget rather than on I/O.
                // Still a hole in the cube, and it must not be read a second time.
                if (landed.count(compute::streaming::toroidalCellKey(sx, sy, sz))) return;

                // The payload is 32 bits and a cell is four numbers, so the key names the
                // cell by its INDEX here. m_dirty is never permuted; the keys are.
                const uint32_t slot = static_cast<uint32_t>(m_dirty.size());
                m_dirty.push_back({ lod, sx, sy, sz });
                m_additionKeys.push_back(
                    makeAdditionKey(lod, sectorDistance(sx, sy, sz, camSx, camSy, camSz),
                                    slot));
            });
        }

        m_stats.dirtySectors = static_cast<uint32_t>(m_dirty.size());
        if (m_dirty.empty()) return;

        // ⚠️ COARSEST FIRST, THEN NEAREST -- AND THIS REVERSES WHAT USED TO BE HERE.
        //
        // The old order was distance before cascade, arguing that a coarse sector two rings
        // out is still covering a hole the camera is looking at and that pure cascade order
        // starves the far field while the near field is cold. Both halves of that are true
        // and neither is the binding constraint, because the SVO is a tree and the tree has
        // a trunk: a LOD0 sector with no resident ancestor is not a detail that arrived
        // early, it is a chunk the traversal has nothing to fall back to while it waits.
        // Distance-first produces exactly that -- the near LOD0 shell lands before any of
        // its parents, and every miss in it is a hole you can see through instead of a
        // coarser draw.
        //
        // Cascade-first answers the same starvation concern from the other side: the far
        // field is what lands FIRST, all of it, in the first few ticks. It is affordable
        // because it is coarse -- a deep cascade's window is a handful of sectors, so the
        // whole of LOD10 is a rounding error against one tick's decode budget.
        //
        // The ordering itself is makeAdditionKey's, and it is proved rather than argued:
        // see VistaMipGuaranteeTest.
        radixSortStreamKeys(m_additionKeys, m_keyScratch);

        uint32_t submitted = 0;
        uint32_t vramDecodes = 0;

        for (const uint64_t key : m_additionKeys) {
            const DirtyCell& cell = m_dirty[streamKeyPayload(key)];
            if (submitted >= m_config.maxSubmitsPerTick) break;
            if (m_inFlight >= m_config.maxReadsInFlight) break;

            // ALREADY IN VRAM? The camera turning back on itself finds the compressed bytes
            // still in the ring even though the decoded pages were shifted out. No disk, no
            // staging, no host copy -- one kernel.
            if (vramDecodes < m_config.maxDecodesPerTick
                && m_bitstreams.holdsSector(cell.lod, cell.sx, cell.sy, cell.sz)) {

                SectorRef ref;
                ref.lod = cell.lod;
                ref.sx = cell.sx; ref.sy = cell.sy; ref.sz = cell.sz;

                if (decodeFromVram(ref)) { ++vramDecodes; continue; }
            }

            SectorRef ref;
            uint32_t bytes = 0;
            uint64_t occupancy = 0;
            if (!resolveSector(cell.lod, cell.sx, cell.sy, cell.sz, ref, bytes, occupancy)) {
                // NOTHING WAS EVER BAKED HERE, which is an answer. Marking it stops the
                // sweep proposing it every tick for as long as the window covers it.
                m_pages.markSectorAbsent(cell.lod, cell.sx, cell.sy, cell.sz);
                ++m_stats.sectorsAbsent;
                continue;
            }

            const VoxelLayer* layer = m_layers->find(ref.layerUuid);
            if (!layer) continue;

            if (!layer->isFileBacked()) {
                // Host RAM already. Copy it into the pending queue on this thread -- the
                // I/O pool must not touch a store the tick can still write to.
                const std::vector<uint8_t>* held =
                    layer->store().getSector(ref.lod, ref.sectorIndex);
                if (held && !held->empty()) {
                    m_pending.push_back({ ref, *held });
                } else {
                    m_pages.markSectorAbsent(cell.lod, cell.sx, cell.sy, cell.sz);
                    ++m_stats.sectorsAbsent;
                }
                continue;
            }

            const uint32_t id = m_store.idFor(ref);
            if (m_io.isInFlight(id)) continue;

            if (m_io.submitRead(id, 0) == kNoTicket) continue;

            ++m_inFlight;
            ++submitted;
            ++m_stats.readsSubmitted;
        }
    }

    void StreamingManager::advanceCompaction() {
        if (!m_bitstreams.isReady()) return;

        if (m_bitstreams.compactionInFlight()) {
            m_bitstreams.pollCompaction();
            return;
        }

        m_bitstreams.beginCompaction(m_stream);
    }

    void StreamingManager::update() {
        if (!isReady()) return;

        PROFILE_CPU("streaming: update");

        shiftWindows();
        drainCompletions();
        serviceDecodes();
        sweepDirtyZones();
        advanceCompaction();

        m_stats.readsInFlight  = m_inFlight;
        m_stats.pendingDecodes = static_cast<uint32_t>(m_pending.size());
        m_stats.cameraChunk[0] = m_cameraChunk[0];
        m_stats.cameraChunk[1] = m_cameraChunk[1];
        m_stats.cameraChunk[2] = m_cameraChunk[2];

        if ((++m_ticks % 120ull) == 0ull) {
            const compute::streaming::ToroidalTable* cube = m_pages.cube(0);
            LOG_INFO("[StreamingManager] camera chunk [{},{},{}], LOD0 window origin "
                     "[{},{},{}] | {} dirty sector(s), {} read(s) in flight, {} pending "
                     "decode(s) | {} submitted / {} completed / {} failed / {} absent | "
                     "decoded {} from disk + {} from VRAM, {} refused, {} stale, {} staging "
                     "deferral(s) | cube holds {} page(s)",
                     m_cameraChunk[0], m_cameraChunk[1], m_cameraChunk[2],
                     cube ? cube->originX() : 0, cube ? cube->originY() : 0,
                     cube ? cube->originZ() : 0,
                     m_stats.dirtySectors, m_stats.readsInFlight, m_stats.pendingDecodes,
                     m_stats.readsSubmitted, m_stats.readsCompleted, m_stats.readsFailed,
                     m_stats.sectorsAbsent,
                     m_stats.decodesFromDisk, m_stats.decodesFromVram,
                     m_stats.decodesRefused, m_stats.completionsStale,
                     m_stats.stagingDeferrals,
                     cube ? cube->filled() : 0);

            // EVERY CASCADE'S WINDOW, not just LOD0's. The far field is eleven independent
            // windows and the line above describes one of them, so a cascade whose window
            // sits somewhere the traversal never looks is invisible in it.
            std::string windows;
            for (uint32_t lod = 0; lod < m_cascades; ++lod) {
                const compute::streaming::ToroidalTable* c = m_pages.cube(lod);
                if (!c) continue;
                if (!windows.empty()) windows += "  ";
                windows += "L" + std::to_string(lod) + "["
                         + std::to_string(c->originX()) + ","
                         + std::to_string(c->originY()) + ","
                         + std::to_string(c->originZ()) + ")+"
                         + std::to_string(m_pages.pageCubeDim(lod)) + " "
                         + std::to_string(c->filled());
            }
            LOG_INFO("[StreamingManager] Windows (origin in that cascade's own units, then "
                     "pages held): {}", windows);
        }
    }

    StreamingManagerStats StreamingManager::stats() const { return m_stats; }

}
