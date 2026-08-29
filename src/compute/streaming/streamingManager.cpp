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
        // A cascade's window centre in that cascade's own units. LOD0 counts chunks, LOD n
        // counts groups of 2^n chunks -- which is what makes the eleven cubes nested rather
        // than eleven independent windows over the same chunks.
        // floorDiv, not a shift: a right shift of a negative is arithmetic here but the
        // intent is floor division, and packetSpace.h already states it once.
        int32_t unitOf(int32_t chunk, uint32_t lod) {
            return floorDiv(chunk, 1 << lod);
        }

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

        compute::svo::ToroidalPageCacheConfig pageConfig;
        pageConfig.cascades    = m_cascades;
        pageConfig.pageCubeDim = config.pageCubeDim;
        if (!m_pages.initialize(cuda, pageConfig)) {
            destroy();
            return false;
        }

        compute::svo::GpuBitstreamCacheConfig bitstreamConfig;
        bitstreamConfig.bytes    = config.bitstreamBytes;
        bitstreamConfig.cascades = m_cascades;
        bitstreamConfig.sectorCubeDim =
            std::max<uint32_t>(1u, m_pages.pageCubeDim() / kSectorEdge);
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

        const uint32_t sectorDim = std::max<uint32_t>(1u, m_pages.pageCubeDim() / kSectorEdge);
        m_occupancySlots = sectorDim * sectorDim * sectorDim;
        m_occupancyCube.resize(m_cascades);
        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            m_occupancyCube[lod].initialize(sectorDim, sectorDim, sectorDim);
        }
        m_occupancy.assign((size_t)m_cascades * m_occupancySlots, 0ull);

        LOG_INFO("[StreamingManager] Ready: {} cascade(s), {}^3-chunk window each, "
                 "{:.1f} MiB decoded + {:.1f} MiB compressed, {} I/O thread(s). Disk, upload "
                 "and decode all live here now; the pagers only read.",
                 m_cascades, m_pages.pageCubeDim(),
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
        m_completions.clear();
        m_layerTags.clear();
        m_occupancyCube.clear();
        m_occupancy.clear();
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
        m_pending.clear();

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

        const int32_t half = (int32_t)m_pages.pageCubeDim() / 2;

        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            const int32_t ux = unitOf(m_cameraChunk[0], lod) - half;
            const int32_t uy = unitOf(m_cameraChunk[1], lod) - half;
            const int32_t uz = unitOf(m_cameraChunk[2], lod) - half;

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

            const uint32_t base = lod * m_occupancySlots;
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

        m_occupancy[ref.lod * m_occupancySlots + slot] = occupancy;
    }

    uint64_t StreamingManager::recallOccupancy(uint32_t lod, int32_t sx, int32_t sy,
                                               int32_t sz) const {
        if (lod >= m_cascades) return 0ull;

        const uint32_t slot = m_occupancyCube[lod].find(sx, sy, sz);
        if (slot == kInvalidToroidalSlot) return 0ull;

        return m_occupancy[lod * m_occupancySlots + slot];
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

        // A RAW container is not a bitstream and has no VRAM path -- the decoder reads its
        // table of contents on the host. Uploading one to the ring would file bytes the
        // device decode kernel cannot parse under a key that says it can.
        const bool raw = containerFormat(container, bytes) == compute::VOXEL_FORMAT_RAW;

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

            m_pending.push_back({ ref, std::move(completion.payload) });
        }
    }

    void StreamingManager::serviceDecodes() {
        uint32_t queued = 0;

        while (!m_pending.empty() && queued < m_config.maxDecodesPerTick) {
            PendingDecode& next = m_pending.front();

            const compute::streaming::ToroidalTable* cube = m_pages.cube(next.ref.lod);
            if (!cube || !cube->covers(next.ref.sx * (int32_t)kSectorEdge,
                                       next.ref.sy * (int32_t)kSectorEdge,
                                       next.ref.sz * (int32_t)kSectorEdge)) {
                ++m_stats.completionsStale;
                m_pending.pop_front();
                continue;
            }

            if (decodeSector(next.ref, next.payload.data(), next.payload.size())) {
                ++m_stats.decodesFromDisk;
            }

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

        const int32_t half = (int32_t)(m_pages.pageCubeDim() / kSectorEdge) / 2;

        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            const compute::streaming::ToroidalTable* cube = m_pages.cube(lod);
            if (!cube) continue;

            const int32_t cx = floorDiv(cube->originX(), (int32_t)kSectorEdge) + half;
            const int32_t cy = floorDiv(cube->originY(), (int32_t)kSectorEdge) + half;
            const int32_t cz = floorDiv(cube->originZ(), (int32_t)kSectorEdge) + half;

            m_pages.forEachDirtySector(lod, [&](int32_t sx, int32_t sy, int32_t sz) {
                const int32_t distance = std::max(std::max(std::abs(sx - cx), std::abs(sy - cy)),
                                                  std::abs(sz - cz));
                m_dirty.push_back({ lod, sx, sy, sz, distance });
            });
        }

        m_stats.dirtySectors = static_cast<uint32_t>(m_dirty.size());
        if (m_dirty.empty()) return;

        // NEAREST FIRST, THEN FINEST. Distance before cascade because a coarse sector two
        // rings out is still the thing covering a hole the camera is looking at, and a
        // pure cascade order starves the far field for as long as the near field is cold --
        // which is the shape the old queue's demand-before-prefetch rule existed to fix.
        std::sort(m_dirty.begin(), m_dirty.end(),
                  [](const DirtyCell& a, const DirtyCell& b) {
                      if (a.distance != b.distance) return a.distance < b.distance;
                      return a.lod < b.lod;
                  });

        uint32_t submitted = 0;
        uint32_t vramDecodes = 0;

        for (const DirtyCell& cell : m_dirty) {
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
        }
    }

    StreamingManagerStats StreamingManager::stats() const { return m_stats; }

}
