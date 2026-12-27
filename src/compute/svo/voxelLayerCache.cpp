#include "compute/svo/voxelLayerCache.h"
#include "compute/svo/cudaTransferTrace.h"
#include "core/profiler.h"

#include "compute/streaming/packetContainer.h"
#include "core/logger.h"

#include <algorithm>
#include <string>

namespace compute::svo {
    using compute::streaming::kInvalidToroidalSlot;
    using compute::streaming::ToroidalTable;

    // Snap toward negative infinity. Integer division rounds negative values toward zero.
    static int32_t floorToSector(int32_t v) {
        const int32_t e = (int32_t)kSectorEdge;
        return (v >= 0 ? (v / e) : -(((-v) + e - 1) / e)) * e;
    }

    uint32_t ToroidalPageCache::dimFor(uint32_t lod) const {
        return cascadeWindowDim(m_config.pageCubeDim, m_config.worldGridX,
                                m_config.worldGridY, m_config.worldGridZ, lod);
    }

    bool ToroidalPageCache::initialize(CudaManager* cuda,
                                       const ToroidalPageCacheConfig& config) {
        if (!cuda || !cuda->isAvailable()) return false;

        m_config   = config;
        m_cascades = std::min<uint32_t>(config.cascades, SVO_MAX_LODS);

        uint32_t dim = config.pageCubeDim;
        if (dim < kSectorEdge) dim = kSectorEdge;
        dim -= (dim % kSectorEdge);           // a sector must land in an aligned block
        m_config.pageCubeDim = dim;

        if (m_cascades == 0 || dim == 0) return false;

        // Compute each cascade's extent and offset in the shared decoded pool.
        m_dim.assign(m_cascades, 0u);
        m_slotBase.assign(m_cascades, 0u);
        m_maxDim = 0;

        size_t slots = 0;
        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            m_dim[lod]      = dimFor(lod);
            m_slotBase[lod] = static_cast<uint32_t>(slots);
            m_maxDim        = std::max(m_maxDim, m_dim[lod]);
            slots += (size_t)m_dim[lod] * m_dim[lod] * m_dim[lod];
        }
        if (slots == 0 || slots > 0xFFFFFFFFull) return false;
        m_slotTotal = static_cast<uint32_t>(slots);

        const size_t bytes = (size_t)m_slotTotal * SVO_PAGE_VOXELS;
        if (cuMemAlloc(&m_pool, bytes) != CUDA_SUCCESS) {
            LOG_ERROR("[ToroidalPageCache] Could not take {:.1f} MiB for {} cascade cube(s) of "
                      "up to {}^3 pages; nothing can be streamed and every cascade reads as a "
                      "hole.", bytes / (1024.0 * 1024.0), m_cascades, dim);
            m_pool = 0;
            return false;
        }

        if (cuEventCreate(&m_readsDone, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            cuMemFree(m_pool);
            m_pool = 0;
            return false;
        }
        m_cube.resize(m_cascades);
        m_sectorCube.resize(m_cascades);

        std::string shape;
        for (uint32_t lod = 0; lod < m_cascades; ++lod) {
            const uint32_t d = m_dim[lod];
            const uint32_t sectorDim = d / kSectorEdge;

            m_cube[lod].initialize(d, d, d);
            m_sectorCube[lod].initialize(sectorDim, sectorDim, sectorDim);

            if (!shape.empty()) shape += " ";
            shape += "L" + std::to_string(lod) + ":" + std::to_string(d);
        }

        m_cuda  = cuda;
        m_stats = ToroidalPageCacheStats{};

        LOG_INFO("[ToroidalPageCache] Ready: {} cascade(s), up to {}^3 units each [{}], "
                 "{:.1f} MiB of decoded density. Addressing is spatial -- there is no LRU "
                 "here and a page leaves only because the camera did.",
                 m_cascades, dim, shape, bytes / (1024.0 * 1024.0));
        return true;
    }

    void ToroidalPageCache::releaseRead(CUstream reader) {
        if (!m_readsDone || !reader) return;
        // A later reader can run concurrently. Its release includes the
        // earlier reader, so one event covers all prior consumers.
        if (m_hasReaders) CUDA_CHECK(traffic::wait(traffic::Density, 801, reader, m_readsDone, 0));
        CUDA_CHECK(cuEventRecord(m_readsDone, reader));
        m_hasReaders = true;
    }

    void ToroidalPageCache::beforeOverwrite(CUstream writer) {
        if (!m_hasReaders || !writer) return;
        CUDA_CHECK(traffic::wait(traffic::Density, 802, writer, m_readsDone, 0));
        m_hasReaders = false;
    }

    void ToroidalPageCache::destroy() {
        // StreamingManager has already drained its own writer at shutdown.
        if (m_readsDone) {
            if (m_hasReaders) CUDA_CHECK(traffic::eventSync(traffic::Density, 803, m_readsDone));
            cuEventDestroy(m_readsDone);
            m_readsDone = nullptr;
        }
        m_hasReaders = false;

        if (m_pool) { cuMemFree(m_pool); m_pool = 0; }

        m_cube.clear();
        m_sectorCube.clear();
        m_dim.clear();
        m_slotBase.clear();
        m_cascades  = 0;
        m_maxDim    = 0;
        m_slotTotal = 0;
        m_cuda = nullptr;
    }

    CUdeviceptr ToroidalPageCache::find(uint32_t lod, int32_t cx, int32_t cy,
                                        int32_t cz) const {
        if (!isReady() || lod >= m_cascades) return 0;

        const uint32_t slot = m_cube[lod].find(cx, cy, cz);
        if (slot == kInvalidToroidalSlot) { ++m_stats.misses; return 0; }

        ++m_stats.hits;
        return m_pool + (size_t)pageIndexOf(lod, slot) * SVO_PAGE_VOXELS;
    }

    ToroidalPageCache::WindowResidency ToroidalPageCache::findChunk(
            uint32_t lod, int32_t cx, int32_t cy, int32_t cz, CUdeviceptr& outSource) const {
        outSource = 0;

        if (!isReady() || lod >= m_cascades) return WindowResidency::Outside;

        const compute::streaming::ToroidalTable& cube = m_cube[lod];

        const uint32_t slot = cube.find(cx, cy, cz);
        if (slot != kInvalidToroidalSlot) {
            ++m_stats.hits;
            outSource = m_pool + (size_t)pageIndexOf(lod, slot) * SVO_PAGE_VOXELS;
            return WindowResidency::Page;
        }

        ++m_stats.misses;

        return cube.covers(cx, cy, cz) ? WindowResidency::Hole : WindowResidency::Outside;
    }

    bool ToroidalPageCache::holds(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const {
        return lod < m_cascades && m_cube[lod].holds(cx, cy, cz);
    }

    uint32_t ToroidalPageCache::setOrigin(uint32_t lod, int32_t ox, int32_t oy, int32_t oz) {
        if (lod >= m_cascades) return 0;

        // Clamp only axes with known extents. Keep origins on sector boundaries.
        const auto clampAxis = [&](int32_t o, uint32_t worldChunks) {
            const int32_t snapped = floorToSector(o);
            if (worldChunks == 0) return snapped;

            const uint32_t units = coarseGridFor(worldChunks, worldChunks, worldChunks, lod).x;
            const int32_t highest = floorToSector(std::max(0, (int32_t)units - (int32_t)m_dim[lod]));

            return std::min(std::max(snapped, 0), highest);
        };

        const int32_t sx = clampAxis(ox, m_config.worldGridX);
        const int32_t sy = clampAxis(oy, m_config.worldGridY);
        const int32_t sz = clampAxis(oz, m_config.worldGridZ);

        const uint32_t dropped = m_cube[lod].setOrigin(sx, sy, sz);

        // Use the same snapped origin for both page and sector tables.
        m_sectorCube[lod].setOrigin(sx / (int32_t)kSectorEdge,
                                    sy / (int32_t)kSectorEdge,
                                    sz / (int32_t)kSectorEdge);

        if (dropped > 0) m_stats.windowDrops += dropped;
        ++m_stats.originShifts;
        return dropped;
    }

    bool ToroidalPageCache::claimSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                                        uint64_t occupancy,
                                        std::vector<uint32_t>& outPageIndices) {
        outPageIndices.clear();
        if (!isReady() || lod >= m_cascades || occupancy == 0) return false;
        if (!m_sectorCube[lod].covers(sx, sy, sz)) return false;

        const int32_t e = (int32_t)kSectorEdge;
        const int32_t bx = sx * e, by = sy * e, bz = sz * e;

        // Ascending set-bit order matches the decoder's destination rank.
        for (uint32_t slotBit = 0; slotBit < kPagesPerSector; ++slotBit) {
            if ((occupancy & (1ull << slotBit)) == 0) continue;

            // The sector own 4x4x4 layout, matching SectorSpace::pageAt: x fastest, then
            // z, then y.
            const int32_t lx = (int32_t)(slotBit % kSectorEdge);
            const int32_t lz = (int32_t)((slotBit / kSectorEdge) % kSectorEdge);
            const int32_t ly = (int32_t)(slotBit / (kSectorEdge * kSectorEdge));

            const uint32_t slot = m_cube[lod].bind(bx + lx, by + ly, bz + lz);
            if (slot == kInvalidToroidalSlot) {
                // Roll back any slots already bound for this sector.
                releaseSector(lod, sx, sy, sz, occupancy);
                outPageIndices.clear();
                return false;
            }

            outPageIndices.push_back(pageIndexOf(lod, slot));
        }

        m_sectorCube[lod].bind(sx, sy, sz);
        return !outPageIndices.empty();
    }

    void ToroidalPageCache::releaseSector(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                                          uint64_t occupancy) {
        if (lod >= m_cascades) return;

        const int32_t e = (int32_t)kSectorEdge;
        for (uint32_t slotBit = 0; slotBit < kPagesPerSector; ++slotBit) {
            if ((occupancy & (1ull << slotBit)) == 0) continue;

            const int32_t lx = (int32_t)(slotBit % kSectorEdge);
            const int32_t lz = (int32_t)((slotBit / kSectorEdge) % kSectorEdge);
            const int32_t ly = (int32_t)(slotBit / (kSectorEdge * kSectorEdge));

            m_cube[lod].unbind(sx * e + lx, sy * e + ly, sz * e + lz);
        }
        m_sectorCube[lod].unbind(sx, sy, sz);
    }

    void ToroidalPageCache::markSectorAbsent(uint32_t lod, int32_t sx, int32_t sy,
                                             int32_t sz) {
        if (lod >= m_cascades) return;
        m_sectorCube[lod].bind(sx, sy, sz);
    }

    void ToroidalPageCache::invalidate() {
        for (ToroidalTable& t : m_cube)       t.clear();
        for (ToroidalTable& t : m_sectorCube) t.clear();
    }

    bool VoxelLayerCache::initialize(CudaManager* cuda, SectorBitstreamStore* store,
                                     const SectorSpace* space,
                                     const VoxelLayerCacheConfig& config) {
        if (!cuda || !store || !space || !space->isValid()) return false;

        m_cuda   = cuda;
        m_store  = store;
        m_space  = space;
        m_config = config;
        m_stats  = VoxelLayerCacheStats{};

        if (m_config.slotCount == 0) m_config.slotCount = 1;

        if (!m_decoder.initialize(cuda, compute::svo::SectorDecoder::Pressure::Defer)) {
            LOG_ERROR("[VoxelLayerCache] The decoder would not initialise; this layer's pages "
                      "could never be unpacked and it would composite as air.");
            m_cuda = nullptr;
            return false;
        }

        const size_t bytes = (size_t)m_config.slotCount * SVO_PAGE_VOXELS;
        if (cuMemAlloc(&m_pool, bytes) != CUDA_SUCCESS) {
            LOG_ERROR("[VoxelLayerCache] Could not allocate a {}-slot unpack pool ({:.1f} MiB).",
                      m_config.slotCount, bytes / (1024.0 * 1024.0));
            m_pool = 0;
            m_decoder.destroy();
            m_cuda = nullptr;
            return false;
        }

        // RAW containers bypass the compressed decoder cache. Undecided
        // storage modes can still receive compressed input.
        m_bypassesBitstreams = m_store->storesRaw();

        if (m_bypassesBitstreams) {
            LOG_INFO("[VoxelLayerCache] RAW storage: no VRAM bitstream cache ({:.1f} MiB not "
                     "taken). Containers decode straight to pages on the host path, which is "
                     "the only path a RAW table of contents has.",
                     m_config.gpuBitstreamCacheBytes / (1024.0 * 1024.0));
        }

        // The decoder can fall back to its transfer buffer.
        if (!m_bypassesBitstreams && m_config.gpuBitstreamCacheBytes > 0) {
            GpuBitstreamCacheConfig bitstreamConfig;
            bitstreamConfig.bytes = m_config.gpuBitstreamCacheBytes;

            if (m_bitstreams.initialize(cuda, bitstreamConfig)) {
                m_decoder.setBitstreamCache(&m_bitstreams);
            }
        }

        m_slotPages.resize(m_config.slotCount);
        for (uint32_t slot = 0; slot < m_config.slotCount; ++slot) m_slotPages[slot] = slot;

        DensityArenaConfig arenaConfig;
        arenaConfig.slotCount = m_config.slotCount;

        m_slotPolicy.attach(&m_arena, m_config.slotCount);
        m_arena.setResidencyPolicy(&m_slotPolicy);
        m_arena.initialize(arenaConfig);

        LOG_INFO("[VoxelLayerCache] Ready: {} slots ({:.1f} MiB) unpacking {} sector(s) of "
                 "{} chunk(s), fed by a {:.1f} MiB VRAM bitstream cache.",
                 m_config.slotCount, bytes / (1024.0 * 1024.0),
                 m_space->sectorCount(), m_space->pageCount(),
                 m_bitstreams.capacityBytes() / (1024.0 * 1024.0));
        return true;
    }

    uint32_t VoxelLayerCache::RoundRobinSlots::chooseSlot(uint32_t) {
        if (!m_arena || m_slots == 0) return kInvalidSlot;

        for (uint32_t step = 0; step < m_slots; ++step) {
            const uint32_t slot = (m_cursor + step) % m_slots;
            if (m_occupied[slot]) continue;

            m_cursor = (slot + 1u) % m_slots;
            return slot;
        }

        for (uint32_t step = 0; step < m_slots; ++step) {
            const uint32_t slot = (m_cursor + step) % m_slots;
            if (!m_arena->mayEvictSlot(slot)) continue;

            m_cursor = (slot + 1u) % m_slots;
            return slot;
        }

        return kInvalidSlot;
    }

    void VoxelLayerCache::destroy() {
        // The decoder first: it holds the pointer to the bitstream cache and synchronises
        // on the way down, so nothing is left reading the ring when it is freed.
        m_decoder.destroy();
        m_bitstreams.destroy();

        if (m_pool) {
            CUDA_CHECK(cuMemFree(m_pool));
            m_pool = 0;
        }
        m_arena.reset();
        m_slotPages.clear();
        m_faultPages.clear();
        m_store = nullptr;
        m_space = nullptr;
        m_cuda  = nullptr;
    }

    VoxelLayerCacheStats VoxelLayerCache::stats() const {
        VoxelLayerCacheStats out = m_stats;
        out.bitstreamHits          = m_decoder.cacheHits();
        out.bitstreamUploads       = m_decoder.uploads();
        out.bitstreamUploadedBytes = m_decoder.uploadedBytes();
        out.chunksSkipped          = m_decoder.chunksSkipped();
        return out;
    }

    void VoxelLayerCache::invalidate() {
        m_arena.reset();
    }

    CUdeviceptr VoxelLayerCache::acquire(uint32_t macroIdx, CUstream stream) {
        if (!isReady()) return 0;

        if (!m_store->hasPage(0, macroIdx)) {
            const uint32_t sector = m_space->sectorOf(macroIdx);
            if (!m_onSectorMiss || sector == kInvalidSector
                || !m_onSectorMiss(0, sector)
                || !m_store->hasPage(0, macroIdx)) {
                ++m_stats.misses;
                return 0;
            }
            ++m_stats.sectorFaults;
        }

        uint32_t slot = kInvalidSlot, evicted = UINT32_MAX;
        const AcquireStatus status = m_arena.acquire(macroIdx, slot, evicted);

        if (status == AcquireStatus::Full) {
            ++m_stats.refusals;
            return 0;
        }

        if (status == AcquireStatus::AlreadyResident) {
            ++m_stats.hits;
            return pageAddress(m_slotPages[slot]);
        }

        if (evicted != UINT32_MAX) ++m_stats.evictions;

        const CUdeviceptr result = faultInSector(macroIdx, slot, stream);
        if (!result) {
            m_arena.releaseSlotFor(macroIdx);
            m_slotPolicy.onUnbound(macroIdx, slot);
        }
        return result;
    }

    CUdeviceptr VoxelLayerCache::faultInSector(uint32_t macroIdx, uint32_t slot, CUstream stream) {
        const uint32_t sectorIndex = m_space->sectorOf(macroIdx);
        if (sectorIndex == kInvalidSector) return 0;

        const std::vector<uint8_t>* held = m_store->getSector(0, sectorIndex);
        if (!held || held->empty()) return 0;

        // Derive the TOC mask from this container's own header.
        const uint64_t occupancy =
            compute::streaming::containerOccupancy(held->data(), held->size());
        if (occupancy == 0) return 0;

        const uint32_t wantedSlot = m_space->slotOf(macroIdx);
        if (wantedSlot >= kPagesPerSector) return 0;
        if ((occupancy & (1ull << wantedSlot)) == 0) return 0;

        // A sector supplies bytes, never demand. Only the exact page being
        // composited can consume a render decode slot.
        const uint64_t taken = 1ull << wantedSlot;
        m_faultPages.assign(1, m_slotPages[slot]);

        // The TOC index is the number of occupied sector slots below the
        // requested slot. One selected bit maps to destination index zero.
        uint64_t chunkMask = 0;
        uint32_t tocIndex = 0;
        for (uint32_t s = 0; s < kPagesPerSector; ++s) {
            if ((occupancy & (1ull << s)) == 0) continue;
            if (taken & (1ull << s)) chunkMask |= (1ull << tocIndex);
            ++tocIndex;
        }

        const uint32_t count = static_cast<uint32_t>(m_faultPages.size());

        SectorDecodeRequest request;
        request.hostContainer   = held->data();
        request.bytes           = held->size();
        // Each layer owns a separate cache, so the sector key is local.
        request.cacheKey        = makeSectorKey(0, sectorIndex);
        request.chunkMask       = chunkMask;
        request.poolBase        = m_pool;
        request.pageIndices     = m_faultPages.data();
        request.count           = count;
        request.containerChunks = tocIndex;

        {
            PROFILE_CPU("decode: dispatch");
            PROFILE_GPU_CUDA(m_gpuProfiler, "Sector decode", stream);

            if (!m_decoder.decode(request, stream)) return 0;
        }

        ++m_stats.decodes;
        m_stats.pagesUnpacked += count;

        return pageAddress(m_slotPages[slot]);
    }

}
