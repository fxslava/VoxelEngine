#include "compute/svo/voxelLayerCache.h"
#include "core/profiler.h"

#include "compute/streaming/packetContainer.h"
#include "core/logger.h"

#include <algorithm>
#include <string>

namespace compute::svo {
    using compute::streaming::kInvalidToroidalSlot;
    using compute::streaming::ToroidalTable;

    // Snap DOWN to a sector boundary, negatives included. A C++ integer division truncates
    // toward zero, so -1/4 is 0 and the window would sit one sector too high on the low
    // side of the world -- which is precisely where a camera that walks off the origin goes.
    static int32_t floorToSector(int32_t v) {
        const int32_t e = (int32_t)kSectorEdge;
        return (v >= 0 ? (v / e) : -(((-v) + e - 1) / e)) * e;
    }

    uint32_t ToroidalPageCache::dimFor(uint32_t lod) const {
        // The rule itself lives in coarsePageSpace.h beside the placement it has to agree
        // with, so that a test can assert the two together without a device. This is not a
        // forward -- it IS the sizing, and there is no second copy of it here.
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

        // PER CASCADE, and the deep ones are where it pays: a 128-chunk world is 4 units
        // across at LOD5 and one unit at LOD7, so a uniform 12^3 cube would spend 54 MiB
        // apiece to hold a handful of occupied slots. Sized here, once, because every table
        // below and every side table above is indexed off these numbers.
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
        if (m_hasReaders) CUDA_CHECK(cuStreamWaitEvent(reader, m_readsDone, 0));
        CUDA_CHECK(cuEventRecord(m_readsDone, reader));
        m_hasReaders = true;
    }

    void ToroidalPageCache::beforeOverwrite(CUstream writer) {
        if (!m_hasReaders || !writer) return;
        CUDA_CHECK(cuStreamWaitEvent(writer, m_readsDone, 0));
        m_hasReaders = false;
    }

    void ToroidalPageCache::destroy() {
        // StreamingManager has already drained its own writer at shutdown.
        if (m_readsDone) {
            if (m_hasReaders) CUDA_CHECK(cuEventSynchronize(m_readsDone));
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

        // covers() is the window test, and it is the ONLY thing separating "the bytes have
        // not landed" from "this cascade's window is in the wrong place or too small".
        return cube.covers(cx, cy, cz) ? WindowResidency::Hole : WindowResidency::Outside;
    }

    bool ToroidalPageCache::holds(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const {
        return lod < m_cascades && m_cube[lod].holds(cx, cy, cz);
    }

    uint32_t ToroidalPageCache::setOrigin(uint32_t lod, int32_t ox, int32_t oy, int32_t oz) {
        if (lod >= m_cascades) return 0;

        // CLAMPED ONTO THE WORLD, and still on a sector boundary. A cascade whose window is
        // no wider than its world would otherwise be parked wherever the camera's
        // half-extent put it -- typically four units left of unit 0, covering nothing that
        // exists, every sector under it resolving as absent. An axis the world is not known
        // on (0) is snapped and left where it is.
        // The clamp is cascadeWindowOriginClamped()'s, and it is applied to an origin this
        // caller has already placed -- so the placement half is passed through unchanged and
        // only the world bound is imposed here. Both halves live in coarsePageSpace.h; see
        // the note there on why the parent-addressability proof needs them device-free.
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

        // The sector cube moves WITH it, in sector coordinates. Two tables over one window
        // can only disagree if they are shifted apart, so they are shifted together here
        // and nowhere else.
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

        // ASCENDING SLOT ORDER, AND THAT IS A CONTRACT. The container packs its chunks
        // densely in slot order and the decode kernel ranks its own kept bit to find its
        // destination, so entry i here must be the i-th SET bit of the occupancy. Filling
        // this in any other order silently lands every chunk in the wrong page.
        for (uint32_t slotBit = 0; slotBit < kPagesPerSector; ++slotBit) {
            if ((occupancy & (1ull << slotBit)) == 0) continue;

            // The sector own 4x4x4 layout, matching SectorSpace::pageAt: x fastest, then
            // z, then y.
            const int32_t lx = (int32_t)(slotBit % kSectorEdge);
            const int32_t lz = (int32_t)((slotBit / kSectorEdge) % kSectorEdge);
            const int32_t ly = (int32_t)(slotBit / (kSectorEdge * kSectorEdge));

            const uint32_t slot = m_cube[lod].bind(bx + lx, by + ly, bz + lz);
            if (slot == kInvalidToroidalSlot) {
                // The window cannot half-cover a sector -- the origin is sector-snapped --
                // so this is unreachable unless the two cubes have been shifted apart.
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

        // ---- PATH B: A RAW LAYER GETS NO BITSTREAM CACHE AT ALL ----------------------
        //
        // Not an optimisation and not a policy -- the ring could never answer a fault here.
        // SectorDecoder::decode() routes a RAW container to decodeRaw() BEFORE it consults
        // the cache, because a RAW container has no table of contents the device decode
        // kernel can read; the chunks are memcpy'd to their pages one at a time from the
        // host. So a bitstream cache on a RAW layer is 64 MiB of VRAM that is allocated,
        // never written and never read.
        //
        // The declared mode is what decides, and it is already set: VoxelLayer::bringUp()
        // calls setStorageMode() before this, from the layer descriptor -- which openFile()
        // fills in from the .voxel header. `Inherit` means the store has not seen a
        // container yet and will adopt one on the first put; that case allocates, because
        // guessing RAW there would leave a compressed layer re-uploading every fault.
        m_bypassesBitstreams = m_store->storesRaw();

        if (m_bypassesBitstreams) {
            LOG_INFO("[VoxelLayerCache] RAW storage: no VRAM bitstream cache ({:.1f} MiB not "
                     "taken). Containers decode straight to pages on the host path, which is "
                     "the only path a RAW table of contents has.",
                     m_config.gpuBitstreamCacheBytes / (1024.0 * 1024.0));
        }

        // Not fatal. Without it the decoder falls back to its own transfer buffer and
        // re-uploads a container on every fault -- slower, but every page still decodes.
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

        // THE CONTAINER'S OWN OCCUPANCY, not the store's index of it. The mask built below
        // is indexed by TOC position, and the TOC is laid out against the header these
        // bytes carry; if the two ever disagreed, every page in the sector would land in
        // the wrong slot rather than merely being missing.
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

        // TOC INDEX, NOT SECTOR SLOT. `taken` is a set of sector slots; the container packs
        // its chunks densely in slot order, so the chunk for slot s sits at TOC index
        // popcount(occupancy below s). Walking both in one pass keeps the mask, the
        // container and m_faultPages agreeing by construction -- and m_faultPages is filled
        // in the same ascending-slot order above, which is what makes the kernel's rank of
        // a kept bit index it correctly.
        //
        // This replaces a CPU rewrite of the container: removeChunk() per unwanted sibling,
        // each one a full parse-and-rebuild of ~700 KiB. That could never survive the bytes
        // arriving by DMA straight into VRAM, because there is no host copy to rewrite.
        uint64_t chunkMask = 0;
        uint32_t tocIndex = 0;
        for (uint32_t s = 0; s < kPagesPerSector; ++s) {
            if ((occupancy & (1ull << s)) == 0) continue;
            if (taken & (1ull << s)) chunkMask |= (1ull << tocIndex);
            ++tocIndex;
        }

        const uint32_t count = static_cast<uint32_t>(m_faultPages.size());

        // The destinations are NOT cleared here. SectorDecoder::decode() opens with
        // clearDestinations() over the same pages, on both its compressed and its raw path,
        // so doing it here as well issued 64 redundant memsets per fault.

        SectorDecodeRequest request;
        request.hostContainer   = held->data();
        request.bytes           = held->size();
        // Names the sector so the second fault into it uploads nothing. Sectors of this
        // layer only -- the cache belongs to this VoxelLayerCache, so the key needs no
        // layer in it.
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
