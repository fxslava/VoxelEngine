#include "compute/svo/voxelBakePipeline.h"

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/svo/mcContracts.h"
#include "core/logger.h"

#include <algorithm>
#include <array>
#include <chrono>

namespace compute::svo {
    namespace {
        constexpr uint32_t kCellArgsWords = 4;

    }

    bool VoxelBakePipeline::meshEnabled() const {
        return m_ping != nullptr && m_ping->isReady();
    }

    void VoxelBakePipeline::allocateJobSlot(JobSlot& slot) {
        const uint32_t pairs = m_config.maxChunksPerJob * SVO_MAX_LODS;

        CUDA_CHECK(cuEventCreate(&slot.event, CU_EVENT_DISABLE_TIMING));

        if (meshEnabled()) {
            CUDA_CHECK(cuMemAlloc(&slot.dRequests, (size_t)pairs * sizeof(McChunkRequest)));
            CUDA_CHECK(cuMemAlloc(&slot.dCells,    (size_t)pairs * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dVertices, (size_t)pairs * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dCellArgs, (size_t)pairs * kCellArgsWords * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dCellList, (size_t)m_config.maxCellsPerChunk * sizeof(uint64_t)));
            slot.hostCells.resize(pairs);
            slot.hostVertices.resize(pairs);
        }

    }

    void VoxelBakePipeline::freeJobSlot(JobSlot& slot) {
        for (CUdeviceptr* p : { &slot.dRequests, &slot.dCells, &slot.dVertices, &slot.dCellArgs, &slot.dCellList }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }
        if (slot.event) { cuEventDestroy(slot.event); slot.event = nullptr; }
    }

    void VoxelBakePipeline::resizeJobSlots(uint32_t count) {
        const uint32_t want = std::max(1u, count);

        for (size_t i = want; i < m_slots.size(); ++i) freeJobSlot(m_slots[i]);

        const size_t had = m_slots.size();
        m_slots.resize(want);
        for (size_t i = had; i < m_slots.size(); ++i) allocateJobSlot(m_slots[i]);
    }

    void VoxelBakePipeline::warnIfArenaCannotFeedTheQueue() const {
        if (!m_pager) return;

        const uint32_t perChunk  = 11u;
        const uint32_t perJob    = m_config.maxChunksPerJob * perChunk;
        const uint32_t worstCase = perJob * std::max(1u, m_config.maxJobsInFlight);
        const uint32_t slots     = m_pager->arena().config().slotCount;

        if (slots < perJob) {
            LOG_WARN("[VoxelBake] Arena has {} slots but a single {}-chunk job can read {} chunks "
                     "({} per chunk). Jobs may stall permanently; either "
                     "raise slotCount or lower maxChunksPerJob.",
                     slots, m_config.maxChunksPerJob, perJob, perChunk);
        } else if (slots < worstCase) {
            LOG_WARN("[VoxelBake] {} jobs of {} chunks can pin {} arena slots against {} available. "
                     "Bakes past the arena's capacity are DEFERRED, not lost -- but raising "
                     "maxInFlightBakes further buys no throughput until densityArenaSlots rises with it.",
                     m_config.maxJobsInFlight, m_config.maxChunksPerJob, worstCase, slots);
        }
    }

    void VoxelBakePipeline::setMaxJobsInFlight(uint32_t jobs) {
        const uint32_t want = std::max(1u, jobs);
        if (want == m_config.maxJobsInFlight) return;
        if (!isReady()) { m_config.maxJobsInFlight = want; return; }

        drain();

        m_config.maxJobsInFlight = want;
        resizeJobSlots(want);

        LOG_INFO("[VoxelBake] Queue depth now {} jobs of up to {} chunks ({} chunk-LOD pairs in flight)",
                 m_config.maxJobsInFlight, m_config.maxChunksPerJob,
                 m_config.maxJobsInFlight * m_config.maxChunksPerJob);
        warnIfArenaCannotFeedTheQueue();
    }

    bool VoxelBakePipeline::initialize(CudaManager* cuda, SvoManager* svo, render::PingPongMeshCache* cache,
                                       render::MeshResolution* resolution, const VoxelBakeConfig& config) {
        if (!cuda || !svo || !cache || !resolution) return false;

        m_ping       = cache;
        m_resolution = resolution;
        m_cuda       = cuda;
        m_svo        = svo;
        m_config     = config;

        m_gridX = svo->getGridX();
        m_gridY = svo->getGridY();
        m_gridZ = svo->getGridZ();

        m_residencyStamp.assign((size_t)m_gridX * m_gridY * m_gridZ, 0ull);
        m_residencyEpoch = 1;
        m_residencyScratch.reserve(11);

        refreshSampling();

        if (!meshEnabled()) {
            LOG_ERROR("[VoxelBake] The store has no capacity; there is nothing to bake into.");
            return false;
        }

        if (meshEnabled() && !m_mesher.initialize(cuda, m_config.maxCellsPerChunk)) {
            LOG_ERROR("[VoxelBake] MeshBuilder init failed");
            return false;
        }

        int lowest = 0, highest = 0;
        if (cuCtxGetStreamPriorityRange(&lowest, &highest) == CUDA_SUCCESS) {
            CUDA_CHECK(cuStreamCreateWithPriority(&m_stream, CU_STREAM_NON_BLOCKING, lowest));
        } else {
            CUDA_CHECK(cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING));
        }

        resizeJobSlots(m_config.maxJobsInFlight);

        if (meshEnabled()) {
            m_cuda->warmupCache({
                "shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                "shaders/render.ptx|extract_mc_cells_lod_kernel",
                "shaders/mc.ptx|mc_shell_count_kernel",
                "shaders/mc.ptx|mc_shell_generate_kernel"
            });
            LOG_INFO("[VoxelBake] Meshes are cached: {} vertices per buffer",
                     m_ping->capacityVertices());
        }

        LOG_INFO("[VoxelBake] Ready: {} chunks/job, {} jobs in flight ({} chunk-LOD pairs), "
                 "LOD mask wanted 0x{:X}, live 0x{:X}",
                 m_config.maxChunksPerJob, m_config.maxJobsInFlight,
                 m_config.maxChunksPerJob * m_config.maxJobsInFlight,
                 m_config.lodMask, m_liveLodMask);

        warnIfArenaCannotFeedTheQueue();
        return true;
    }

    void VoxelBakePipeline::destroy() {
        if (!m_cuda) return;
        drain();

        for (JobSlot& slot : m_slots) freeJobSlot(slot);
        m_slots.clear();

        if (m_stream) { cuStreamDestroy(m_stream); m_stream = nullptr; }
        m_mesher.destroy();

        m_jobs.clear();
        m_dirty.clear();
        m_generation.clear();

        m_pager = nullptr;
        m_cuda = nullptr;
    }

    void VoxelBakePipeline::expandHalo(int32_t cx, int32_t cy, int32_t cz) {
        uint16_t chunkMask = 0;
        uint16_t groupMask = 0;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!bakeableAt(lod)) continue;
            (coarseAt(lod) ? groupMask : chunkMask) |= static_cast<uint16_t>(1u << lod);
        }

        for (int32_t dz = -1; dz <= 0; ++dz) {
            for (int32_t dy = -1; dy <= 0; ++dy) {
                for (int32_t dx = -1; dx <= 0; ++dx) {
                    const int32_t nx = cx + dx, ny = cy + dy, nz = cz + dz;
                    if (!inGrid(nx, ny, nz)) continue;

                    const uint32_t macroIdx = macroIndex(nx, ny, nz);

                    ++m_generation[macroIdx];

                    if (chunkMask != 0) {
                        uint16_t& owed = m_dirty[macroIdx];
                        const bool wasNew = (owed == 0);
                        owed |= chunkMask;

                        if (wasNew && (dx || dy || dz)) ++m_stats.haloChunks;
                    }

                    m_resolution->markStale(macroIdx);
                }
            }
        }

        if (groupMask == 0) return;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((groupMask & (1u << lod)) == 0) continue;

            const GroupRef home = coarseGroupOf(cx, cy, cz, lod, m_gridX, m_gridY, m_gridZ);
            if (!home.valid) continue;

            for (int32_t dz = -1; dz <= 0; ++dz) {
                for (int32_t dy = -1; dy <= 0; ++dy) {
                    for (int32_t dx = -1; dx <= 0; ++dx) {
                        const int32_t gx = (int32_t)home.gx + dx;
                        const int32_t gy = (int32_t)home.gy + dy;
                        const int32_t gz = (int32_t)home.gz + dz;
                        if (!inUnitGrid(lod, gx, gy, gz)) continue;

                        const uint32_t groupIndex = unitIndex(lod, gx, gy, gz);
                        const GroupAnchor anchor  = coarseGroupAnchor(groupIndex, lod,
                                                                     m_gridX, m_gridY, m_gridZ);
                        if (!anchor.valid) continue;

                        const uint32_t anchorIdx = macroIndex(anchor.cx, anchor.cy, anchor.cz);

                        ++m_generation[anchorIdx];

                        uint16_t& owed = m_dirty[anchorIdx];
                        const bool wasNew = (owed == 0);
                        owed |= static_cast<uint16_t>(1u << lod);
                        if (wasNew) ++m_stats.haloChunks;

                        m_resolution->markStale(anchorIdx);
                    }
                }
            }
        }
    }

    bool VoxelBakePipeline::unitDensityReadable(uint32_t lod, const JobChunk& chunk) const {
        if (!m_svo) return true;

        if (!m_sampling[lod].coarse) {
            const uint32_t* table = m_svo->getHostPageTable();
            if (!table) return true;

            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (chunk.macroIdx >= cells) return true;
            return svoPageIsResident(table[chunk.macroIdx]);
        }

        return svoPageIsResident(m_svo->coarsePageState(lod, chunk.unitIdx));
    }

    void VoxelBakePipeline::refreshSampling() {
        m_liveLodMask = 0;

        if (m_svo) m_svo->refreshParentChains(m_stream);

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_sampling[lod] = m_svo ? m_svo->samplingFor(lod) : SvoManager::LodSampling{};

            if ((m_config.lodMask & (1u << lod)) == 0) continue;
            if (m_sampling[lod].pool == 0 || m_sampling[lod].dim == 0) continue;

            m_liveLodMask |= (1u << lod);
        }
    }

    void VoxelBakePipeline::resolveUnit(JobChunk& chunk, uint32_t lod) const {
        if (!coarseAt(lod)) {
            chunk.unitIdx = chunk.macroIdx;
            chunk.ux = chunk.cx; chunk.uy = chunk.cy; chunk.uz = chunk.cz;
            return;
        }

        const GroupRef group = coarseGroupOf((int32_t)chunk.cx, (int32_t)chunk.cy, (int32_t)chunk.cz,
                                             lod, m_gridX, m_gridY, m_gridZ);
        if (!group.valid) {
            chunk.unitIdx = chunk.macroIdx;
            chunk.ux = chunk.cx; chunk.uy = chunk.cy; chunk.uz = chunk.cz;
            return;
        }

        chunk.unitIdx = group.index;
        chunk.ux = group.gx; chunk.uy = group.gy; chunk.uz = group.gz;
    }

    void VoxelBakePipeline::invalidate(const std::vector<ChunkRef>& footprint) {
        for (const ChunkRef& chunk : footprint) {
            expandHalo(chunk.cx, chunk.cy, chunk.cz);
        }
        m_stats.dirtyChunks = static_cast<uint32_t>(m_dirty.size());
    }

    void VoxelBakePipeline::invalidateChunk(int32_t cx, int32_t cy, int32_t cz) {
        expandHalo(cx, cy, cz);
        m_stats.dirtyChunks = static_cast<uint32_t>(m_dirty.size());
    }

    bool VoxelBakePipeline::requestUnit(uint32_t lod, uint32_t unitIndex) {
        if (!bakeableAt(lod)) return false;

        if (!coarseAt(lod)) {
            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (unitIndex >= cells) return false;

            m_dirty[unitIndex] |= static_cast<uint16_t>(1u << lod);
            m_stats.dirtyChunks = static_cast<uint32_t>(m_dirty.size());
            return true;
        }

        const GroupAnchor anchor = coarseGroupAnchor(unitIndex, lod, m_gridX, m_gridY, m_gridZ);
        if (!anchor.valid) return false;

        const uint32_t anchorIdx = macroIndex(anchor.cx, anchor.cy, anchor.cz);

        m_dirty[anchorIdx] |= static_cast<uint16_t>(1u << lod);
        m_stats.dirtyChunks = static_cast<uint32_t>(m_dirty.size());
        return true;
    }

    void VoxelBakePipeline::invalidateAll() {
        if (m_liveLodMask == 0) return;

        uint16_t chunkMask = 0;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!bakeableAt(lod)) continue;
            if (!coarseAt(lod)) chunkMask |= static_cast<uint16_t>(1u << lod);
        }

        for (uint32_t cy = 0; cy < m_gridY; ++cy) {
            for (uint32_t cz = 0; cz < m_gridZ; ++cz) {
                for (uint32_t cx = 0; cx < m_gridX; ++cx) {
                    const uint32_t macroIdx = macroIndex((int32_t)cx, (int32_t)cy, (int32_t)cz);
                    ++m_generation[macroIdx];
                    if (chunkMask) m_dirty[macroIdx] |= chunkMask;
                }
            }
        }

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!bakeableAt(lod)) continue;
            if (!coarseAt(lod)) continue;

            const SvoManager::LodSampling& s = m_sampling[lod];
            const size_t groups = (size_t)s.gridX * s.gridY * s.gridZ;

            for (uint32_t g = 0; g < groups; ++g) {
                const GroupAnchor anchor = coarseGroupAnchor(g, lod, m_gridX, m_gridY, m_gridZ);
                if (!anchor.valid) continue;

                const uint32_t anchorIdx = macroIndex(anchor.cx, anchor.cy, anchor.cz);
                ++m_generation[anchorIdx];
                m_dirty[anchorIdx] |= static_cast<uint16_t>(1u << lod);
            }
        }

        m_stats.dirtyChunks = static_cast<uint32_t>(m_dirty.size());
    }

    void VoxelBakePipeline::gatherResidencyNeighbourhood(
            const JobChunk& chunk, std::vector<std::array<int32_t, 3>>& out) const {
        out.clear();

        for (int32_t dz = 0; dz <= 1; ++dz) {
            for (int32_t dy = 0; dy <= 1; ++dy) {
                for (int32_t dx = 0; dx <= 1; ++dx) {
                    out.push_back({ (int32_t)chunk.ux + dx, (int32_t)chunk.uy + dy, (int32_t)chunk.uz + dz });
                }
            }
        }

        out.push_back({ (int32_t)chunk.ux - 1, (int32_t)chunk.uy,     (int32_t)chunk.uz     });
        out.push_back({ (int32_t)chunk.ux,     (int32_t)chunk.uy - 1, (int32_t)chunk.uz     });
        out.push_back({ (int32_t)chunk.ux,     (int32_t)chunk.uy,     (int32_t)chunk.uz - 1 });
    }

    bool VoxelBakePipeline::acquireResidency(BakeJob& job, const JobChunk& chunk) {
        const uint32_t lod    = coarsestOwed(job.lodMask);
        const bool     coarse = lod < SVO_MAX_LODS && coarseAt(lod);

        if (!m_pager && !coarse) return true;

        gatherResidencyNeighbourhood(chunk, m_residencyScratch);

        const size_t mark = job.pinnedMacros.size();

        for (const auto& n : m_residencyScratch) {
            if (!inUnitGrid(lod, n[0], n[1], n[2])) continue;

            const uint32_t macroIdx = unitIndex(lod, n[0], n[1], n[2]);
            ++m_stats.residencyRequests;

            if (m_residencyStamp[macroIdx] == m_residencyEpoch) continue;
            m_residencyStamp[macroIdx] = m_residencyEpoch;

            uint32_t page = UINT32_MAX;
            bool refused = false;

            if (coarse) {
                const CoarseResidency st = m_coarsePager->makeResident(lod, macroIdx, page, m_stream);
                refused = (st == CoarseResidency::ArenaFull || st == CoarseResidency::Invalid);
            } else {
                const ResidencyStatus st = m_pager->makeResident(
                    n[0], n[1], n[2], page, m_stream,
                    DensityPager::ResidencyMode::NonBlocking,
                    DensityPager::ResidencyPurpose::BoundarySample);
                refused = (st == ResidencyStatus::ArenaFull || st == ResidencyStatus::Invalid);
            }

            if (refused) {
                m_residencyStamp[macroIdx] = 0;
                for (size_t i = mark; i < job.pinnedMacros.size(); ++i) {
                    m_residencyStamp[job.pinnedMacros[i]] = 0;
                }
                releasePins(job.pinnedMacros, mark, lod);
                m_arenaWasFull = true;
                return false;
            }

            if (coarse) m_coarsePager->pin(lod, macroIdx);
            else        m_pager->pin(n[0], n[1], n[2]);

            job.pinnedMacros.push_back(macroIdx);
            ++m_stats.residencyAcquires;
        }
        return true;
    }

    void VoxelBakePipeline::releasePins(std::vector<uint32_t>& pinned, size_t from, uint32_t lod) {
        if (lod < SVO_MAX_LODS && coarseAt(lod)) {
            for (size_t i = from; i < pinned.size(); ++i) {
                m_coarsePager->unpin(lod, pinned[i]);
            }
            pinned.resize(from);
            return;
        }

        if (!m_pager) { pinned.resize(from); return; }
        for (size_t i = from; i < pinned.size(); ++i) {
            const uint32_t macroIdx = pinned[i];
            const int32_t cy = (int32_t)(macroIdx / (m_gridX * m_gridZ));
            const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
            m_pager->unpin((int32_t)(rem % m_gridX), cy, (int32_t)(rem / m_gridX));
        }
        pinned.resize(from);
    }

    void VoxelBakePipeline::releaseResidency(BakeJob& job) {
        releasePins(job.pinnedMacros, 0, coarsestOwed(job.lodMask));
    }

    bool VoxelBakePipeline::dispatchEstimate(BakeJob& job) {
        JobSlot& slot = m_slots[job.slot];
        const uint32_t chunkCount = static_cast<uint32_t>(job.chunks.size());
        if (chunkCount == 0) return false;

        const size_t entries = (size_t)chunkCount * SVO_MAX_LODS;

        if (meshEnabled()) {
            std::vector<McChunkRequest> requests(entries);
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                for (uint32_t i = 0; i < chunkCount; ++i) {
                    const JobChunk& chunk = job.chunks[i];
                    requests[lod * chunkCount + i] = {
                        static_cast<uint16_t>(chunk.ux), static_cast<uint16_t>(chunk.uy),
                        static_cast<uint16_t>(chunk.uz), static_cast<uint16_t>(lod)
                    };
                }
            }

            CUDA_CHECK(cuMemcpyHtoDAsync(slot.dRequests, requests.data(), entries * sizeof(McChunkRequest), m_stream));
            CUDA_CHECK(cuMemsetD32Async(slot.dCells,    0, entries, m_stream));
            CUDA_CHECK(cuMemsetD32Async(slot.dVertices, 0, entries, m_stream));

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if ((job.lodMask & (1u << lod)) == 0) continue;

                const SvoManager::LodSampling& s = m_sampling[lod];
                const uint32_t block = (s.dim < 16) ? s.dim : 16;

                m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                    chunkCount, 1, 1,  block, block, 1,  m_stream,
                    slot.dRequests, lod * chunkCount, chunkCount,
                    s.pageTable, s.pool,
                    s.gridX, s.gridY, s.gridZ, static_cast<int>(s.dim),
                    slot.dCells, slot.dVertices,

                    s.parents, s.parentCount);
            }
        }

        if (meshEnabled()) {
            CUDA_CHECK(cuMemcpyDtoHAsync(slot.hostCells.data(),    slot.dCells,    entries * sizeof(uint32_t), m_stream));
            CUDA_CHECK(cuMemcpyDtoHAsync(slot.hostVertices.data(), slot.dVertices, entries * sizeof(uint32_t), m_stream));
        }
        CUDA_CHECK(cuEventRecord(slot.event, m_stream));

        job.evtStage = slot.event;
        job.stage    = Stage::Estimating;
        return true;
    }

    void VoxelBakePipeline::dispatchMeshing(BakeJob& job) {
        JobSlot& slot = m_slots[job.slot];
        const uint32_t chunkCount = static_cast<uint32_t>(job.chunks.size());

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((job.lodMask & (1u << lod)) == 0) continue;

            for (uint32_t i = 0; i < chunkCount; ++i) {
                const size_t at = (size_t)lod * chunkCount + i;
                if (meshEnabled()) {
                    job.chunks[i].cells[lod]    = std::min(slot.hostCells[at], m_config.maxCellsPerChunk);
                    job.chunks[i].vertices[lod] = slot.hostVertices[at];
                }
            }
        }

        for (JobChunk& chunk : job.chunks) {
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (chunk.vertices[lod] == 0) continue;

                chunk.pending[lod] = m_ping->appendMesh(chunk.macroIdx, lod, chunk.vertices[lod]);
                if (!chunk.pending[lod].valid()) ++m_stats.allocFailures;
            }
        }

        for (uint32_t i = 0; i < chunkCount; ++i) {
            JobChunk& chunk = job.chunks[i];

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (chunk.cells[lod] == 0) continue;

                const CUdeviceptr writeAddress  = chunk.pending[lod].writeAddress;
                const uint32_t    writeCapacity = chunk.pending[lod].vertexCount;
                if (writeAddress == 0 || writeCapacity == 0) continue;

                const SvoManager::LodSampling& s = m_sampling[lod];
                const uint32_t block = (s.dim < 16) ? s.dim : 16;
                const size_t   at    = (size_t)lod * chunkCount + i;

                const CUdeviceptr args = slot.dCellArgs + at * kCellArgsWords * sizeof(uint32_t);
                CUDA_CHECK(cuMemsetD32Async(args, 0, kCellArgsWords, m_stream));

                if (!unitDensityReadable(lod, chunk)) {
                    chunk.pluggedMask |= static_cast<uint16_t>(1u << lod);
                }

                m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                    1, 1, 1,  block, block, 1,  m_stream,
                    s.pageTable, s.pool,
                    s.gridX, s.gridY, s.gridZ, static_cast<int>(s.dim),
                    slot.dRequests, static_cast<uint32_t>(at), 1u,
                    args, slot.dCellList, m_config.maxCellsPerChunk,
                    s.parents, s.parentCount);

                m_mesher.generateMeshAsync(
                    slot.dCellList, chunk.cells[lod],
                    writeAddress, writeCapacity,
                    s, m_stream);
            }
        }

        CUDA_CHECK(cuEventRecord(slot.event, m_stream));
        job.evtStage = slot.event;
        job.stage    = Stage::Meshing;
        if (m_ping) m_dispatchedSlots.push_back(job.slot);
        ++m_stats.meshingDispatches;
    }

    void VoxelBakePipeline::promoteThisTick() {
        if (m_dispatchedSlots.empty()) return;

        const render::PromoteResult promoted = m_ping->promoteScratch(m_stream);

        m_stats.allocFailures += promoted.meshesRefused;

        if (m_ping->shouldCompact()) m_ping->compactAndSwap(m_stream);

        for (uint32_t slot : m_dispatchedSlots) {
            if (slot < m_slots.size()) CUDA_CHECK(cuEventRecord(m_slots[slot].event, m_stream));
        }
        m_dispatchedSlots.clear();
    }

    void VoxelBakePipeline::finish(BakeJob& job, uint64_t frameFenceValue) {
        for (JobChunk& chunk : job.chunks) {
            const auto it = m_generation.find(chunk.macroIdx);
            const uint64_t current = (it == m_generation.end()) ? 0 : it->second;

            if (current != chunk.generation) {
                ++m_stats.chunksSuperseded;

                m_dirty[chunk.macroIdx] |= static_cast<uint16_t>(m_liveLodMask);
                continue;
            }

            render::PendingResolution resolved;
            resolved.macroIdx     = chunk.macroIdx;
            resolved.cx           = chunk.cx;
            resolved.cy           = chunk.cy;
            resolved.cz           = chunk.cz;
            resolved.generation   = chunk.generation;
            resolved.lodMask      = job.lodMask;
            resolved.fallbackMask = chunk.pluggedMask;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                resolved.lod[lod] = m_ping->publishedRun(chunk.pending[lod], chunk.macroIdx, lod);
            }

            m_released.clear();
            m_resolution->publish(resolved, m_released);

            for (const render::ReleasedRun& stale : m_released) {
                if (m_ping->handleOf(stale.macroIdx, stale.lod) == stale.run.storageTag) continue;
                m_ping->invalidateMesh(stale.macroIdx, stale.lod);
            }
            ++m_stats.chunksBaked;

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (job.lodMask & (1u << lod)) ++m_stats.bakedAtLod[lod];
            }
        }

        releaseResidency(job);

        releaseSlot(job.slot);
        ++m_stats.jobsCompleted;
    }

    void VoxelBakePipeline::releaseSlot(uint32_t slot) {
        if (slot < m_slots.size()) m_slots[slot].inUse = false;
    }

    void VoxelBakePipeline::update(uint64_t frameFenceValue, uint64_t completedFenceValue) {
        if (!isReady()) return;
        ++m_stats.updateTicks;

        const auto cpuStart = std::chrono::steady_clock::now();
        struct ScopedCpuTimer {
            VoxelBakeStats& stats;
            std::chrono::steady_clock::time_point start;
            ~ScopedCpuTimer() {
                const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count();
                stats.updateCpuMicros = static_cast<uint64_t>(micros);
                stats.updateCpuMicrosPeak = std::max(stats.updateCpuMicrosPeak, stats.updateCpuMicros);
            }
        } cpuTimer{ m_stats, cpuStart };

        const auto tickBudgetSpent = [this](std::chrono::steady_clock::time_point start) {
            const auto spent = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count();
            return static_cast<uint64_t>(spent) >= m_config.updateCpuBudgetMicros;
        };

        m_ping->beginFrame();
        m_dispatchedSlots.clear();

        const auto retireStart = std::chrono::steady_clock::now();
        for (;;) {
            if (m_jobs.empty()) break;
            BakeJob& job = m_jobs.front();

            const CUresult ready = cuEventQuery(job.evtStage);
            if (ready == CUDA_ERROR_NOT_READY) break;
            if (ready != CUDA_SUCCESS) {
                const char* name = nullptr;
                cuGetErrorName(ready, &name);
                LOG_ERROR("[VoxelBake] Job {} event query failed ({} = {}); stage {}, slot {}, event {} (slot event {}); dropping the job",
                          job.id, (int)ready, name ? name : "?", (int)job.stage, job.slot,
                          (void*)job.evtStage, (void*)m_slots[job.slot].event);
                releaseResidency(job);
                releaseSlot(job.slot);
                m_jobs.pop_front();
                continue;
            }

            if (job.stage == Stage::Estimating) break;

            finish(job, frameFenceValue);
            m_jobs.pop_front();
        }

        m_stats.retireCpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - retireStart).count());

        {
            const auto dispatchStart = std::chrono::steady_clock::now();
            uint32_t advanced = 0;

            for (BakeJob& job : m_jobs) {
                if (job.stage != Stage::Estimating) continue;
                if (cuEventQuery(job.evtStage) != CUDA_SUCCESS) break;

                if (advanced > 0) {
                    if (advanced >= m_config.maxMeshingDispatchesPerTick) break;
                    if (tickBudgetSpent(cpuStart)) break;
                }

                dispatchMeshing(job);
                ++advanced;
            }

            m_stats.dispatchCpuMicros = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - dispatchStart).count());
        }

        promoteThisTick();

        static constexpr uint32_t kSelectionOversample = 2;

        const auto selectStart = std::chrono::steady_clock::now();
        selectScheduleOrder(m_config.maxJobsInFlight * m_config.maxChunksPerJob
                            * kSelectionOversample);
        m_stats.selectCpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - selectStart).count());

        size_t nextInOrder = 0;

        const auto buildStart = std::chrono::steady_clock::now();
        uint32_t built = 0;
        while (m_jobs.size() < m_config.maxJobsInFlight && nextInOrder < m_scheduleOrder.size()) {
            if (built > 0 && tickBudgetSpent(cpuStart)) break;
            uint32_t slotIndex = UINT32_MAX;
            for (uint32_t s = 0; s < m_slots.size(); ++s) {
                if (!m_slots[s].inUse) { slotIndex = s; break; }
            }
            if (slotIndex == UINT32_MAX) break;

            BakeJob job;
            job.id   = m_nextJobId++;
            job.slot = slotIndex;

            ++m_residencyEpoch;

            while (nextInOrder < m_scheduleOrder.size() && m_scheduleTaken[nextInOrder]) ++nextInOrder;
            if (nextInOrder >= m_scheduleOrder.size()) break;

            job.lodMask = static_cast<uint16_t>(1u << m_scheduleOrder[nextInOrder].lod);

            int32_t seedCx = 0, seedCy = 0, seedCz = 0;
            bool seedInNearField = false;
            bool haveSeed = false;

            while (job.chunks.size() < m_config.maxChunksPerJob) {
                size_t pick = m_scheduleOrder.size();
                if (!haveSeed) {
                    while (nextInOrder < m_scheduleOrder.size() && m_scheduleTaken[nextInOrder]) {
                        ++nextInOrder;
                    }
                    if (nextInOrder >= m_scheduleOrder.size()) break;
                    if ((job.lodMask & (1u << m_scheduleOrder[nextInOrder].lod)) == 0) {
                        break;
                    }
                    pick = nextInOrder;
                } else {
                    uint64_t bestDistSq = UINT64_MAX;
                    for (size_t i = nextInOrder; i < m_scheduleOrder.size(); ++i) {
                        if (m_scheduleTaken[i]) continue;
                        const ScheduleEntry& cand = m_scheduleOrder[i];
                        if ((job.lodMask & (1u << cand.lod)) == 0) continue;

                        if (cand.inNearField != seedInNearField) continue;

                        const int64_t dx = cand.cx - seedCx;
                        const int64_t dy = cand.cy - seedCy;
                        const int64_t dz = cand.cz - seedCz;
                        const uint64_t distSq = (uint64_t)(dx * dx + dy * dy + dz * dz);

                        if (distSq < bestDistSq) { bestDistSq = distSq; pick = i; }
                    }
                    if (pick >= m_scheduleOrder.size()) break;
                }

                const ScheduleEntry entry = m_scheduleOrder[pick];
                m_scheduleTaken[pick] = 1u;

                const auto owed = m_dirty.find(entry.macroIdx);
                if (owed == m_dirty.end()) continue;
                if ((owed->second & (1u << entry.lod)) == 0) continue;

                owed->second &= static_cast<uint16_t>(~(1u << entry.lod));
                if (owed->second == 0) m_dirty.erase(owed);

                JobChunk chunk;
                chunk.macroIdx   = entry.macroIdx;
                chunk.cx         = entry.macroIdx % m_gridX;
                chunk.cz         = (entry.macroIdx / m_gridX) % m_gridZ;
                chunk.cy         = entry.macroIdx / (m_gridX * m_gridZ);
                chunk.generation = m_generation[entry.macroIdx];

                resolveUnit(chunk, entry.lod);

                if (!acquireResidency(job, chunk)) {
                    requeue(entry.macroIdx, entry.lod);
                    break;
                }

                if (!haveSeed) {
                    seedCx = entry.cx; seedCy = entry.cy; seedCz = entry.cz;
                    seedInNearField = entry.inNearField;
                    haveSeed = true;
                }
                job.chunks.push_back(std::move(chunk));
            }

            if (job.chunks.empty()) break;

            m_slots[slotIndex].inUse = true;
            if (!dispatchEstimate(job)) {
                m_slots[slotIndex].inUse = false;
                for (JobChunk& chunk : job.chunks) {
                    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                        if (job.lodMask & (1u << lod)) requeue(chunk.macroIdx, lod);
                    }
                }
                releaseResidency(job);
                break;
            }
            m_jobs.push_back(std::move(job));
            ++built;
        }
        m_stats.buildCpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - buildStart).count());

        m_stats.dirtyChunks  = static_cast<uint32_t>(m_dirty.size());
        m_stats.jobsInFlight = static_cast<uint32_t>(m_jobs.size());
    }

    void VoxelBakePipeline::selectScheduleOrder(uint32_t count) {
        m_scheduleOrder.clear();
        m_scheduleTaken.clear();
        m_stats.dirtyLodPairs = 0;
        m_stats.nearFieldChunks = 0;
        m_stats.schedulingLod = SVO_MAX_LODS;
        if (m_dirty.empty()) return;

        const SvoWorldConfig config = m_svo->getWorldConfig();
        const float sizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
        const float sizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
        const float sizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

        const bool  tiered      = m_hasViewer && m_config.nearFieldRadius > 0.0f;
        const float nearRadiusSq = m_config.nearFieldRadius * m_config.nearFieldRadius;

        const auto better = [](const ScheduleEntry& a, const ScheduleEntry& b) {
            if (a.inNearField != b.inNearField) return a.inNearField;
            if (a.lod != b.lod) return a.lod > b.lod;
            return a.distSq < b.distSq;
        };

        std::vector<ScheduleEntry> best;
        best.reserve(count + 1);

        for (const auto& [macroIdx, owedMask] : m_dirty) {
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (owedMask & (1u << lod)) ++m_stats.dirtyLodPairs;
            }

            const uint32_t lod = coarsestOwed(owedMask);
            if (lod >= SVO_MAX_LODS) continue;

            const uint32_t cy  = macroIdx / (m_gridX * m_gridZ);
            const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
            const uint32_t cz  = rem / m_gridX;
            const uint32_t cx  = rem % m_gridX;

            ScheduleEntry entry;
            entry.macroIdx = macroIdx;
            entry.lod      = lod;

            entry.cx = (int32_t)cx;
            entry.cy = (int32_t)cy;
            entry.cz = (int32_t)cz;

            if (m_hasViewer) {
                const float dx = config.worldMin.x + (cx + 0.5f) * sizeX - m_viewerX;
                const float dy = config.worldMin.y + (cy + 0.5f) * sizeY - m_viewerY;
                const float dz = config.worldMin.z + (cz + 0.5f) * sizeZ - m_viewerZ;
                entry.distSq = dx * dx + dy * dy + dz * dz;
                entry.inNearField = tiered && entry.distSq <= nearRadiusSq;
                if (entry.inNearField) ++m_stats.nearFieldChunks;
            }

            if (count == 0) continue;

            if (best.size() < count) {
                best.push_back(entry);
                std::push_heap(best.begin(), best.end(), better);
            } else if (better(entry, best.front())) {
                std::pop_heap(best.begin(), best.end(), better);
                best.back() = entry;
                std::push_heap(best.begin(), best.end(), better);
            }
        }

        std::sort_heap(best.begin(), best.end(), better);

        if (!best.empty()) m_stats.schedulingLod = best.front().lod;
        m_scheduleOrder.swap(best);
        m_scheduleTaken.assign(m_scheduleOrder.size(), 0u);
    }

    void VoxelBakePipeline::drain() {
        if (!m_cuda || !m_stream) return;

        while (!m_jobs.empty()) {
            cuStreamSynchronize(m_stream);

            BakeJob& job = m_jobs.front();
            if (job.stage == Stage::Estimating) {
                dispatchMeshing(job);
                continue;
            }
            finish(job, 0);
            m_jobs.pop_front();
        }
    }

}
