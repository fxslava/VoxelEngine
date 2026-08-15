#include "compute/svo/voxelBakePipeline.h"

#include "compute/svo/mcContracts.h"
#include "core/logger.h"

#include <algorithm>

namespace compute::svo {

    namespace {
        /// Bytes of the DrawIndirectArgs block extract_mc_cells_lod_kernel counts
        /// into. Only InstanceCount is used, but the kernel indexes the struct.
        constexpr uint32_t kCellArgsWords = 4;
    }

    bool VoxelBakePipeline::initialize(CudaManager* cuda, SvoManager* svo, render::VoxelMeshCache* cache,
                                       const VoxelBakeConfig& config) {
        if (!cuda || !svo || !cache) return false;

        m_cuda   = cuda;
        m_svo    = svo;
        m_cache  = cache;
        m_config = config;

        m_gridX = svo->getGridX();
        m_gridY = svo->getGridY();
        m_gridZ = svo->getGridZ();

        if (!m_mesher.initialize(cuda, m_config.maxCellsPerChunk)) {
            LOG_ERROR("[VoxelBake] MeshBuilder init failed");
            return false;
        }

        // A dedicated stream at low priority: baking must never delay extraction
        // or an edit. Falls back to the default priority if the device has no
        // priority range, which costs correctness nothing.
        int lowest = 0, highest = 0;
        if (cuCtxGetStreamPriorityRange(&lowest, &highest) == CUDA_SUCCESS) {
            CUDA_CHECK(cuStreamCreateWithPriority(&m_stream, CU_STREAM_NON_BLOCKING, lowest));
        } else {
            CUDA_CHECK(cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING));
        }

        const uint32_t pairs = m_config.maxChunksPerJob * SVO_MAX_LODS;
        m_slots.resize(std::max(1u, m_config.maxJobsInFlight));
        for (JobSlot& slot : m_slots) {
            CUDA_CHECK(cuMemAlloc(&slot.dRequests, (size_t)pairs * sizeof(McChunkRequest)));
            CUDA_CHECK(cuMemAlloc(&slot.dCells,    (size_t)pairs * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dVertices, (size_t)pairs * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dCellArgs, (size_t)pairs * kCellArgsWords * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dCellList, (size_t)m_config.maxCellsPerChunk * sizeof(uint64_t)));
            CUDA_CHECK(cuEventCreate(&slot.event, CU_EVENT_DISABLE_TIMING));
            slot.hostCells.resize(pairs);
            slot.hostVertices.resize(pairs);
        }

        m_cuda->warmupCache({
            "shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel",
            "shaders/mc.ptx|mc_shell_count_kernel",
            "shaders/mc.ptx|mc_shell_generate_kernel"
        });

        LOG_INFO("[VoxelBake] Ready: {} chunks/job, {} jobs in flight, LOD mask 0x{:X}",
                 m_config.maxChunksPerJob, m_config.maxJobsInFlight, m_config.lodMask);

        if (m_pager) {
            // A job of k chunks reads up to 8k chunks of density -- itself plus
            // the positive neighbours every cell samples into. An arena smaller
            // than that cannot ever satisfy a full job, and the symptom is not an
            // error: acquireResidency() refuses, the chunk goes back in the dirty
            // set, and bakes simply never happen. Say so at startup instead.
            const uint32_t worstCase = m_config.maxChunksPerJob * 8;
            const uint32_t slots = m_pager->arena().config().slotCount;
            if (slots < worstCase) {
                LOG_WARN("[VoxelBake] Arena has {} slots but a {}-chunk job can read {} chunks "
                         "(itself plus positive neighbours). Jobs may stall permanently; either "
                         "raise slotCount or lower maxChunksPerJob.",
                         slots, m_config.maxChunksPerJob, worstCase);
            }
        }
        return true;
    }

    void VoxelBakePipeline::destroy() {
        if (!m_cuda) return;
        drain();

        for (JobSlot& slot : m_slots) {
            for (CUdeviceptr* p : { &slot.dRequests, &slot.dCells, &slot.dVertices, &slot.dCellArgs, &slot.dCellList }) {
                if (*p) { cuMemFree(*p); *p = 0; }
            }
            if (slot.event) { cuEventDestroy(slot.event); slot.event = nullptr; }
        }
        m_slots.clear();

        if (m_stream) { cuStreamDestroy(m_stream); m_stream = nullptr; }
        m_mesher.destroy();

        m_jobs.clear();
        m_dirty.clear();
        m_generation.clear();
        m_cuda = nullptr;
    }

    // =======================================================================
    // RULE 1: THE DEPENDENCY HALO
    //
    // A cell owned by chunk C samples densities at +1 in each axis, so it reads
    // into C+X, C+Y and C+Z. Turn that around: a change inside chunk N is read
    // by cells belonging to N and to every chunk one step in the NEGATIVE
    // direction. Eight chunks per edited chunk, the edited one included.
    //
    // Only the negative side. Adding the positive neighbours as well would be
    // safe but would double the work for nothing -- their cells never sample
    // backwards.
    // =======================================================================
    void VoxelBakePipeline::expandHalo(int32_t cx, int32_t cy, int32_t cz) {
        for (int32_t dz = -1; dz <= 0; ++dz) {
            for (int32_t dy = -1; dy <= 0; ++dy) {
                for (int32_t dx = -1; dx <= 0; ++dx) {
                    const int32_t nx = cx + dx, ny = cy + dy, nz = cz + dz;
                    if (!inGrid(nx, ny, nz)) continue;

                    const uint32_t macroIdx = macroIndex(nx, ny, nz);

                    // Rule 2: bumping the generation is what supersedes any job
                    // already carrying this chunk. It has to happen for the halo
                    // as well as the edited chunk, or a halo chunk could publish
                    // geometry measured before the edit landed.
                    ++m_generation[macroIdx];

                    if (m_dirty.insert(macroIdx).second && (dx || dy || dz)) {
                        ++m_stats.haloChunks;
                    }

                    // Rule 3: it goes on drawing what it has until the bake lands.
                    m_cache->markStale(macroIdx);
                }
            }
        }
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

    void VoxelBakePipeline::invalidateAll() {
        for (uint32_t cy = 0; cy < m_gridY; ++cy) {
            for (uint32_t cz = 0; cz < m_gridZ; ++cz) {
                for (uint32_t cx = 0; cx < m_gridX; ++cx) {
                    const uint32_t macroIdx = macroIndex((int32_t)cx, (int32_t)cy, (int32_t)cz);
                    ++m_generation[macroIdx];
                    m_dirty.insert(macroIdx);
                }
            }
        }
        m_stats.dirtyChunks = static_cast<uint32_t>(m_dirty.size());
    }

    // =======================================================================
    // RESIDENCY: THE OTHER NEIGHBOURHOOD
    //
    // expandHalo() above answers "whose mesh is now wrong" and looks BACKWARDS.
    // This answers "whose density will be read" and looks FORWARDS, because
    // meshing chunk N samples gx..gx+1 and therefore reads N+X, N+Y, N+Z and
    // their diagonals. Both are eight chunks; they are not the same eight, and
    // using the halo here would leave the far faces of every job reading a
    // compressed neighbour as air -- a surface that closes off along exactly the
    // chunk boundaries the user just edited.
    // =======================================================================
    bool VoxelBakePipeline::acquireResidency(JobChunk& chunk) {
        if (!m_pager) return true;   // world is resident; nothing to do

        for (int32_t dz = 0; dz <= 1; ++dz) {
            for (int32_t dy = 0; dy <= 1; ++dy) {
                for (int32_t dx = 0; dx <= 1; ++dx) {
                    const int32_t nx = (int32_t)chunk.cx + dx;
                    const int32_t ny = (int32_t)chunk.cy + dy;
                    const int32_t nz = (int32_t)chunk.cz + dz;
                    if (!inGrid(nx, ny, nz)) continue;   // edge of the world reads as air legitimately

                    uint32_t page = UINT32_MAX;
                    const ResidencyStatus st = m_pager->makeResident(nx, ny, nz, page, m_stream);
                    if (st == ResidencyStatus::ArenaFull || st == ResidencyStatus::Invalid) {
                        // Give back everything taken so far. A job that cannot be
                        // fully resident must leave no trace, or its partial pins
                        // hold slots hostage for work that will never run.
                        releaseResidency(chunk);
                        m_arenaWasFull = true;
                        return false;
                    }
                    m_pager->pin(nx, ny, nz);
                    chunk.pinnedMacros.push_back(macroIndex(nx, ny, nz));
                }
            }
        }
        return true;
    }

    void VoxelBakePipeline::releaseResidency(JobChunk& chunk) {
        if (!m_pager) return;
        for (const uint32_t macroIdx : chunk.pinnedMacros) {
            const int32_t cy = (int32_t)(macroIdx / (m_gridX * m_gridZ));
            const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
            m_pager->unpin((int32_t)(rem % m_gridX), cy, (int32_t)(rem / m_gridX));
        }
        chunk.pinnedMacros.clear();
    }

    // =======================================================================
    // STAGE 1: MEASURE
    //
    // One launch per LOD over the whole job, producing exact per-chunk active
    // cell and vertex counts, then a single readback. Exact, not estimated: the
    // pre-pass shares its cell classification with the counting pass the mesher
    // runs (see MeshBuilder::estimateGeometry), which is what lets stage 2
    // allocate the precise block and launch exact grids with no further
    // synchronisation.
    // =======================================================================
    bool VoxelBakePipeline::dispatchEstimate(BakeJob& job) {
        JobSlot& slot = m_slots[job.slot];
        const uint32_t chunkCount = static_cast<uint32_t>(job.chunks.size());
        if (chunkCount == 0) return false;

        // requests[lod * chunkCount + i]. The estimate kernel takes lodDim as a
        // launch parameter and ignores McChunkRequest::lod, so the list has to be
        // grouped by LOD rather than tagged per entry.
        std::vector<McChunkRequest> requests(chunkCount * SVO_MAX_LODS);
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            for (uint32_t i = 0; i < chunkCount; ++i) {
                const JobChunk& chunk = job.chunks[i];
                requests[lod * chunkCount + i] = {
                    static_cast<uint16_t>(chunk.cx), static_cast<uint16_t>(chunk.cy),
                    static_cast<uint16_t>(chunk.cz), static_cast<uint16_t>(lod)
                };
            }
        }

        const size_t entries = requests.size();
        CUDA_CHECK(cuMemcpyHtoDAsync(slot.dRequests, requests.data(), entries * sizeof(McChunkRequest), m_stream));
        CUDA_CHECK(cuMemsetD32Async(slot.dCells,    0, entries, m_stream));
        CUDA_CHECK(cuMemsetD32Async(slot.dVertices, 0, entries, m_stream));

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((m_config.lodMask & (1u << lod)) == 0) continue;

            const uint32_t lodDim = SVO_LOD_DIM[lod];
            const uint32_t block  = (lodDim < 16) ? lodDim : 16;

            m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                chunkCount, 1, 1,  block, block, 1,  m_stream,
                slot.dRequests, lod * chunkCount, chunkCount,
                m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                m_gridX, m_gridY, m_gridZ, static_cast<int>(lodDim),
                slot.dCells, slot.dVertices);
        }

        CUDA_CHECK(cuMemcpyDtoHAsync(slot.hostCells.data(),    slot.dCells,    entries * sizeof(uint32_t), m_stream));
        CUDA_CHECK(cuMemcpyDtoHAsync(slot.hostVertices.data(), slot.dVertices, entries * sizeof(uint32_t), m_stream));
        CUDA_CHECK(cuEventRecord(slot.event, m_stream));

        job.evtStage = slot.event;
        job.stage    = Stage::Estimating;
        return true;
    }

    // =======================================================================
    // STAGE 2: ALLOCATE AND MESH
    //
    // Runs on the host once the measurement has landed, so every launch grid and
    // every block size below is exact. No readback and no synchronisation from
    // here to publication.
    //
    // Extraction and meshing are per (chunk, LOD) rather than batched, because a
    // block belongs to one chunk and the mesher's prefix scan produces offsets
    // relative to the start of its cell list -- batching would land every chunk's
    // vertices in the first chunk's block. Batching is possible with a per-chunk
    // segmented scan; it is not worth doing before the launch count shows up in a
    // profile.
    // =======================================================================
    void VoxelBakePipeline::dispatchMeshing(BakeJob& job) {
        JobSlot& slot = m_slots[job.slot];
        const uint32_t chunkCount = static_cast<uint32_t>(job.chunks.size());

        // --- Read the measurement back into the job ---------------------------
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            for (uint32_t i = 0; i < chunkCount; ++i) {
                const size_t at = (size_t)lod * chunkCount + i;
                job.chunks[i].cells[lod]    = std::min(slot.hostCells[at], m_config.maxCellsPerChunk);
                job.chunks[i].vertices[lod] = slot.hostVertices[at];
            }
        }

        // --- Allocate every block first --------------------------------------
        // Before any launch, so a job that cannot fit fails cleanly rather than
        // half-writing the pool. A chunk that gets some LODs and not others is
        // fine and is handled by the cache's coarsening fallback.
        for (JobChunk& chunk : job.chunks) {
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (chunk.vertices[lod] == 0) continue;

                chunk.block[lod] = m_cache->acquire(chunk.vertices[lod]);
                if (!chunk.block[lod].valid()) ++m_stats.allocFailures;
            }
        }

        // --- Extract cells and mesh, one (chunk, LOD) at a time ---------------
        for (uint32_t i = 0; i < chunkCount; ++i) {
            JobChunk& chunk = job.chunks[i];

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (chunk.cells[lod] == 0 || !chunk.block[lod].valid()) continue;

                const uint32_t lodDim = SVO_LOD_DIM[lod];
                const uint32_t block  = (lodDim < 16) ? lodDim : 16;
                const size_t   at     = (size_t)lod * chunkCount + i;

                const CUdeviceptr args = slot.dCellArgs + at * kCellArgsWords * sizeof(uint32_t);
                CUDA_CHECK(cuMemsetD32Async(args, 0, kCellArgsWords, m_stream));

                m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                    1, 1, 1,  block, block, 1,  m_stream,
                    m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                    m_gridX, m_gridY, m_gridZ, static_cast<int>(lodDim),
                    slot.dRequests, static_cast<uint32_t>(at), 1u,
                    args, slot.dCellList, m_config.maxCellsPerChunk);

                m_mesher.generateMeshAsync(
                    slot.dCellList, chunk.cells[lod],
                    m_cache->blockAddress(chunk.block[lod]), chunk.block[lod].capacity,
                    m_svo, lod, m_stream);
            }
        }

        CUDA_CHECK(cuEventRecord(slot.event, m_stream));
        job.evtStage = slot.event;
        job.stage    = Stage::Meshing;
    }

    // =======================================================================
    // STAGE 3: PUBLISH -- OR THROW AWAY
    //
    // Rule 2's payoff. A chunk whose generation moved while the job was in flight
    // has been edited again since it was measured, so the geometry sitting in the
    // block is of a world that no longer exists. It is discarded and the chunk
    // stays dirty, which is what makes a two-second drag cost one bake per
    // completed round trip instead of one per frame.
    // =======================================================================
    void VoxelBakePipeline::finish(BakeJob& job, uint64_t frameFenceValue) {
        for (JobChunk& chunk : job.chunks) {
            const auto it = m_generation.find(chunk.macroIdx);
            const uint64_t current = (it == m_generation.end()) ? 0 : it->second;

            if (current != chunk.generation) {
                for (auto& block : chunk.block) m_cache->discard(block);
                ++m_stats.chunksSuperseded;
                m_dirty.insert(chunk.macroIdx); // re-bake with the new density
                continue;
            }

            render::PendingChunkMesh pending;
            pending.macroIdx   = chunk.macroIdx;
            pending.cx         = chunk.cx;
            pending.cy         = chunk.cy;
            pending.cz         = chunk.cz;
            pending.generation = chunk.generation;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) pending.lod[lod] = chunk.block[lod];

            m_cache->publish(pending, frameFenceValue);
            ++m_stats.chunksBaked;
        }

        // Every pin this job took, given back -- including for the superseded
        // chunks that `continue`d above. Released after publication rather than
        // before: until the mesh is in the cache the density is still the only
        // description of that surface.
        for (JobChunk& chunk : job.chunks) releaseResidency(chunk);

        releaseSlot(job.slot);
        ++m_stats.jobsCompleted;
    }

    void VoxelBakePipeline::releaseSlot(uint32_t slot) {
        if (slot < m_slots.size()) m_slots[slot].inUse = false;
    }

    void VoxelBakePipeline::update(uint64_t frameFenceValue, uint64_t completedFenceValue) {
        if (!isReady()) return;

        // Blocks whose last possible reader has retired go back to the allocator
        // before anything asks for new ones -- an edit-heavy frame can otherwise
        // fail an allocation while the memory it needs is sitting in the queue.
        m_cache->retire(completedFenceValue);

        // Jobs are issued on one stream, so they complete in order: the first
        // unfinished job blocks the rest and there is no point querying past it.
        while (!m_jobs.empty()) {
            BakeJob& job = m_jobs.front();

            const CUresult ready = cuEventQuery(job.evtStage);
            if (ready == CUDA_ERROR_NOT_READY) break;
            if (ready != CUDA_SUCCESS) {
                const char* name = nullptr;
                cuGetErrorName(ready, &name);
                LOG_ERROR("[VoxelBake] Job {} event query failed ({} = {}); stage {}, slot {}, event {} (slot event {}); dropping the job",
                          job.id, (int)ready, name ? name : "?", (int)job.stage, job.slot,
                          (void*)job.evtStage, (void*)m_slots[job.slot].event);
                for (JobChunk& chunk : job.chunks) {
                    for (auto& block : chunk.block) m_cache->discard(block);
                    releaseResidency(chunk);   // a dropped job must not strand slots
                }
                releaseSlot(job.slot);
                m_jobs.pop_front();
                continue;
            }

            if (job.stage == Stage::Estimating) {
                dispatchMeshing(job);
                break; // its meshing is queued behind everything else; poll next tick
            }

            finish(job, frameFenceValue);
            m_jobs.pop_front();
        }

        // --- Schedule ---------------------------------------------------------
        while (m_jobs.size() < m_config.maxJobsInFlight && !m_dirty.empty()) {
            uint32_t slotIndex = UINT32_MAX;
            for (uint32_t s = 0; s < m_slots.size(); ++s) {
                if (!m_slots[s].inUse) { slotIndex = s; break; }
            }
            if (slotIndex == UINT32_MAX) break;

            BakeJob job;
            job.id   = m_nextJobId++;
            job.slot = slotIndex;

            // Rule 2 again: the generation is captured HERE, so anything that
            // dirties the chunk after this point supersedes the job.
            while (!m_dirty.empty() && job.chunks.size() < m_config.maxChunksPerJob) {
                const uint32_t macroIdx = *m_dirty.begin();
                m_dirty.erase(m_dirty.begin());

                JobChunk chunk;
                chunk.macroIdx   = macroIdx;
                chunk.cx         = macroIdx % m_gridX;
                chunk.cz         = (macroIdx / m_gridX) % m_gridZ;
                chunk.cy         = macroIdx / (m_gridX * m_gridZ);
                chunk.generation = m_generation[macroIdx];

                // Density first, and it may refuse. Put the chunk back in the
                // dirty set and stop building THIS job rather than dropping it:
                // the arena needs its encodes drained, which happens below, and
                // the chunk is still owed a bake.
                if (!acquireResidency(chunk)) {
                    m_dirty.insert(macroIdx);
                    break;
                }
                job.chunks.push_back(std::move(chunk));
            }

            if (job.chunks.empty()) break;

            m_slots[slotIndex].inUse = true;
            if (!dispatchEstimate(job)) {
                m_slots[slotIndex].inUse = false;
                for (JobChunk& chunk : job.chunks) {
                    m_dirty.insert(chunk.macroIdx);   // still owed a bake
                    releaseResidency(chunk);
                }
                break;
            }
            m_jobs.push_back(std::move(job));
        }

        // The arena's tick, last: encodes started here are what free the slots
        // the next tick's jobs will ask for. `underPressure` skips the debounce
        // when an acquire was refused, which is the difference between recovering
        // in one tick and stalling until the debounce happens to expire.
        if (m_pager) {
            m_pager->update(m_stream, m_arenaWasFull);
            m_arenaWasFull = false;
        }

        m_stats.dirtyChunks  = static_cast<uint32_t>(m_dirty.size());
        m_stats.jobsInFlight = static_cast<uint32_t>(m_jobs.size());
    }

    void VoxelBakePipeline::drain() {
        if (!m_cuda || !m_stream) return;

        // Teardown and world-wipe only. Publishing against fence value 0 means
        // the blocks it retires are freed by the next retire() with any value at
        // all -- correct here precisely because the caller has already made sure
        // nothing is reading them.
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

} // namespace compute::svo
