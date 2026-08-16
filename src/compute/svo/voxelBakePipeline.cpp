#include "compute/svo/voxelBakePipeline.h"

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/svo/mcContracts.h"
#include "core/logger.h"

#include <algorithm>
#include <array>

namespace compute::svo {

    namespace {
        /// Bytes of the DrawIndirectArgs block extract_mc_cells_lod_kernel counts
        /// into. Only InstanceCount is used, but the kernel indexes the struct.
        constexpr uint32_t kCellArgsWords = 4;

        /// Shell marking works in COLUMNS: one bitfield per (x, z) of a chunk,
        /// one bit per y. So a LOD has lodDim^2 columns, and a chunk needs room
        /// for all of them at every LOD at once (see JobSlot::dShellMarks).
        constexpr uint32_t shellColumns(uint32_t lodDim) { return lodDim * lodDim; }

        /// Offset of a LOD's columns within one chunk's slice of the marks
        /// buffer, and the total width of that slice.
        uint32_t shellColumnBase(uint32_t lod) {
            uint32_t base = 0;
            for (uint32_t l = 0; l < lod; ++l) base += shellColumns(SVO_LOD_DIM[l]);
            return base;
        }
        uint32_t shellColumnsAllLods() { return shellColumnBase(SVO_MAX_LODS); }

        /// The widest single-LOD scan, which is what the scan scratch must cover.
        uint32_t shellMaxColumns() {
            uint32_t widest = 0;
            for (uint32_t l = 0; l < SVO_MAX_LODS; ++l) widest = std::max(widest, shellColumns(SVO_LOD_DIM[l]));
            return widest;
        }
    }

    bool VoxelBakePipeline::cubesEnabled() const {
        return m_cache != nullptr && m_cache->shellPoolInstances() > 0;
    }

    bool VoxelBakePipeline::meshEnabled() const {
        return m_cache != nullptr && m_cache->poolVertices() > 0;
    }

    // =======================================================================
    // JOB SLOTS -- THE SCRATCH ONE OUTSTANDING JOB OWNS
    //
    // Split out of initialize() so the queue depth can be changed while the
    // pipeline is up (setMaxJobsInFlight). A slot is ~450 KiB of device memory
    // at the defaults, almost all of it dCellList, so growing the depth is
    // cheap in VRAM and the thing to watch is the ARENA, not this.
    // =======================================================================
    void VoxelBakePipeline::allocateJobSlot(JobSlot& slot) {
        const uint32_t pairs = m_config.maxChunksPerJob * SVO_MAX_LODS;

        CUDA_CHECK(cuEventCreate(&slot.event, CU_EVENT_DISABLE_TIMING));

        // The Marching Cubes scratch, and only when there is a vertex pool.
        // The whole group is allocated or none of it is, which is what lets
        // every launch below test meshEnabled() once instead of testing a
        // pointer each: a half-allocated slot would pass those tests and
        // fault inside the driver.
        if (meshEnabled()) {
            CUDA_CHECK(cuMemAlloc(&slot.dRequests, (size_t)pairs * sizeof(McChunkRequest)));
            CUDA_CHECK(cuMemAlloc(&slot.dCells,    (size_t)pairs * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dVertices, (size_t)pairs * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dCellArgs, (size_t)pairs * kCellArgsWords * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dCellList, (size_t)m_config.maxCellsPerChunk * sizeof(uint64_t)));
            slot.hostCells.resize(pairs);
            slot.hostVertices.resize(pairs);
        }

        if (cubesEnabled()) {
            const size_t marks = (size_t)m_config.maxChunksPerJob * shellColumnsAllLods();
            CUDA_CHECK(cuMemAlloc(&slot.dShellMarks,   marks * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dShellOffsets, marks * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dShellScanTmp,
                                  std::max<size_t>(256, compute::algo::exclusiveScanTempBytes(shellMaxColumns()))));
            CUDA_CHECK(cuMemAlloc(&slot.dShellCounts,  (size_t)pairs * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dShellChunks,  (size_t)m_config.maxChunksPerJob * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dShellOne,     sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dShellJobCount, sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&slot.dShellArgs,    kCellArgsWords * sizeof(uint32_t)));

            // The pack kernel takes the active-chunk count as a DEVICE
            // pointer, because the per-frame graph produced it on the
            // device. Baking knows it is one chunk at a time, so the "1"
            // is written once here rather than memset before every pack.
            const uint32_t one = 1;
            CUDA_CHECK(cuMemcpyHtoD(slot.dShellOne, &one, sizeof(uint32_t)));

            slot.hostShellCounts.resize(pairs);
        }
    }

    void VoxelBakePipeline::freeJobSlot(JobSlot& slot) {
        for (CUdeviceptr* p : { &slot.dRequests, &slot.dCells, &slot.dVertices, &slot.dCellArgs, &slot.dCellList,
                                &slot.dShellMarks, &slot.dShellOffsets, &slot.dShellScanTmp, &slot.dShellCounts,
                                &slot.dShellChunks, &slot.dShellOne, &slot.dShellJobCount, &slot.dShellArgs }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }
        if (slot.event) { cuEventDestroy(slot.event); slot.event = nullptr; }
    }

    void VoxelBakePipeline::resizeJobSlots(uint32_t count) {
        const uint32_t want = std::max(1u, count);

        // Shrinking frees the tail FIRST, while the vector still owns it. The
        // caller has drained, so nothing in the tail is in use; a resize() that
        // dropped the elements would leak every device pointer in them.
        for (size_t i = want; i < m_slots.size(); ++i) freeJobSlot(m_slots[i]);

        const size_t had = m_slots.size();
        m_slots.resize(want);
        for (size_t i = had; i < m_slots.size(); ++i) allocateJobSlot(m_slots[i]);
    }

    // =======================================================================
    // ⚠️ THE ARENA, NOT THE QUEUE, IS WHAT CAPS BAKE THROUGHPUT
    //
    // Every job in flight holds residency pins for every chunk it carries plus
    // the neighbours that chunk's cells read. N jobs of k chunks is up to
    // 11*N*k pinned slots, and an arena smaller than that does not fail -- it
    // REFUSES, the pair goes back in the dirty map, and the tick dispatches
    // less than it selected. Silent, and indistinguishable from a GPU that is
    // simply busy, which is why it is said out loud whenever the depth is set.
    // =======================================================================
    void VoxelBakePipeline::warnIfArenaCannotFeedTheQueue() const {
        if (!m_pager) return;

        // 8 for the mesh, plus 3 backward face neighbours once the cubes stage
        // is on -- see acquireResidency() for why those three.
        const uint32_t perChunk  = cubesEnabled() ? 11u : 8u;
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

        // ⚠️ DRAIN FIRST, ALWAYS -- INCLUDING WHEN GROWING. A slot's scratch is
        // named by launches already queued on m_stream, and the vector's
        // reallocation moves every JobSlot. The pointers inside them survive the
        // move, but `inUse` and the slot indices jobs hold do not survive a
        // shrink, and half of this function's callers are a settings apply where
        // one synchronous stall is invisible. One rule rather than two.
        drain();

        m_config.maxJobsInFlight = want;
        resizeJobSlots(want);

        LOG_INFO("[VoxelBake] Queue depth now {} jobs of up to {} chunks ({} chunk-LOD pairs in flight)",
                 m_config.maxJobsInFlight, m_config.maxChunksPerJob,
                 m_config.maxJobsInFlight * m_config.maxChunksPerJob);
        warnIfArenaCannotFeedTheQueue();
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

        if (!meshEnabled() && !cubesEnabled()) {
            LOG_ERROR("[VoxelBake] The cache has neither pool; there is nothing to bake into.");
            return false;
        }

        // Only when there is somewhere to put the triangles. MeshBuilder's
        // scratch is sized by maxCellsPerChunk and its warm-up compiles three
        // kernels, both of which are pure cost in a Cubes-only session.
        if (meshEnabled() && !m_mesher.initialize(cuda, m_config.maxCellsPerChunk)) {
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

        resizeJobSlots(m_config.maxJobsInFlight);

        if (meshEnabled()) {
            m_cuda->warmupCache({
                "shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                "shaders/render.ptx|extract_mc_cells_lod_kernel",
                "shaders/mc.ptx|mc_shell_count_kernel",
                "shaders/mc.ptx|mc_shell_generate_kernel"
            });
            LOG_INFO("[VoxelBake] Meshes are cached: {} vertices of pool", m_cache->poolVertices());
        }

        if (cubesEnabled()) {
            m_cuda->warmupCache({
                "shaders/render.ptx|mark_shell_voxels_kernel",
                "shaders/render.ptx|count_shell_voxels_kernel",
                "shaders/render.ptx|pack_shell_voxels_kernel"
            });
            LOG_INFO("[VoxelBake] Cubes are cached: {} instances of shell pool",
                     m_cache->shellPoolInstances());
        }

        LOG_INFO("[VoxelBake] Ready: {} chunks/job, {} jobs in flight ({} chunk-LOD pairs), LOD mask 0x{:X}",
                 m_config.maxChunksPerJob, m_config.maxJobsInFlight,
                 m_config.maxChunksPerJob * m_config.maxJobsInFlight, m_config.lodMask);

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

        // Dropped AFTER drain(), which is the one thing here that uses it: the
        // jobs it finishes release their residency pins through the pager. Held
        // until now and released here so that a second destroy(), or anything
        // reaching this object after teardown, cannot follow the pointer.
        m_pager = nullptr;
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

                    // EVERY LOD, because the density under all three changed.
                    // OR rather than assign: a chunk that was already owed its
                    // LOD0 keeps owing it, and one whose coarse pass is in
                    // flight gets that pass re-queued by the supersede check in
                    // finish() rather than by this line.
                    //
                    // A lodMask of zero would otherwise leave a permanent entry
                    // owing nothing: never schedulable, never erased, and
                    // counted in the backlog forever.
                    if (m_config.lodMask != 0) {
                        uint8_t& owed = m_dirty[macroIdx];
                        const bool wasNew = (owed == 0);
                        owed |= static_cast<uint8_t>(m_config.lodMask);

                        if (wasNew && (dx || dy || dz)) ++m_stats.haloChunks;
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
        if (m_config.lodMask == 0) return;

        for (uint32_t cy = 0; cy < m_gridY; ++cy) {
            for (uint32_t cz = 0; cz < m_gridZ; ++cz) {
                for (uint32_t cx = 0; cx < m_gridX; ++cx) {
                    const uint32_t macroIdx = macroIndex((int32_t)cx, (int32_t)cy, (int32_t)cz);
                    ++m_generation[macroIdx];
                    m_dirty[macroIdx] |= static_cast<uint8_t>(m_config.lodMask);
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

        // The eight forward chunks the MESH reads: N and its positive
        // neighbours, diagonals included.
        std::vector<std::array<int32_t, 3>> wanted;
        wanted.reserve(11);
        for (int32_t dz = 0; dz <= 1; ++dz) {
            for (int32_t dy = 0; dy <= 1; ++dy) {
                for (int32_t dx = 0; dx <= 1; ++dx) {
                    wanted.push_back({ (int32_t)chunk.cx + dx, (int32_t)chunk.cy + dy, (int32_t)chunk.cz + dz });
                }
            }
        }

        // ...plus the three BACKWARD face neighbours, which only the CUBES
        // stage reads. mark_shell_voxels_kernel asks whether a solid voxel has
        // an empty face, and at a chunk's lower boundary that question samples
        // gx-1 / gy-1 / gz-1 in the neighbour. A compressed neighbour answers
        // "air", so every boundary voxel looks exposed and the chunk grows a
        // full wall of cubes along the faces it shares with whatever is not
        // resident. That reads exactly like a draw-path bug and is not one.
        //
        // Only the three FACE neighbours: the marking never samples a backward
        // diagonal, so pulling in the other four would cost slots for nothing.
        if (cubesEnabled()) {
            wanted.push_back({ (int32_t)chunk.cx - 1, (int32_t)chunk.cy,     (int32_t)chunk.cz     });
            wanted.push_back({ (int32_t)chunk.cx,     (int32_t)chunk.cy - 1, (int32_t)chunk.cz     });
            wanted.push_back({ (int32_t)chunk.cx,     (int32_t)chunk.cy,     (int32_t)chunk.cz - 1 });
        }

        for (const auto& n : wanted) {
            if (!inGrid(n[0], n[1], n[2])) continue;   // edge of the world reads as air legitimately

            uint32_t page = UINT32_MAX;
            const ResidencyStatus st = m_pager->makeResident(n[0], n[1], n[2], page, m_stream);
            if (st == ResidencyStatus::ArenaFull || st == ResidencyStatus::Invalid) {
                // Give back everything taken so far. A job that cannot be
                // fully resident must leave no trace, or its partial pins
                // hold slots hostage for work that will never run.
                releaseResidency(chunk);
                m_arenaWasFull = true;
                return false;
            }
            m_pager->pin(n[0], n[1], n[2]);
            chunk.pinnedMacros.push_back(macroIndex(n[0], n[1], n[2]));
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

        const size_t entries = (size_t)chunkCount * SVO_MAX_LODS;

        // The whole Marching Cubes measurement, skipped when the cache has no
        // vertex pool to put the result in. Note that this leaves the stage
        // itself in place: the Cubes measure below still has to run, and the
        // event still has to be recorded, or the job never advances.
        if (meshEnabled()) {
            // requests[lod * chunkCount + i]. The estimate kernel takes lodDim as a
            // launch parameter and ignores McChunkRequest::lod, so the list has to be
            // grouped by LOD rather than tagged per entry.
            std::vector<McChunkRequest> requests(entries);
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                for (uint32_t i = 0; i < chunkCount; ++i) {
                    const JobChunk& chunk = job.chunks[i];
                    requests[lod * chunkCount + i] = {
                        static_cast<uint16_t>(chunk.cx), static_cast<uint16_t>(chunk.cy),
                        static_cast<uint16_t>(chunk.cz), static_cast<uint16_t>(lod)
                    };
                }
            }

            CUDA_CHECK(cuMemcpyHtoDAsync(slot.dRequests, requests.data(), entries * sizeof(McChunkRequest), m_stream));
            CUDA_CHECK(cuMemsetD32Async(slot.dCells,    0, entries, m_stream));
            CUDA_CHECK(cuMemsetD32Async(slot.dVertices, 0, entries, m_stream));

            // THE JOB'S LOD, not the config's. Rule 4 makes a job one cascade
            // wide; measuring the other two would cost the estimate launches and
            // the readback for counts nothing downstream is allowed to allocate
            // against -- publish() would leave those LODs alone anyway.
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if ((job.lodMask & (1u << lod)) == 0) continue;

                const uint32_t lodDim = SVO_LOD_DIM[lod];
                const uint32_t block  = (lodDim < 16) ? lodDim : 16;

                m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                    chunkCount, 1, 1,  block, block, 1,  m_stream,
                    slot.dRequests, lod * chunkCount, chunkCount,
                    m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                    m_gridX, m_gridY, m_gridZ, static_cast<int>(lodDim),
                    slot.dCells, slot.dVertices);
            }
        }

        // The Cubes measurement rides along in the same stage and the same
        // readback. It has to be measured while the density is resident, and
        // this is the only point where that is guaranteed for the whole job.
        dispatchShellCount(job);

        if (meshEnabled()) {
            CUDA_CHECK(cuMemcpyDtoHAsync(slot.hostCells.data(),    slot.dCells,    entries * sizeof(uint32_t), m_stream));
            CUDA_CHECK(cuMemcpyDtoHAsync(slot.hostVertices.data(), slot.dVertices, entries * sizeof(uint32_t), m_stream));
        }
        if (cubesEnabled()) {
            CUDA_CHECK(cuMemcpyDtoHAsync(slot.hostShellCounts.data(), slot.dShellCounts,
                                         entries * sizeof(uint32_t), m_stream));
        }
        CUDA_CHECK(cuEventRecord(slot.event, m_stream));

        job.evtStage = slot.event;
        job.stage    = Stage::Estimating;
        return true;
    }

    // =======================================================================
    // THE CUBES MEASURE
    //
    // mark_shell_voxels_kernel is reused exactly as the per-frame graph used
    // it, with one substitution: the active-chunk list is the JOB's chunks
    // rather than whatever find_active_chunks_kernel found near the camera.
    // That is the whole of R2's "stop treating Cubes as a second pipeline" --
    // same predicate, same kernel, different question about which chunks.
    //
    // Reusing the kernel is deliberate and is what makes the switch checkable:
    // if the cached instances differ from the per-frame ones, the difference is
    // in the plumbing around the kernel, not in the kernel.
    // =======================================================================
    void VoxelBakePipeline::dispatchShellCount(BakeJob& job) {
        if (!cubesEnabled()) return;

        JobSlot& slot = m_slots[job.slot];
        const uint32_t chunkCount = static_cast<uint32_t>(job.chunks.size());

        std::vector<uint32_t> macros(chunkCount);
        for (uint32_t i = 0; i < chunkCount; ++i) macros[i] = job.chunks[i].macroIdx;
        CUDA_CHECK(cuMemcpyHtoDAsync(slot.dShellChunks, macros.data(), chunkCount * sizeof(uint32_t), m_stream));
        CUDA_CHECK(cuMemsetD32Async(slot.dShellJobCount, chunkCount, 1, m_stream));

        CUDA_CHECK(cuMemsetD32Async(slot.dShellCounts, 0, (size_t)chunkCount * SVO_MAX_LODS, m_stream));

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((job.lodMask & (1u << lod)) == 0) continue;

            const uint32_t lodDim  = SVO_LOD_DIM[lod];
            const uint32_t columns = shellColumns(lodDim);

            // ONE THREAD PER COLUMN, so the block must be exactly lodDim x
            // lodDim. mark_shell_voxels_kernel does not stride over the columns
            // -- it returns early for lx/lz >= lodDim and walks y in a loop --
            // so a smaller block silently marks only the corner of the chunk it
            // covers. The per-frame graph never hit this because it only ever
            // ran this kernel at LOD2, where lodDim is 8 and the meshing block
            // size of 16 happened to be large enough.
            //
            // 32x32 = 1024 threads at LOD0, which is the hardware maximum and
            // is why this cannot simply be raised further if a finer LOD is
            // ever added: that would need the kernel to learn to stride.
            const uint32_t block = lodDim;

            // Every chunk's marks for this LOD sit at a fixed stride inside the
            // slot's buffer. The kernel indexes chunkSlot * columns from the
            // pointer it is given, so the LOD's base is folded into the pointer.
            const CUdeviceptr marks = slot.dShellMarks
                                    + (size_t)shellColumnBase(lod) * m_config.maxChunksPerJob * sizeof(uint32_t);

            m_cuda->launchKernel("shaders/render.ptx|mark_shell_voxels_kernel",
                chunkCount, 1, 1,  block, block, 1,  m_stream,
                slot.dShellChunks, slot.dShellJobCount,
                m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                m_gridX, m_gridY, m_gridZ, static_cast<int>(lodDim), marks);

            m_cuda->launchKernel("shaders/render.ptx|count_shell_voxels_kernel",
                chunkCount, 1, 1,  256, 1, 1,  m_stream,
                marks, columns, slot.dShellCounts, lod * chunkCount);
        }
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
        // Whichever halves ran. The counts of a representation that has no pool
        // stay zero, and every loop below is already written to skip a zero.
        // A LOD outside the job's mask was never measured. Its slot entries were
        // zeroed before the launches and would therefore read as "no geometry"
        // -- but reading them at all is a dependency on that memset, and the
        // slot is reused by every later job. Skipped explicitly, so a chunk can
        // never be allocated a block from another job's measurement.
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((job.lodMask & (1u << lod)) == 0) continue;

            for (uint32_t i = 0; i < chunkCount; ++i) {
                const size_t at = (size_t)lod * chunkCount + i;
                if (meshEnabled()) {
                    job.chunks[i].cells[lod]    = std::min(slot.hostCells[at], m_config.maxCellsPerChunk);
                    job.chunks[i].vertices[lod] = slot.hostVertices[at];
                }
                if (cubesEnabled()) job.chunks[i].shellInstances[lod] = slot.hostShellCounts[at];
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

        // The Cubes blocks, out of the other pool. Separately, and tolerating a
        // separate failure: a chunk that gets its mesh but not its shell is
        // still worth publishing, and the draw side already copes with a
        // representation that is missing a LOD.
        if (cubesEnabled()) {
            for (JobChunk& chunk : job.chunks) {
                for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                    if (chunk.shellInstances[lod] == 0) continue;

                    chunk.shellBlock[lod] = m_cache->acquireShell(chunk.shellInstances[lod]);
                    if (!chunk.shellBlock[lod].valid()) ++m_stats.allocFailures;
                }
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

        // --- Pack the cubes, same granularity, same stream --------------------
        // After the meshing rather than interleaved with it, only because the
        // marks were produced in the measure stage and nothing here invalidates
        // them. Same stream, so the density stays pinned for both.
        if (cubesEnabled()) {
            for (uint32_t i = 0; i < chunkCount; ++i) {
                for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                    if (job.chunks[i].shellInstances[lod] == 0) continue;
                    if (!job.chunks[i].shellBlock[lod].valid()) continue;
                    dispatchShellPack(job, i, lod);
                }
            }
        }

        CUDA_CHECK(cuEventRecord(slot.event, m_stream));
        job.evtStage = slot.event;
        job.stage    = Stage::Meshing;
    }

    // =======================================================================
    // THE CUBES PACK
    //
    // One (chunk, LOD) at a time, into its own block, so the scan's offsets are
    // CHUNK-LOCAL: pack writes at columnOffsets[column], and the block's own
    // base is added by the draw side through the shader's chunkId. Scanning the
    // whole job in one go would produce job-relative offsets and land every
    // chunk's cubes in the first chunk's block -- the same trap the meshing loop
    // documents for the vertex scan.
    // =======================================================================
    void VoxelBakePipeline::dispatchShellPack(BakeJob& job, uint32_t chunkIndex, uint32_t lod) {
        JobSlot& slot = m_slots[job.slot];
        JobChunk& chunk = job.chunks[chunkIndex];

        const uint32_t lodDim  = SVO_LOD_DIM[lod];
        const uint32_t columns = shellColumns(lodDim);

        const size_t at = (size_t)shellColumnBase(lod) * m_config.maxChunksPerJob
                        + (size_t)chunkIndex * columns;
        const CUdeviceptr marks   = slot.dShellMarks   + at * sizeof(uint32_t);
        const CUdeviceptr offsets = slot.dShellOffsets + at * sizeof(uint32_t);

        compute::algo::exclusiveScanPopc(m_cuda, m_stream, marks, offsets, columns, slot.dShellScanTmp);

        // The pack atomicMaxes a running total into this; the host already knows
        // the count from the measure stage, so it is written and never read.
        CUDA_CHECK(cuMemsetD32Async(slot.dShellArgs, 0, kCellArgsWords, m_stream));

        m_cuda->launchKernel("shaders/render.ptx|pack_shell_voxels_kernel",
            (columns + 255) / 256, 1, 1,  256, 1, 1,  m_stream,
            slot.dShellChunks + (size_t)chunkIndex * sizeof(uint32_t), slot.dShellOne,
            m_gridX, m_gridY, m_gridZ, static_cast<int>(lodDim),
            marks, offsets,
            slot.dShellArgs,
            m_cache->shellBlockAddress(chunk.shellBlock[lod]),
            chunk.shellBlock[lod].capacity);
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
                for (auto& block : chunk.block)      m_cache->discard(block);
                for (auto& block : chunk.shellBlock) m_cache->discardShell(block);
                ++m_stats.chunksSuperseded;

                // EVERY LOD, not just this job's. The generation moved because
                // the density changed, which invalidates the coarse cascades
                // this job was not carrying just as thoroughly as the one it
                // was. expandHalo() has already re-owed them; this covers the
                // case where the chunk's other LODs were mid-flight in a
                // different job that will make the same decision.
                m_dirty[chunk.macroIdx] |= static_cast<uint8_t>(m_config.lodMask);
                continue;
            }

            render::PendingChunkMesh pending;
            pending.macroIdx   = chunk.macroIdx;
            pending.cx         = chunk.cx;
            pending.cy         = chunk.cy;
            pending.cz         = chunk.cz;
            pending.generation = chunk.generation;
            pending.lodMask    = job.lodMask;   // ...and ONLY these LODs are replaced
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                pending.lod[lod]   = chunk.block[lod];
                pending.shell[lod] = chunk.shellBlock[lod];
            }

            m_cache->publish(pending, frameFenceValue);
            ++m_stats.chunksBaked;

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (job.lodMask & (1u << lod)) ++m_stats.bakedAtLod[lod];
            }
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
                    for (auto& block : chunk.block)      m_cache->discard(block);
                    // The shell blocks too. They were missing here, which meant
                    // a dropped job leaked its Cubes allocations for the life of
                    // the session -- invisible while the shell pool was 32 MiB
                    // of slack, and not invisible now that it can be the only
                    // pool there is.
                    for (auto& block : chunk.shellBlock) m_cache->discardShell(block);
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
        //
        // COARSEST LOD FIRST, THEN NEAREST. Everything this tick can dispatch is
        // chosen up front, once, so the selection cost is one pass over the
        // backlog rather than one per job. See selectScheduleOrder().
        selectScheduleOrder(m_config.maxJobsInFlight * m_config.maxChunksPerJob);
        size_t nextInOrder = 0;

        while (m_jobs.size() < m_config.maxJobsInFlight && nextInOrder < m_scheduleOrder.size()) {
            uint32_t slotIndex = UINT32_MAX;
            for (uint32_t s = 0; s < m_slots.size(); ++s) {
                if (!m_slots[s].inUse) { slotIndex = s; break; }
            }
            if (slotIndex == UINT32_MAX) break;

            BakeJob job;
            job.id   = m_nextJobId++;
            job.slot = slotIndex;

            // ONE CASCADE PER JOB. The job's LOD is the first entry's, and the
            // fill loop below stops at the first entry of a different one --
            // which, because the selection is sorted by LOD, means a job never
            // straddles a cascade boundary. Mixing them would be legal but would
            // put a LOD0 chunk's 19k-vertex allocation in the same job as the
            // coarse pass it is supposed to come after.
            job.lodMask = static_cast<uint8_t>(1u << m_scheduleOrder[nextInOrder].lod);

            // Rule 2 again: the generation is captured HERE, so anything that
            // dirties the chunk after this point supersedes the job.
            while (nextInOrder < m_scheduleOrder.size() && job.chunks.size() < m_config.maxChunksPerJob) {
                const ScheduleEntry entry = m_scheduleOrder[nextInOrder];
                if ((job.lodMask & (1u << entry.lod)) == 0) break;   // next cascade; next job
                ++nextInOrder;

                // The selection was taken before this loop, so an entry can have
                // stopped being owed in between -- by a job that finished, or by
                // invalidateAll(). Taking the bit out is the membership test as
                // well as the removal.
                const auto owed = m_dirty.find(entry.macroIdx);
                if (owed == m_dirty.end()) continue;
                if ((owed->second & (1u << entry.lod)) == 0) continue;

                owed->second &= static_cast<uint8_t>(~(1u << entry.lod));
                if (owed->second == 0) m_dirty.erase(owed);

                JobChunk chunk;
                chunk.macroIdx   = entry.macroIdx;
                chunk.cx         = entry.macroIdx % m_gridX;
                chunk.cz         = (entry.macroIdx / m_gridX) % m_gridZ;
                chunk.cy         = entry.macroIdx / (m_gridX * m_gridZ);
                chunk.generation = m_generation[entry.macroIdx];

                // Density first, and it may refuse. Put the LOD back and stop
                // building THIS job rather than dropping it: the arena needs its
                // encodes drained, which happens below, and the pair is still
                // owed a bake.
                if (!acquireResidency(chunk)) {
                    requeue(entry.macroIdx, entry.lod);
                    break;
                }
                job.chunks.push_back(std::move(chunk));
            }

            if (job.chunks.empty()) break;

            m_slots[slotIndex].inUse = true;
            if (!dispatchEstimate(job)) {
                m_slots[slotIndex].inUse = false;
                for (JobChunk& chunk : job.chunks) {
                    // Exactly the bit this job took, and no more: the chunk's
                    // other cascades are either already baked or owed by a
                    // separate entry, and re-owing all three here would undo a
                    // completed coarse pass on a dispatch hiccup.
                    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                        if (job.lodMask & (1u << lod)) requeue(chunk.macroIdx, lod);
                    }
                    releaseResidency(chunk);
                }
                break;
            }
            m_jobs.push_back(std::move(job));
        }

        // ⚠️ THE PAGER'S TICK USED TO BE HERE AND IS NOW SimulationEngine's.
        //
        // It looked like it belonged here -- encodes started by the tick are
        // what free the slots the next tick's jobs ask for -- and it was wrong
        // for a reason that only appears once the pager owns the world's
        // density rather than a bake's scratch: this function is behind
        // VoxelRenderManager::updateGeometryCache()'s `if (!m_cacheEnabled)
        // return`. Turn the geometry cache off and the pager stops ticking:
        // no encodes ever fire, so a user's edits sit dirty in the arena
        // forever, and the arena's clock stops, so every slot has identical
        // heat and the eviction ranking degenerates. A diagnostic toggle would
        // have been silently deciding whether sculpted density is saved.
        //
        // What DOES belong here is the pressure signal, because this is where
        // an acquire gets refused. It is read and cleared by the tick's owner.
        m_stats.dirtyChunks  = static_cast<uint32_t>(m_dirty.size());
        m_stats.jobsInFlight = static_cast<uint32_t>(m_jobs.size());
    }

    // =======================================================================
    // RULE 4: THE COARSEST CASCADE FIRST, THEN THE NEAREST CHUNK IN IT
    //
    // ── WHY NEAREST-FIRST ALONE PRODUCES A WORLD FULL OF HOLES ──────────────
    //
    // Nearest-first was the right fix for the problem it was written for: in
    // hash order the chunk under the camera was no likelier to be baked than
    // one a kilometre behind it. But it left the unit of work as A CHUNK,
    // meaning all three cascades of it, and that has a cost the ordering cannot
    // reach:
    //
    //   * LOD0 is 64x the cells of LOD2 and, measured, ~7,700 vertices against
    //     a couple of hundred. A 320 MiB mesh pool holds a few hundred chunks
    //     at LOD0 and tens of thousands at LOD2.
    //   * So nearest-first spends the ENTIRE pool on the chunks closest to the
    //     camera, at full detail, and every chunk past that radius has no
    //     geometry at all. Not coarse geometry -- none. It is a hole.
    //   * A hole draws nothing, so it puts no pixel on screen, so it never
    //     appears in the PageID readback, so the arena ranks its density as the
    //     coldest thing it holds and takes its slot first. The chunk that
    //     needed baking most is the one the system is most confident nobody
    //     wants. That is the catch-22, and it is stable: nothing in the loop
    //     ever pushes it towards resolving.
    //
    // Baking coarse-first breaks it at the only point where a cheap change has
    // leverage. A complete LOD2 shell over the whole world costs roughly what a
    // few hundred LOD0 chunks cost, so it FITS -- and the moment it is drawn,
    // every chunk in it starts reporting itself visible, the heatmap becomes
    // meaningful, and the finer passes that follow are aimed by measurement
    // rather than by guesswork.
    //
    // Distance is still the secondary key and still matters: within the coarse
    // pass the near shell seals first, and within LOD0 the ordering is exactly
    // what it was.
    //
    // ── THE SELECTION IS STILL O(n log k) ───────────────────────────────────
    //
    // m_dirty holds tens of thousands of entries and the tick can dispatch at
    // most maxJobsInFlight * maxChunksPerJob of them -- 64 at the defaults.
    // Sorting the whole backlog to take 64 would be O(n log n) per frame for an
    // answer that is thrown away; a bounded max-heap is O(n log k), and the pass
    // over the map is a squared distance per entry.
    //
    // ⚠️ ONLY THE COARSEST LOD EACH CHUNK STILL OWES IS A CANDIDATE. Offering
    // all of a chunk's owed cascades would let one chunk fill the whole
    // selection with its own pyramid, which is nearest-first again wearing rule
    // 4's clothes.
    //
    // ══ ...AND WHY COARSE-FIRST ALONE STARVES THE CHUNK YOU ARE STANDING ON ══
    //
    // Strict coarse-first was the right fix for the catch-22 above and it has a
    // failure mode of its own, which is what a real scene showed: the backlog
    // is not a fixed set that drains. A world streaming in keeps ADDING chunks
    // that owe LOD2, tens of thousands of them, all of which outrank the LOD0
    // upgrade of the chunk under the camera. Priority being strict, the near
    // field then stays coarse for as long as new territory keeps arriving --
    // which, for a camera that is moving at all, is always. §0.7.1 of the
    // handoff predicted exactly this and named a per-tick QUOTA as the
    // refinement.
    //
    // THE QUOTA IS NOT WHAT WENT IN, and the reason is worth keeping. A quota
    // ("reserve k of the 64 slots for the finest owed cascade") is a rate, so
    // what it guarantees is that fine work happens at SOME rate -- it cannot
    // say WHICH fine work, so with 48,000 distant pairs owed it spends its
    // reserved slots on whichever of them the distance key happens to surface,
    // and the chunk in front of the camera is one candidate among thousands.
    // What the failure actually calls for is a statement about PLACE, not rate:
    // inside the radius the distance bands will draw at LOD0 or LOD1, being
    // near beats being coarse. That is one term in the comparator, it needs no
    // tuning against the backlog's size, and it degenerates to the old order
    // exactly when there is no near field (no camera, or radius 0).
    //
    // Coarse-first still governs INSIDE the near field, which is what keeps the
    // catch-22 shut where it matters: a near chunk still gets its cheap LOD2
    // block before its LOD0 one, so it draws something within a tick or two of
    // becoming near and starts reporting itself visible.
    // =======================================================================
    void VoxelBakePipeline::selectScheduleOrder(uint32_t count) {
        m_scheduleOrder.clear();
        m_stats.dirtyLodPairs = 0;
        m_stats.nearFieldChunks = 0;
        m_stats.schedulingLod = SVO_MAX_LODS;
        if (m_dirty.empty()) return;

        const SvoWorldConfig config = m_svo->getWorldConfig();
        const float sizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
        const float sizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
        const float sizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

        // Squared once, out here, and only meaningful with a viewer: without one
        // every entry's distance is zero, and a near-field test against that
        // would put the ENTIRE backlog in the near tier -- which is the same
        // order as no tier at all, but only by accident. m_hasViewer gates it
        // explicitly so it stays true on purpose.
        const bool  tiered      = m_hasViewer && m_config.nearFieldRadius > 0.0f;
        const float nearRadiusSq = m_config.nearFieldRadius * m_config.nearFieldRadius;

        // NEAR BEATS COARSE, COARSE BEATS FINE, NEAR BEATS FAR. This answers
        // "does a come before b", so std::push_heap keeps the WORST of the
        // current best `count` at the root -- which is what lets a new candidate
        // be rejected by a single comparison in the overwhelmingly common case.
        //
        // Squared distance throughout: the ordering is identical and a sqrt per
        // entry over a backlog this size is the one piece of arithmetic here
        // that would show up in a profile.
        const auto better = [](const ScheduleEntry& a, const ScheduleEntry& b) {
            if (a.inNearField != b.inNearField) return a.inNearField;  // the near field, whatever its cascade
            if (a.lod != b.lod) return a.lod > b.lod;                   // then the coarser cascade
            return a.distSq < b.distSq;                                 // then the nearer chunk
        };

        std::vector<ScheduleEntry> best;
        best.reserve(count + 1);

        for (const auto& [macroIdx, owedMask] : m_dirty) {
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (owedMask & (1u << lod)) ++m_stats.dirtyLodPairs;
            }

            const uint32_t lod = coarsestOwed(owedMask);
            if (lod >= SVO_MAX_LODS) continue;   // an entry owing nothing; erased on sight elsewhere

            ScheduleEntry entry;
            entry.macroIdx = macroIdx;
            entry.lod      = lod;

            // No viewer means no basis for a distance order, and inventing one
            // against the world origin would be worse than none: a world centred
            // anywhere else would drain from a corner. The LOD half of the key
            // still applies -- it needs no camera -- and the distance half
            // degenerates to a constant, which leaves the map's own order.
            if (m_hasViewer) {
                const uint32_t cy  = macroIdx / (m_gridX * m_gridZ);
                const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
                const uint32_t cz  = rem / m_gridX;
                const uint32_t cx  = rem % m_gridX;

                const float dx = config.worldMin.x + (cx + 0.5f) * sizeX - m_viewerX;
                const float dy = config.worldMin.y + (cy + 0.5f) * sizeY - m_viewerY;
                const float dz = config.worldMin.z + (cz + 0.5f) * sizeZ - m_viewerZ;
                entry.distSq = dx * dx + dy * dy + dz * dz;
                entry.inNearField = tiered && entry.distSq <= nearRadiusSq;
                if (entry.inNearField) ++m_stats.nearFieldChunks;
            }

            if (count == 0) continue;   // still counting pairs, but selecting nothing

            if (best.size() < count) {
                best.push_back(entry);
                std::push_heap(best.begin(), best.end(), better);
            } else if (better(entry, best.front())) {
                std::pop_heap(best.begin(), best.end(), better);
                best.back() = entry;
                std::push_heap(best.begin(), best.end(), better);
            }
        }

        // Best FIRST, so a tick that cannot dispatch everything it selected --
        // the arena refuses, a slot is busy -- still spends what it has on the
        // coarsest and closest work rather than on an arbitrary 64 of it.
        std::sort_heap(best.begin(), best.end(), better);

        if (!best.empty()) m_stats.schedulingLod = best.front().lod;
        m_scheduleOrder.swap(best);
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
