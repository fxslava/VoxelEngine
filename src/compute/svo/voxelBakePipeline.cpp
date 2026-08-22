#include "compute/svo/voxelBakePipeline.h"

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/svo/mcContracts.h"
#include "core/logger.h"

#include <algorithm>
#include <array>
#include <chrono>

namespace compute::svo {

    namespace {
        /// Bytes of the DrawIndirectArgs block extract_mc_cells_lod_kernel counts
        /// into. Only InstanceCount is used, but the kernel indexes the struct.
        constexpr uint32_t kCellArgsWords = 4;

        /// Shell marking works in COLUMNS: one bitfield per (x, z) of a chunk,
        /// one bit per y. So a LOD has lodDim^2 columns, and a chunk needs room
        /// for all of them at every LOD at once (see JobSlot::dShellMarks).
        constexpr uint32_t shellColumns(uint32_t lodDim) { return lodDim * lodDim; }

        // ══ THE MARK BUFFER IS SIZED FOR A UNIFORM PAGE AT EVERY CASCADE ═════
        //
        // It used to be laid out from SVO_LOD_DIM, so cascade 1 got 16^2
        // columns and cascade 2 got 8^2. Under the migration a coarse page is
        // 32^3 whatever the cascade, so those regions are four and sixteen times
        // too narrow -- and the failure is not a refusal. mark_shell_voxels_kernel
        // is one thread per column with an early return past lodDim, so a launch
        // sized for the page would write 1,024 columns into a 256-column region
        // and run into the NEXT cascade's marks; a launch sized for the region
        // would mark one corner of the page and leave the rest of the group with
        // no cubes at all.
        //
        // So every cascade gets a full 32^2. The cost is the honest one and it
        // is small: 3 x 1024 columns instead of 1344, i.e. 12 KiB per chunk of a
        // job against 5.25 KiB -- 384 KiB per job slot at the default 32 chunks,
        // and the slot is already ~450 KiB of dCellList.
        constexpr uint32_t kShellColumnsPerLod = shellColumns(SVO_PAGE_DIM);

        /// Offset of a LOD's columns within one chunk's slice of the marks
        /// buffer, and the total width of that slice.
        constexpr uint32_t shellColumnBase(uint32_t lod) { return lod * kShellColumnsPerLod; }
        constexpr uint32_t shellColumnsAllLods() { return SVO_MAX_LODS * kShellColumnsPerLod; }

        /// The widest single-LOD scan, which is what the scan scratch must cover.
        constexpr uint32_t shellMaxColumns() { return kShellColumnsPerLod; }
    }

    // The Cubes representation has no equivalent in the single-tick store: that
    // buffer pair is 60-byte vertices only, and Cubes is retired.
    bool VoxelBakePipeline::cubesEnabled() const {
        return m_ping == nullptr && m_cache != nullptr && m_cache->shellPoolInstances() > 0;
    }

    bool VoxelBakePipeline::meshEnabled() const {
        if (m_ping) return m_ping->isReady();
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
    //
    // ⚠️ 11*N*k IS NOW A WORST CASE RATHER THAN THE TYPICAL ONE, and it is kept
    // as the warning's basis anyway. Since the residency set became per JOB
    // rather than per chunk, a job of neighbouring chunks pins the UNION of
    // their neighbourhoods -- measured around a fifth of 11*k on a cascade
    // sweep. But the union only collapses when the chunks really are
    // neighbours, and the case where they are not is exactly the case this
    // warning exists for: a sparse backlog scattered across the world pins the
    // full 11 per chunk. A warning tuned to the lucky case would go quiet
    // precisely when the arena was about to start refusing.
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

        m_cache      = cache;
        m_ping       = nullptr;
        m_resolution = &cache->resolution();
        return bringUp(cuda, svo, config);
    }

    bool VoxelBakePipeline::initialize(CudaManager* cuda, SvoManager* svo, render::PingPongMeshCache* cache,
                                       render::MeshResolution* resolution, const VoxelBakeConfig& config) {
        if (!cuda || !svo || !cache || !resolution) return false;

        m_cache      = nullptr;
        m_ping       = cache;
        m_resolution = resolution;
        return bringUp(cuda, svo, config);
    }

    bool VoxelBakePipeline::bringUp(CudaManager* cuda, SvoManager* svo,
                                    const VoxelBakeConfig& config) {
        m_cuda   = cuda;
        m_svo    = svo;
        m_config = config;

        m_gridX = svo->getGridX();
        m_gridY = svo->getGridY();
        m_gridZ = svo->getGridZ();

        // One entry per chunk, for the per-job residency set's membership test.
        // Sized here because the grid is known here and never changes without a
        // re-initialize; see the member's comment for why it is a stamp.
        m_residencyStamp.assign((size_t)m_gridX * m_gridY * m_gridZ, 0ull);
        m_residencyEpoch = 1;
        m_residencyScratch.reserve(11);

        // ⚠️ THE STAMP ARRAY IS SHARED BETWEEN THE CHUNK AND GROUP SPACES AND
        // THAT IS SAFE FOR ONE REASON: a job is a single cascade (rule 4), and
        // the epoch is bumped per JOB. So the indices in flight against the
        // array at any moment are all from one space, and a coarse grid is
        // strictly smaller than the chunk grid, so a group index is always in
        // bounds. Two cascades sharing one epoch would alias -- group 5 of LOD2
        // and chunk 5 -- which is why the epoch bump must stay per job and not
        // per tick.

        refreshSampling();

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
            LOG_INFO("[VoxelBake] Meshes are cached: {} vertices of pool",
                     m_ping ? m_ping->capacityVertices() : m_cache->poolVertices());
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

        // BOTH masks, because they routinely differ and the difference is the
        // thing worth seeing: `wanted` is what the caller asked for and `live`
        // is what has a page table behind it. A live mask of 0x7 under a wanted
        // mask of 0x7FF is the normal state for a world whose deep cascades
        // have not been brought up, and is not an error -- but it is also the
        // answer to "why is the far field not meshing".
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
        // The FINE cascade's mask, and any coarse cascade still running per
        // chunk. Split from the group-owed mask below because the two are owed
        // by different things: a per-chunk cascade is owed by this chunk, a
        // group cascade is owed by the group's anchor.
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
                    if (chunkMask != 0) {
                        uint16_t& owed = m_dirty[macroIdx];
                        const bool wasNew = (owed == 0);
                        owed |= chunkMask;

                        if (wasNew && (dx || dy || dz)) ++m_stats.haloChunks;
                    }

                    // Rule 3: it goes on drawing what it has until the bake lands.
                    m_resolution->markStale(macroIdx);
                }
            }
        }

        // ══ THE SAME HALO, ONE LEVEL UP ═════════════════════════════════════
        //
        // At a group cascade the unit is a group, so rule 1 has to be restated
        // in group space rather than applied to chunks and then projected. Both
        // readings look plausible and only one is right:
        //
        //   WRONG  map each of the eight halo CHUNKS to its group. That is the
        //          set of groups the edit touches, which is not the same thing:
        //          a group whose mesh reads across into the edited group is not
        //          itself touched, so it is missed, and the far field keeps a
        //          one-voxel band of stale surface along every group seam. The
        //          band is 4 m wide at LOD2, which is a visible ridge.
        //
        //   RIGHT  take the edited chunk's group and go one step negative IN
        //          GROUPS, because a coarse cell owned by group G samples
        //          forwards into G+X, G+Y and G+Z exactly as a fine cell does
        //          into its chunk neighbours.
        //
        // The anchor chunk is what carries the bit, which is what keeps the
        // whole backlog in one index space -- see setCoarsePager().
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

                        // The anchor's generation has to move too. It is what
                        // finish() compares against to decide whether the coarse
                        // geometry a job is holding still describes this world,
                        // and the anchor is usually NOT one of the eight chunks
                        // the loop above bumped.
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

    // ⚠️ "READABLE", NOT "RESIDENT", AND THE TWO DIFFER AT EVERY CASCADE
    // BUT ZERO. A fine chunk is readable when its page table entry is a pool
    // index. A coarse GROUP is readable when ITS cascade's entry is -- and the
    // unit's coarse index is not its macro index, which is the confusion
    // coarsePageSpace.h exists to prevent. Asking the wrong table would report
    // every coarse bake as a plug.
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

        // ⚠️ THE PLUG CHAINS FIRST, BECAUSE samplingFor() HANDS THEM OUT. The
        // chains are what a mesher walks when a chunk's own density is missing
        // (rule 4), and they hold device pointers into the coarse pools -- so
        // they have to be re-uploaded before any sampling that quotes them is
        // taken, and on THIS stream, which is the one the mesh launches use.
        if (m_svo) m_svo->refreshParentChains(m_stream);

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_sampling[lod] = m_svo ? m_svo->samplingFor(lod) : SvoManager::LodSampling{};

            // ⚠️ THE POOL AND THE STRIDE, NOT THE PERMISSION. See bakeableAt():
            // a cascade nothing brought up answers with a zeroed sampling, and
            // scheduling it launches the mesher at address 0 with stride 0.
            // That is an illegal address, and CUDA context errors are sticky --
            // one such launch turns every later call in the process into
            // error 700, from code nowhere near here.
            if ((m_config.lodMask & (1u << lod)) == 0) continue;
            if (m_sampling[lod].pool == 0 || m_sampling[lod].dim == 0) continue;

            m_liveLodMask |= (1u << lod);
        }
    }

    void VoxelBakePipeline::resolveUnit(JobChunk& chunk, uint32_t lod) const {
        if (!coarseAt(lod)) {
            // The unit IS the chunk. Spelled rather than left uninitialised so
            // every downstream site can read the unit fields unconditionally.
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

        // Cascade 0's unit IS the chunk, so the index needs no translation --
        // and the fine cascade is not the scout's main business anyway: those
        // requests go to the streamer, which makes them RESIDENT, and residency
        // is what announces them to this. Accepted here regardless, so a caller
        // that has one does not have to know which of the two paths it is on.
        if (!coarseAt(lod)) {
            // ⚠️ AGAINST THE GRID, NOT AGAINST m_generation.size(). That map
            // holds only the chunks something has already touched -- it is empty
            // on the first tick -- so bounding by it would refuse every request
            // until an unrelated edit happened to populate it.
            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (unitIndex >= cells) return false;

            m_dirty[unitIndex] |= static_cast<uint16_t>(1u << lod);
            m_stats.dirtyChunks = static_cast<uint32_t>(m_dirty.size());
            return true;
        }

        // ⚠️ THE GROUP IS NAMED BY ITS ANCHOR CHUNK, throughout this class. See
        // the block over setCoarsePager(): m_dirty, m_generation and the mesh
        // cache's records stay keyed by MACRO INDEX and a coarse cascade's bit
        // is only ever set on the group's minimum-corner chunk. Writing the
        // GROUP index into m_dirty instead would mark some unrelated chunk
        // dirty and leave the group itself never baked -- with both halves
        // looking normal.
        const GroupAnchor anchor = coarseGroupAnchor(unitIndex, lod, m_gridX, m_gridY, m_gridZ);
        if (!anchor.valid) return false;

        // No bound test on the anchor: coarseGroupAnchor() only returns valid
        // for a group index inside the cascade's table, and ceil division puts
        // every such group's minimum corner inside the chunk grid by
        // construction (coarsePageSpace.h). A test here would be a second,
        // weaker statement of that.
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

        // The group cascades are walked over GROUPS, not over chunks filtered to
        // anchors. Same set either way, and this one is 8x and 64x cheaper --
        // which for the editor's 327,680-chunk grid is the difference between
        // three full sweeps and one plus a rounding error.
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
    void VoxelBakePipeline::gatherResidencyNeighbourhood(
            const JobChunk& chunk, std::vector<std::array<int32_t, 3>>& out) const {
        out.clear();

        // ⚠️ THE UNIT'S COORDINATES, NOT THE CHUNK'S. The residency question is
        // "which pages does this mesh read", and at a coarse cascade a mesh
        // reads coarse PAGES: group G's cells sample gx..gx+1 in the cascade's
        // own voxel space, so they read into G's positive GROUP neighbours.
        // Walking chunk neighbours here would pin the eight chunks around the
        // anchor -- seven of which are inside G itself and none of which is the
        // page being read -- so the group's far faces would sample a COMPRESSED
        // coarse page as air and the surface would close off along every group
        // seam. That is the §0.7.3 seam, 64 m wide.
        for (int32_t dz = 0; dz <= 1; ++dz) {
            for (int32_t dy = 0; dy <= 1; ++dy) {
                for (int32_t dx = 0; dx <= 1; ++dx) {
                    out.push_back({ (int32_t)chunk.ux + dx, (int32_t)chunk.uy + dy, (int32_t)chunk.uz + dz });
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
            out.push_back({ (int32_t)chunk.ux - 1, (int32_t)chunk.uy,     (int32_t)chunk.uz     });
            out.push_back({ (int32_t)chunk.ux,     (int32_t)chunk.uy - 1, (int32_t)chunk.uz     });
            out.push_back({ (int32_t)chunk.ux,     (int32_t)chunk.uy,     (int32_t)chunk.uz - 1 });
        }
    }

    bool VoxelBakePipeline::acquireResidency(BakeJob& job, const JobChunk& chunk) {
        // A job is one cascade wide (rule 4), so its mask has exactly one bit
        // and that bit decides which index space and which pager this walk is
        // in. Derived rather than passed, so it cannot disagree with the mask
        // the dispatch stages read.
        const uint32_t lod    = coarsestOwed(job.lodMask);
        const bool     coarse = lod < SVO_MAX_LODS && coarseAt(lod);

        // The world is resident and nothing pages: the historical behaviour.
        // A coarse cascade always pages -- there is no "resident" state for a
        // group, its page is an evaluation nobody has run yet -- so the fine
        // pager being absent does not exempt it.
        if (!m_pager && !coarse) return true;

        gatherResidencyNeighbourhood(chunk, m_residencyScratch);

        // Where this chunk's contribution to the job's set begins, so a refusal
        // can be rolled back to exactly here. Earlier chunks keep their pins:
        // they are still going to be measured and meshed.
        const size_t mark = job.pinnedMacros.size();

        for (const auto& n : m_residencyScratch) {
            // Edge of the world reads as air legitimately. Bounded by the
            // CASCADE's grid, which for a coarse one is the group grid -- and
            // ceil division means its maximum corner may cover chunks that do
            // not exist, whose voxels evaluate to air, which is correct.
            if (!inUnitGrid(lod, n[0], n[1], n[2])) continue;

            const uint32_t macroIdx = unitIndex(lod, n[0], n[1], n[2]);
            ++m_stats.residencyRequests;

            // ── THE DEDUPLICATION, AND WHY IT IS A STAMP AND NOT A SET ──────
            //
            // A hash set per job would allocate on every job built and pay a
            // hash for every one of the ~350 requests. The macro index is
            // already a dense integer over the grid, so a stamp array indexed
            // by it answers the same question with one load and one compare,
            // out of one allocation made at initialize(). The epoch is bumped
            // per job rather than the array being cleared, because clearing
            // 327,680 entries per job would cost more than the duplicates did.
            if (m_residencyStamp[macroIdx] == m_residencyEpoch) continue;
            m_residencyStamp[macroIdx] = m_residencyEpoch;

            // ── EVERY ONE OF THESE IS A BOUNDARY SAMPLE, THE JOB'S OWN CHUNK
            //    INCLUDED, AND THAT IS NOT A ROUNDING-OFF ────────────────────
            //
            // Nothing this pipeline faults in should enter this pipeline's own
            // queue. The neighbours are read across and were never asked for;
            // the job's own chunk is being meshed RIGHT NOW, so announcing it
            // would put it back on the dirty list it was just taken off -- and
            // because an announcement expands into an eight-neighbour halo at
            // every cascade, that is the queue re-seeding itself out of its own
            // progress. What genuinely wants a chunk baked is an edit, the
            // streamer's desired set, or a PageID request, and all three reach
            // the queue by paths that do not run through here.
            //
            // A neighbour that is wanted on its own account later still gets
            // its announcement -- see DensityPager::m_slotOwesAnnounce.
            uint32_t page = UINT32_MAX;
            bool refused = false;

            if (coarse) {
                // ── THE COARSE PATH, AND IT ASKS NO ANNOUNCEMENT QUESTION ────
                //
                // ResidencyPurpose exists because a fine fault-in could put a
                // chunk on the "gained density" queue and set off the ghost-
                // neighbour cascade (§0.10.1). There is no such queue for
                // groups: coarse bakes are scheduled out of m_dirty by the
                // anchor that owes them, and setCoarsePageIndex() announces
                // nothing at all. So the whole distinction is absent here
                // rather than defaulted -- which is the honest shape, since a
                // group faulted in as a neighbour and wanted later is simply
                // AlreadyResident and already has its bit owed if anyone owes it.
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
                // Give back everything THIS CHUNK took. A chunk that cannot be
                // fully resident must leave no trace, or its partial pins hold
                // slots hostage for work that will never run -- and its stamps
                // must go too, or a chunk added to this job afterwards would
                // read a page as pinned that nothing pinned.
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
        // ⚠️ THE LOD DECIDES WHICH INDEX SPACE THE STORED NUMBERS ARE IN, and
        // getting it wrong is silent in both directions: a group index decoded
        // over the chunk grid names some unrelated chunk and unpins it (freeing
        // a slot a live job is reading), while leaving the real pin held forever
        // (a coarse slot the arena can never reuse). Neither fails an assert.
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
            // ⚠️ THE UNIT'S COORDINATES. The kernel computes gx = c* * lodDim,
            // which at a coarse cascade must be group * 32 -- see JobChunk::ux
            // for what passing the anchor chunk instead would place where.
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

            // THE JOB'S LOD, not the config's. Rule 4 makes a job one cascade
            // wide; measuring the other two would cost the estimate launches and
            // the readback for counts nothing downstream is allowed to allocate
            // against -- publish() would leave those LODs alone anyway.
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
                    // ⚠️ RULE 4's CHAIN, AND THE ESTIMATE HAS TO SEE IT FIRST.
                    // This pass sizes the vertex range the extraction and the
                    // generation will then fill. If it did not know about the
                    // plug it would size a chunk whose density is missing at
                    // zero, no block would be reserved, and the generation would
                    // have nowhere to put the geometry it now produces.
                    s.parents, s.parentCount);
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

        // The unit's index: mark_shell_voxels_kernel decodes this against the
        // grid dimensions it is handed, which for a coarse cascade are the
        // GROUP grid's.
        std::vector<uint32_t> macros(chunkCount);
        for (uint32_t i = 0; i < chunkCount; ++i) macros[i] = job.chunks[i].unitIdx;
        CUDA_CHECK(cuMemcpyHtoDAsync(slot.dShellChunks, macros.data(), chunkCount * sizeof(uint32_t), m_stream));
        CUDA_CHECK(cuMemsetD32Async(slot.dShellJobCount, chunkCount, 1, m_stream));

        CUDA_CHECK(cuMemsetD32Async(slot.dShellCounts, 0, (size_t)chunkCount * SVO_MAX_LODS, m_stream));

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((job.lodMask & (1u << lod)) == 0) continue;

            const SvoManager::LodSampling& s = m_sampling[lod];
            const uint32_t lodDim  = s.dim;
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
                s.pageTable, s.pool,
                s.gridX, s.gridY, s.gridZ, static_cast<int>(lodDim), marks);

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

        // --- Claim space for every mesh first ---------------------------------
        // Before any launch, so a job that cannot fit fails cleanly rather than
        // half-writing the store. A chunk that gets some LODs and not others is
        // fine and is handled by the coarsening fallback.
        //
        // Under the single-tick store this is a CPU bump pointer and nothing
        // else: appendMesh() is m_scratchHead += vertexCount, with no CUDA
        // allocation anywhere in the frame. The estimate stage above computed
        // counts and allocated nothing, which is what makes that possible.
        for (JobChunk& chunk : job.chunks) {
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (chunk.vertices[lod] == 0) continue;

                if (m_ping) {
                    chunk.pending[lod] = m_ping->appendMesh(chunk.macroIdx, lod, chunk.vertices[lod]);
                    if (!chunk.pending[lod].valid()) ++m_stats.allocFailures;
                } else {
                    chunk.block[lod] = m_cache->acquire(chunk.vertices[lod]);
                    if (!chunk.block[lod].valid()) ++m_stats.allocFailures;
                }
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
                if (chunk.cells[lod] == 0) continue;

                // Where the Marching Cubes writes, and how much room it has.
                // Under the single-tick store that is scratch, not the drawn
                // buffer -- the promotion at the end of the tick moves it.
                const CUdeviceptr writeAddress = m_ping ? chunk.pending[lod].writeAddress
                                                        : m_cache->blockAddress(chunk.block[lod]);
                const uint32_t    writeCapacity = m_ping ? chunk.pending[lod].vertexCount
                                                         : chunk.block[lod].capacity;
                if (writeAddress == 0 || writeCapacity == 0) continue;

                const SvoManager::LodSampling& s = m_sampling[lod];
                const uint32_t block = (s.dim < 16) ? s.dim : 16;
                const size_t   at    = (size_t)lod * chunkCount + i;

                const CUdeviceptr args = slot.dCellArgs + at * kCellArgsWords * sizeof(uint32_t);
                CUDA_CHECK(cuMemsetD32Async(args, 0, kCellArgsWords, m_stream));

                // ══════════════════ RULE 4, RECORDED ══════════════════
                //
                // Asked BEFORE the extraction rather than after it, because the
                // extraction is asynchronous: reading the table afterwards would
                // race the pager's next fault-in and answer for a world the
                // kernel did not see.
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

        // Recorded here for the legacy store, where the meshing IS the last
        // thing this job puts on the stream. Under the single-tick store the
        // promotion still has to run, so tick() re-records this same event after
        // promoteScratch() -- publishing on the event as recorded here would let
        // a record become drawable while the copy is still in flight.
        CUDA_CHECK(cuEventRecord(slot.event, m_stream));
        job.evtStage = slot.event;
        job.stage    = Stage::Meshing;
        if (m_ping) m_dispatchedSlots.push_back(job.slot);
        ++m_stats.meshingDispatches;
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

        const SvoManager::LodSampling& s = m_sampling[lod];
        const uint32_t lodDim  = s.dim;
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
            s.gridX, s.gridY, s.gridZ, static_cast<int>(lodDim),
            marks, offsets,
            slot.dShellArgs,
            m_cache->shellBlockAddress(chunk.shellBlock[lod]),
            chunk.shellBlock[lod].capacity);
    }

    // =======================================================================
    // PHASE 3: PROMOTE
    //
    // One copy for the whole tick's scratch, appended to the ACTIVE buffer.
    // Compaction is LAZY and is not part of a promotion: promoteScratch() only
    // compacts when the scratch does not otherwise fit, and the dead-weight
    // threshold below is checked once afterwards. A full A-to-B copy every frame
    // would move a 500 MiB live set at 60 Hz to no purpose.
    // =======================================================================
    void VoxelBakePipeline::promoteThisTick() {
        if (!m_ping || m_dispatchedSlots.empty()) return;

        const render::PromoteResult promoted = m_ping->promoteScratch(m_stream);
        (void)promoted;

        if (m_ping->shouldCompact()) m_ping->compactAndSwap(m_stream);

        // The completion event moves to HERE, behind the promotion. finish()
        // publishes on it, and a record published while the copy that carries
        // its vertices is still in flight names memory the draw would read
        // mid-write.
        for (uint32_t slot : m_dispatchedSlots) {
            if (slot < m_slots.size()) CUDA_CHECK(cuEventRecord(m_slots[slot].event, m_stream));
        }
        m_dispatchedSlots.clear();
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
                // Nothing to hand back under the single-tick store: the scratch
                // was rewound at the top of the tick that wrote it, and the
                // promotion reused the key's own handle, so the geometry sitting
                // in it is this chunk's -- merely one edit out of date. Left
                // drawable rather than invalidated, because the record already
                // names that handle and a hole is worse than a stale surface.
                if (!m_ping) {
                    for (auto& block : chunk.block)      m_cache->discard(block);
                    for (auto& block : chunk.shellBlock) m_cache->discardShell(block);
                }
                ++m_stats.chunksSuperseded;

                // EVERY LOD, not just this job's. The generation moved because
                // the density changed, which invalidates the coarse cascades
                // this job was not carrying just as thoroughly as the one it
                // was. expandHalo() has already re-owed them; this covers the
                // case where the chunk's other LODs were mid-flight in a
                // different job that will make the same decision.
                m_dirty[chunk.macroIdx] |= static_cast<uint16_t>(m_liveLodMask);
                continue;
            }

            if (m_ping) {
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

                // A re-bake keeps its key's handle, so the run a publication
                // displaces is usually the SAME handle it just published --
                // retiring that would kill the geometry this call exists to
                // announce. Only a handle the store no longer maps to this key
                // is genuinely orphaned.
                for (const render::ReleasedRun& stale : m_released) {
                    if (stale.shell) continue;
                    if (m_ping->handleOf(stale.macroIdx, stale.lod) == stale.run.storageTag) continue;
                    m_ping->invalidateMesh(stale.macroIdx, stale.lod);
                }
            } else {
                render::PendingChunkMesh pending;
                pending.macroIdx   = chunk.macroIdx;
                pending.cx         = chunk.cx;
                pending.cy         = chunk.cy;
                pending.cz         = chunk.cz;
                pending.generation = chunk.generation;
                pending.lodMask    = job.lodMask;   // ...and ONLY these LODs are replaced
                pending.fallbackMask = chunk.pluggedMask;
                for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                    pending.lod[lod]   = chunk.block[lod];
                    pending.shell[lod] = chunk.shellBlock[lod];
                }

                m_cache->publish(pending, frameFenceValue);
            }
            ++m_stats.chunksBaked;

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (job.lodMask & (1u << lod)) ++m_stats.bakedAtLod[lod];
            }
        }

        // Every pin this job took, given back -- including for the superseded
        // chunks that `continue`d above. Released after publication rather than
        // before: until the mesh is in the cache the density is still the only
        // description of that surface.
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

        // See VoxelBakeStats::updateCpuMicros. Two clock reads a tick against a
        // function that issues thousands of driver calls; the measurement is
        // free relative to what it measures, and without it "the bake is slow"
        // is indistinguishable from "the GPU is busy".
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

        // ══ THE PER-TICK CPU BUDGET, AND WHY IT COVERS THE WHOLE TICK ════════
        //
        // maxJobsInFlight says how much work may be RESIDENT in the pipeline.
        // It has never said anything about how much of it ONE TICK may ISSUE,
        // and the two are different questions: every phase below is driver
        // calls on the calling thread, and the GPU may be idle throughout.
        //
        // Shift 18 uncapped the stage advance (a real throughput fix -- one job
        // per tick was the old ceiling whatever the depth said) and the editor
        // collapsed to ~14 FPS, because the `break` that had capped throughput
        // was also the only thing capping cost. Splitting the timers four ways
        // then showed the advance was 5 MICROSECONDS and the job-BUILDING loop
        // was 25 MILLISECONDS -- so the budget belongs around the tick, not
        // around the phase that was suspected.
        //
        // WALL CLOCK rather than a job count, because the cost of a job is a
        // property of the machine and the scene: measured on this one, building
        // a job drifts between 1.5 ms and 6 ms depending on how much of its
        // residency has to be faulted in. A count tuned against either figure is
        // wrong against the other.
        //
        // ⚠️ EVERY LOOP ALWAYS DOES AT LEAST ONE. Checking the budget before the
        // first item would let a machine slower than the budget stall the
        // pipeline outright -- no job would ever be built, none would ever
        // advance, nothing would be published, and the world would simply never
        // mesh with no error anywhere. Degrading to one-per-tick is the FLOOR,
        // which is exactly the behaviour that shipped before this shift.
        const auto tickBudgetSpent = [this](std::chrono::steady_clock::time_point start) {
            const auto spent = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count();
            return static_cast<uint64_t>(spent) >= m_config.updateCpuBudgetMicros;
        };

        // PHASE 1 of the single-tick contract: rewind the frame scratch and age
        // the swap window. Everything this tick reserves is measured from zero,
        // and anything an earlier tick left unpromoted is gone -- which is what
        // makes the promotion at the bottom of this function mandatory rather
        // than an optimisation.
        //
        // The legacy store has no scratch and a fenced free list instead: blocks
        // whose last possible reader has retired go back to the allocator before
        // anything asks for new ones, or an edit-heavy frame fails an allocation
        // while the memory it needs is sitting in the queue.
        if (m_ping) {
            m_ping->beginFrame();
            m_dispatchedSlots.clear();
        } else {
            m_cache->retire(completedFenceValue);
        }

        // ══ TWO PASSES, AND SPLITTING THEM IS WHAT UNCAPPED THE THROUGHPUT ═══
        //
        // Jobs are issued on ONE stream, so they complete in order: the ready
        // ones are always a PREFIX of the deque and there is no point querying
        // past the first that has not fired.
        //
        // ⚠️ THIS USED TO BE ONE LOOP THAT `break`ed AFTER DISPATCHING ONE JOB'S
        // MESHING, and that was the real ceiling on bake throughput -- not the
        // queue depth, and not the scratch the queue depth sizes. A job takes
        // two stages, and only the FRONT one could be advanced from Estimating
        // to Meshing per tick, so exactly one job left the pipeline per tick
        // whatever maxJobsInFlight said. Raising it from 16 to 64 bought four
        // times the RESIDENCY PRESSURE (11 arena slots per chunk, held longer)
        // and not one extra chunk of geometry per second, which is precisely
        // the shape shift 17 saw when it pushed the setting and got a CPU choke
        // instead of throughput.
        //
        // Retiring and advancing are therefore separated. finish() must pop
        // from the front, so pass 1 walks only the completed prefix; advancing
        // a job's stage does not move it in the deque, so pass 2 is free to
        // walk as far as the stream has got.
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
                if (!m_ping) {
                    for (JobChunk& chunk : job.chunks) {
                        for (auto& block : chunk.block)      m_cache->discard(block);
                        // The shell blocks too. Without this a dropped job leaked
                        // its Cubes allocations for the life of the session.
                        for (auto& block : chunk.shellBlock) m_cache->discardShell(block);
                    }
                }
                releaseResidency(job);   // a dropped job must not strand slots
                releaseSlot(job.slot);
                m_jobs.pop_front();
                continue;
            }

            // Its estimate has landed but its meshing has not been issued yet.
            // Pass 2 does that; retiring stops here because everything behind
            // this job is, by the in-order stream, no further along than it.
            if (job.stage == Stage::Estimating) break;

            finish(job, frameFenceValue);
            m_jobs.pop_front();
        }

        m_stats.retireCpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - retireStart).count());

        // PASS 2: every job whose estimate has landed gets its meshing issued,
        // not just the one at the front. A failed query is left alone rather
        // than handled here -- the job stays where it is, the pass above owns
        // the drop path, and it will reach the front once the jobs ahead of it
        // retire. Two places that can destroy a job is one more than is worth
        // having.
        {
            const auto dispatchStart = std::chrono::steady_clock::now();
            uint32_t advanced = 0;

            for (BakeJob& job : m_jobs) {
                if (job.stage != Stage::Estimating) continue;
                if (cuEventQuery(job.evtStage) != CUDA_SUCCESS) break;   // in order: nothing behind is ready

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

        // PHASE 3: promote everything this tick meshed, in the tick that meshed
        // it, on the stream that meshed it. Same stream is the whole ordering
        // guarantee -- the device-to-device copy cannot start before the
        // Marching Cubes launches ahead of it have retired, so no event and no
        // synchronisation is needed between them.
        promoteThisTick();

        // --- Schedule ---------------------------------------------------------
        //
        // COARSEST LOD FIRST, THEN NEAREST. Everything this tick can dispatch is
        // chosen up front, once, so the selection cost is one pass over the
        // backlog rather than one per job. See selectScheduleOrder().
        // ⚠️ THE SELECTION IS A CANDIDATE POOL, NOT A WORK LIST, AND THE FACTOR
        //    IS WHAT GIVES THE LOCALITY FILL ANYTHING TO CHOOSE FROM.
        //
        // It used to select exactly what the tick could dispatch, which was
        // right while jobs consumed it in order. Under the locality fill it is
        // the wrong quantity: a selection of exactly N entries taken off a
        // DISTANCE SHELL leaves the fill picking between chunks that are all
        // roughly equidistant from the eye and therefore spread over a sphere.
        // With nothing nearer to offer, "nearest to the seed" degenerates to
        // "next in rank" and the residency set collapses nothing.
        //
        // Over-selecting costs one pass with a heap of 2k instead of k -- the
        // pass over the backlog is the O(n) part and is unchanged -- and the
        // surplus is not work that gets done: an entry is taken out of m_dirty
        // only when a job actually takes it, so whatever is not used this tick
        // is simply selected again next tick.
        //
        // TWO, not more. The seed is still the best-ranked entry, so rule 4 and
        // the near-field term are exact; what the factor bounds is how far down
        // the ranking a job's REMAINING chunks may come from. At 2 the worst
        // case is a chunk that would have been dispatched one tick later
        // anyway, which is well inside the noise of a queue tens of thousands
        // deep. A large factor would let a job fill itself with distant chunks
        // that happen to be clustered, which is nearest-first quietly undone.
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
            // ⚠️ THE SAME BUDGET, AND THIS IS THE LOOP THAT ACTUALLY NEEDED IT.
            //
            // Measured on assets/scenes/Untitled.scene, per tick:
            //
            //     retire 128 us | dispatch 5 us | select 1112 us | build 25855 us
            //
            // Building a job is where acquireResidency() runs, and that is
            // ELEVEN arena acquires per chunk -- each of which can fault a chunk
            // in through the pager, which decodes or re-evaluates it and flushes
            // a page-table span. Four jobs of 32 chunks is ~1,400 makeResident()
            // calls inside one frame, and after a drain the loop is free to
            // build the WHOLE queue depth.
            //
            // Bounding pass 2 alone took the editor from 12 to 50 fps and left
            // this untouched, which is why the timers were split four ways
            // before anything else was changed: the phase that was obviously
            // suspect cost 5 microseconds and the one nobody had looked at cost
            // 25 milliseconds.
            if (built > 0 && tickBudgetSpent(cpuStart)) break;
            uint32_t slotIndex = UINT32_MAX;
            for (uint32_t s = 0; s < m_slots.size(); ++s) {
                if (!m_slots[s].inUse) { slotIndex = s; break; }
            }
            if (slotIndex == UINT32_MAX) break;

            BakeJob job;
            job.id   = m_nextJobId++;
            job.slot = slotIndex;

            // A fresh epoch, so nothing the PREVIOUS job pinned reads as
            // already pinned by this one. Bumped per job and not per tick
            // because a pin belongs to a job: two jobs sharing a neighbour must
            // each hold their own, or the first to finish unpins it out from
            // under the second.
            ++m_residencyEpoch;

            // The seed: the best-ranked entry nobody has taken yet. Rule 4, the
            // near-field term and the distance order are all decided HERE and
            // only here, which is what lets the rest of the job be filled by
            // shape without disturbing any of them.
            while (nextInOrder < m_scheduleOrder.size() && m_scheduleTaken[nextInOrder]) ++nextInOrder;
            if (nextInOrder >= m_scheduleOrder.size()) break;

            // ONE CASCADE PER JOB. The job's LOD is its seed's, and the fill
            // below considers only entries of that cascade -- which, because the
            // selection is sorted by LOD, means a job never straddles a cascade
            // boundary. Mixing them would be legal but would put a LOD0 chunk's
            // 19k-vertex allocation in the same job as the coarse pass it is
            // supposed to come after.
            job.lodMask = static_cast<uint16_t>(1u << m_scheduleOrder[nextInOrder].lod);

            // Where the job is in chunk space, set from the first chunk that
            // actually gets in. NOT from the seed ENTRY: a seed whose LOD turned
            // out to be stale is skipped, and anchoring the job's shape on a
            // chunk it does not contain would pull the fill towards a place
            // nothing is being baked.
            int32_t seedCx = 0, seedCy = 0, seedCz = 0;
            bool seedInNearField = false;
            bool haveSeed = false;

            // Rule 2 again: the generation is captured HERE, so anything that
            // dirties the chunk after this point supersedes the job.
            while (job.chunks.size() < m_config.maxChunksPerJob) {
                // ── WHICH ENTRY NEXT: RANK FOR THE SEED, PROXIMITY AFTER ─────
                //
                // The scan is over the tick's selection, which is bounded by
                // maxJobsInFlight * maxChunksPerJob (64 at the defaults) -- so
                // this is at worst 64 squared-distance comparisons per chunk of
                // per job, against an acquireResidency() that issues up to
                // eleven arena acquires and can fault a chunk in through the
                // pager. The comparison is free at this scale and the acquire
                // it removes is not.
                size_t pick = m_scheduleOrder.size();
                if (!haveSeed) {
                    while (nextInOrder < m_scheduleOrder.size() && m_scheduleTaken[nextInOrder]) {
                        ++nextInOrder;
                    }
                    if (nextInOrder >= m_scheduleOrder.size()) break;
                    if ((job.lodMask & (1u << m_scheduleOrder[nextInOrder].lod)) == 0) {
                        break;   // next cascade; next job
                    }
                    pick = nextInOrder;
                } else {
                    uint64_t bestDistSq = UINT64_MAX;
                    for (size_t i = nextInOrder; i < m_scheduleOrder.size(); ++i) {
                        if (m_scheduleTaken[i]) continue;
                        const ScheduleEntry& cand = m_scheduleOrder[i];
                        if ((job.lodMask & (1u << cand.lod)) == 0) continue;

                        // ⚠️ THE NEAR-FIELD TIER IS A HARD FENCE, NOT A
                        // PREFERENCE. It is the term that outranks the cascade
                        // (§0.8.2), and it exists because a streaming world
                        // keeps adding distant coarse work that would otherwise
                        // starve the chunk under the camera forever. Letting
                        // proximity-to-seed pull a far chunk into a near job
                        // would spend near-field throughput on exactly the work
                        // the tier was invented to outrank -- and it would do it
                        // invisibly, because the job still looks compact.
                        if (cand.inNearField != seedInNearField) continue;

                        const int64_t dx = cand.cx - seedCx;
                        const int64_t dy = cand.cy - seedCy;
                        const int64_t dz = cand.cz - seedCz;
                        const uint64_t distSq = (uint64_t)(dx * dx + dy * dy + dz * dz);

                        // Strictly less, so a tie is broken by the entry's RANK
                        // -- the selection is already sorted, so the earlier
                        // index is the better-ranked chunk. Without that the
                        // fill would prefer whichever of several equidistant
                        // chunks happened to be later in the array.
                        if (distSq < bestDistSq) { bestDistSq = distSq; pick = i; }
                    }
                    if (pick >= m_scheduleOrder.size()) break;   // nothing left at this cascade
                }

                const ScheduleEntry entry = m_scheduleOrder[pick];
                m_scheduleTaken[pick] = 1u;

                // The selection was taken before this loop, so an entry can have
                // stopped being owed in between -- by a job that finished, or by
                // invalidateAll(). Taking the bit out is the membership test as
                // well as the removal.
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

                // The cascade's own space, before anything reads it: residency,
                // the estimate requests and the shell list all take the unit
                // fields, and they must be resolved from the LOD this entry is
                // for rather than from the job's mask, which is only set once
                // the first entry has been taken.
                resolveUnit(chunk, entry.lod);

                // Density first, and it may refuse. Put the LOD back and stop
                // building THIS job rather than dropping it: the arena needs its
                // encodes drained, which happens below, and the pair is still
                // owed a bake.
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
                    // Exactly the bit this job took, and no more: the chunk's
                    // other cascades are either already baked or owed by a
                    // separate entry, and re-owing all three here would undo a
                    // completed coarse pass on a dispatch hiccup.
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
        m_scheduleTaken.clear();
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

            const uint32_t cy  = macroIdx / (m_gridX * m_gridZ);
            const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
            const uint32_t cz  = rem / m_gridX;
            const uint32_t cx  = rem % m_gridX;

            ScheduleEntry entry;
            entry.macroIdx = macroIdx;
            entry.lod      = lod;
            // Resolved unconditionally, unlike the distance below: the locality
            // fill needs them with or without a camera, and it is the fill that
            // decides whether the residency set collapses.
            entry.cx = (int32_t)cx;
            entry.cy = (int32_t)cy;
            entry.cz = (int32_t)cz;

            // No viewer means no basis for a distance order, and inventing one
            // against the world origin would be worse than none: a world centred
            // anywhere else would drain from a corner. The LOD half of the key
            // still applies -- it needs no camera -- and the distance half
            // degenerates to a constant, which leaves the map's own order.
            if (m_hasViewer) {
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
        m_scheduleTaken.assign(m_scheduleOrder.size(), 0u);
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
