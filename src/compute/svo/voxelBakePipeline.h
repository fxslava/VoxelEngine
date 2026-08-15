/**
 * @file voxelBakePipeline.h
 * @brief Turns "this chunk changed" into cached geometry, asynchronously.
 *
 * The replacement for re-meshing the visible world every frame. An edit calls
 * invalidate(); this expands the footprint by the mesh dependency halo,
 * coalesces it against whatever is already queued or in flight, and drives the
 * measure -> allocate -> mesh -> publish chain on its own CUDA streams. update()
 * issues work and polls events. It never calls cuStreamSynchronize, and the
 * editor thread never waits on the device.
 *
 * WHAT IT DOES AND DOES NOT OWN
 *
 * It owns MESHING. Density is still written synchronously by RockModifierSystem
 * before invalidate() is called, and the pool is still fully resident. That
 * split is deliberate and is step 3 of the migration in
 * docs/virtualVoxelPaging/design.md: with the density path unchanged, the worst
 * a bug here can produce is a STALE mesh -- visible, reproducible and harmless
 * -- rather than corrupt density. Moving the CSG onto the bake streams and the
 * density into a transient arena is step 4 and comes with the codec.
 *
 * ── THE THREE RULES ──────────────────────────────────────────────────────────
 *
 * 1. THE DEPENDENCY HALO. extract_mc_cells_lod_kernel evaluates cells at
 *    gx..gx+1, gy..gy+1, gz..gz+1, so a cell owned by chunk C reads density out
 *    of C+X, C+Y and C+Z. Editing chunk N therefore invalidates the mesh of N
 *    *and of its seven negative-direction neighbours* -- N-x, N-y, N-z, N-xy,
 *    N-xz, N-yz, N-xyz. Skipping them leaves a one-voxel band of stale surface
 *    along every edit boundary, which looks exactly like a mesher precision bug
 *    and is not one. See expandHalo().
 *
 * 2. COALESCING. A gizmo drag calls apply() every frame. Without coalescing, two
 *    seconds of dragging queues 120 bakes of the same chunks and the queue never
 *    drains. Dirty chunks accumulate in a SET, at most kMaxJobsInFlight jobs
 *    exist at once, and each chunk carries a generation counter: a job whose
 *    chunk generation no longer matches the table's is discarded on completion
 *    rather than published. The bake rate then self-throttles to whatever the
 *    GPU can sustain, and the user gets continuous feedback at that rate instead
 *    of a frozen viewport followed by one late update.
 *
 * 3. STALE BEATS EMPTY. An invalidated chunk keeps drawing its old geometry
 *    until the replacement is published. One frame of slightly wrong surface is
 *    not noticeable; one frame of hole is.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelMeshCache.h"

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo {

    struct VoxelBakeConfig {
        /// Chunks one job may carry. A large edit is split across several jobs
        /// and therefore across several frames, which is what keeps a
        /// thousand-chunk footprint from becoming one enormous launch burst.
        uint32_t maxChunksPerJob = 32;

        /// Jobs that may be outstanding at once. Two lets the GPU work on one
        /// while the CPU dispatches the next; more mostly costs scratch memory.
        uint32_t maxJobsInFlight = 2;

        /// Cells one job may extract, per chunk per LOD. Sized from the measured
        /// worst case (~19k vertices at LOD0, roughly 6.4k cells) with headroom.
        uint32_t maxCellsPerChunk = 32768;

        /// Bake every LOD, or only the ones a chunk is likely to be drawn at.
        /// All three is the correct default -- LOD1 and LOD2 together cost 31%
        /// of LOD0 (measured), so the saving from skipping them is small and the
        /// cost of not having them is a chunk that vanishes when the camera
        /// pulls back.
        uint32_t lodMask = 0x7;
    };

    struct VoxelBakeStats {
        uint32_t dirtyChunks     = 0;  ///< Waiting to be scheduled.
        uint32_t jobsInFlight    = 0;
        uint64_t jobsCompleted   = 0;
        uint64_t chunksBaked     = 0;
        uint64_t chunksSuperseded = 0; ///< Baked, then thrown away as stale. High is fine during a drag.
        uint64_t allocFailures   = 0;  ///< Pool full; the governor owes an eviction.
        uint64_t haloChunks      = 0;  ///< Chunks pulled in by rule 1 rather than edited directly.
    };

    class VoxelBakePipeline {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, render::VoxelMeshCache* cache,
                        const VoxelBakeConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_cache != nullptr; }

        void setConfig(const VoxelBakeConfig& config) { m_config = config; }
        const VoxelBakeConfig& config() const { return m_config; }

        /**
         * @brief Opt into paging density through the arena instead of assuming
         *        the whole world is resident.
         *
         * NULL BY DEFAULT, AND THAT IS THE SHIPPING PATH FOR NOW. With no pager
         * this class behaves exactly as it did: density is whatever the pool
         * already holds, and nothing is decoded or evicted. Passing one turns on
         * step 4 of docs/virtualVoxelPaging/design.md for the bake path only.
         *
         * ── THE RESIDENCY SET IS BIGGER THAN THE JOB, AND IN THE OTHER
         *    DIRECTION FROM THE HALO ────────────────────────────────────────
         *
         * These are two different neighbourhoods and confusing them produces a
         * seam that looks like a mesher precision bug:
         *
         *   * THE HALO (rule 1, expandHalo) is about which meshes are INVALID
         *     when chunk N changes -- N and its seven NEGATIVE neighbours,
         *     because their cells sample forwards into N.
         *
         *   * THE RESIDENCY SET is about which density a job READS. Meshing
         *     chunk N samples gx..gx+1, so it reads N and its seven POSITIVE
         *     neighbours. Every one of those must be in the arena, or
         *     getVoxelDensityLOD() answers 0 for a compressed chunk and the
         *     surface closes off along that face.
         *
         * So a job of k chunks needs up to 8k slots. `maxChunksPerJob * 8` must
         * fit in the arena; initialize() warns when it does not, because the
         * symptom otherwise is jobs that quietly never schedule.
         */
        void setDensityPager(DensityPager* pager) { m_pager = pager; }
        DensityPager* densityPager() const { return m_pager; }

        /**
         * @brief Marks an edit's footprint for re-meshing, halo included.
         *
         * Cheap and safe to call every frame of a drag -- that is the case it is
         * built for. Does not touch the device.
         */
        void invalidate(const std::vector<ChunkRef>& footprint);

        /// One chunk, same rules. Grid coordinates, not a macro index, because
        /// the halo is computed in grid space.
        void invalidateChunk(int32_t cx, int32_t cy, int32_t cz);

        /// Everything currently cached, for a world wipe or a grid change.
        void invalidateAll();

        /**
         * @brief One tick. Poll completions, publish what is ready, dispatch new
         *        work. Call at the top of the frame, before the render graph is
         *        built -- publication has to happen at a defined point or a draw
         *        can name a block that was freed a moment ago.
         *
         * @param frameFenceValue     The value D3D12 will signal for the frame
         *                            being recorded now. Blocks retired this tick
         *                            are held until it completes.
         * @param completedFenceValue What D3D12 has already signalled.
         */
        void update(uint64_t frameFenceValue, uint64_t completedFenceValue);

        /// Blocks until nothing is in flight. Only for teardown and world wipes;
        /// the frame path must never call it.
        void drain();

        const VoxelBakeStats& stats() const { return m_stats; }

    private:
        enum class Stage : uint8_t { Estimating, Meshing };

        struct JobChunk {
            uint32_t macroIdx = 0;
            uint32_t cx = 0, cy = 0, cz = 0;
            uint64_t generation = 0;      ///< What the table said when the job was built.
            /// Every chunk this job pinned on this chunk's behalf -- itself plus
            /// whichever of its positive neighbours exist. Held so finish() can
            /// release exactly what it took, including on the error paths: a pin
            /// leaked here is a slot the arena can never reuse.
            std::vector<uint32_t> pinnedMacros;
            uint32_t cells[SVO_MAX_LODS]    = {0};
            uint32_t vertices[SVO_MAX_LODS] = {0};
            memory::MeshBlockAlloc block[SVO_MAX_LODS];

            /// The Cubes representation, measured and allocated alongside the
            /// mesh. Zero everywhere when the cache has no shell pool.
            uint32_t shellInstances[SVO_MAX_LODS] = {0};
            memory::MeshBlockAlloc shellBlock[SVO_MAX_LODS];
        };

        struct BakeJob {
            uint64_t id = 0;
            Stage    stage = Stage::Estimating;
            std::vector<JobChunk> chunks;

            CUevent evtStage = nullptr;  ///< Completion of whatever the current stage issued.

            /// Device scratch, owned by the job slot rather than the job, so a
            /// steady stream of edits does not allocate.
            uint32_t slot = 0;
        };

        /// Per-slot device scratch. One set per job in flight.
        struct JobSlot {
            CUdeviceptr dRequests  = 0;  ///< McChunkRequest[maxChunksPerJob * SVO_MAX_LODS]
            CUdeviceptr dCells     = 0;  ///< uint32[...] active cells, per (chunk, lod)
            CUdeviceptr dVertices  = 0;  ///< uint32[...] vertices, per (chunk, lod)
            CUdeviceptr dCellArgs  = 0;  ///< 4 uint32 per (chunk, lod): a DrawIndirectArgs the extractor counts into
            CUdeviceptr dCellList  = 0;  ///< ShellInstance[maxCellsPerChunk] -- one chunk-LOD at a time
            CUevent     event      = nullptr;
            bool        inUse      = false;

            std::vector<uint32_t> hostCells;
            std::vector<uint32_t> hostVertices;

            // ── The Cubes stage ───────────────────────────────────────────────
            /// Column bitfields, for EVERY LOD at once: kShellColumnsAllLods per
            /// chunk. All three LODs are kept rather than one buffer reused,
            /// because the marks are produced in the measure stage and consumed
            /// in the pack stage, and a shared buffer would have LOD2 overwrite
            /// the LOD0 marks between them.
            CUdeviceptr dShellMarks   = 0;
            CUdeviceptr dShellOffsets = 0;  ///< Scan of the above, chunk-local.
            CUdeviceptr dShellScanTmp = 0;  ///< exclusiveScanTempBytes(maxColumnsPerChunk)
            CUdeviceptr dShellCounts  = 0;  ///< uint32 per (chunk, LOD)
            CUdeviceptr dShellChunks  = 0;  ///< uint32 macroIdx per chunk, for the kernels
            CUdeviceptr dShellOne     = 0;  ///< A device-resident 1, for the per-chunk pack
            CUdeviceptr dShellJobCount = 0; ///< This job's chunk count, for the batched mark
            CUdeviceptr dShellArgs    = 0;  ///< A DrawIndirectArgs the pack atomicMaxes into and we ignore

            std::vector<uint32_t> hostShellCounts;
        };

        void expandHalo(int32_t cx, int32_t cy, int32_t cz);

        /// Makes @p chunk and its positive neighbours resident and pins them.
        /// @return false if the arena refused, in which case NOTHING is left
        ///         pinned -- a partial pin would strand slots for a job that is
        ///         never going to run.
        bool acquireResidency(JobChunk& chunk);
        void releaseResidency(JobChunk& chunk);
        bool dispatchEstimate(BakeJob& job);
        void dispatchMeshing(BakeJob& job);

        /// True when the cache was given a Cubes pool. The whole shell stage is
        /// gated on this rather than on a config flag: a pool of zero instances
        /// is already the complete statement of "do not cache cubes", and a
        /// second knob could only disagree with it.
        bool cubesEnabled() const;

        /// The same statement for the other representation, and the reason the
        /// two are symmetric: the engine allocates exactly one of the pools, so
        /// in a running session one of these is always false. Everything
        /// Marching Cubes -- MeshBuilder, the per-slot cell scratch, the
        /// estimate launches, the extraction and the meshing -- hangs off it.
        bool meshEnabled() const;

        /// Marks + counts one job's shell columns, for every LOD in the mask.
        /// Issued on m_stream inside the measure stage.
        void dispatchShellCount(BakeJob& job);

        /// Scans and packs one (chunk, LOD)'s marks into its allocated block.
        void dispatchShellPack(BakeJob& job, uint32_t chunkIndex, uint32_t lod);
        void finish(BakeJob& job, uint64_t frameFenceValue);
        void releaseSlot(uint32_t slot);

        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ + (size_t)cz * m_gridX + cx);
        }
        bool inGrid(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= 0 && cy >= 0 && cz >= 0 &&
                   cx < (int32_t)m_gridX && cy < (int32_t)m_gridY && cz < (int32_t)m_gridZ;
        }

        CudaManager*            m_cuda  = nullptr;
        SvoManager*             m_svo   = nullptr;
        render::VoxelMeshCache* m_cache = nullptr;

        /// Optional. Null means "the world is resident", which is how this class
        /// has always behaved. See setDensityPager().
        DensityPager* m_pager = nullptr;

        /// Set when an acquire was refused this tick, so the next update() runs
        /// its encodes without waiting for the debounce.
        bool m_arenaWasFull = false;

        /// The pipeline's own mesher. NOT the render manager's: MeshBuilder holds
        /// one set of count/scan scratch buffers, and two callers on two streams
        /// would interleave inside them.
        MeshBuilder m_mesher;

        VoxelBakeConfig m_config;
        VoxelBakeStats  m_stats;

        /// Dispatch and completion both live here. One stream, because the
        /// stages are strictly ordered anyway and a second would only add
        /// synchronisation without adding overlap.
        CUstream m_stream = nullptr;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        /// macroIdx -> generation. Bumped on every invalidate; a job publishes
        /// only if the value it captured still matches. This is rule 2.
        std::unordered_map<uint32_t, uint64_t> m_generation;

        /// Dirty set. A set, not a queue: re-dirtying a chunk that is already
        /// waiting must not enqueue it twice.
        std::unordered_set<uint32_t> m_dirty;

        std::deque<BakeJob> m_jobs;
        std::vector<JobSlot> m_slots;

        uint64_t m_nextJobId = 1;
    };

} // namespace compute::svo
