#pragma once
/**
 * @file meshResolution.h
 * @brief Draw-resolution over cached geometry: which cascade covers which volume.
 *
 * Storage-agnostic by construction. It holds per-chunk RECORDS of MeshRuns -- a
 * run is {firstVertex, vertexCount} plus whatever the storage needs to hand it
 * back -- and never learns where those vertices live. Both geometry stores
 * produce that shape: MeshBlockAllocator's size-classed blocks and
 * PingPongMeshCache's indirection-table slices.
 *
 * What it decides:
 *   - distance-banded LOD selection, per chunk or per coarse GROUP;
 *   - the coarsening fallback, so an evicted fine run degrades instead of
 *     vanishing;
 *   - the [SOLID | FADING OUT | FADING IN] grouping the dither cross-fade needs;
 *   - the [PROCEDURAL | LAYER | FALLBACK] label runs inside the solid group;
 *   - hole and plug accounting.
 *
 * What it does not decide: allocation, freeing, fences, or device memory. Every
 * mutation that drops geometry appends to a caller-supplied ReleasedRun list;
 * the storage decides what "release" means.
 *
 * No CUDA and no D3D12. Not thread-safe.
 */

#include "compute/memory/meshBudget.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo { class VoxelLayerRegistry; }

namespace compute::render {

    /// Where a chunk stands with respect to its cached geometry. Stale is STILL
    /// DRAWN until its replacement lands -- one frame of slightly old surface
    /// beats a hole.
    enum class ChunkMeshState : uint8_t {
        Empty,
        Baking,
        Resident,
        Stale
    };

    /**
     * @brief One contiguous run of cached geometry, as the draw side sees it.
     *
     * storageTag is OPAQUE here and is the only thing that lets a release be
     * carried out by whoever produced the run: MeshBlockAllocator puts its size
     * class in it, PingPongMeshCache its table handle. Nothing in this file may
     * interpret it.
     */
    struct MeshRun {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;  ///< What is drawn.
        uint32_t capacity    = 0;  ///< What the storage reserved. >= vertexCount.
        uint32_t storageTag  = 0;

        bool valid() const { return capacity > 0; }
    };

    /// One chunk's cached geometry at every cascade that has any.
    struct ResolutionRecord {
        uint32_t macroIdx = 0;
        MeshRun  lod[svo::SVO_MAX_LODS];
        MeshRun  shell[svo::SVO_MAX_LODS];

        /// Bit l set means cascade l's run was meshed from a COARSER parent's
        /// density -- a mesher-level plug. A property of the MESH, not of the
        /// draw: the vertices are already confined to this chunk's own cells, so
        /// nothing downstream may read this as licence to draw a different run.
        uint16_t fallbackMask = 0;

        ChunkMeshState state      = ChunkMeshState::Empty;
        uint64_t       generation = 0;
        uint32_t       cx = 0, cy = 0, cz = 0;

        bool hasGeometry() const {
            for (const auto& run : lod)   if (run.valid()) return true;
            for (const auto& run : shell) if (run.valid()) return true;
            return false;
        }
    };

    /// What a finished bake hands to publish().
    struct PendingResolution {
        uint32_t macroIdx   = 0;
        uint32_t cx = 0, cy = 0, cz = 0;
        uint64_t generation = 0;
        MeshRun  lod[svo::SVO_MAX_LODS];
        MeshRun  shell[svo::SVO_MAX_LODS];

        /// Which cascades this publication speaks for. A job is one chunk at ONE
        /// cascade, so runs outside the mask must be left exactly where they are
        /// -- otherwise each finer pass dismantles the coarse world the previous
        /// pass built.
        ///
        /// uint16_t and not uint8_t: (1u << 11) - 1 does not fit in a byte, and
        /// the truncation silently drops cascades 8..10.
        uint16_t lodMask = static_cast<uint16_t>((1u << svo::SVO_MAX_LODS) - 1u);

        /// Bit l set means cascade l was meshed through the fallback sampler.
        uint16_t fallbackMask = 0;
    };

    /**
     * @brief Where a run's CURRENT offset comes from.
     *
     * A store that never moves geometry leaves this null and the record's own
     * `firstVertex` is the answer. A store that COMPACTS -- PingPongMeshCache --
     * relocates blocks behind a stable handle, so a record's offset is stale the
     * moment a compaction runs and the offset has to be read from the store at
     * list-build time instead. This is the whole reason `storageTag` exists.
     *
     * Called once per emitted draw item, after any compaction that frame.
     */
    class IMeshRunSource {
    public:
        virtual ~IMeshRunSource() = default;

        /// The run @p stored names right now. A zero `capacity` means the
        /// geometry is gone and the item must not be issued.
        virtual MeshRun resolveRun(const MeshRun& stored) const = 0;
    };

    /// Geometry the resolution layer has stopped drawing. The storage that
    /// produced the run decides what happens to it.
    struct ReleasedRun {
        uint32_t macroIdx = 0;
        uint32_t lod      = 0;
        bool     shell    = false;
        MeshRun  run;
    };

    /// One DrawInstanced worth of work, resolved from a record.
    struct MeshDrawItem {
        uint32_t vertexCount = 0;
        uint32_t firstVertex = 0;
    };

    /// The Cubes equivalent. firstInstance is the shader's chunkId push constant:
    /// it indexes the pool as a StructuredBuffer, so it cannot be folded into
    /// StartInstanceLocation, which does not reach SV_InstanceID.
    struct ShellDrawItem {
        uint32_t instanceCount = 0;
        uint32_t firstInstance = 0;
    };

    /// How one cascade's command buffer is divided, and the band edges the dither
    /// fades across. Distances are in WORLD UNITS, converted once by whoever owns
    /// the world scale.
    struct MeshLodBlend {
        uint32_t solidCount   = 0;
        uint32_t fadeOutCount = 0;
        uint32_t fadeInCount  = 0;

        /// The solid group's three label runs, in the order
        /// [PROCEDURAL | LAYER | FALLBACK] and summing to solidCount. Labels
        /// only: they reorder commands within the group and decide nothing.
        uint32_t proceduralCount = 0;
        uint32_t layerCount      = 0;
        uint32_t fallbackCount   = 0;

        /// Where this cascade hands over to the next coarser one, read by the
        /// FADING OUT group; and the same number from the other side, read by the
        /// FADING IN group.
        float fadeOutBoundary = 0.0f;
        float fadeInBoundary  = 0.0f;

        /// Half-width of the fade zone. Zero means no group ever clips.
        float halfWidth = 0.0f;
    };

    /**
     * @brief The draw-resolution layer over a geometry store.
     */
    class MeshResolution {
    public:
        // --- The record table ---

        /// Makes pending the chunk's current geometry. Runs the publication
        /// displaces are appended to released; runs outside lodMask are untouched.
        void publish(const PendingResolution& pending, std::vector<ReleasedRun>& released);

        /// Marks a chunk out of date without releasing anything. It keeps being
        /// drawn until a bake replaces it.
        void markStale(uint32_t macroIdx);

        /// Drops a chunk entirely.
        void evict(uint32_t macroIdx, std::vector<ReleasedRun>& released);

        /// Drops everything. Releases nothing: the caller is resetting the whole
        /// store, so there is no run left to hand back.
        void clear();

        /// Where @p stored's geometry is THIS frame. Identity without a run
        /// source; a table lookup with one. Anything turning a record into a draw
        /// -- including a test reading one back -- must go through this rather
        /// than off the record, or it reads an offset a compaction has moved.
        MeshRun resolveRun(const MeshRun& stored) const {
            return m_runSource ? m_runSource->resolveRun(stored) : stored;
        }

        /// Points the draw side at a store that relocates its geometry. Null --
        /// the default -- means a record's own `firstVertex` is authoritative.
        void setRunSource(const IMeshRunSource* source) { m_runSource = source; }

        const ResolutionRecord* find(uint32_t macroIdx) const;
        ChunkMeshState stateOf(uint32_t macroIdx) const;
        size_t residentChunks() const { return m_records.size(); }

        /// Read-only and not stable across publish(), evict() or clear().
        const std::unordered_map<uint32_t, ResolutionRecord>& records() const { return m_records; }

        /**
         * @brief Was macroIdx baked at generation and found to hold no geometry?
         *
         * publish() erases the record of a chunk that produced no runs, so without
         * this memo "does the cache have this chunk" answers NO for every air and
         * every solid chunk forever -- and the priming pass re-queues each of them
         * on every arena fault-in. Keyed on the generation so an edit invalidates
         * the answer.
         */
        bool isKnownEmptyAt(uint32_t macroIdx, uint64_t generation) const {
            const auto it = m_emptyChunks.find(macroIdx);
            return it != m_emptyChunks.end() && it->second == generation;
        }

        /// Diagnostic only -- a large number here is healthy.
        size_t knownEmptyChunks() const { return m_emptyChunks.size(); }

        /// The frame's visible set, replaced wholesale: "visible" means THIS
        /// frame, so a union with previous frames would slowly mark the whole
        /// world visible with no counter moving. macroIds must ALREADY be resolved
        /// from the packed PageID entries.
        void setVisibleChunks(const uint32_t* macroIds, uint32_t count);
        size_t visibleChunkCount() const { return m_visibleChunks.size(); }

        /// Vertices held by published records. Not the storage's used count, which
        /// also covers runs that are reserved but not yet published.
        uint64_t residentVertices() const;

        // --- The draw side ---

        /**
         * @brief What the coarse cascades cover, so the list build can descend a
         *        hierarchy instead of choosing per chunk.
         *
         * Per-chunk selection produces HOLES (an anchor near enough to want LOD0
         * draws its own run, so its group's coarse run is never issued and the
         * other members have nothing to fall back to) and DOUBLES (an anchor far
         * enough to want LOD1 draws the group run while a nearer member draws its
         * LOD0 run over the top). All-false collapses the descent to the
         * per-chunk first-band-wins rule.
         */
        struct CoarseDrawGrid {
            uint32_t gridX = 0, gridY = 0, gridZ = 0;

            /// Read by the debug view's LABELLING only. It must not reach the
            /// descent: a coverage source that decided anything would move
            /// geometry when a layer is removed rather than merely re-colour it.
            const svo::VoxelLayerRegistry* layers = nullptr;

            /// Whether each cascade's runs cover a GROUP rather than a chunk.
            /// Index 0 is always false.
            bool coarse[svo::SVO_MAX_LODS] = {};

            bool any() const {
                for (bool c : coarse) if (c) return true;
                return false;
            }
        };

        /**
         * @brief Chooses one cascade per cached region and groups the draws by it.
         *
         * The finest CACHED cascade the distance bands allow, which is not always
         * the one the bands ask for -- a chunk whose LOD0 run was evicted still
         * draws at LOD1 rather than vanishing.
         *
         * @param blendVoxels HALF-WIDTH of the cross-fade zone in LOD0 voxels.
         *        Zero is a hard switch and lists every chunk once. Non-zero lists
         *        a chunk near its band's outer edge at BOTH cascades, and the two
         *        draws clip on complementary halves of one Bayer threshold. A
         *        chunk whose coarse partner does not exist is emitted once and
         *        unfaded -- a fade against nothing thins out into a hole.
         */
        void buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                            const float* lodMinDist, const float* lodMaxDist,
                            float blendVoxels = 0.0f,
                            const CoarseDrawGrid& coarseGrid = {});

        /// A cascade's list is [SOLID | FADING OUT | FADING IN] and the counts
        /// below say where the seams are. The fade is a property of a PAIR of
        /// draws emitted together, not of a distance: deriving it from the pixel's
        /// own depth clips exactly the chunks the coarsening fallback moved off
        /// their distance-implied cascade.
        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_drawLists[lod]; }

        uint32_t drawSolidCount(uint32_t lod) const { return m_drawSolid[lod]; }
        uint32_t drawFadeOutCount(uint32_t lod) const { return m_drawFadeOut[lod]; }
        uint32_t drawFadeInCount(uint32_t lod) const {
            return static_cast<uint32_t>(m_drawLists[lod].size()) - m_drawSolid[lod] - m_drawFadeOut[lod];
        }

        /// The solid group's label runs, summing to drawSolidCount().
        uint32_t drawProceduralCount(uint32_t lod) const { return m_drawProcedural[lod]; }
        uint32_t drawLayerCount(uint32_t lod) const { return m_drawLayer[lod]; }
        uint32_t drawFallbackCount(uint32_t lod) const { return m_drawFallback[lod]; }

        /// What the last build resolved, as pure observation. Nothing here feeds
        /// back into the selection: letting the draw side hold a region at its
        /// coarse parent draws one parent mesh over eight children's volume and
        /// suppresses the requests that would refine it.
        struct DrawResolution {
            uint32_t exactUnits    = 0;   ///< drawn at the cascade the bands asked for
            uint32_t coarserUnits  = 0;   ///< drawn coarser, because no finer run exists
            uint32_t plugUnits     = 0;   ///< ...whose mesh is a mesher-level plug

            /// Units in a band that selected nothing. A hole draws no pixel,
            /// raises no error and reports no PageID sample, so it appears in no
            /// other counter in the engine.
            uint32_t holeUnits     = 0;
        };
        const DrawResolution& drawResolution() const { return m_drawResolution; }

        uint32_t drawnVertices(uint32_t lod) const { return m_drawnVertices[lod]; }

        const std::vector<ShellDrawItem>& shellDrawList(uint32_t lod) const { return m_shellDrawLists[lod]; }
        uint32_t drawnInstances(uint32_t lod) const { return m_drawnInstances[lod]; }

        // --- The VRAM governor ---

        /**
         * @brief Demotes distant chunks and drops runs until the budget is met.
         *
         * Which runs to drop is planMeshBudget()'s decision; this carries it out
         * against the records and appends every dropped run to released. Call
         * before the frame's bakes reserve space -- room freed after a reservation
         * has already failed is a hole on screen for a frame.
         *
         * Camera and rings are both in LOD0 voxels, matching buildDrawLists().
         */
        /// @param coarseGrid which cascades cover a GROUP rather than a chunk.
        ///        The planner needs it to know which of a chunk's runs are that
        ///        chunk's to DRAW: a group's run is issued once by its anchor, so
        ///        demoting a non-anchor member out of its own finest cascade
        ///        leaves it holding runs it may not issue and drawing nothing.
        ///        Default-constructed is the per-chunk world, where every run a
        ///        chunk holds is its own.
        memory::MeshBudgetPlan enforceBudget(float camVoxX, float camVoxY, float camVoxZ,
                                             const memory::MeshBudgetRings& rings,
                                             std::vector<ReleasedRun>& released,
                                             const CoarseDrawGrid& coarseGrid = {});

    private:
        /// How a draw is LABELLED for the debug view. A plug outranks everything:
        /// "this surface is coarser than it looks" is the more urgent fact about
        /// it than what produced the density.
        enum class DrawLabel : uint8_t { Procedural = 0, Layer = 1, Fallback = 2 };

        /// Appends one already-CHOSEN run to lod's solid group. It takes the run,
        /// it does not pick one. @p run must already be resolved.
        void pushLabelled(uint32_t lod, const MeshRun& run, DrawLabel label);

        /// Concatenates [PROCEDURAL | LAYER | FALLBACK] and records the seams.
        void sealSolidRuns();

        /// Records what one already-made choice cost. Called AFTER the run has
        /// been pushed and influences nothing.
        void noteResolution(const ResolutionRecord& record, uint32_t chosen, uint32_t desired);
        void noteHole(uint32_t macroIdx);

        DrawLabel labelFor(const ResolutionRecord& record, uint32_t lod,
                           const CoarseDrawGrid& grid) const;

        /// Which cascades @p record may ISSUE a run at: the per-chunk ones
        /// always, and a coarse one only when this chunk is its group's anchor.
        uint16_t drawableMaskFor(const ResolutionRecord& record,
                                 const CoarseDrawGrid& grid) const;

        /// The record holding groupIndex's coarse runs -- its ANCHOR chunk's.
        /// Null when the group has never been baked.
        const ResolutionRecord* findGroupAnchorRecord(uint32_t groupIndex, uint32_t lod,
                                                      const CoarseDrawGrid& grid) const;

        /// The coarse-aware half of buildDrawLists(). Split out because the two
        /// share only their preamble: one chooses per chunk, the other descends a
        /// region hierarchy.
        ///
        /// The cross-fade is OFF under this path and not merely unimplemented: a
        /// chunk's coarse partner is its GROUP's run, covering up to 64 chunks, so
        /// fading against it would issue the group's whole geometry once per
        /// fading member and overdraw the members that are not fading.
        void buildCoarseDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                  const float* lodMinDist, const float* lodMaxDist,
                                  const CoarseDrawGrid& grid);

        const IMeshRunSource* m_runSource = nullptr;

        std::unordered_map<uint32_t, ResolutionRecord> m_records;

        /// macroIdx -> the generation at which it baked to nothing. Deliberately
        /// NOT a record: everything that walks the record map would then have to
        /// filter out entries with no runs, and one that forgot would issue a
        /// zero-vertex command per air chunk in the world.
        std::unordered_map<uint32_t, uint64_t> m_emptyChunks;

        /// Rebuilt every frame from the PageID readback; empty when the readback
        /// is not running, which leaves the planner on its distance tie-break.
        std::unordered_set<uint32_t> m_visibleChunks;

        std::vector<MeshDrawItem> m_drawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnVertices[svo::SVO_MAX_LODS] = {0};

        uint32_t m_drawSolid[svo::SVO_MAX_LODS]      = {0};
        uint32_t m_drawFadeOut[svo::SVO_MAX_LODS]    = {0};
        uint32_t m_drawProcedural[svo::SVO_MAX_LODS] = {0};
        uint32_t m_drawLayer[svo::SVO_MAX_LODS]      = {0};
        uint32_t m_drawFallback[svo::SVO_MAX_LODS]   = {0};

        DrawResolution m_drawResolution;

        /// Scratch for the two fading groups while the solid one is filled in
        /// place, and for the two trailing label runs. Members so a frame's list
        /// build does not allocate.
        std::vector<MeshDrawItem> m_fadeOut[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_fadeIn[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_layerRun[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_fallbackRun[svo::SVO_MAX_LODS];

        std::vector<ShellDrawItem> m_shellDrawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnInstances[svo::SVO_MAX_LODS] = {0};

        /// group index -> whether anything inside it both WANTS and CAN be drawn
        /// finer than this cascade, and which groups have already had their run
        /// issued this frame. A group run is shared by up to 64 records, so
        /// without the second map the far field is drawn 64 times.
        std::unordered_map<uint32_t, uint8_t> m_groupNeedsFiner[svo::SVO_MAX_LODS];
        std::unordered_map<uint32_t, uint8_t> m_groupEmitted[svo::SVO_MAX_LODS];

        /// One record's resolved draw decision, computed in pass 1 and consumed by
        /// passes 2 and 3.
        struct DrawEntry {
            uint32_t macroIdx = 0;
            const ResolutionRecord* record = nullptr;
            float    dist = 0.0f;

            /// The band the chunk's centre falls in, or SVO_MAX_LODS past the
            /// coarsest band's far plane.
            uint32_t desired = svo::SVO_MAX_LODS;

            /// Finest cascade this record holds a MESH run at, or SVO_MAX_LODS.
            uint32_t finestMesh = svo::SVO_MAX_LODS;

            uint32_t group[svo::SVO_MAX_LODS] = {0};
        };
        std::vector<DrawEntry> m_drawEntries;
    };

} // namespace compute::render
