#pragma once
/**
 * @file voxelLayer.h
 * @brief A voxelized layer, as an ASSET that owns its own density.
 *
 * ============================================================================
 * THE THING THIS REPLACES, AND WHY IT WAS THE ARCHITECTURE AND NOT A BUG
 * ============================================================================
 *
 * "Voxelize Procedural Layer" (§0.13.6) migrated a layer's density into the
 * GLOBAL streaming caches and then destroyed its primitives. Nothing owned the
 * result. The bytes lived in L2 under global macro indices, the pages lived in
 * the global arena, and the layer existed only as an absence -- a region of the
 * world that no expression described any more.
 *
 * Everything that went wrong in shift 22 follows from that one fact:
 *
 *   * the global arena held density nothing could rebuild, so eviction needed a
 *     special case and every repaint path needed a guard;
 *   * the streamer's coverage filter could not see the layer, because coverage
 *     was derived from the scene and the layer was not in it;
 *   * deleting the primitives was CORRECT invalidation, and the engine treated
 *     it as data loss -- because it was, but only because the data had nowhere
 *     else to live.
 *
 * A `VoxelLayer` is where it lives. It owns its bitstreams, its unpack cache and
 * its blend op, it appears in the scene graph as an entity, and it is an INPUT
 * to the compositor exactly as a procedural layer is. The global arena goes back
 * to being output.
 *
 * ============================================================================
 * ⚠️ GRID-ALIGNED, AND SESSION-LIFETIME. BOTH ARE THIS LANDING'S SCOPE.
 * ============================================================================
 *
 *   * ALIGNED: a layer's chunk k is the global grid's chunk k. Sampling is a page
 *     lookup and a blend, with no resampling and no filtering error. The layer
 *     is therefore not yet MOVABLE -- moving one means sampling through an
 *     inverse affine with trilinear filtering, which changes
 *     `composite_layer_kernel` and nothing else about the pipeline. The
 *     ownership model here is what that needs; the sampling is what it adds.
 *
 *   * ~~IN MEMORY~~ -- NO LONGER TRUE, AND THE CHANGE IS BIGGER THAN A SAVE.
 *     `saveTo()` writes the layer's containers to a `.voxel` with a sector
 *     directory (voxelLayerFile.h) and `openFile()` reads one back WITHOUT
 *     reading its payload. A layer therefore has three states rather than two:
 *
 *         in memory only     every sector `Voxelized` -- the arena may not drop
 *                            one, because the bytes exist nowhere else
 *         file-backed        every sector `Warm` -- dropping one costs a read
 *         both              (a saved layer that has since been re-voxelized)
 *
 *     ⚠️ THE SECOND ROW IS WHAT MAKES RADIUS STREAMING INTO L2 MEAN ANYTHING.
 *     Streaming a tier that is forbidden to forget is not streaming, it is
 *     loading with extra steps: the residency would only ever grow, and it would
 *     grow to the whole layer. The file is what turns L2 into a cache.
 *
 * Both are stated here rather than discovered, because each is a place where the
 * next shift adds code and neither is a place where it rewrites this one.
 */

#include "compute/cudaManager.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/voxelLayerCache.h"
#include "compute/svo/voxelLayerFile.h"
#include "scene/sceneComponents.h"   // core::VoxelBlendMode

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace compute::svo {

    /**
     * @brief Everything about a layer that is DATA rather than storage.
     *
     * Exactly the fields a `.vxl` header would carry, which is why they are a
     * struct and not scattered members: the serializer this shift does not write
     * writes this, plus the containers.
     */
    struct VoxelLayerDesc {
        /// The scene entity's UUID. The layer is addressed by it from the
        /// registry and would be resolved by it from an asset reference.
        uint64_t uuid = 0;

        /// A name for the outliner and the logs. Not load-bearing.
        std::string name;

        /// How this layer composites onto whatever is beneath it -- the SAME
        /// mode and radius its procedural ancestor carried, because voxelizing a
        /// layer must not change the picture (§0.13.7).
        core::VoxelBlendMode blend = core::VoxelBlendMode::Union;
        float blendRadius = 0.0f;

        /// Position in the layer stack. Lower composites first.
        int32_t order = 0;

        /// The layer's footprint in GLOBAL macro-chunks, inclusive. This is the
        /// streamer's coverage source -- the thing that replaces shift 22's
        /// page-table check, and a better one, because it says where the layer IS
        /// rather than where density happens to be resident.
        uint32_t minCx = 1, minCy = 1, minCz = 1;
        uint32_t maxCx = 0, maxCy = 0, maxCz = 0;

        bool footprintEmpty() const {
            return minCx > maxCx || minCy > maxCy || minCz > maxCz;
        }

        bool covers(int32_t cx, int32_t cy, int32_t cz) const {
            if (cx < 0 || cy < 0 || cz < 0) return false;
            const uint32_t ux = (uint32_t)cx, uy = (uint32_t)cy, uz = (uint32_t)cz;
            return ux >= minCx && ux <= maxCx
                && uy >= minCy && uy <= maxCy
                && uz >= minCz && uz <= maxCz;
        }

        /// Chunks the footprint spans. For the estimate and for the logs.
        uint64_t chunkCount() const {
            if (footprintEmpty()) return 0;
            return (uint64_t)(maxCx - minCx + 1) * (maxCy - minCy + 1) * (maxCz - minCz + 1);
        }
    };

    /**
     * @brief One sector of a layer's OWN topology: which cascade, which sector,
     *        and which of its 64 slots carry a page.
     *
     * The unit the SVO topology stamp walks (svoLayerTopology.h). Deliberately
     * carries the occupancy rather than a chunk list: the whole point of the
     * stamp is that it costs a directory read and no payload read, and 64 bits
     * is what the directory already holds.
     */
    struct VoxelLayerSectorRef {
        uint32_t lod = 0;
        uint32_t sectorIndex = kInvalidSector;
        uint64_t occupancy = 0;
    };

    struct VoxelLayerStats {
        /// Chunks the layer actually stores, which is <= the footprint: a sector
        /// straddling the edge stores only the chunks inside it.
        ///
        /// ⚠️ RESIDENT chunks, not owned ones. For a file-backed layer this is
        /// what L2 is holding right now and it moves with the camera; the layer
        /// still COVERS everything in `fileSectors`. Reading this as "how much of
        /// the layer exists" is the mistake that reads a working radius streamer
        /// as data loss.
        uint32_t storedChunks = 0;
        uint64_t storedBytes  = 0;
        uint32_t sectors      = 0;

        /// Sectors the layer's `.voxel` holds, and the bytes they occupy on
        /// disk. Zero for a layer that has never been saved. Against `sectors`
        /// above this is the L2 residency as a fraction of the layer.
        uint32_t fileSectors = 0;
        uint64_t fileBytes   = 0;

        /// Sectors read off disk into L2 since the layer was opened, and sectors
        /// asked for that the file did not have. The second must stay zero for
        /// any chunk the footprint claims: it is a layer that covers a region and
        /// cannot produce it.
        uint64_t sectorFaults  = 0;
        uint64_t sectorMisses  = 0;
    };

    /**
     * @brief One voxelized layer: its bytes, its unpack cache, and its blend.
     *
     * Owned by `VoxelLayerRegistry` and referenced by the compositor. Move-only
     * in spirit -- it holds device memory -- so it is handed around by pointer.
     */
    class VoxelLayer {
    public:
        /// See BitstreamArenaConfig::budgetBytes for why this is a gigabyte for a
        /// layer that owns its only copy.
        static constexpr size_t kDefaultLayerBudgetBytes = 1024ull * 1024 * 1024;

        /// L2 residency for a layer whose bytes are on disk. 128 MiB is ~65,000
        /// chunks at 0.12.5's measured 1,970 B -- far more world than a camera's
        /// load radius reaches, and a BOUND rather than a footprint, which is the
        /// difference the file makes.
        static constexpr size_t kFileBackedBudgetBytes = 128ull * 1024 * 1024;

        // ══ ⚠️ THE WHOLE POOL CONFIG, NOT JUST THE BUDGET ═══════════════════
        //
        // `segmentBytes` is the granularity the pool GROWS in, and the budget
        // only bites once a size class has run out of blocks inside the segments
        // it already holds (BitstreamArena::allocBlock, case 3). So a small
        // budget with the default 256 KiB segment does not evict anything until
        // ~128 entries have accumulated in one class -- which is the correct
        // shipping behaviour and makes the eviction path impossible to reach in
        // a test without passing both numbers.
        //
        // Exposed as whole structs rather than as two size_t parameters so that
        // a third knob does not change four signatures.

        static BitstreamArenaConfig inMemoryPoolConfig() {
            BitstreamArenaConfig c;
            c.budgetBytes = kDefaultLayerBudgetBytes;
            return c;
        }

        static BitstreamArenaConfig fileBackedPoolConfig() {
            BitstreamArenaConfig c;
            c.budgetBytes = kFileBackedBudgetBytes;
            return c;
        }

        VoxelLayer() = default;
        ~VoxelLayer() { destroy(); }

        VoxelLayer(const VoxelLayer&) = delete;
        VoxelLayer& operator=(const VoxelLayer&) = delete;

        /**
         * @brief Brings up the layer's own storage over the global chunk grid.
         *
         * ⚠️ THE SECTOR SPACE IS THE LAYER'S OWN, over the same dimensions as the
         * global one. Sharing the engine's would be smaller and would tie the
         * layer's addressing to a grid it does not own -- and the first thing a
         * movable layer needs is a space of its own size and origin. One
         * `SectorSpace` is a handful of integers, so the copy costs nothing and
         * the coupling would cost the next shift.
         */
        bool initialize(CudaManager* cuda, const VoxelLayerDesc& desc,
                        uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                        BitstreamArenaConfig poolConfig = inMemoryPoolConfig(),
                        const VoxelLayerCacheConfig& cacheConfig = {});

        /**
         * @brief Brings up a layer from a `.voxel`, WITHOUT reading its payload.
         *
         * The desc, the footprint and the grid all come out of the file's header,
         * so this is the whole load path: a scene load calls it once per layer and
         * costs a header read and a directory read each, whatever the layer's
         * size. The containers arrive later, a sector at a time, through
         * `ensureSectorResident()` -- which is what the radius streamer drives.
         *
         * WARNING: THE GRID MUST MATCH. A sector index is a cell of a grid derived
         * from the world's macro-chunk dimensions, so opening a layer into a
         * differently-shaped world would file every container under a cell nobody
         * authored -- valid bytes, wrong place, no error. Refused rather than
         * resampled, exactly as `SculptLayerData` refuses a canvas-resolution
         * change and for exactly the same reason.
         *
         * @return false when the file will not open, or when its grid disagrees.
         */
        bool openFile(CudaManager* cuda, const std::string& path,
                      uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                      BitstreamArenaConfig poolConfig = fileBackedPoolConfig(),
                      const VoxelLayerCacheConfig& cacheConfig = {});

        /**
         * @brief Writes every sector the layer holds to @p path and adopts it as
         *        this layer's backing.
         *
         * ADOPTING IS NOT A SIDE EFFECT, IT IS HALF THE POINT. Before the save the
         * layer's sectors are `Voxelized` and the pool may not drop one; after it
         * they are re-filed as `Warm`, because the file can produce them again. A
         * layer that stayed un-droppable after being saved would keep every byte
         * it has ever touched for the session -- which is the unbounded L2 this
         * whole tier exists not to be.
         *
         * WARNING: A RE-SAVE OF A FILE-BACKED LAYER NEEDS EVERY SECTOR BACK IN L2
         * FIRST, because the save writes what the STORE holds and L2 is by then a
         * moving subset. This refuses rather than truncating -- see the
         * definition, and note that it is why the editor saves a layer once, at
         * the moment it is created, rather than on every scene save.
         */
        bool saveTo(const std::string& path);

        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        const VoxelLayerDesc& desc() const { return m_desc; }
        VoxelLayerDesc& desc() { return m_desc; }

        uint64_t uuid() const { return m_desc.uuid; }

        /// Where the layer's encoded bytes go and come from. THE OWNERSHIP: this
        /// store belongs to this layer, is keyed in this layer's own space, and
        /// is destroyed with it -- as against shift 22, where the bytes went into
        /// the engine's one global L2 under global keys and outlived nothing.
        SectorBitstreamStore& store() { return m_store; }
        const SectorBitstreamStore& store() const { return m_store; }

        const SectorSpace& space() const { return m_space; }

        /// The layer's own L2 pool. Exposed read-only for the debug view and the
        /// budget readout: the budget, the size classes and the eviction policy
        /// are all its, and a caller that wants to know what L2 costs has to ask
        /// the thing that spends it.
        const BitstreamArena& pool() const { return m_pool; }

        VoxelLayerCache& cache() { return m_cache; }
        const VoxelLayerCache& cache() const { return m_cache; }

        /**
         * @brief True when the layer OWNS density for this chunk -- whether or
         *        not L2 is holding the bytes right now.
         *
         * WARNING: TWO SOURCES, AND ASKING ONLY THE FIRST IS A HOLE IN THE WORLD.
         * The store answers for what is resident; the file's directory answers
         * for what the layer covers. Once L2 is bounded those differ constantly,
         * and a compositor that consulted only the store would skip every sector
         * the budget had dropped -- a chunk that goes to air because the camera
         * flew far enough away and back, which reads as a streaming bug and is a
         * missing question.
         *
         * The footprint (`covers()`) is the conservative box and is cheaper
         * still; this is the exact answer.
         */
        bool holds(uint32_t macroIdx) const;

        /**
         * @brief Makes sure @p sectorIndex's container is in L2, reading it off
         *        disk if it is not.
         *
         * THE RADIUS STREAMER'S WHOLE JOB, spelled as one call. Cheap and
         * idempotent when the sector is already resident (one hash lookup), a
         * seek and a read when it is not.
         *
         * @return true when the sector is resident afterwards. False means the
         *         layer genuinely has nothing for that sector -- which is normal
         *         at a footprint's edge and is NOT an error.
         */
        bool ensureSectorResident(uint32_t lod, uint32_t sectorIndex);

        /// The sector holding @p macroIdx at LOD0, or kInvalidSector.
        uint32_t sectorOfChunk(uint32_t macroIdx) const {
            return m_space.isValid() ? m_space.sectorOf(macroIdx) : kInvalidSector;
        }

        /**
         * @brief Every sector this layer OWNS, at every cascade -- its LOCAL SVO.
         *
         * ⚠️ THE DIRECTORY FIRST, THE STORE ONLY AS A FALLBACK, and reading
         * that the other way round is a hole in the world. The store answers for
         * what L2 is holding RIGHT NOW, which for a file-backed layer is a
         * moving subset that shrinks when the camera flies away. The directory
         * answers for what the layer covers, full stop. A topology stamp built
         * from the store would therefore describe the world as whatever the
         * budget last happened to keep -- and since a stamp only ever writes
         * over EMPTY, the cells it missed would stay EMPTY, i.e. permanently
         * invisible to discovery.
         *
         * An in-memory layer (never saved) has no directory, and there the store
         * IS the complete record -- its sectors are Voxelized and the pool may
         * not drop one, which is exactly what makes that reading safe.
         *
         * Costs a walk of the directory and no payload read at either cascade.
         */
        void collectTopology(std::vector<VoxelLayerSectorRef>& out) const;

        /// The layer's per-cascade sector spaces. What turns a
        /// (lod, sector, slot) triple from collectTopology() into a page index
        /// in that cascade's own grid -- a MACRO index at LOD0 and a GROUP index
        /// above it. Exposed for the topology stamp, which has to do exactly
        /// that mapping and must do it with the LAYER's spaces rather than
        /// rebuilding its own.
        const CascadeSectorSpace& cascades() const { return m_cascades; }

        /// Bit l set means the layer's topology reaches cascade l.
        ///
        /// ⚠️ A GAP IN THIS MASK IS A GAP IN RULE 3's HIERARCHY GUARANTEE.
        /// The fallback chain assumes a visible chunk's parents exist all the
        /// way up; a layer baked with a shallow `maxLod` has ancestors that
        /// nothing can produce, and the renderer's walk up the tree runs off the
        /// top and draws nothing. Reported so the load path can say so once,
        /// rather than leaving it to be found as a hole.
        uint32_t cascadeMask() const;

        /// True when a `.voxel` is open behind this layer. False means every byte
        /// it has is in RAM and nothing may drop one.
        bool isFileBacked() const { return m_file.isOpen(); }

        const std::string& filePath() const { return m_file.path(); }

        /// The grid the layer's sector space was built over. What the serializer
        /// writes and what `openFile()` checks the world against.
        void authoredGrid(uint32_t& x, uint32_t& y, uint32_t& z) const {
            x = m_grid[0]; y = m_grid[1]; z = m_grid[2];
        }

        /// The footprint test, which is cheaper and is what the streamer's
        /// coverage filter wants -- it has to answer for chunks the layer has
        /// not been asked about yet.
        bool covers(int32_t cx, int32_t cy, int32_t cz) const { return m_desc.covers(cx, cy, cz); }

        VoxelLayerStats stats() const;

        /// Bytes of host RAM the layer's bitstreams occupy.
        size_t hostBytes() const { return m_pool.totalBytes(); }

    private:
        /// The shared half of initialize() and openFile(): the pool, the sector
        /// space, the store and the cache, over the given grid.
        bool bringUp(CudaManager* cuda, const VoxelLayerDesc& desc,
                     uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                     const BitstreamArenaConfig& poolConfig,
                     const VoxelLayerCacheConfig& cacheConfig);

        /// The class a put should use, which is entirely a question of whether
        /// anything could produce the bytes again. See the file-state table in
        /// this file's header.
        BitstreamClass storageClass() const {
            return m_file.isOpen() ? BitstreamClass::Warm : BitstreamClass::Voxelized;
        }

        CudaManager* m_cuda = nullptr;

        VoxelLayerDesc m_desc;

        /// The macro-chunk grid this layer's sector space was built over. Not
        /// recoverable from the space (which holds the DERIVED page grid) and
        /// needed verbatim by the serializer.
        uint32_t m_grid[3] = { 0, 0, 0 };

        /// The `.voxel` behind the layer, or a closed handle. THE TIER BELOW L2:
        /// see the header's three-state table, and note that its being open is
        /// exactly what `storageClass()` reads.
        VoxelLayerFile m_file;

        /// Scratch for one sector's read. A member so the streaming path does not
        /// allocate per fault.
        std::vector<uint8_t> m_faultBytes;

        mutable VoxelLayerStats m_counters;

        /// THE LAYER'S OWN POOL. Not the engine's -- see the class comment. Its
        /// budget bounds this layer alone, so one enormous layer cannot evict
        /// another's only copy, which is precisely what a shared global L2 did.
        BitstreamArena m_pool;

        /// One cascade for now: LOD0. The coarse cascades of a voxelized layer
        /// are still served by the global CoarsePager out of the global sector
        /// tier, which is the one piece of shift 22's storage this landing does
        /// not move -- see densityCompositor.h.
        CascadeSectorSpace   m_cascades;
        SectorSpace          m_space;
        SectorBitstreamStore m_store;

        VoxelLayerCache m_cache;
    };

    /**
     * @brief Every VoxelLayer in the world, in composite order.
     *
     * The compositor walks this; the streamer asks it for coverage; the editor
     * adds to it when a voxelize finishes and removes from it on undo. Held by
     * SimulationEngine, which is the one object that outlives a scene load.
     */
    class VoxelLayerRegistry {
    public:
        /// Takes ownership. Returns the layer, or null if it would not come up.
        VoxelLayer* add(std::unique_ptr<VoxelLayer> layer);

        /// @return true if a layer with that uuid was removed.
        bool remove(uint64_t uuid);

        void clear() { m_layers.clear(); }

        VoxelLayer* find(uint64_t uuid);
        const VoxelLayer* find(uint64_t uuid) const;

        /// In ascending composite order -- see sortByOrder(). The compositor
        /// depends on this being sorted, so `add()` re-sorts rather than leaving
        /// it to the caller.
        const std::vector<std::unique_ptr<VoxelLayer>>& layers() const { return m_layers; }

        bool empty() const { return m_layers.empty(); }
        size_t size() const { return m_layers.size(); }

        /// True when ANY layer's footprint reaches this chunk. The streamer's
        /// coverage question, and the reason a voxelized layer is streamable at
        /// all once its primitives are gone.
        bool anyCovers(int32_t cx, int32_t cy, int32_t cz) const;

        /// Total host RAM across every layer, for the budget readout.
        size_t hostBytes() const;

    private:
        void sortByOrder();

        /// ⚠️ SORTED BY (order, uuid) AND NOT BY INSERTION. CSG is
        /// order-dependent, and insertion order here is whatever order the editor
        /// happened to voxelize things in -- which changes between a session and
        /// the same scene reloaded. The uuid breaks ties the same way every time,
        /// exactly as RockModifierSystem::stampPlacementsInto() sorts its stack
        /// and for exactly the same reason.
        std::vector<std::unique_ptr<VoxelLayer>> m_layers;
    };

} // namespace compute::svo
