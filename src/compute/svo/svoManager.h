/**
 * @file svoManager.h
 * @brief Manages the Sparse Voxel Octree (SVO) memory, page tables, and global terrain canvas.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"
// For the one static_assert below that pins SVO_MAX_LODS to the width of the
// screen-space feedback's cascade nibble. engine_core, header-only, no cost.
#include "core/pageIdFeedback.h"
#include <cuda.h>
#include <cstdint>
#include <DirectXMath.h>
#include <unordered_map>
#include <mutex>
#include <vector>
#include <memory>

// The unified page pool is held by POINTER and its header is included only in
// svoManager.cpp. unifiedPagePool.h -> coarsePageSpace.h -> svoManager.h is a
// cycle, and this class is the one that has to break it.
namespace compute::memory { class UnifiedPagePool; }

#include "rhi/resources/gpuTexture.h"

// Forward declaration to avoid full include if possible
namespace renderer {
    class renderTargetManager;
}

namespace compute::svo {

    class MeshBuilder;

    // Forward-declared rather than included: terrainCanvas.h needs
    // SvoWorldConfig from this header, so including it here would close a
    // cycle. The unique_ptr member below is why ~SvoManager() has to stay
    // out-of-line in the .cpp -- an implicit destructor here could not see the
    // complete type.
    class TerrainCanvas;

    // ── Page-table sentinels ─────────────────────────────────────────────────
    //
    // These mirror src/kernels/svo_page_state.cuh EXACTLY. That file is the
    // device-side copy and carries the reasoning; this one is what the host
    // writes into the table. They are two files because nvcc and cl.exe compile
    // different things, not because the values are allowed to differ.
    //
    // SENTINELS ARE ALLOCATED DOWNWARD FROM 0xFFFFFFFF, and the test for "is
    // this a real page index" is a single compare against the lowest one
    // (svoPageIsResident below). Do not open-code the test as a chain of
    // != comparisons: that spelling is correct only for the sentinels that
    // existed when it was written, and a state added afterwards falls through
    // as a page index and is multiplied by the page stride.

    /** @brief Represents an empty voxel space (Air). */
    static constexpr uint32_t SVO_PAGE_EMPTY    = 0xFFFFFFFF;
    /** @brief Represents a fully solid voxel space (Underground). */
    static constexpr uint32_t SVO_PAGE_SOLID    = 0xFFFFFFFE;
    /** @brief Represents an area that defers to the 2.5D heightmap for geometry. */
    static constexpr uint32_t SVO_PAGE_FALLBACK = 0xFFFFFFFD;
    /**
     * @brief Real density exists for this chunk, but it is not resident.
     *
     * The chunk's authority is its compressed bitstream in the packet
     * hierarchy; it has to be decoded into an arena page before any kernel can
     * read it. Distinct from EMPTY, and the distinction is the whole point:
     * EMPTY means "there is nothing here", COMPRESSED means "there is something
     * here and you cannot see it yet".
     *
     * A density read of a compressed chunk answers 0. That is a lie, and it is
     * confined by making residency of a job's chunks AND their halo the bake
     * pipeline's precondition. See docs/virtualVoxelPaging/design.md R2.
     */
    static constexpr uint32_t SVO_PAGE_COMPRESSED = 0xFFFFFFFC;

    /**
     * @brief A VoxelLayer's compressed bitstream covers this page, and it has
     *        NOT been unpacked into L1.
     *
     * Indistinguishable from COMPRESSED to a sampler; what differs is who wrote
     * it. COMPRESSED is the EVICTOR's word about a cell it already owned. This
     * is TOPOLOGY STAMPING's word about a cell nothing has ever made resident --
     * which is the whole of the cold-load story: a scene whose geometry lives in
     * a `.voxel` comes up with a page table full of EMPTY, EMPTY means "there
     * was never anything here", and so every scout ray skips the world and
     * nothing is ever requested. See svoLayerTopology.h.
     *
     * ⚠️ IT IS A PROMISE. Marking a page L2_AVAILABLE asserts something can
     * produce it on demand. A stamp for a sector the layer's directory does not
     * list is a request nothing can serve, and the ray that found it finds it
     * again every frame forever.
     */
    static constexpr uint32_t SVO_PAGE_L2_AVAILABLE = 0xFFFFFFFB;

    /// The lowest sentinel. New sentinels go below this and move it down.
    static constexpr uint32_t SVO_PAGE_FIRST_SENTINEL = SVO_PAGE_L2_AVAILABLE;

    /// True when @p state is a physical index into the LOD pool rather than a
    /// state. The only sanctioned way to ask.
    inline constexpr bool svoPageIsResident(uint32_t state) {
        return state < SVO_PAGE_FIRST_SENTINEL;
    }

    /// True when @p state is a sentinel, i.e. no pool read may be issued.
    inline constexpr bool svoPageIsSentinel(uint32_t state) {
        return state >= SVO_PAGE_FIRST_SENTINEL;
    }

    /// True when @p state means "geometry exists here and you cannot read it
    /// yet" -- i.e. the page is worth ASKING FOR. The scout's emit test, and
    /// deliberately NOT a residency test (rule 2: discovery answers about
    /// existence). Mirrored by svoPageIsPending() in svo_page_state.cuh.
    inline constexpr bool svoPageIsPending(uint32_t state) {
        return state == SVO_PAGE_COMPRESSED || state == SVO_PAGE_L2_AVAILABLE;
    }

    // Pinned as literals here and again in src/kernels/svo_page_state.cuh. The
    // two cannot include each other (different compilers, and the macro names
    // there collide with these constants), so matching literal asserts are what
    // stands in for a shared definition: a value can only change by two
    // deliberate edits, never by one accidental one.
    static_assert(SVO_PAGE_EMPTY      == 0xFFFFFFFFu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_SOLID      == 0xFFFFFFFEu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_FALLBACK   == 0xFFFFFFFDu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_COMPRESSED == 0xFFFFFFFCu, "device mirror in svo_page_state.cuh must agree");
    static_assert(SVO_PAGE_L2_AVAILABLE == 0xFFFFFFFBu, "device mirror in svo_page_state.cuh must agree");
    static_assert(svoPageIsResident(0u) && svoPageIsResident(SVO_PAGE_L2_AVAILABLE - 1u),
                  "a physical page index must read as resident");
    static_assert(svoPageIsSentinel(SVO_PAGE_L2_AVAILABLE) && svoPageIsSentinel(SVO_PAGE_COMPRESSED)
                  && svoPageIsSentinel(SVO_PAGE_EMPTY),
                  "every sentinel must read as a sentinel");
    static_assert(svoPageIsPending(SVO_PAGE_COMPRESSED) && svoPageIsPending(SVO_PAGE_L2_AVAILABLE)
                  && !svoPageIsPending(SVO_PAGE_EMPTY) && !svoPageIsPending(SVO_PAGE_SOLID)
                  && !svoPageIsPending(SVO_PAGE_FALLBACK),
                  "pending is exactly the 'exists but not readable' states");

    // ═══════════════════════════════════════════════════════════════════════
    // TWO CASCADE COUNTS, AND CONFUSING THEM IS A GIGABYTE
    //
    // SVO_MAX_LODS is how deep the CASCADE CHAIN goes: how many uniform-32^3
    // page tables exist, how many rings buildDrawLists() descends, how many
    // bands the feedback can name. Under the coarse-page migration a cascade
    // costs a page table over ceil(grid / 2^lod) groups, which SHRINKS BY 8x per
    // level -- so cascade 10 over the editor's 128x20x128 world is a single
    // group and a handful of bytes.
    //
    // SVO_LEGACY_LODS is how many cascades still have a PER-CHUNK MIP PAGE in
    // the parallel pools SvoManager allocates at initialize(). Those are the
    // pre-migration 32^3 / 16^3 / 8^3 pages, they are indexed by the shared
    // macro page table, and they cost maxPages * dim^3 EACH. They are what the
    // per-frame smooth-mesh path and generate_brick_mip_kernel read, and both of
    // those are hard-wired to a 32->16->8 chain.
    //
    // ⚠️ THEY ARE DELIBERATELY NOT THE SAME NUMBER ANY MORE. Deepening the
    // cascade chain to 11 while leaving them equal would allocate eight more
    // per-chunk mip pools, ask generate_brick_mip_kernel for a 0-dimension mip,
    // and index SVO_LOD_DIM out of bounds -- for cascades that have no legacy
    // representation at all, because a LOD3+ page has only ever existed as a
    // coarse group.
    // ═══════════════════════════════════════════════════════════════════════

    /**
     * @brief Cascades in the chain: LOD0 (fine) through LOD10.
     *
     * ══ WHY ELEVEN, AND WHY THE CHAIN HAD TO GET DEEPER ════════════════════
     *
     * At three cascades the coarsest page covers a 4x4x4 chunk group -- 128 m at
     * 1 m voxels -- so a mountain two kilometres away is still meshed sixteen
     * groups across. `Big.scene` at the 384 MiB geometry budget exhausted both
     * pools doing exactly that: `allocFail 2102` and `Arena: 2048/2048 slots
     * used`, with the far field consuming the residency the near field needed.
     * The chain was not too small a budget, it was too SHALLOW: there was no
     * representation cheap enough for distant geometry to fall back to.
     *
     * A cascade covers 2^lod chunks per axis (coarseGroupSpan), so cascade 10 is
     * a 1024^3 chunk group -- 32 km at 1 m voxels, which is past any world this
     * engine addresses, and is the point: the chain now bottoms out in "the
     * whole world, one page" for every grid, rather than in a fixed 128 m.
     *
     * The cost of the extra eight is close to nothing, and that is what makes
     * this a constant rather than a design: each cascade's page table is over
     * ceil(grid / 2^lod) groups, so cascades 3..10 together are under 15% of
     * cascade 2's table, and their page POOLS are a residency the config sizes
     * (see core::VoxelMemoryBudget::coarsePages).
     *
     * ⚠️ ELEVEN IS ALSO THE CEILING SEVERAL PACKINGS ALLOW, and they are checked
     * rather than assumed: the feedback wire format gives the cascade four bits
     * (core::pageIdFeedback.h), the L2 store key gives it four
     * (sectorSpace.h), and an owed-LOD mask is a uint16_t
     * (VoxelBakePipeline). A twelfth cascade fits all three; a seventeenth does
     * not, and every one of those files says so in a static_assert.
     */
    static constexpr uint32_t SVO_MAX_LODS = 11;

    /**
     * @brief Cascades with a legacy per-chunk mip page. See the block above.
     *
     * Three, forever, unless the per-frame smooth-mesh path and
     * generate_brick_mip_kernel are rewritten -- both assume a 32 -> 16 -> 8
     * chain of per-chunk mips off the shared page table, which is a different
     * thing from a cascade and always was.
     */
    static constexpr uint32_t SVO_LEGACY_LODS = 3;

    /** @brief Dimensions of a legacy per-chunk mip page at each of those LODs. */
    static constexpr uint32_t SVO_LOD_DIM[SVO_LEGACY_LODS] = { 32, 16, 8 };

    /**
     * @brief Volume in voxels (bytes) of a LEGACY per-chunk mip page.
     *
     * ⚠️ ZERO PAST SVO_LEGACY_LODS, RATHER THAN AN OUT-OF-BOUNDS READ. There is
     * no legacy page at cascade 3 and above -- those cascades exist only as
     * coarse groups, whose page is a uniform kCoarsePageBytes. A caller that
     * reaches here for a deep cascade is asking the wrong question, and a zero
     * makes the allocation it was about to size collapse to nothing instead of
     * reading past the array.
     */
    inline constexpr uint32_t getLodPageBytes(uint32_t lod) {
        return (lod < SVO_LEGACY_LODS)
             ? SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod]
             : 0u;
    }

    static_assert(SVO_LEGACY_LODS <= SVO_MAX_LODS,
                  "the legacy mip chain is a prefix of the cascade chain, never longer than it");

    // ⚠️ THE CASCADE CHAIN MUST FIT THE FEEDBACK'S NIBBLE. A packed feedback id
    // is (lod << 28) | macroIdx and 0xF is the "no chunk" sentinel, so a chain
    // that reached LOD15 would have its deepest cascade decode as sky --
    // silently, in the one path that decides what gets paged in. Asserted here
    // rather than in core/pageIdFeedback.h because that file is engine_core and
    // may not know this constant exists.
    static_assert(SVO_MAX_LODS <= core::kPageIdMaxCascades,
                  "a cascade past this aliases onto kPageIdNone -- the far field would "
                  "report itself as sky and never be requested");

    // ...and the debug palette must name every one of them, or the viewport's
    // "Page LODs" mode paints the deepest cascades a fallback grey and the one
    // view that exists to show which cascade is being requested stops being able
    // to distinguish the ones that were added last.
    static_assert(SVO_MAX_LODS <= core::kPageIdPaletteCascades,
                  "core::kPageIdCascadeColour needs a row for every cascade -- and so does "
                  "kCascadeColour in src/shaders/debug_view.hlsl, which mirrors it");

    /**
     * @brief Voxels per axis of the LEGACY per-chunk mip page at @p lod.
     *
     * The bounds-checked spelling of `SVO_LOD_DIM[lod]`, and the only one that
     * should appear with a runtime `lod`. Zero past SVO_LEGACY_LODS for the same
     * reason getLodPageBytes() is: there is no legacy page out there, and a
     * kernel handed a zero dimension launches over nothing instead of striding
     * through a pool that does not exist.
     */
    inline constexpr uint32_t getLegacyLodDim(uint32_t lod) {
        return (lod < SVO_LEGACY_LODS) ? SVO_LOD_DIM[lod] : 0u;
    }

    // Legacy constants pointing to LOD 0
    static constexpr uint32_t SVO_PAGE_DIM    = SVO_LOD_DIM[0];
    static constexpr uint32_t SVO_PAGE_VOXELS = getLodPageBytes(0); 
    static constexpr uint32_t SVO_PAGE_BYTES  = getLodPageBytes(0); 

    /**
     * @struct SvoWorldConfig
     * @brief Defines the physical dimensions and resolution of the voxel world.
     */
    struct SvoWorldConfig {
        DirectX::XMFLOAT3 worldMin; ///< Minimum world coordinates (bottom-left-back)
        DirectX::XMFLOAT3 worldMax; ///< Maximum world coordinates (top-right-front)
        uint32_t gridX;             ///< Number of macro-chunks along the X axis
        uint32_t gridY;             ///< Number of macro-chunks along the Y axis
        uint32_t gridZ;             ///< Number of macro-chunks along the Z axis

        /// Pages the UnifiedPagePool reserves for the COARSE cascades, on top of
        /// maxPages for LOD0. The coarse cascades come up on demand, after this
        /// config is read, so their capacity has to be budgeted here rather than
        /// discovered -- a cascade that finds the pool empty is disabled, not
        /// run short.
        uint32_t coarseReservePages = 16384;

        float getSizeX() const { return worldMax.x - worldMin.x; }
        float getSizeY() const { return worldMax.y - worldMin.y; }
        float getSizeZ() const { return worldMax.z - worldMin.z; }
        
        float getVoxelSizeX() const { return getSizeX() / (gridX * SVO_PAGE_DIM); }
        float getVoxelSizeY() const { return getSizeY() / (gridY * SVO_PAGE_DIM); }
        float getVoxelSizeZ() const { return getSizeZ() / (gridZ * SVO_PAGE_DIM); }
    };

    /**
     * @struct PageHandle
     * @brief CPU-side handle representing an allocated macro-chunk page.
     */
    struct PageHandle {
        uint32_t    pageIndex = 0; ///< Physical index in the memory pool
        int32_t     cx = 0, cy = 0, cz = 0; ///< Grid coordinates
        bool        isDirty = false; ///< True if the page needs mesh regeneration
    };

    /**
     * @class SvoManager
     * @brief Core manager handling GPU memory allocation for the voxel world.
     */
    class SvoManager {
    public:
        SvoManager();
        ~SvoManager();

        /**
         * @name Lifecycle
         * @{
         */
        
        /**
         * @brief Initializes the SVO memory pools and page tables.
         * @param cuda Pointer to the initialized CudaManager.
         * @param maxPages Maximum number of macro-chunks that can be allocated simultaneously.
         * @param config The physical and logical configuration of the world.
         * @return True if initialization was successful.
         */
        bool initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config);
        
        /**
         * @brief Releases all allocated CPU and GPU memory.
         */
        void destroy();
        
        /** @} */

        /**
         * @name Global Terrain Canvas (Fallback System)
         * @{
         */

        // setGlobalFallback() IS GONE, and its absence is load-bearing.
        //
        // It let any caller install an arbitrary texture as the world's 2.5D
        // surface, which is how the imported heightmap used to become the
        // ground. The fallback is now the TerrainCanvas this class owns and
        // publishes itself, in ABSOLUTE world metres; a survivor of the old
        // signature could still overwrite those handles with a normalised
        // heightfield, and the result -- terrain drawn flat at the world floor,
        // no error anywhere -- is not a failure mode worth keeping a dead
        // setter around for. Layers reach the canvas through setLayers().

        /// Metres per unit of the fallback's stored height. ONE, always, since
        /// the canvas stores absolute metres; kept because the particle and
        /// erosion paths still multiply by it. See initGlobalCanvas().
		float getGlobalHeightScale() const { return m_globalHeightScale; }

        /**
         * @brief Brings up the persistent 2D fallback terrain.
         *
         * Creates the TerrainCanvas G-buffer, shares it with CUDA, fills it from
         * whatever layer stack is registered, and publishes its height channel
         * through the getGlobalHeightmap*() accessors below -- so every existing
         * consumer of the fallback (the tile renderer, particle collision, the
         * erosion sim) sees a real canvas instead of the zero handles this used
         * to leave behind.
         *
         * MARKS EVERY COLUMN FALLBACK. That is what makes the canvas visible:
         * FALLBACK is the page-table state the 2.5D tile path draws from, and a
         * world whose table is all EMPTY draws nothing however good its canvas
         * is. Columns are taken back out of that state by promotion, not here.
         *
         * @param rtManager Where the DX12 textures come from.
         * @param resolution Canvas edge in texels; 0 means the default.
         * @return True if the canvas was created and mapped successfully.
         */
        bool initGlobalCanvas(renderer::renderTargetManager* rtManager, uint32_t resolution);

        /// The compositing stack behind the fallback. Null until
        /// initGlobalCanvas() has succeeded.
        TerrainCanvas* getTerrainCanvas() const { return m_canvas.get(); }

        /**
         * @brief Bakes a local heightmap patch into the global terrain canvas.
         *
         * BOUNDED BY THE PATCH, not by the canvas. The dispatch used to be
         * canvasRes^2 whatever was being baked; it is now the patch's own texel
         * rect, so a 200 m patch costs a 200 m launch rather than 67 million
         * threads that mostly return immediately.
         *
         * @param localHeightmap The CUDA texture object of the loaded local heightmap.
         * @param localMin Minimum world coordinates of the local patch.
         * @param localMax Maximum world coordinates of the local patch.
         * @param stream The CUDA stream to execute the baking kernel on.
         */
        void bakeHeightmap(CUtexObject localHeightmap, const DirectX::XMFLOAT3& localMin, const DirectX::XMFLOAT3& localMax, CUstream stream);

        /** @return The CUDA texture object of the global canvas for kernel reads. */
        CUtexObject getGlobalHeightmapCuda() const { return m_globalTexture; }
        CUsurfObject getGlobalHeightmapSurface() const { return m_globalSurface; }
        
        /** @return The DX12 SRV index of the global canvas for shaders. */
        uint32_t    getGlobalHeightmapSrv() const { return m_globalSrvIdx; }
        
        /** @} */

        /**
         * @name SVO Page Management
         * @{
         */

        /**
         * @brief Allocates a new macro-chunk page in the GPU pool.
         * @param cx,cy,cz Grid coordinates of the macro-chunk.
         * @return Pointer to the allocated PageHandle, or nullptr if out of memory.
         */
        PageHandle* allocPage(int32_t cx, int32_t cy, int32_t cz);
        
        /**
         * @brief Retrieves an existing page handle if it exists.
         */
        PageHandle* getPage(int32_t cx, int32_t cy, int32_t cz);

        /**
         * @brief Returns one macro-chunk's page to the pool and marks the cell
         *        EMPTY in the page table.
         *
         * The counterpart allocPage() never had. Without it the pool was a pure
         * bump allocator -- m_nextFreePageIndex only ever went up -- so a world
         * edited for long enough simply ran out, and, more visibly, a chunk that
         * had been emptied stayed RESIDENT in the page table forever.
         *
         * That second consequence is the one users see. A resident page is one
         * that "must always be visited" as far as
         * VoxelRenderManager::refreshCandidateChunks() is concerned, because a
         * page with memory behind it could contain anything -- so every chunk a
         * modifier had ever passed through went on costing a thread block per
         * frame in the meshing pre-pass, for the rest of the session, to
         * rediscover that it is empty.
         *
         * ONLY CALL THIS FOR A CHUNK KNOWN TO BE ALL AIR. The page table cannot
         * express "resident but empty"; EMPTY means the sampler returns air
         * without reading memory, so freeing a page that still holds density
         * makes that density invisible to every kernel while leaving it in the
         * pool to reappear under the next chunk that reuses the index.
         *
         * @return false when no page was allocated for these coordinates.
         */
        bool freePage(int32_t cx, int32_t cy, int32_t cz);

        /// Pages handed out and not yet returned. pageCount() is the same figure
        /// counted from the other side; they must agree.
        uint32_t pagesInUse() const;

        /**
         * @brief Appends every resident macro-chunk to @p out, sorted by macro
         *        index.
         *
         * What a modifier with an unbounded footprint is applied to. A heightmap
         * covers more chunks than the pool can hold, so "rebuild everything it
         * touches" is not expressible -- but "rebuild everything it touches that
         * is REAL" is, and is bounded by the pool. Whatever is not resident is
         * stamped by VoxelStreamer when it brings the chunk in.
         *
         */
        void collectResidentChunks(std::vector<PageHandle>& out) const;

        /**
         * @brief Detaches a page from the grid WITHOUT returning its index to
         *        the free list. Returns the orphaned index, or UINT32_MAX.
         *
         * The eviction half of streaming, and the split is the whole point.
         * freePage() does two things at once -- marks the cell EMPTY and makes
         * the index reusable -- and the second is unsafe the moment anything is
         * in flight: extraction kernels launched one or two frames ago still
         * hold that index, and allocPage() handing it straight back means the
         * new chunk's zeroing memset lands in the middle of them.
         *
         * Marking the cell EMPTY is safe immediately, because no LAUNCH ISSUED
         * FROM NOW ON can resolve to the page. So the streamer retires here, and
         * calls releasePageIndex() once enough frames have passed for the
         * launches that predate the retirement to have finished.
         */
        uint32_t retirePage(int32_t cx, int32_t cy, int32_t cz);

        /// Returns an index from retirePage() to the free list. Only call once
        /// no in-flight work can still be reading it.
        void releasePageIndex(uint32_t pageIndex);

        /**
         * @brief Marks a macro-chunk as completely solid (underground).
         */
        void markPageSolid(int32_t cx, int32_t cy, int32_t cz) const;
        
        /**
         * @brief Marks a macro-chunk to fallback to the 2.5D heightmap.
         */
        void markPageFallback(int32_t cx, int32_t cy, int32_t cz) const;

        /**
         * @brief Marks a macro-chunk's density as existing but not resident.
         *
         * What the arena calls when it evicts a page: the chunk's authority
         * moves to its compressed bitstream and the pool index stops being
         * meaningful. Distinct from freePage(), which asserts the chunk is AIR.
         * Getting the two the wrong way round is how real geometry disappears
         * permanently -- EMPTY tells every later pass there was never anything
         * there, so nothing ever asks for it to be decoded back.
         *
         * DOES NOT RELEASE THE PAGE INDEX. The caller owns that, and must not
         * release it until the encode that captured the page has completed --
         * see DensityArena, which is the only thing that should be calling this.
         */
        void markPageCompressed(int32_t cx, int32_t cy, int32_t cz) const;

        /**
         * @brief Publishes "something exists here" for a chunk NOTHING HAS EVER
         *        MADE RESIDENT -- the topology half of the page table.
         *
         * ══ WHY THIS IS A SEPARATE CALL AND NOT markPageCompressed() ══════════
         *
         * markPageCompressed() is the EVICTION path: a page that was resident
         * stops being so, and overwriting whatever is in the cell is exactly
         * right because the caller is the thing that owned it. This is the
         * DISCOVERY path, and it is called about cells whose current occupant it
         * knows nothing about. Overwriting there is a whole class of bug:
         *
         *   * over a POOL INDEX it strands a live page -- the arena still thinks
         *     it owns the slot, and every read of that chunk answers air until
         *     the slot is recycled;
         *   * over SOLID it discards a classification the voxelizer
         *     established, which is geometry changing shape for no authored
         *     reason;
         *   * over COMPRESSED it re-labels a cell the evictor owns, which moves
         *     nothing but makes the two counters lie about each other.
         *
         * So this writes over EMPTY -- the cell nobody has ever claimed, which
         * is precisely the cell a discovery pass has something to say about --
         * and over exactly one other state.
         *
         * ⚠️ ...AND OVER FALLBACK, WHICH IS NOT AN EXCEPTION BUT THE MAIN CASE.
         *
         * `initGlobalCanvas()` marks EVERY cell of EVERY column FALLBACK, so a
         * world with a terrain canvas -- which is every editor world -- has no
         * EMPTY cells at all. An "EMPTY only" stamp is therefore a no-op at
         * cascade 0 in the shipping engine, and measures as one: on
         * `Big_Vox.scene` it stamped cascades 1..10 and reported all 9,427 fine
         * cells as already claimed, leaving the near field exactly as invisible
         * as it was before the stamp existed.
         *
         * FALLBACK is not somebody's claim about this chunk. It is the canvas's
         * blanket statement that the COLUMN has no 3D density, made before any
         * layer was opened and true of the world it was made about. A layer's
         * sector directory is direct evidence to the contrary, and superseding
         * it is exactly the promotion `mark_and_compact_2d_tiles_kernel` already
         * performs the moment a page becomes pending or resident (render.cu) --
         * this only makes it happen a fault earlier, which is what discovery
         * needs in order to ask for the fault at all.
         *
         * @param state must be a PENDING state -- SVO_PAGE_COMPRESSED or
         *        SVO_PAGE_L2_AVAILABLE (svoPageIsPending()). Anything else is
         *        refused: this call cannot declare geometry solid, free a page,
         *        or hand out a pool index.
         * @return true when the cell was EMPTY and now carries @p state.
         */
        bool stampPageTopology(int32_t cx, int32_t cy, int32_t cz, uint32_t state) const;

        /**
         * @brief Takes a page index out of the pool WITHOUT binding it to a chunk.
         *
         * allocPage() couples "give me a page" to "this chunk owns it", and
         * refuses coordinates outside the grid because a page nothing can look
         * up is an invisible leak. Both are right for the chunk-owns-a-page
         * model and both are exactly wrong for an arena, where a SLOT owns the
         * page for life and chunks move through slots.
         *
         * So this is the raw half: a page index, zeroed in every LOD pool, with
         * no entry in the page map and no page-table write. The caller owns it
         * until destroy() -- there is deliberately no counterpart that hands one
         * back, because an arena's pages are reserved once at startup and a
         * release path would only add the early-reuse hazard (R3) that owning
         * them for life exists to avoid.
         *
         * @param stream where the zeroing memsets are issued.
         * @return the index, or UINT32_MAX when the pool is exhausted.
         *
         * ⚠️ THE FIRST CALL TAKES THE POOL. See isPoolArenaOwned() below.
         */
        uint32_t reservePageIndex(CUstream stream);

        /**
         * @brief True once an arena has reserved pages, and therefore owns them.
         *
         * ── WHY THIS IS DERIVED AND NOT SET ─────────────────────────────────
         *
         * Two allocators over one pool is the failure this shift existed to
         * remove, and it is silent: allocPage() hands out an index an arena slot
         * already holds for life, two chunks write the same 32 KiB, and what you
         * see is one chunk's geometry standing in another chunk -- somewhere
         * else in the world, some minutes later, with nothing connecting it to
         * the allocation that caused it.
         *
         * A flag somebody has to remember to set is not a fix for that; the
         * whole point is that the mistake is one of forgetting. So ownership is
         * a CONSEQUENCE of reserving: the first reservePageIndex() takes the
         * pool, and from then on allocPage(), freePage() and retirePage() refuse
         * and say why. They are not merely unnecessary under an arena -- each of
         * them is actively wrong, and each is unreachable in code that has been
         * migrated, so a refusal here means something was missed.
         *
         * The refusal is the safe direction in both halves: allocPage() already
         * returns null on pool exhaustion and every caller handles it, and
         * freePage()/retirePage() failing leaves a page allocated, which costs
         * memory rather than correctness.
         */
        bool isPoolArenaOwned() const { return m_poolArenaOwned; }

        /**
         * @brief Points a macro-chunk at an ALREADY-ALLOCATED page.
         *
         * The inverse of markPageCompressed(), and the other half of what makes
         * a density arena possible: allocPage() couples "give me a page" to
         * "this chunk now owns it", which is exactly the coupling an arena has
         * to break. An arena slot owns its page for life and chunks move
         * THROUGH slots, so bringing a chunk back needs a way to re-point the
         * table without allocating anything.
         *
         * @param pageIndex a physical pool index the caller already owns. NOT a
         *        sentinel -- use markPageEmpty/Solid/Fallback/Compressed for
         *        those. Rejected if out of range, because a sentinel passed here
         *        would be written into the table as if it were an index and the
         *        distinction is the only thing keeping the sampler honest.
         *
         * @param announceNewDensity whether this fault-in may enter the
         *        "chunks that gained density" queue -- i.e. whether it may cause
         *        a MESH to be baked. See announceChunkMeshable() for why this is
         *        the caller's decision and not this function's.
         *
         *        FALSE for a page brought in only so a neighbour's marching-cubes
         *        cells can read ACROSS it. That page is density the mesher
         *        samples, not geometry anybody asked to see, and queueing it is
         *        what turns one bake into a spreading wave of them.
         *
         *        It is ANDed with the COMPRESSED test below, never substituted
         *        for it: a caller passing true still does not re-announce a chunk
         *        that is merely coming home.
         *
         * @return false if the coordinates are outside the grid, or @p pageIndex
         *         is not a valid page.
         */
        bool setPageIndexForChunk(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex,
                                  bool announceNewDensity = true);

        /**
         * @brief Puts a chunk on the "gained density" queue WITHOUT touching the
         *        page table.
         *
         * ══ WHY AN ANNOUNCEMENT IS NOW SEPARABLE FROM A FAULT-IN ═══════════════
         *
         * Every other producer of that queue is a table write, because until now
         * the two questions had the same answer: a chunk got a page exactly when
         * somebody wanted to look at it. Under the bake pipeline's +1 voxel
         * overlap they came apart. VoxelBakePipeline::acquireResidency() faults
         * in each job chunk's POSITIVE neighbours so the mesher can sample gx+1
         * across the boundary (§0.7.3) -- and those neighbours were then queued
         * for meshing themselves, each dragging its own eight-neighbour halo in
         * behind it, out of density nobody had asked to see.
         *
         * So residency and bakeability are now two decisions. A boundary sample
         * takes the page and announces nothing; whoever genuinely wants the chunk
         * calls this. DensityPager holds the flag that makes the second one
         * arrive even when the first got there first -- see m_slotOwesAnnounce,
         * without which a chunk faulted in as a neighbour and wanted later would
         * be AlreadyResident forever and never bake at all.
         *
         * Idempotent as far as the consumer is concerned: the queue carries
         * duplicates by design and VoxelRenderManager::primeCacheFromNewDensity()
         * filters them. It does NOT bump the table version, because nothing about
         * the table changed.
         */
        void announceChunkMeshable(int32_t cx, int32_t cy, int32_t cz) const;

        /**
         * @brief Zeroes one already-allocated page's density in @p lod's pool.
         *
         * The counterpart to Voxelizer::rebuildChunksFromHeightmap(): it is what
         * restores a chunk to bare *nothing* in a world that has no heightmap to
         * restore it to. Before this existed the only base field was a terrain
         * surface, which is why every write path refused to run without one --
         * see RockModifierSystem::rebuildAndRestamp().
         *
         * @param pageIndex Physical pool index from PageHandle, NOT a page-table
         *                  state. Passing SVO_PAGE_EMPTY/SOLID/FALLBACK here
         *                  would compute an offset far outside the pool, so the
         *                  bound is checked rather than assumed.
         */
        void clearPage(uint32_t pageIndex, uint32_t lod, CUstream stream) const;

        /**
         * @brief THE NUKE. Returns the storage to the state initialize() left it
         *        in: every LOD pool zeroed, every page-table entry EMPTY, every
         *        page handle dropped and the pool's bump allocator rewound.
         *
         * This is the only path that reclaims pages. allocPage() bumps
         * m_nextFreePageIndex and nothing ever gives an index back, so without
         * this a world that has been edited enough simply runs out -- and a
         * chunk that was allocated once stays a meshing candidate forever, which
         * is what leaves geometry on screen after the thing that put it there is
         * gone (see VoxelRenderManager::refreshCandidateChunks).
         *
         * SYNCHRONISATION IS THE CALLER'S. The pools are read by extraction
         * kernels and, through them, by DX12. This issues its memsets on
         * @p stream and does not fence: call it from an orchestrator that has
         * already made the GPU idle. compute::SimulationEngine::clearVoxelWorld()
         * is that orchestrator.
         */
        void clearAll(CUstream stream);

        /** @} */

        /**
         * @name GPU Synchronization
         * @{
         */

        /**
         * @brief Flushes the entire CPU shadow page table to the GPU.
         */
        void flushTableToGPU(CUstream stream);
        
        /**
         * @brief Flushes only the recently modified page table entries to the GPU.
         */
        void flushUpdatesToGPU(CUstream stream);

        /** @} */

        /**
         * @name Getters & Metadata
         * @{
         */

        CUdeviceptr getPageTable() const { return m_devicePageTable; }
        const uint32_t* getHostPageTable() const { return m_hostPageTable; }

        // ═══════════════════════════════════════════════════════════════════
        // THE COARSE CASCADES -- THEIR OWN TABLES, THEIR OWN POOLS
        //
        // A LOD1 page covers a 2x2x2 chunk group and a LOD2 page a 4x4x4 one,
        // at 2 m and 4 m steps, and every page is the same 32^3. So a coarse
        // cascade is indexed by GROUP, over a grid of ceil(gridN / 2^lod)
        // groups -- a different index space from the macro index, which is why
        // it needs a table of its own rather than a second reading of this one.
        //
        // ⚠️ SEPARATE POOLS ARE THE DECISION, NOT AN OPTIMISATION. Keeping the
        // "one page index addresses all three pools" identity would reserve a
        // 32 KiB LOD1 page for all eight chunks of every group and a LOD2 page
        // for all sixty-four -- 768 MiB against 292 MiB at 8,192 slots, of
        // which 476 MiB is never read. coarsePoolComparison() has that
        // arithmetic and CoarsePageSpaceTest asserts the difference.
        //
        // ⚠️ AND THEY ARE DORMANT UNTIL initializeCoarseCascade() IS CALLED.
        // Everything below answers for the LEGACY layout until then --
        // samplingFor() hands back the shared table, the parallel m_lodPools
        // and SVO_LOD_DIM -- so an engine that has not brought the coarse pager
        // up behaves exactly as it did before any of this existed. That
        // fallback is what lets the migration land a piece at a time instead of
        // in the half-migrated state §0.8.5 warns is unrecoverable.
        // ═══════════════════════════════════════════════════════════════════

        /**
         * @brief Brings up one coarse cascade's page table and page pool.
         *
         * @param lod       1 or 2. LOD0 is the fine cascade and is never coarse.
         * @param pageCount Pages the cascade's pool holds -- its RESIDENCY, and
         *        deliberately NOT the group count. Full residency is what this
         *        design exists to avoid: LOD1 over the editor's 128x20x128 grid
         *        is 64x10x64 groups = 1.28 GiB. The pool is sized like the fine
         *        arena, by what is being looked at, and CoarsePager pages groups
         *        through it on demand.
         *
         * The table is filled with SVO_PAGE_COMPRESSED rather than EMPTY, and
         * that polarity is load-bearing: EMPTY means "there is nothing here and
         * never was", which tells the sampler to answer air and tells nothing to
         * ever ask for the group. COMPRESSED means "there is something here and
         * you cannot see it yet", which is exactly true of a coarse group that
         * has not been evaluated -- its density is a pure function of the CSG
         * stack and can be produced whenever somebody wants it.
         */
        bool initializeCoarseCascade(uint32_t lod, uint32_t pageCount);

        /// True once @p lod has a table and a pool. False for LOD0 always -- the
        /// fine cascade is not one of these.
        bool coarseCascadeReady(uint32_t lod) const {
            return lod > 0 && lod < SVO_MAX_LODS && m_coarsePool[lod] != 0;
        }

        /// The cascade's page table, in GROUP order. Zero when dormant.
        CUdeviceptr getCoarsePageTable(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? m_coarseDeviceTable[lod] : 0;
        }

        /// The cascade's page pool: pageCount * 32768 bytes. Zero when dormant.
        CUdeviceptr getCoarsePool(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? m_coarsePool[lod] : 0;
        }

        uint32_t getCoarseGridX(uint32_t lod) const { return dimOf(lod, 0); }
        uint32_t getCoarseGridY(uint32_t lod) const { return dimOf(lod, 1); }
        uint32_t getCoarseGridZ(uint32_t lod) const { return dimOf(lod, 2); }

        /// Pages the cascade's pool holds. Zero when dormant.
        uint32_t getCoarsePageCount(uint32_t lod) const {
            return (lod < SVO_MAX_LODS) ? m_coarsePageCount[lod] : 0;
        }

        /**
         * @brief Everything a kernel needs in order to sample one cascade.
         *
         * ══ THE MIGRATION, FROM THE CONSUMER'S SIDE, IS THIS STRUCT ═══════════
         *
         * getVoxelDensityLOD() already takes (pageTable, pool, gridX/Y/Z, dim)
         * and derives everything from them -- so under the migration the SAMPLER
         * DOES NOT CHANGE AT ALL. Only what is handed to it does: the cascade's
         * own table, its own pool, its grid measured in GROUPS, and a stride of
         * a constant 32 instead of a per-cascade 32/16/8.
         *
         * That is why the migrated form is simpler than the one it replaces, and
         * why this is one accessor rather than a change at each of the eight
         * launch sites. A site that resolves its arguments itself is a site that
         * can disagree with the others, which is the failure coarsePageSpace.h
         * opens by describing: not a crash, real geometry standing where nobody
         * authored it.
         *
         * ⚠️ THE GLOBAL VOXEL COORDINATE PASSED IN IS UNCHANGED BY THE
         * MIGRATION, which is the fact the whole exercise turns on. At cascade l
         * the world is `gridX * (32 / 2^l)` voxels across before and
         * `ceil(gridX / 2^l) * 32` after, and those are the same span at the
         * same step. Callers keep computing exactly the coordinates they already
         * computed. See coarsePageSpace.h and its exhaustive cross-check.
         */
        struct LodSampling {
            CUdeviceptr pageTable = 0;
            CUdeviceptr pool      = 0;
            uint32_t gridX = 0, gridY = 0, gridZ = 0;

            /// Voxels per axis in a page: 32 once migrated, SVO_LOD_DIM[lod]
            /// while the cascade is dormant.
            uint32_t dim = 0;

            /// True when this is the migrated (uniform 32^3, own table) form.
            /// For a caller that has to know which index space it is in -- the
            /// bake pipeline keys its coarse work on GROUPS when this is set and
            /// on chunks when it is not.
            bool coarse = false;

            // ══════════════════ RULE 4: THE PLUG CHAIN ══════════════════
            //
            // Every cascade COARSER than this one, on the device, as an array of
            // `SvoParentCascade` (svo_sampler.cuh). The mesher walks it when a
            // sample lands in a chunk whose own page is not readable, and meshes
            // the finest resident ancestor's density INSIDE THAT CHUNK'S OWN
            // CELLS -- a plug, sized and placed for the hole it fills.
            //
            // ⚠️ IT BELONGS ON THE SAMPLING RATHER THAN ON THE CALL, because
            // samplingFor() is already the one answer to "how do I read cascade
            // l", and the estimate, the extraction and the generation must all
            // read a cell identically or the VRAM governor is promised a vertex
            // count it does not get. One struct threaded through all three is
            // what makes that true by construction.
            //
            // Zero and 0 when nothing coarser is up, which is the pre-rule-4
            // behaviour exactly -- the sampler's fast path is the same
            // instruction sequence it always was.
            CUdeviceptr parents = 0;
            uint32_t    parentCount = 0;
        };

        LodSampling samplingFor(uint32_t lod) const;

        /**
         * @brief Rebuilds the per-cascade plug chains on the device.
         *
         * Call once a tick, before anything meshes. Cheap: eleven arrays of at
         * most eleven 40-byte entries, uploaded unconditionally.
         *
         * %s UNCONDITIONALLY RATHER THAN WHEN SOMETHING MOVED, for the reason
         * SvoScout::dispatch() gives about its own table: the alternative is
         * tracking every event that can change a pool pointer -- a cascade
         * brought up, a world cleared, a pool reallocated by a settings change --
         * and a stale pointer here is a kernel reading freed device memory. Half
         * a kilobyte of PCIe traffic a tick is not worth that class of bug.
         */
        void refreshParentChains(CUstream stream);

        /**
         * @brief Takes a coarse page out of @p lod's pool, zeroed, bound to
         *        nothing.
         *
         * The coarse twin of reservePageIndex(), and it exists for the same
         * reason: a CoarsePager slot owns its page for life and groups move
         * THROUGH slots, so "give me a page" must not be coupled to "this group
         * owns it". There is deliberately no counterpart that hands one back.
         */
        uint32_t reserveCoarsePageIndex(uint32_t lod, CUstream stream);

        /// Points @p groupIndex at an already-reserved coarse page. Refuses a
        /// sentinel or an out-of-pool index for the same reason
        /// setPageIndexForChunk() does: the bound is the only thing separating
        /// a page index from a page state.
        ///
        /// ⚠️ ANNOUNCES NOTHING. drainChunksWithNewDensity() is a queue of
        /// MACRO indices consumed by the geometry cache's priming scan, and a
        /// group index is not one -- feeding it a group would prime some
        /// unrelated chunk. Coarse bakes are scheduled by the bake pipeline
        /// from the group's own dirty set instead.
        bool setCoarsePageIndex(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex);

        /// Marks a coarse group's density as existing but not resident. What the
        /// coarse arena calls on eviction -- and, unlike the fine cascade, it is
        /// always true rather than conditionally so: a coarse page is CSG
        /// re-evaluated, so it can always be produced again.
        void markCoarsePageCompressed(uint32_t lod, uint32_t groupIndex);

        /**
         * @brief The coarse twin of stampPageTopology().
         *
         * Same "never over a pool index, never over SOLID/FALLBACK" rule, and
         * one deliberate difference: a coarse cell that is already COMPRESSED
         * MAY be re-stamped L2_AVAILABLE.
         *
         * ⚠️ AND THAT ASYMMETRY IS THE WHOLE REASON THIS EXISTS. A coarse
         * table initialises to COMPRESSED everywhere -- "the CSG stack can
         * produce this group whenever you ask" -- which is true of a procedural
         * world and is a LIE about a group whose only geometry is a frozen
         * layer's. Asking the CSG for that group returns air, the group is
         * published resident-and-empty, and the far field is then permanently
         * blank with every counter reading normal. Re-labelling the cell
         * L2_AVAILABLE is what routes the fill to the layer's own bitstream
         * instead. See CoarsePager::decodeGroup().
         *
         * The reverse is refused: nothing may quietly downgrade an
         * L2_AVAILABLE cell back to COMPRESSED.
         */
        bool stampCoarseTopology(uint32_t lod, uint32_t groupIndex, uint32_t state);

        /// Copies @p lod's changed table entries to the device. Same dirty-span
        /// discipline as flushTableToGPU(), and for the same reason: the coarse
        /// pager flushes once per group made resident.
        void flushCoarseTableToGPU(uint32_t lod, CUstream stream);

        /// Zeroes one coarse page. Called before a fill so the evaluation writes
        /// over nothing but zeros -- csg_eval_chunk_kernel writes only the
        /// voxels its program touches.
        void clearCoarsePage(uint32_t lod, uint32_t pageIndex, CUstream stream) const;

        /// The coarse table entry for a group, for tests and diagnostics.
        uint32_t coarsePageState(uint32_t lod, uint32_t groupIndex) const;

        /**
         * @brief Counter bumped on every change to the CPU shadow page table.
         *
         * Lets consumers cache work derived from the table's topology (which
         * macro-chunks can produce surface geometry, for instance) and rebuild it
         * only when the world actually changes, rather than every frame.
         *
         * ⚠️ USELESS AS A CACHE KEY ONCE AN ARENA OWNS THE POOL, and that is not
         * a defect in it -- it is the honest answer to the question it is asked.
         * Before the pager, "the table changed" meant a page was allocated or
         * freed: rare, a few times a second. With the pager it also means a chunk
         * moved into or out of an arena slot, which happens dozens of times per
         * FRAME and is not a change to what the world contains at all. A consumer
         * keyed on this therefore re-derives everything every frame forever. Use
         * drainChunksWithNewDensity() for "what became meshable", which is the
         * question the version was standing in for.
         */
        uint64_t getTableVersion() const { return m_tableVersion; }

        /**
         * @brief Takes the list of chunks that GAINED density since the last
         *        call, and says whether the list can be trusted to be complete.
         *
         * ══ WHY A QUEUE AND NOT A VERSION NUMBER ═══════════════════════════════
         *
         * The consumer is the geometry cache's priming scan, whose job is to
         * notice density that no edit announced -- terrain voxelised before the
         * first tick, a scene loaded with rocks in it, a chunk the streamer just
         * faulted in. It used to do that by walking the ENTIRE grid whenever
         * getTableVersion() moved. Under the pager the version moves every frame,
         * so a 256x128x256 world walked eight million entries per frame to find
         * the forty that had changed.
         *
         * This is those forty. O(changes) instead of O(world), exact rather than
         * conservative, and -- the part the version could not express at all --
         * it is only appended to by transitions that make a chunk MESHABLE.
         *
         * ⚠️ AN EVICTION IS NOT AN EVENT HERE. markPageCompressed() writes the
         * table and bumps the version and appends NOTHING, because a chunk
         * leaving an arena slot has not changed what it contains: its geometry is
         * still correct and re-baking it produces identical vertices. That
         * asymmetry is the whole point -- with it, a full arena's normal churn
         * costs the bake queue nothing.
         *
         * ⚠️ ...AND NEITHER IS THE FAULT-IN THAT UNDOES IT. Shift 16 wrote the
         * sentence above and implemented only half of it: setPageIndexForChunk()
         * announced unconditionally, so a chunk evicted and decoded back was
         * silent on the way out and loud on the way in. A full arena's churn
         * therefore cost the bake queue everything -- ~200 announcements a
         * frame, each expanded into an eight-neighbour halo at three cascades,
         * for density that did not change. It is now conditioned on the previous
         * page state; see setPageIndexForChunk().
         *
         * @param out  cleared and filled with macro indices. May contain
         *        duplicates: de-duplicating would need a set per frame, and the
         *        consumer already has to look each one up.
         * @return TRUE when the queue overflowed or the world was wiped, meaning
         *         the caller must fall back to a full scan this once. A consumer
         *         that ignores the return value silently misses chunks -- which
         *         is a hole in the world, so it is a return value rather than a
         *         flag to query.
         */
        bool drainChunksWithNewDensity(std::vector<uint32_t>& out);

        /// Makes the next drainChunksWithNewDensity() report a full rescan. For
        /// a consumer that has just thrown away everything it derived from the
        /// table and cannot be told about it by a delta -- the geometry cache
        /// being rebuilt at a new pool size, for instance.
        void requestDensityRescan() {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_newDensity.clear();
            m_newDensityResync = true;
        }
        
        /**
         * @brief Retrieves the voxel memory pool for a specific LOD level.
         */
        /// The LEGACY per-chunk mip pool for @p lod. Zero past SVO_LEGACY_LODS,
        /// because a deep cascade has no per-chunk page -- ask samplingFor() or
        /// getCoarsePool() for those.
        CUdeviceptr getVoxelPool(uint32_t lod = 0) const { return (lod < SVO_LEGACY_LODS) ? m_lodPools[lod] : 0; }

        uint32_t getMaxPages() const { return m_maxPages; }
        bool pageExists(int32_t cx, int32_t cy, int32_t cz) const;
        uint32_t pageCount() const;
        
        const SvoWorldConfig& getWorldConfig() const { return m_config; }
        uint32_t getGridX() const { return m_gridX; }
        uint32_t getGridY() const { return m_gridY; }
        uint32_t getGridZ() const { return m_gridZ; }

        /** @} */

    private:
        struct PageUpdateCmd {
            uint32_t macroIdx;
            uint32_t pageIndex;
        };

        static uint64_t encodeKey(int32_t cx, int32_t cy, int32_t cz) {
            return ((uint64_t)(cx & 0x1FFFFF))
                 | ((uint64_t)(cy & 0x1FFFFF) << 21)
                 | ((uint64_t)(cz & 0x1FFFFF) << 42);
        }

    private:
        CudaManager* m_cuda    = nullptr;
        SvoWorldConfig m_config;
        
        // Parallel per-chunk mip pools, LEGACY LODS ONLY -- see the block over
        // SVO_LEGACY_LODS. Sizing these by SVO_MAX_LODS would allocate eight
        // more pools for cascades that have never had a per-chunk page.
        CUdeviceptr  m_lodPools[SVO_LEGACY_LODS] = { 0 };
        size_t       m_lodCapacities[SVO_LEGACY_LODS] = { 0 };
        
        uint32_t     m_nextFreePageIndex = 0;
        uint32_t     m_maxPages = 128 * 128;

        // Indices returned by freePage(), reused before m_nextFreePageIndex is
        // bumped again. A vector used as a stack rather than a queue on purpose:
        // the most recently freed page is the one most likely to still be in
        // cache, and nothing here cares about fairness between indices.
        std::vector<uint32_t> m_freePages;

        // Indirection Table
        uint32_t* m_hostPageTable   = nullptr; 
        CUdeviceptr  m_devicePageTable = 0;       
        uint32_t     m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        size_t       m_tableSizeBytes  = 0;
        // mutable: markPageSolid/markPageFallback are const but do edit the table.
        mutable uint64_t m_tableVersion = 0;

        // ====================================================================
        // THE HALF-OPEN RANGE OF ENTRIES THE DEVICE COPY HAS NOT SEEN YET.
        //
        // flushTableToGPU() used to copy the whole table every time, which was
        // affordable while the callers were "an edit" and "a streaming tick" --
        // one flush each, a few times a second. DensityPager::makeResident()
        // flushes PER CHUNK, so with the pager on and a streaming budget of 48
        // chunks a tick that became 48 copies of 1.3 MiB per tick, every tick,
        // for a total of 192 changed bytes.
        //
        // Empty is expressed as begin > end (the initial UINT32_MAX / 0), so a
        // flush with nothing dirty costs a comparison and no driver call at all.
        // Kept as indices rather than bytes because every writer already has the
        // macro index in hand and none of them has an offset.
        // ====================================================================
        mutable size_t m_dirtyBegin = SIZE_MAX;
        mutable size_t m_dirtyEnd   = 0;

        /// Set by the first reservePageIndex() and never cleared except by
        /// destroy(). See isPoolArenaOwned() for why this is derived rather than
        /// configured.
        bool m_poolArenaOwned = false;

        // ── The coarse cascades' storage. Index 0 is unused throughout. ──────
        //
        // The grid dimensions are computed for EVERY cascade at initialize(),
        // whether or not the cascade is ever brought up, because they are pure
        // arithmetic over the chunk grid and samplingFor() must be able to
        // answer without a null check per field. The pools and tables are the
        // part that costs memory, and those are allocated only on demand.
        uint32_t    m_coarseGrid[SVO_MAX_LODS][3] = {};
        uint32_t*   m_coarseHostTable[SVO_MAX_LODS]   = { nullptr };
        CUdeviceptr m_coarseDeviceTable[SVO_MAX_LODS] = { 0 };
        size_t      m_coarseTableCells[SVO_MAX_LODS]  = { 0 };
        CUdeviceptr m_coarsePool[SVO_MAX_LODS]        = { 0 };
        uint32_t    m_coarsePageCount[SVO_MAX_LODS]   = { 0 };
        uint32_t    m_coarseNextPage[SVO_MAX_LODS]    = { 0 };

        // ── THE ONE DENSITY ALLOCATION ──────────────────────────────────────
        //
        // One region of uniform 32 KiB pages behind LOD0 and every coarse
        // cascade. m_lodPools[0] and m_coarsePool[lod] are CACHED COPIES of its
        // base, kept so that every existing `base + index * 32768` call site
        // stays correct without an edit.
        //
        // ⚠️ m_lodPools[1] AND m_lodPools[2] ARE NOT IN IT. Those are the legacy
        // per-chunk mips at 16^3 and 8^3 -- 4096 and 512 bytes a page -- and a
        // uniform 32 KiB pool would waste 8x and 64x on them.
        std::unique_ptr<memory::UnifiedPagePool> m_unifiedPool;

        /// LOD0's pages, taken in one block at bring-up.
        ///
        /// ⚠️ TAKEN FIRST, AND THAT IS LOAD-BEARING. A LOD0 page index also
        /// indexes m_lodPools[1] and m_lodPools[2], which are sized for maxPages
        /// -- so a LOD0 page numbered past maxPages would address those two pools
        /// out of bounds. Claiming the block up front makes 0..maxPages-1 LOD0's
        /// by construction rather than by the order the pagers happen to start.
        std::vector<uint32_t> m_lod0Reserve;

        /// Each coarse cascade's pages, taken when the cascade comes up.
        std::vector<uint32_t> m_coarseReserve[SVO_MAX_LODS];

        /// Rule 4's plug chains: for each base cascade, the cascades above it,
        /// on the device. See LodSampling::parents.
        CUdeviceptr m_dParentChain[SVO_MAX_LODS]      = { 0 };
        uint32_t    m_parentChainCount[SVO_MAX_LODS]  = { 0 };

        /// Per-cascade half-open dirty span, exactly as m_dirtyBegin/End is for
        /// the fine table. Empty is begin > end.
        mutable size_t m_coarseDirtyBegin[SVO_MAX_LODS] = {};
        mutable size_t m_coarseDirtyEnd[SVO_MAX_LODS]   = {};

        uint32_t dimOf(uint32_t lod, uint32_t axis) const {
            return (lod < SVO_MAX_LODS) ? m_coarseGrid[lod][axis] : 0;
        }

        /// Fills m_coarseGrid from the chunk grid. Called by initialize(); split
        /// out so the ceil division lives beside nothing else.
        void computeCoarseGrids();

        void markCoarseEntryDirty(uint32_t lod, size_t cell) const {
            if (cell < m_coarseDirtyBegin[lod]) m_coarseDirtyBegin[lod] = cell;
            if (cell + 1 > m_coarseDirtyEnd[lod]) m_coarseDirtyEnd[lod] = cell + 1;
        }

        /// Widens the dirty range to include @p macroIdx. Every write to
        /// m_hostPageTable must go through this, which is why it takes the index
        /// the writers already computed rather than deriving one.
        void markTableEntryDirty(size_t macroIdx) const {
            if (macroIdx < m_dirtyBegin) m_dirtyBegin = macroIdx;
            if (macroIdx + 1 > m_dirtyEnd) m_dirtyEnd = macroIdx + 1;
        }

        /// For the wholesale rewrites -- initialisation and clearWorld().
        void markWholeTableDirty() const {
            m_dirtyBegin = 0;
            m_dirtyEnd   = (size_t)m_gridX * m_gridY * m_gridZ;
        }

        // ====================================================================
        // CHUNKS THAT GAINED DENSITY -- see drainChunksWithNewDensity().
        //
        // Appended to by allocPage(), setPageIndexForChunk() and
        // markPageSolid(), which are the three transitions after which a chunk
        // can produce a surface it could not produce before. Deliberately NOT by
        // markPageCompressed(), freePage() or retirePage().
        // ====================================================================

        /// Bound on the queue. Past it the entries are dropped and a full rescan
        /// is owed instead -- which is cheaper than the scan it replaces only
        /// while the list is short, and a consumer that has stopped draining
        /// (the geometry cache turned off) would otherwise grow it without
        /// limit. One chunk per entry, so this is a quarter of a megabyte.
        static constexpr size_t kMaxNewDensityQueued = 65536;

        /// mutable for the same reason m_tableVersion is: markPageSolid() is a
        /// const member that does change the table, and a chunk becoming SOLID
        /// is exactly a chunk gaining density.
        mutable std::vector<uint32_t> m_newDensity;

        /// Set when the queue overflowed or the world was wiped. Cleared by the
        /// drain that reports it.
        mutable bool m_newDensityResync = false;

        void noteChunkGainedDensity(uint32_t macroIdx) const {
            if (m_newDensityResync) return;              // a rescan is already owed
            if (m_newDensity.size() >= kMaxNewDensityQueued) {
                m_newDensity.clear();
                m_newDensityResync = true;
                return;
            }
            m_newDensity.push_back(macroIdx);
        }

        // Global Canvas Resources
        std::unique_ptr<TerrainCanvas> m_canvas;
        float m_globalHeightScale = 0.0f;
        rhi::gpuTexture* m_globalHeightmap = nullptr;
        CUexternalMemory m_extMemHeightmap = nullptr;
        CUmipmappedArray m_mipArrayHeightmap = nullptr;
        CUsurfObject     m_globalSurface = 0;
        CUtexObject      m_globalTexture = 0;
        uint32_t         m_globalSrvIdx = 0;

        // Update Queue
        std::vector<PageUpdateCmd> m_updateQueue;
        CUdeviceptr m_deviceUpdateQueue = 0;
        uint32_t    m_maxUpdates = 16384; 

        std::unordered_map<uint64_t, PageHandle> m_pages;
        mutable std::mutex m_mutex;
    };

} // namespace compute::svo