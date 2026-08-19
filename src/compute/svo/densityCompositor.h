#pragma once
/**
 * @file densityCompositor.h
 * @brief The pass that fills a global chunk: substrate, then the CSG stack, then
 *        every VoxelLayer that reaches it.
 *
 * ============================================================================
 * THE GLOBAL ARENA IS A CANVAS, AND THIS IS WHAT PAINTS IT
 * ============================================================================
 *
 * Before this existed, a global page had exactly one producer -- the CSG stack --
 * and `DensityPager`'s regenerator was a direct call into `RockModifierSystem`.
 * That made the arena's central invariant true by accident: every page could be
 * rebuilt, so a page could be discarded on eviction and re-derived on the way
 * back in, and `WriteSource::Procedural` meant what it said.
 *
 * "Voxelize Procedural Layer" broke the invariant rather than the code. It
 * migrated a layer's density into the arena and destroyed the expression that
 * produced it, so those pages became irreproducible -- and an arena holding
 * irreproducible data needs an encode before every eviction, a tier to encode
 * INTO, a guard on every repaint path, and a special case in the streamer's
 * coverage filter. Shift 22 built all four. They were all consequences of one
 * missing idea.
 *
 * The idea is that the layer keeps its own density (voxelLayer.h) and the global
 * page is OUTPUT:
 *
 *     zero  ->  substrate  ->  CSG stack  ->  blend each VoxelLayer
 *
 * Every input outlives the primitives, so the output is reproducible again and
 * the four special cases go away rather than being maintained.
 *
 * ============================================================================
 * ⚠️ THIS IS THE REGENERATOR. IT MUST BE TOTAL AND IT MUST BE DETERMINISTIC.
 * ============================================================================
 *
 * `DensityPager::setRegenerator()` is the contract that makes discarding safe:
 * `allowsDiscard()` is DEFINED as "a regenerator is installed", so installing
 * this is also the statement that any page may be thrown away. Two properties
 * follow and neither is optional:
 *
 *   * TOTAL -- it must produce the right answer for any chunk, in any order,
 *     with nothing else resident. It may not read the global arena, because the
 *     chunk it is filling is the only page it is allowed to touch.
 *
 *   * DETERMINISTIC -- re-running it must reproduce the same bytes.
 *     `RegeneratedEditTest::ADiscardedChunkIsRebuiltByteForByte` asserts this
 *     for the CSG half against a whole page; the layer half is a decode of
 *     immutable bytes, which is deterministic by construction.
 *
 * ⚠️ AND IT RUNS INSIDE `makeResident()`. The pager is mid-acquire: it has taken
 * a slot, zeroed the page and not yet published it. So nothing here may call
 * back into the global pager, and nothing here may take a global arena slot --
 * which is exactly why a layer's pages live in the layer's own cache and not in
 * the arena. The one shared resource is the CUDA stream, and everything is
 * issued on the caller's.
 *
 * ============================================================================
 * ⚠️ LAYERS COMPOSITE AFTER THE WHOLE CSG STACK. THIS IS THE LANDING'S ONE
 *    KNOWN ORDERING GAP, AND IT IS WRITTEN DOWN RATHER THAN DISCOVERED.
 * ============================================================================
 *
 * A layer carries the `order` its procedural ancestor had, and layers composite
 * among themselves in that order. But they all composite after the CSG stack,
 * so a voxelized layer at order 1 lands ABOVE a live procedural layer at order
 * 2 rather than below it. For Union that is invisible; for a live Subtract above
 * a voxelized layer it is not -- the subtraction no longer cuts the layer.
 *
 * Fixing it properly means splitting the CSG evaluation at the layer's order,
 * which means compiling two programs per chunk, and `CSG_OP_PUSH_LAYER` (== 7,
 * reserved in csgContracts.h since the tree was written, "a frozen voxel layer
 * sampled through the page table") is where it goes: a layer becomes a LEAF in
 * the expression and the compiler's existing stack ordering handles it for free,
 * with no separate pass at all. That is the destination. This is the landing
 * that makes the ownership real, and it stops short of the interpreter.
 */

#include "compute/cudaManager.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelLayer.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    struct DensityCompositorStats {
        uint64_t chunksComposited = 0;  ///< regenerate() calls that produced a page
        uint64_t csgEvaluations   = 0;  ///< ...of which ran the CSG stack
        uint64_t layerBlends      = 0;  ///< layer-into-chunk composite launches
        uint64_t layerMisses      = 0;  ///< a covering layer had no page for the chunk
        uint64_t layerRefusals    = 0;  ///< ...or its cache would not give one up

        /// Chunks whose only contribution was a layer -- the population that did
        /// not exist before this class and that shift 22 could not serve at all.
        uint64_t layerOnlyChunks  = 0;
    };

    /**
     * @brief Fills one global chunk from every source the world has.
     *
     * Installed as `DensityPager`'s regenerator. Owns no residency of its own:
     * the CSG half is `RockModifierSystem`'s and the layer half is each layer's
     * own cache.
     */
    class DensityCompositor {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* rocks,
                        VoxelLayerRegistry* layers);
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        /**
         * @brief THE REGENERATOR. Fills @p pageIndex with the composited density
         *        for chunk (@p cx, @p cy, @p cz).
         *
         * @param pageIndex a global LOD0 page, ALREADY ZEROED by the pager. The
         *        zero matters to both halves: the CSG evaluator writes an
         *        absolute field but the layer blend is a read-modify-write, so a
         *        page holding the previous occupant's density would composite the
         *        layer onto somebody else's rock.
         *
         * @return false only when the system is not ready or the chunk is outside
         *         the grid. A chunk that no source reaches returns TRUE with the
         *         page left as air, which is the correct answer and not a
         *         failure -- the pager reads false as "nothing could rebuild
         *         this" and would keep the page out of circulation.
         *
         * Asynchronous: everything is issued on @p stream and nothing is waited
         * on. Mips are regenerated here, after the last blend, because LOD1 and
         * LOD2 must be a downsample of the FINAL field rather than of the CSG's
         * intermediate.
         */
        bool regenerate(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex, CUstream stream);

        /**
         * @brief Blends every layer into a BATCH of chunks the caller has just
         *        written -- the edit path's half of the same pass.
         *
         * ══ WHY THE EDIT PATH NEEDS THIS, AND WHY LEAVING IT OUT IS SUBTLE ════
         *
         * regenerate() above runs on a FAULT-IN. That covers a chunk arriving in
         * a slot, which is most of them, and it does not cover a chunk that is
         * ALREADY RESIDENT when the CSG stack changes: `applyCsgEdits()` repaints
         * those in place -- restore the base field, re-stamp the stack -- and
         * never goes near the pager.
         *
         * Without this, deleting a layer's primitives repaints its chunks to air
         * and they STAY air until something happens to evict them, at which point
         * the fault-in composites them correctly. A chunk that is wrong until you
         * fly far enough away and come back is worse than one that is simply
         * wrong: it reads as a streaming bug, and it is a missing pass.
         *
         * So the rule is that every producer of a global page ends with the same
         * three steps in the same order -- substrate, CSG, layers -- and this is
         * how the edit path spells the third.
         *
         * @param chunks and @p params must be PARALLEL, entry for entry. The same
         *        contract stampPlacementsInto() states, for the same reason: the
         *        refs carry grid coordinates and the params carry page indices,
         *        and a mismatch composites one chunk's layer into another's page.
         *
         * ⚠️ THE CALLER OWNS THE MIPS. This writes LOD0 only, so a caller that
         * has already downsampled must do it again afterwards -- which is why
         * both callers pass withMips=false to the step before this one.
         */
        void compositeLayers(const std::vector<ChunkRef>& chunks,
                             const std::vector<RockChunkParams>& params,
                             CUstream stream);

        /// Once per frame, so each layer cache's eviction clock advances.
        void tick();

        /// True when some layer's footprint reaches the chunk. The streamer's
        /// coverage question; see VoxelLayerRegistry::anyCovers().
        bool anyLayerCovers(int32_t cx, int32_t cy, int32_t cz) const;

        const DensityCompositorStats& stats() const { return m_stats; }
        void resetStats() { m_stats = DensityCompositorStats{}; }

    private:
        /// Blends one layer's page for one chunk into @p pageIndex. Returns false
        /// when the layer has nothing for this chunk, which is not an error.
        bool blendLayer(VoxelLayer& layer, uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        /// LOD0 -> LOD1 -> LOD2 for one chunk, after everything has been written.
        void regenerateMips(int32_t cx, int32_t cy, int32_t cz, uint32_t pageIndex, CUstream stream);

        /// ⚠️ FIRST, BECAUSE IT IS alignas(16). Anywhere else in the layout the
        /// compiler inserts padding to reach its alignment and /W4 reports C4324
        /// -- which is a correct warning about a real hole, not noise to
        /// suppress. Leading with the strictest member removes the hole instead.
        ///
        /// It is the HOST copy the mip launch uploads from, and it is a member
        /// rather than a local because that upload is cuMemcpyHtoDAsync: a stack
        /// local would be gone while the DMA still named it, and the mip pass
        /// would downsample whatever happened to be on the stack. Same reason
        /// RockModifierSystem::m_regenParams is a member.
        RockChunkParams m_mipParams{};

        CudaManager*        m_cuda  = nullptr;
        SvoManager*         m_svo   = nullptr;
        RockModifierSystem* m_rocks = nullptr;
        VoxelLayerRegistry* m_layers = nullptr;

        DensityCompositorStats m_stats;

        /// The device slot m_mipParams is uploaded into. Allocated once: this
        /// runs inside every fault-in and a cuMemAlloc here would be a
        /// synchronising operation on the residency path.
        CUdeviceptr m_dMipChunk = 0;

        /// Pins this composite is holding, released after the launches are
        /// issued. Not after they COMPLETE -- everything is on one stream, so a
        /// later eviction's decode is ordered behind the blend that reads the
        /// page, and waiting would put a synchronise inside makeResident().
        std::vector<std::pair<VoxelLayer*, uint32_t>> m_pinned;
    };

} // namespace compute::svo
