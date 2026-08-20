#pragma once
/**
 * @file svoLayerTopology.h
 * @brief Merging a VoxelLayer's LOCAL SVO into the global page tables, so that
 *        discovery can see a layer nothing has ever made resident.
 *
 * ============================================================================
 * COLD LOAD BLINDNESS, AND WHY IT IS A TOPOLOGY BUG RATHER THAN A STREAMING ONE
 * ============================================================================
 *
 * Loading `Big_Vox.scene` -- a scene whose entire terrain is one baked
 * `.voxel` -- gives an empty viewport. Every counter reads normal. Nothing
 * errors, nothing is refused, the layer opens, the directory is right, the
 * bytes are on disk. And no frame ever draws anything.
 *
 * The chain is four steps and each one is individually correct:
 *
 *   1. `VoxelLayer::openFile()` reads a header and a directory and STOPS. That
 *      is the whole point of the lazy load (voxelLayerFile.h) -- a
 *      world-covering layer must not page itself into RAM before frame one.
 *   2. So nothing writes to the global page table. `SvoManager::initialize()`
 *      filled it with SVO_PAGE_EMPTY.
 *   3. EMPTY does not mean "not resident". It means **there was never anything
 *      here**. `svo_scout.cu` therefore takes the empty-space skip -- the
 *      optimisation that makes a 32 km march affordable -- and jumps the page.
 *   4. A ray that skips every page reports nothing. Nothing is requested,
 *      nothing is unpacked, nothing is meshed, nothing is drawn. Which produces
 *      no requests next frame either, because the world still looks empty.
 *
 * It is a fixed point, and it is the same fixed point `l1BootstrapRadius`
 * existed to break and the scout inherited. The scout removed the RADIUS
 * problem and kept this one: a raymarcher is only ever as good as the topology
 * it marches through, and an unstamped layer is a hole in that topology.
 *
 * ============================================================================
 * THE FIX IS THE LAYER'S OWN SECTOR DIRECTORY, WHICH IS ALREADY AN SVO
 * ============================================================================
 *
 * A `.voxel` carries `(lod, sectorIndex, occupancy)` for every sector it holds,
 * at every cascade the bake produced (voxelLayerFile.h). That is not a list of
 * bytes -- it is a sparse hierarchical description of exactly where the layer
 * has geometry, at eleven resolutions. A local SVO, already written, already
 * read at open, already indexed.
 *
 * So this module transcribes it into the global tables:
 *
 *     for each (lod, sector, occupancy) the layer owns
 *         for each occupied slot
 *             page = layer.cascades().cascade(lod)->pageAt(sector, slot)
 *             lod == 0 ? svo.stampPageTopology(chunk of page, L2_AVAILABLE)
 *                      : svo.stampCoarseTopology(lod, page,    L2_AVAILABLE)
 *
 * and the world stops being invisible. `Big_Vox.scene` is 259 sectors; the walk
 * is microseconds and reads no payload at all.
 *
 * ============================================================================
 * ⚠️ WHY THE PRECISE FOOTPRINT AND NOT THE BOUNDING BOX
 * ============================================================================
 *
 * `VoxelLayerDesc` already carries a chunk-space AABB, and stamping that is
 * four nested loops and no directory walk. It is also wrong in a way that costs
 * more than it saves.
 *
 * A layer's box is mostly air -- the offline bake measured 6,604 of 17,706
 * pages as provably empty on `Big.scene` and did not store them, which is over
 * a third of the box. Stamping the box marks all of that L2_AVAILABLE, and
 * L2_AVAILABLE is a PROMISE that something can produce the page. Nothing can:
 * there is no container, and the fault comes back empty. The consequences
 * compound:
 *
 *   * every scout ray entering the box stops at the first air page and emits a
 *     request instead of skipping the whole box -- the empty-space skip, which
 *     is the property that makes the march cheap, switched off across the
 *     largest object in the scene;
 *   * the request cannot be served, so the page never leaves L2_AVAILABLE, so
 *     the SAME ray emits the SAME request every frame, forever;
 *   * and the requests are indistinguishable from real ones, so they consume
 *     the per-tick request budget that the geometry actually there needs.
 *
 * A false positive here is not a small inefficiency, it is a permanent
 * non-converging request loop. The directory costs one walk and cannot produce
 * one.
 *
 * ============================================================================
 * ⚠️ WHAT THIS DOES NOT DO: IT DOES NOT MAKE ANYTHING RESIDENT
 * ============================================================================
 *
 * Rule 1 of the pipeline is that a layer streams into L2 by radius and does NOT
 * unpack into L1 by itself. This module writes page-table entries and touches
 * no arena, no pool, no cache and no stream. Everything it writes is a sentinel
 * -- a statement that geometry EXISTS -- and every byte still arrives the same
 * way it did before: because discovery asked for it.
 *
 * Which is also why it is safe to call on the load path, before any device work
 * has been queued at all.
 */

#include "compute/svo/svoManager.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    class VoxelLayer;
    class VoxelLayerRegistry;

    /**
     * @brief What one stamp actually wrote. Every field is a diagnosis.
     */
    struct LayerTopologyStamp {
        /// Directory rows walked, and pages named by them.
        uint32_t sectorsWalked = 0;
        uint32_t pagesNamed    = 0;

        /// Cells that now say L2_AVAILABLE and did not before, per cascade.
        uint32_t stamped[SVO_MAX_LODS] = {};

        /// Cells somebody else already owns -- a live pool index, SOLID, or an
        /// eviction's COMPRESSED. (FALLBACK is NOT one of them: it is the
        /// canvas's blanket claim about a column, and a layer's directory
        /// supersedes it. See SvoManager::stampPageTopology.)
        ///
        /// ⚠️ NOT AN ERROR, AND USUALLY THE MAJORITY ON A RE-STAMP. A layer
        /// re-stamped after some of it has been paged in finds those cells
        /// holding page indices, and leaving them alone is the entire point of
        /// the rule. It reads as an error only if it is the whole count on a
        /// COLD load, which would mean something claimed the region first.
        uint32_t alreadyClaimed = 0;

        /// Pages the directory named that this world cannot place: outside the
        /// grid, or in a cascade nothing brought up.
        ///
        /// ⚠️ MUST BE ZERO FOR ANY CASCADE THAT IS UP. A layer only opens when
        /// its authored grid matches the world's (VoxelLayer::openFile refuses
        /// otherwise), so a page it names is a page this world has -- unless the
        /// cascade is dormant, which is the one legitimate cause.
        uint32_t unplaceable = 0;

        /// Bit l set means the layer's directory reaches cascade l.
        uint32_t layerCascades = 0;

        /// Bit l set means the stamp WROTE something at cascade l.
        uint32_t stampedCascades = 0;

        /// Bit l set means this world could PLACE the layer's pages at cascade
        /// l -- the cascade is live and the indices resolved -- whether or not
        /// any cell needed writing.
        ///
        /// ⚠️ THIS IS THE ONE THE GAP TEST USES, AND stampedCascades IS NOT.
        /// A cascade whose cells were all already claimed is fully covered and
        /// writes nothing, which is the ordinary state of a re-stamp and of the
        /// fine cascade on a world with a terrain canvas. Reading a zero there
        /// as "dormant" reports a hole in the fallback chain that is not there,
        /// which is exactly the false alarm a diagnostic must not raise.
        uint32_t placeableCascades = 0;

        uint32_t totalStamped() const {
            uint32_t n = 0;
            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) n += stamped[lod];
            return n;
        }
    };

    /**
     * @brief Merges @p layer's local SVO into @p svo's page tables.
     *
     * Idempotent: a second call over an unchanged world stamps nothing and
     * reports every cell as alreadyClaimed. Cheap enough to call on every layer
     * at scene load and again whenever a bake installs one.
     *
     * ⚠️ THE LAYER'S GRID MUST BE THE WORLD'S. `openFile()` already refuses a
     * mismatch, and this refuses it again rather than trusting the caller,
     * because the failure is silent: a sector index is a cell of a grid derived
     * from those three numbers, so a mismatched stamp marks real geometry in
     * cells nobody authored and there is no later point at which that is
     * detectable.
     *
     * @return what was written. A stamp reporting `totalStamped() == 0` on a
     *         cold load is the bug this module exists to fix, arriving through a
     *         different door.
     */
    LayerTopologyStamp stampLayerTopology(SvoManager& svo, const VoxelLayer& layer);

    /// Every layer in @p layers, summed. What the scene load calls.
    LayerTopologyStamp stampAllLayerTopology(SvoManager& svo, const VoxelLayerRegistry& layers);

    // =======================================================================
    // RULE 3 -- THE HIERARCHY GUARANTEE, AS ARITHMETIC
    // =======================================================================
    //
    // "When the Scout requests a chunk at LOD X, the pager must ensure that
    // chunk AND its entire parent hierarchy up to LOD10 are requested."
    //
    // ⚠️ WHY THE EXPANSION IS HERE AND NOT AT THE CALL SITE. There are two
    // producers of residency requests -- the scout's ray march and the raster
    // PageIdFeedback pass -- and rule 4's fallback is only safe if EVERY
    // request carries its ancestors. A parent that exists for scout-discovered
    // chunks but not for feedback-discovered ones is a fallback chain with
    // holes in exactly the places the renderer will look for it, and the
    // symptom is a hole in the picture that moves with the camera.
    //
    // So the expansion is one function, over the addressing algebra
    // (coarsePageSpace.h), with no reference to which pass asked.
    //
    // ⚠️ AND IT IS BOUNDED BY SHARING RATHER THAN BY A CAP. Ten ancestors per
    // request sounds like an eleven-fold cost and is not: a LOD5 group covers
    // 32x32x32 chunks, so the entire near field shares one, and the deep
    // cascades collapse to a handful of groups for the whole world. The
    // caller's dedup is what turns that sharing into the saving -- expandAncestors
    // appends, and appending duplicates is the caller's to collapse.

    /// One coarse residency request: a cascade and a group index into that
    /// cascade's own table. Mirrors SvoScout::CoarseRequest, which cannot be
    /// included here (svoScout.h includes this file's consumers).
    struct AncestorRequest {
        uint32_t lod = 0;
        uint32_t groupIndex = 0;
    };

    /**
     * @brief Appends every ancestor of a chunk, from cascade @p fromLod + 1 up
     *        to the deepest cascade the world has.
     *
     * @param cx,cy,cz  the CHUNK, in macro-chunk coordinates -- never a group.
     *        A caller holding a coarse request converts with
     *        coarseGroupAnchor() first, which is the anchor chunk and is what
     *        makes the two cases one function.
     * @param fromLod   the cascade already being asked for. Its own request is
     *        NOT appended; this is strictly the parents.
     * @param maxLod    one past the deepest cascade to walk, normally
     *        SVO_MAX_LODS.
     *
     * Appends rather than assigns, and does not deduplicate. Both are the
     * caller's, because the caller is accumulating across many requests and is
     * the only place a dedup can be done once instead of per chunk.
     */
    void expandAncestors(int32_t cx, int32_t cy, int32_t cz,
                         uint32_t fromLod, uint32_t maxLod,
                         uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                         std::vector<AncestorRequest>& out);

    /**
     * @brief The finest cascade at or above @p fromLod whose page for this chunk
     *        is READABLE right now.
     *
     * Rule 4's whole decision, and the reason it is here rather than in the
     * renderer: it is the same walk up the same tables that expandAncestors()
     * walks down, and the two must agree about which cascade a chunk belongs to
     * or the renderer looks for a parent nobody was asked to produce.
     *
     * @return the cascade, or UINT32_MAX when nothing in the chain is resident
     *         -- which under rule 3 means the chunk is genuinely new this frame
     *         and there is nothing to draw for it yet.
     */
    uint32_t finestResidentAncestor(const SvoManager& svo,
                                    int32_t cx, int32_t cy, int32_t cz,
                                    uint32_t fromLod);

} // namespace compute::svo
