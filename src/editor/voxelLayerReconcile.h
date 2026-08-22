#pragma once
/**
 * @file voxelLayerReconcile.h
 * @brief Which registered voxel layers no scene entity claims any more.
 *
 * ══ WHY THIS IS A FREE FUNCTION OVER TWO VECTORS ════════════════════════════
 *
 * EditorVoxelWorld::syncVoxelLayers() is a reconcile: once a frame it asks
 * "does a live entity still claim this engine layer", and unregisters the ones
 * nothing does. That is the right shape -- the undo stack, the Play/Stop
 * snapshot and a scene load all replace entities wholesale, and an
 * entt::on_destroy hook fires for each of those in ways that are hard to tell
 * apart from a real delete.
 *
 * It is also a reconcile that DELETES DATA. A layer it collects has its bytes
 * dropped and its footprint repainted back to whatever the CSG stack says, so a
 * wrong answer here is a silent, total loss of a voxelize pass -- which is
 * exactly what shift 23 shipped (see below). The decision is therefore split
 * out from the machinery that carries it out: the vectors below need no CUDA,
 * no registry and no engine, so the rule can be asserted directly.
 *
 * ══ ⚠️ THE FAILURE THIS EXISTS TO PIN DOWN ═════════════════════════════════
 *
 * "Voxelize Procedural Layer" mints a BAKED uuid before the pass starts, keys
 * the engine's VoxelLayer by it, and creates an entity carrying it when the
 * pass finishes. Two uuids are therefore in play at once:
 *
 *   sourceUuid   the CSG subtree being migrated; destroyed at the end
 *   voxelizedUuid    what the engine keyed the layer by, and what the NEW entity
 *                must carry
 *
 * The completion callback was handed the baked uuid through a parameter named
 * `sourceUuid`. Both are uint64_t, so it compiled; the callback then looked the
 * baked uuid up in the scene, found nothing -- creating that entity is the
 * callback's own job -- and returned before registering anything. One frame
 * later this rule found a layer nothing claimed and collected it:
 *
 *     [Editor] Voxel layer <uuid> has no entity in the scene any more;
 *              unregistering it and repainting its footprint.
 *
 * The rule was right. What was wrong was the claim it was given. Both halves
 * are asserted in tests/suites/test_voxel_layer_reconcile.cpp.
 */

#include <cstdint>
#include <vector>

namespace editor {

    /**
     * @brief The registered layers that nothing in the scene claims.
     *
     * @param registered uuids of the engine's live VoxelLayers, in registry
     *        order. The result preserves that order, because the caller pairs
     *        each orphan with the footprint it has to repaint and an order that
     *        depended on a set's iteration would make that pairing arbitrary.
     *
     * @param claimed uuids carried by scene entities that hold a
     *        VoxelLayerComponent. Duplicates and zeros are harmless: a zero uuid
     *        is "not yet assigned" and can never match a registered layer,
     *        because a layer keyed by zero is refused at beginVoxelize().
     *
     * @param inFlight the layer a voxelize pass is CURRENTLY WRITING INTO, or 0.
     *
     * ⚠️ THE IN-FLIGHT LAYER IS NOT ORPHANED, IT IS UNBORN. Its entity is
     * created by the completion callback, so between begin() and that call
     * nothing in the scene claims it -- and collecting it here would delete the
     * layer the pass is still encoding into, mid-batch. It is a separate
     * parameter rather than an extra entry in @p claimed so that the exemption
     * is visible at the call site and cannot be lost by someone rebuilding the
     * claim list.
     */
    std::vector<uint64_t> planVoxelLayerReconcile(const std::vector<uint64_t>& registered,
                                                  const std::vector<uint64_t>& claimed,
                                                  uint64_t inFlight);

} // namespace editor
