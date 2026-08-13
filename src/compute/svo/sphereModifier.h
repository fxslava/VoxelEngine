/**
 * @file sphereModifier.h
 * @brief Where an analytic sphere reaches, and which macro-chunks that touches.
 *
 * The CPU half of the sphere modifier, and the exact counterpart of
 * rockModifier.h -- same split, same reasons: no CUDA here, so the geometry can
 * be unit-tested on a GPU-less machine.
 *
 * WorldBounds, ChunkRef and collectOverlappedChunks() are NOT redeclared here.
 * They live in rockModifier.h, which documents them as belonging to no
 * particular modifier ("will happily take the bounds of any other modifier we
 * add later"), and this is that later modifier. Duplicating the chunk walk is
 * the one thing that must not happen: it decides the macro index, and two
 * implementations that disagreed by a single axis order would corrupt a
 * different chunk each rather than fail.
 *
 * @see scene/sceneComponents.h for the authored parameters.
 */

#pragma once

#include "compute/svo/rockModifier.h" // WorldBounds, ChunkRef, collectOverlappedChunks
#include "compute/svo/svoManager.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <cstdint>
#include <vector>

namespace compute::svo {

    /**
     * @brief Exact world bounds of the sphere's field.
     *
     * Simpler than rockWorldBounds() in exactly the way the shape is simpler:
     * the reach is `radius` and nothing else. There is no noise term inflating
     * it, so this bound is tight rather than merely conservative -- the surface
     * really does touch the box.
     *
     * Two things it still has to get right, both shared with the rock:
     *
     *   * centreOffset is a LOCAL displacement, so it is transformed by the full
     *     matrix (scale and rotation included), not added to xf.position. Adding
     *     it in world space would leave the sphere in place while the entity was
     *     rotated around it.
     *
     *   * The base sphere becomes an ellipsoid under a non-uniform scale, and its
     *     support along world axis i is sqrt(sum_k (semi_k * R[k][i])^2) by
     *     Cauchy-Schwarz -- exactly as rockWorldBounds() derives it, and for the
     *     same payoff on a stretched, tilted object.
     *
     * A non-positive or NaN radius yields the default empty box, which overlaps
     * nothing.
     */
    WorldBounds sphereWorldBounds(const core::VoxelSphereComponent& sphere,
                                  const core::transform& xf);

    /**
     * @brief sphereWorldBounds() composed with collectOverlappedChunks().
     *
     * The call the editor makes when a sphere's slider or gizmo moves.
     */
    uint32_t collectSphereChunks(const SvoWorldConfig& config,
                                 const core::VoxelSphereComponent& sphere,
                                 const core::transform& xf,
                                 std::vector<ChunkRef>& outChunks);

} // namespace compute::svo
