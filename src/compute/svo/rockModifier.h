/**
 * @file rockModifier.h
 * @brief Where a procedural rock reaches, and which macro-chunks that touches.
 *
 * The CPU half of the rock modifier: it answers "what does this edit cover?"
 * and nothing else. No CUDA calls, no SvoManager, no page allocation -- those
 * belong to the dispatch step, and keeping them out is what lets the geometry
 * be unit-tested on a machine with no GPU (see tests/suites/test_rock_modifier.cpp).
 *
 * The two questions are separate on purpose:
 *
 *   rockWorldBounds()        depends only on the entity -- its parameters and
 *                            its transform. It knows nothing about the grid.
 *   collectOverlappedChunks() depends only on the world layout. It knows nothing
 *                            about rocks, and will happily take the bounds of
 *                            any other modifier we add later.
 *
 * @see scene/sceneComponents.h for the authored parameters.
 */

#pragma once

#include "compute/svo/svoManager.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <DirectXMath.h>
#include <cstdint>
#include <vector>

namespace compute::svo {

    /**
     * @brief An axis-aligned box in world metres.
     *
     * Default-constructed to an inverted (empty) box, so a bounds value that was
     * never filled in overlaps nothing rather than overlapping everything.
     */
    struct WorldBounds {
        DirectX::XMFLOAT3 min{  1.0f, 1.0f, 1.0f };
        DirectX::XMFLOAT3 max{ -1.0f,-1.0f,-1.0f };

        bool isEmpty() const {
            return max.x < min.x || max.y < min.y || max.z < min.z;
        }
    };

    /**
     * @brief One macro-chunk an edit lands in.
     *
     * `macroIdx` is precomputed because every consumer needs it and getting the
     * axis order wrong is silent: the page table is indexed Y-major, then Z,
     * then X -- @c cy*gridX*gridZ + cz*gridX + cx -- which matches
     * SvoManager::allocPage() and getVoxelDensityLOD() in svo_sampler.cuh. A
     * plausible-looking cx/cy/cz ordering addresses a real chunk somewhere else
     * in the world and corrupts it instead of failing.
     */
    struct ChunkRef {
        int32_t  cx = 0, cy = 0, cz = 0;
        uint32_t macroIdx = 0;
    };

    /**
     * @brief Conservative world bounds of the rock's field, including its noise.
     *
     * The subtlety this function exists for: the rock's surface is *not* at
     * `radius`. Ridged noise pushes it outward by up to `ridgeAmplitude * radius`
     * and the domain warp displaces the sample point by up to `warpStrength`
     * before the ridges are even evaluated, so the true reach is
     *
     *     radius * (1 + ridgeAmplitude) + warpStrength
     *
     * Bounding by `radius` alone leaves the outermost ridges outside the chunk
     * set, and because the surrounding chunks are then never written, the rock
     * comes out with its spikes cleanly sliced off at the chunk planes -- a
     * defect that looks like a meshing bug and is not one.
     *
     * Rotation and non-uniform scale are handled exactly rather than by a
     * bounding sphere: the base sphere maps to an ellipsoid with semi-axes
     * (reach*sx, reach*sy, reach*sz), and the support of that ellipsoid along
     * world axis i is sqrt(sum_k (semi_k * R[k][i])^2) by Cauchy-Schwarz. For a
     * long, thin, tilted rock this is dramatically tighter than the sphere of
     * radius reach*max(scale), and the difference is measured in whole chunks
     * that would otherwise be locked and rewritten for nothing.
     *
     * Negative authored values are folded through fabs rather than rejected: a
     * negative amplitude is a legal field (it carves inward instead of outward)
     * and its reach is still symmetric, so the bound stays conservative.
     */
    WorldBounds rockWorldBounds(const core::VoxelRockComponent& rock,
                                const core::transform& xf);

    /**
     * @brief World bounds of a local-space sphere of @p radius centred at
     *        @p centreOffset, carried through @p xf.
     *
     * Shape-agnostic on purpose, and it lives HERE rather than beside either
     * caller for the reason this file's other free functions do: the analytic
     * sphere and the subtractive cave are the same ellipsoid under a transform,
     * and the two subtleties below are exactly the kind that get fixed in one
     * copy and not the other.
     *
     *   * centreOffset is a LOCAL displacement, so it goes through the FULL
     *     matrix -- scale and rotation included. xf.position + centreOffset is
     *     the same thing only for an unrotated, unscaled entity, and drifts
     *     apart from where the kernel puts the surface for every other one.
     *
     *   * A non-uniform scale turns the sphere into an ellipsoid whose support
     *     along world axis i is sqrt(sum_k (semi_k * R[k][i])^2), by
     *     Cauchy-Schwarz. Taking the largest semi-axis instead would be
     *     conservative but wildly loose on a stretched, tilted object -- and the
     *     bound decides how many chunks an edit rewrites.
     *
     * A non-positive or NaN radius yields the default empty box, which overlaps
     * nothing.
     */
    WorldBounds ellipsoidWorldBounds(float radius,
                                     const DirectX::XMFLOAT3& centreOffset,
                                     const core::transform& xf);

    /**
     * @brief Macro-chunks overlapping @p bounds, appended to @p outChunks.
     *
     * The box is dilated by one voxel per side first. That is not slack for the
     * bounds above -- those are already conservative -- but a consequence of how
     * Marching Cubes reads the field: a cell owns the eight corners at
     * (x..x+1, y..y+1, z..z+1), so a surface sitting exactly on a chunk's last
     * voxel plane is reconstructed from densities one voxel into the *next*
     * chunk. Without the dilation those densities are never written and the
     * rock develops a seam precisely at the chunk boundary.
     *
     * Chunks outside the world grid are dropped, not clamped: clamping would
     * fold a rock hanging over the world edge back onto the opposite face.
     *
     * @param config  World layout; a degenerate config (zero grid or zero
     *                extent) yields no chunks rather than dividing by zero.
     * @param bounds  World-space box, typically from rockWorldBounds().
     * @param outChunks Appended to, not cleared -- so several modifiers can
     *                accumulate into one list before it is de-duplicated.
     * @return Number of chunks appended by this call.
     */
    uint32_t collectOverlappedChunks(const SvoWorldConfig& config,
                                     const WorldBounds& bounds,
                                     std::vector<ChunkRef>& outChunks);

    /**
     * @brief rockWorldBounds() composed with collectOverlappedChunks().
     *
     * The call the editor actually makes when a gizmo moves.
     */
    uint32_t collectRockChunks(const SvoWorldConfig& config,
                               const core::VoxelRockComponent& rock,
                               const core::transform& xf,
                               std::vector<ChunkRef>& outChunks);

} // namespace compute::svo
