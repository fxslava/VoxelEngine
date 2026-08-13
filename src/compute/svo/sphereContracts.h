/**
 * @file sphereContracts.h
 * @brief CPU/GPU struct contract for the analytic sphere modifier.
 *
 * Mirror of SphereGpuParams in src/kernels/sphere.cu. Same arrangement as
 * rockContracts.h, and for the same reason: the kernel cannot include a C++
 * header, so the layout is written twice and pinned by static_assert on both
 * sides. Changing a field here without changing sphere.cu produces garbage
 * geometry rather than a compile error, so keep the two adjacent in review.
 *
 * The chunk-list struct is not repeated here -- the sphere is dispatched over
 * the same RockChunkParams list every other modifier uses, which is what lets
 * one uploaded chunk list drive the terrain rebuild, every modifier and the mip
 * generation without a buffer each.
 */

#pragma once

#include <cstdint>

namespace compute::svo {

    /**
     * @brief The resolved, GPU-ready form of core::VoxelSphereComponent.
     *
     * Authored parameters plus everything derived from the transform, so the
     * kernel does no matrix work of its own.
     */
    struct alignas(16) SphereGpuParams {
        /// World -> local affine, row-major 3x4. Includes the inverse scale, so
        /// the kernel evaluates a plain sphere of `radius` in this space.
        float worldToLocal[12];

        float radius;       ///< Local-space sphere radius, metres.

        /// Local-space centre, from VoxelSphereComponent::centreOffset. Applied
        /// after the world->local transform, so it moves the surface within the
        /// entity's own frame rather than moving the frame.
        float centreX, centreY, centreZ;

        float blendRadius;  ///< Smooth-union k in world metres; <= 0 is a hard union.

        /// min(|scale|) -- converts the local-space distance into a world one.
        /// Exact under uniform scale, and a conservative (never over-estimating)
        /// lower bound otherwise; see the header comment in sphere.cu for why
        /// that distinction matters more for this shape than for the rock.
        float lipschitz;

        /// World metres mapped onto the full density swing either side of the
        /// isosurface. Sets how sharp the quantised surface is.
        float bandMetres;

        /// core::VoxelBlendMode as its underlying type. Replaces the former
        /// padding word, so the layout is unchanged in size and alignment.
        uint32_t blendMode;
    };
    static_assert(sizeof(SphereGpuParams) == 80,
                  "SphereGpuParams layout mismatch - must match sphere.cu byte for byte");

} // namespace compute::svo
