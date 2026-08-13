/**
 * @file caveContracts.h
 * @brief CPU/GPU struct contract for the subtractive cave modifier.
 *
 * Mirror of CaveGpuParams in src/kernels/cave.cu. Same arrangement as
 * rockContracts.h and sphereContracts.h, and for the same reason: the kernel
 * cannot include a C++ header, so the layout is written twice and pinned by
 * static_assert on both sides.
 *
 * THE LAYOUT IS DELIBERATELY IDENTICAL TO SphereGpuParams, and that is not an
 * invitation to merge them. The two carry the same numbers because a cave is
 * currently the same ellipsoid the sphere is -- but they reach different
 * kernels applying OPPOSITE CSG operators, and a shared struct would make
 * "which operator does this run under" a property of the call site rather than
 * of the type. When the cave grows a shape parameter the sphere has no meaning
 * for (a tube, a worm radius, a taper), the split is already in place.
 *
 * The chunk-list struct is not repeated here -- the cave is dispatched over the
 * same RockChunkParams list every other modifier uses.
 */

#pragma once

#include <cstdint>

namespace compute::svo {

    /**
     * @brief The resolved, GPU-ready form of core::VoxelCaveComponent.
     *
     * Authored parameters plus everything derived from the transform, so the
     * kernel does no matrix work of its own.
     */
    struct alignas(16) CaveGpuParams {
        /// World -> local affine, row-major 3x4. Includes the inverse scale, so
        /// the kernel evaluates a plain sphere of `radius` in this space -- a
        /// non-uniform scale is therefore how an elongated cave is authored.
        float worldToLocal[12];

        float radius;       ///< Local-space void radius, metres.

        /// Local-space centre, from VoxelCaveComponent::centreOffset. Applied
        /// after the world->local transform, so it moves the void within the
        /// entity's own frame rather than moving the frame.
        float centreX, centreY, centreZ;

        /// Smooth-subtraction k in world metres; <= 0 is a hard cut. Unlike the
        /// additive modifiers this rounds the fillet where the void meets rock,
        /// which is the difference between a cave mouth and a drilled hole.
        float blendRadius;

        /// min(|scale|) -- converts the local-space distance into a world one.
        /// Exact under uniform scale, a conservative lower bound otherwise.
        float lipschitz;

        /// World metres mapped onto the full density swing either side of the
        /// isosurface. Sets how sharp the quantised surface is.
        float bandMetres;

        /// core::VoxelBlendMode as its underlying type. A cave defaults to
        /// SmoothSubtract but is not restricted to it -- the mode is authored,
        /// and this field is what carries that choice to the kernel.
        uint32_t blendMode;
    };
    static_assert(sizeof(CaveGpuParams) == 80,
                  "CaveGpuParams layout mismatch - must match cave.cu byte for byte");

} // namespace compute::svo
