/**
 * @file rockContracts.h
 * @brief CPU/GPU struct contracts for the procedural rock modifier.
 *
 * Mirrors of the structs in src/kernels/rock.cu. The same arrangement
 * mcContracts.h uses, and for the same reason: the kernel cannot include a
 * C++ header, so the layout is written twice and pinned by static_assert on
 * both sides. Changing a field here without changing rock.cu produces garbage
 * geometry rather than a compile error, so keep the two adjacent in review.
 */

#pragma once

#include "scene/sceneComponents.h"

#include <cstdint>

namespace compute::svo {

    // ========================================================================
    // The CSG operator numbering, pinned across the language boundary.
    //
    // core::VoxelBlendMode is the authored enum and ends up in a .scene file;
    // CSG_* in src/kernels/density_csg.cuh is what the kernels switch on. The
    // two are separate declarations because a .cu cannot include a C++ header,
    // so nothing but these asserts stops them drifting -- and drift here is
    // silent: renumbering the enum alone turns every Subtract into an Intersect,
    // which does not crash, does not fail to mesh, and deletes the world.
    //
    // Kept beside the struct contracts rather than in a header of its own for
    // the same reason those live here: one place to look when a kernel and its
    // host side disagree.
    // ========================================================================
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::Union) == 0u,
                  "CSG_UNION drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::Subtract) == 1u,
                  "CSG_SUBTRACT drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::Intersect) == 2u,
                  "CSG_INTERSECT drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::SmoothUnion) == 3u,
                  "CSG_SMOOTH_UNION drift - see src/kernels/density_csg.cuh");
    static_assert(static_cast<uint32_t>(core::VoxelBlendMode::SmoothSubtract) == 4u,
                  "CSG_SMOOTH_SUBTRACT drift - see src/kernels/density_csg.cuh");

    // ========================================================================
    // THE QUANTISATION BAND, in voxels.
    //
    // World metres either side of the isosurface that map onto the full density
    // swing; multiply by the voxel size for `bandMetres`. It sets how sharp the
    // quantised surface is, and -- the reason it is here rather than beside one
    // caller -- it is ALSO the dilation every CSG bound carries.
    //
    // Two consumers that must not disagree:
    //
    //   makeRockGpuParams() and friends   what the kernel quantises with
    //   CsgTree / csgBounds.h             what the compiler prunes with
    //
    // A compiler that dilates by less than the kernel writes prunes a node the
    // kernel would have evaluated, and the shape loses a shell exactly one band
    // thick at the chunk boundary -- a hairline crack on chunk planes and on no
    // other geometry. Two spellings of "2.0f" in two files is precisely how that
    // arrives, so there is one.
    // ========================================================================
    inline constexpr float kDensityBandVoxels = 2.0f;

    /**
     * @brief One chunk the rock kernel should visit.
     *
     * Byte-identical to VoxelizeChunkParams / ChunkParams in voxelize.cu, so the
     * same uploaded list can drive the terrain rebuild, the rock kernel and the
     * mip generation without three separate buffers.
     */
    struct alignas(16) RockChunkParams {
        uint16_t cx, cy, cz, _pad;
        uint32_t pageIndex;
        uint32_t _pad2;
    };
    static_assert(sizeof(RockChunkParams) == 16,
                  "RockChunkParams must stay 16 bytes and match ChunkParams in the kernels");

    /**
     * @brief The resolved, GPU-ready form of core::VoxelRockComponent.
     *
     * Authored parameters plus everything derived from the transform, so the
     * kernel does no matrix work of its own.
     */
    struct alignas(16) RockGpuParams {
        /// World -> local affine, row-major 3x4. Includes the inverse scale, so
        /// the rock is a plain sphere of `radius` in this space.
        float worldToLocal[12];

        float radius;          ///< Local-space sphere radius, metres.
        float ridgeAmplitude;  ///< Fraction of radius; displacement is +/- this.
        float noiseFrequency;  ///< Cycles per local metre.
        float warpStrength;    ///< Max domain-warp displacement, local metres.
        float blendRadius;     ///< Smooth-union k in world metres; <= 0 is a hard union.

        /// min(|scale|) -- converts the local-space distance into a conservative
        /// (never over-estimating) world distance. A non-uniform scale makes the
        /// local SDF non-metric; scaling by the smallest axis keeps it a valid
        /// lower bound, which is all the narrow-band quantisation needs.
        float lipschitz;

        /// World metres mapped onto the full density swing either side of the
        /// isosurface. Sets how sharp the quantised surface is.
        float bandMetres;

        uint32_t octaves;
        uint32_t seed;

        /// core::VoxelBlendMode as its underlying type -- which CSG operator
        /// composites this shape into the field already in the chunk. Takes one
        /// of the three padding words, so the struct size is unchanged.
        uint32_t blendMode;

        uint32_t _pad[2];
    };
    static_assert(sizeof(RockGpuParams) == 96,
                  "RockGpuParams layout mismatch - must match rock.cu byte for byte");

} // namespace compute::svo
