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

#include <cstdint>

namespace compute::svo {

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
        uint32_t _pad[3];
    };
    static_assert(sizeof(RockGpuParams) == 96,
                  "RockGpuParams layout mismatch - must match rock.cu byte for byte");

} // namespace compute::svo
