// cave.cu
//
// The SUBTRACTIVE modifier: an ellipsoidal void carved out of whatever density
// is already in the chunk. It is what makes the hybrid world hybrid -- the one
// authored thing that cannot be expressed as a height, and therefore the one
// thing that forces a macro-chunk to hold real 3D voxels.
//
// WHY THIS IS NOT A FLAG ON sphere.cu
//
// sphere.cu is a measuring instrument. Its header commits it to evaluating
// exactly |p - c| - r and nothing else, so that any artefact appearing on it is
// provably a defect in the SVO, the quantisation or the mesher rather than in
// the shape. Bolting a second CSG mode onto it would give that reference two
// behaviours and make "the sphere looks wrong" an ambiguous report again.
//
// THE FIELD IT WRITES INTO IS THE SAME ONE
//
// Same uint8 density, same quantisation, same band, same atomic CAS -- only the
// operator differs, and it differs in the specific way density_csg.cuh spends
// forty lines on: min() against the NEGATED distance, never max(). See
// densitySubtract().
//
// PROMOTION IS NOT THIS KERNEL'S BUSINESS. By the time it runs, the host has
// already turned the cave's world AABB into a macro-chunk range
// (collectPromotionBounds), allocated a page for every chunk in it, and seeded
// those pages from the 2D canvas so there is solid ground here to carve. This
// kernel only removes.
//
// Mirrors compute::svo::CaveGpuParams in src/compute/svo/caveContracts.h. Both
// sides are static_asserted.

#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#include "density_csg.cuh" // Shared density quantisation and CSG subtraction

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2;
};

struct alignas(16) CaveGpuParams {
    float worldToLocal[12];

    float radius;
    float centreX, centreY, centreZ;
    float blendRadius;
    float lipschitz;
    float bandMetres;

    uint32_t blendMode;
};

// ---------------------------------------------------------------------------
// cave_apply_kernel
//
// One block per chunk, one thread per (x, z) column, marching y -- the same
// shape as rock_apply_kernel and sphere_apply_kernel, and for the same reason:
// the density index is y*1024 + z*32 + x, so consecutive threadIdx.x are
// consecutive addresses and the writes coalesce.
//
// Writes LOD0 only. LOD1/LOD2 are box-filtered from it afterwards by
// generate_brick_mip_kernel over the same chunk list -- which matters more here
// than for an additive shape: a cave that exists at LOD0 and not at LOD1 is a
// hole that seals itself as the camera backs away.
// ---------------------------------------------------------------------------
extern "C" __global__ void cave_apply_kernel(
    const ChunkParams* __restrict__ chunkList,
    uint32_t chunkCount,
    uint8_t* pool,
    uint32_t lodDim,
    float worldMinX, float worldMinY, float worldMinZ,
    float voxelSize,
    CaveGpuParams params)
{
    const uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    __shared__ ChunkParams s_chunk;
    if (threadIdx.x == 0u && threadIdx.y == 0u) {
        s_chunk = chunkList[chunkIdx];
    }
    __syncthreads();

    if (s_chunk.pageIndex == 0xFFFFFFFFu) return; // materialisation failed on the host

    const uint32_t lx = threadIdx.x;
    const uint32_t lz = threadIdx.y;
    if (lx >= lodDim || lz >= lodDim) return;

    const uint32_t pageVoxels = lodDim * lodDim * lodDim;
    uint8_t* chunkBase = pool + (size_t)s_chunk.pageIndex * pageVoxels;

    const uint32_t gx = (uint32_t)s_chunk.cx * lodDim + lx;
    const uint32_t gz = (uint32_t)s_chunk.cz * lodDim + lz;

    // Voxel -> world, matching VoxelRenderManager::getWorldMatrix() and both
    // sibling modifiers exactly: uniform voxelSize, translated by worldMin, and
    // NO half-voxel offset because mc.cu samples the field at integer cell
    // corners. Half a voxel of disagreement here would put the cave mouth half a
    // voxel off the terrain it is cut into -- which is the seam the whole
    // promotion path exists to keep closed.
    const float wx = worldMinX + (float)gx * voxelSize;
    const float wz = worldMinZ + (float)gz * voxelSize;

    // Outside this local radius the cut is a no-op: the subtraction only lowers
    // density within reach of the cave surface, and beyond it the operator
    // returns `current` unchanged. The reach includes the smoothing width,
    // because a smooth subtraction keeps filleting for blendRadius past the
    // band -- see densityCsgReach().
    const float reach        = densityCsgReach(params.blendMode, params.bandMetres, params.blendRadius);
    const float skipRadius   = params.radius + (reach / fmaxf(params.lipschitz, 1e-6f));
    const float skipRadiusSq = skipRadius * skipRadius;

    // Intersection is the exception: it clears everything the shape does not
    // contain, so there is nothing to skip. See densityCsgVisitsWholeChunk().
    const bool visitAll = densityCsgVisitsWholeChunk(params.blendMode);

    const float* m = params.worldToLocal;

    for (uint32_t ly = 0u; ly < lodDim; ++ly) {
        const uint32_t gy = (uint32_t)s_chunk.cy * lodDim + ly;
        const float wy = worldMinY + (float)gy * voxelSize;

        // World -> local. Row-major 3x4 affine, already inverted on the host.
        const float px = m[0] * wx + m[1] * wy + m[2]  * wz + m[3];
        const float py = m[4] * wx + m[5] * wy + m[6]  * wz + m[7];
        const float pz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];

        const float ox = px - params.centreX;
        const float oy = py - params.centreY;
        const float oz = pz - params.centreZ;

        const float lenSq = ox * ox + oy * oy + oz * oz;
        if (!visitAll && lenSq > skipRadiusSq) continue; // cheap reject, no sqrt

        const float dLocal = sqrtf(lenSq) - params.radius;
        const float dWorld = dLocal * params.lipschitz;

        // Outside the reach on the AIR side of the cave wall there is nothing to
        // remove. The same one-sided test the additive kernels make, correct for
        // the same reason: the operator is the identity once d exceeds it.
        if (!visitAll && dWorld > reach) continue;

        uint8_t* addr = chunkBase + ly * (lodDim * lodDim) + lz * lodDim + lx;
        densityAtomicCsgU8(addr, dWorld, params.blendMode,
                           params.blendRadius, params.bandMetres);
    }
}
