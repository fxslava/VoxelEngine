// sphere.cu
//
// Analytic sphere modifier: evaluates an exact sphere SDF and unions it into the
// same uint8 density field rock.cu writes, through the same quantisation and the
// same CSG union (density_csg.cuh).
//
// WHY A SECOND, SIMPLER MODIFIER EXISTS
//
// This kernel is a measuring instrument, not a content feature. Everything the
// rock does between the voxel position and the density byte -- warp, fbm,
// displacement -- is removed, leaving exactly one operation:
//
//     d(p) = |p - c| - r
//
// which is the true signed Euclidean distance to the surface, everywhere in
// space, with no approximation anywhere in it. That matters because it makes the
// rest of the pipeline falsifiable. When a rock shows a crease at a chunk plane
// or a facet in its normals, nothing distinguishes a meshing bug from noise that
// genuinely does that; there is no independent statement of where the surface
// should have been. Here there is. Any seam, terrace, pinched normal or
// half-voxel offset that appears on this shape is a defect in the SVO, the
// quantisation or the mesher -- and its magnitude can be read off against the
// analytic answer instead of argued about.
//
// So: no noise is to be added to this kernel, ever. The moment it acquires a
// term that is not |p - c| - r it stops being able to answer the question it
// was written to answer.
//
// EXACTNESS UNDER SCALE
//
// The kernel evaluates in local space, where the shape is a true sphere, and the
// host multiplies the result by `lipschitz` = min(|scale|) to get world metres.
// Under a UNIFORM scale that product is the exact world distance. Under a
// non-uniform one the local sphere is a world ellipsoid, no closed-form distance
// exists, and min(|scale|) makes the result a conservative under-estimate -- the
// same convention rock.cu uses, and still a valid SDF for the narrow band, but
// no longer exact. Keep the scale uniform when the exactness is the point.
//
// Mirrors compute::svo::SphereGpuParams in
// src/compute/svo/sphereContracts.h. Both sides are static_asserted.

#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#include "density_csg.cuh" // Shared density quantisation and CSG union

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2;
};

struct alignas(16) SphereGpuParams {
    float worldToLocal[12];

    float radius;
    float centreX, centreY, centreZ;
    float blendRadius;
    float lipschitz;
    float bandMetres;

    uint32_t blendMode;
};

// ---------------------------------------------------------------------------
// sphere_apply_kernel
//
// One block per chunk, one thread per (x, z) column, marching y -- the same
// shape as rock_apply_kernel and voxelize_chunk_kernel, and for the same reason:
// the density index is y*1024 + z*32 + x, so consecutive threadIdx.x are
// consecutive addresses and the writes coalesce.
//
// Writes LOD0 only. LOD1/LOD2 are box-filtered from it afterwards by
// generate_brick_mip_kernel, dispatched by the host over the same chunk list.
// ---------------------------------------------------------------------------
extern "C" __global__ void sphere_apply_kernel(
    const ChunkParams* __restrict__ chunkList,
    uint32_t chunkCount,
    uint8_t* pool,
    uint32_t lodDim,
    float worldMinX, float worldMinY, float worldMinZ,
    float voxelSize,
    SphereGpuParams params)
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

    // Global voxel coordinate of this column.
    const uint32_t gx = (uint32_t)s_chunk.cx * lodDim + lx;
    const uint32_t gz = (uint32_t)s_chunk.cz * lodDim + lz;

    // Voxel -> world. Matches VoxelRenderManager::getWorldMatrix() exactly:
    // uniform voxelSize on every axis, translated by worldMin, and no half-voxel
    // offset because mc.cu samples the field at integer cell corners. A
    // half-voxel added here would put the analytic surface half a voxel off the
    // meshed one and manufacture precisely the artefact this shape exists to
    // detect.
    const float wx = worldMinX + (float)gx * voxelSize;
    const float wz = worldMinZ + (float)gz * voxelSize;

    // Outside this local radius the sphere's contribution is the identity, so
    // the whole voxel can be skipped. Unlike the rock's equivalent there is no
    // noise term to be conservative about: the surface is at exactly `radius`,
    // and the reach converted back into local units is the only slack needed.
    //
    // THE REACH IS OPERATOR-DEPENDENT. A smooth blend keeps pulling the surface
    // for `blendRadius` past the band, so the cutoff has to include it or the
    // fillet is truncated exactly where it was widest. See densityCsgReach().
    const float reach = densityCsgReach(params.blendMode, params.bandMetres, params.blendRadius);
    const float skipRadius = params.radius + (reach / fmaxf(params.lipschitz, 1e-6f));
    const float skipRadiusSq = skipRadius * skipRadius;

    // ...and INTERSECTION has no reach at all: it is min(current, air) far from
    // the shape, which is the operation, not an optimisation to skip. A voxel
    // the sphere does not contain must be cleared, so every voxel is visited.
    const bool visitAll = densityCsgVisitsWholeChunk(params.blendMode);

    const float* m = params.worldToLocal;

    for (uint32_t ly = 0u; ly < lodDim; ++ly) {
        const uint32_t gy = (uint32_t)s_chunk.cy * lodDim + ly;
        const float wy = worldMinY + (float)gy * voxelSize;

        // World -> local. Row-major 3x4 affine, already inverted on the host.
        const float px = m[0] * wx + m[1] * wy + m[2]  * wz + m[3];
        const float py = m[4] * wx + m[5] * wy + m[6]  * wz + m[7];
        const float pz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];

        // Offset to the authored centre, still in local space.
        const float ox = px - params.centreX;
        const float oy = py - params.centreY;
        const float oz = pz - params.centreZ;

        const float lenSq = ox * ox + oy * oy + oz * oz;
        if (!visitAll && lenSq > skipRadiusSq) continue; // cheap reject, no sqrt

        // The entire shape, in one line. sqrtf rather than a fast reciprocal
        // approximation: __frsqrt_rn and friends carry a couple of ULP of error,
        // which is invisible on a rock and is exactly the sort of thing that
        // would be mistaken for a meshing artefact here.
        const float dLocal = sqrtf(lenSq) - params.radius;
        const float dWorld = dLocal * params.lipschitz;

        if (!visitAll && dWorld > reach) continue; // beyond reach: the identity

        uint8_t* addr = chunkBase + ly * (lodDim * lodDim) + lz * lodDim + lx;
        densityAtomicCsgU8(addr, dWorld, params.blendMode,
                           params.blendRadius, params.bandMetres);
    }
}
