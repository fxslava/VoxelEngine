// rock.cu
//
// Procedural rock modifier: evaluates a domain-warped ridged-noise SDF and
// unions it into the global uint8 density field that Marching Cubes reads.
//
// The quantisation and the CSG union it writes through live in
// density_csg.cuh, shared with sphere.cu -- see that header for why the field
// behaves the way it does (density not distance, 8-bit, iso at 127).
//
// Mirrors compute::svo::RockChunkParams / RockGpuParams in
// src/compute/svo/rockContracts.h. Both sides are static_asserted.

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

struct alignas(16) RockGpuParams {
    float worldToLocal[12];

    float radius;
    float ridgeAmplitude;
    float noiseFrequency;
    float warpStrength;
    float blendRadius;
    float lipschitz;
    float bandMetres;

    uint32_t octaves;
    uint32_t seed;
    uint32_t blendMode;
    uint32_t _pad[2];
};

// ---------------------------------------------------------------------------
// Hash and gradient noise
//
// A value hash rather than a permutation table: the table would have to be
// uploaded to constant memory and kept in sync with the host, and this is a
// handful of ALU ops that no one has to maintain. The mixing constants are the
// standard xorshift-multiply finalisers, which pass avalanche well enough that
// neighbouring lattice points decorrelate -- visible immediately if they do not,
// as axis-aligned streaking in the ridges.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hashU32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint32_t hashLattice(int ix, int iy, int iz, uint32_t seed) {
    uint32_t h = (uint32_t)(ix * 73856093) ^ (uint32_t)(iy * 19349663) ^ (uint32_t)(iz * 83492791);
    return hashU32(h ^ (seed * 0x9e3779b9u));
}

/// Perlin's 12 cube-edge gradients, selected by the low bits of the hash.
/// Picking from a fixed well-distributed set rather than a random unit vector is
/// what keeps the noise isotropic without a normalise per lattice corner.
__device__ __forceinline__ float gradDot(uint32_t h, float x, float y, float z) {
    switch (h & 15u) {
        case  0: return  x + y;
        case  1: return -x + y;
        case  2: return  x - y;
        case  3: return -x - y;
        case  4: return  x + z;
        case  5: return -x + z;
        case  6: return  x - z;
        case  7: return -x - z;
        case  8: return  y + z;
        case  9: return -y + z;
        case 10: return  y - z;
        case 11: return -y - z;
        case 12: return  x + y;
        case 13: return -y + z;
        case 14: return -x + y;
        default: return -y - z;
    }
}

/// Quintic fade. The cubic one leaves second-derivative discontinuities at the
/// lattice planes, which ridged noise turns into visible creases because the
/// 1-|n| fold amplifies exactly the places where the derivative misbehaves.
__device__ __forceinline__ float fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

/// Gradient (Perlin) noise, roughly [-1, 1].
__device__ float perlin3(float x, float y, float z, uint32_t seed) {
    const float fx = floorf(x), fy = floorf(y), fz = floorf(z);
    const int ix = (int)fx, iy = (int)fy, iz = (int)fz;

    const float rx = x - fx, ry = y - fy, rz = z - fz;
    const float u = fade(rx), v = fade(ry), w = fade(rz);

    const float n000 = gradDot(hashLattice(ix,   iy,   iz,   seed), rx,        ry,        rz);
    const float n100 = gradDot(hashLattice(ix+1, iy,   iz,   seed), rx - 1.0f, ry,        rz);
    const float n010 = gradDot(hashLattice(ix,   iy+1, iz,   seed), rx,        ry - 1.0f, rz);
    const float n110 = gradDot(hashLattice(ix+1, iy+1, iz,   seed), rx - 1.0f, ry - 1.0f, rz);
    const float n001 = gradDot(hashLattice(ix,   iy,   iz+1, seed), rx,        ry,        rz - 1.0f);
    const float n101 = gradDot(hashLattice(ix+1, iy,   iz+1, seed), rx - 1.0f, ry,        rz - 1.0f);
    const float n011 = gradDot(hashLattice(ix,   iy+1, iz+1, seed), rx,        ry - 1.0f, rz - 1.0f);
    const float n111 = gradDot(hashLattice(ix+1, iy+1, iz+1, seed), rx - 1.0f, ry - 1.0f, rz - 1.0f);

    const float x00 = n000 + u * (n100 - n000);
    const float x10 = n010 + u * (n110 - n010);
    const float x01 = n001 + u * (n101 - n001);
    const float x11 = n011 + u * (n111 - n011);

    const float y0 = x00 + v * (x10 - x00);
    const float y1 = x01 + v * (x11 - x01);

    return y0 + w * (y1 - y0);
}

/// Ridged fractal noise in [0, 1].
///
/// The 1-|n| fold is what turns smooth blobs into sharp crests; squaring it
/// sharpens the crests further and flattens the troughs, which is the
/// characteristic profile of fractured rock rather than eroded dune.
/// Normalised by the accumulated amplitude so the range stays [0,1] whatever
/// the octave count -- otherwise raising octaves in the UI would visibly inflate
/// the rock, since the result feeds a displacement.
__device__ float ridgedFbm(float x, float y, float z, uint32_t octaves, uint32_t seed) {
    float sum = 0.0f, norm = 0.0f;
    float amp = 1.0f, freq = 1.0f;

    if (octaves == 0u) octaves = 1u;
    if (octaves > 8u)  octaves = 8u; // matches the UI clamp; bounds the loop

    for (uint32_t i = 0u; i < octaves; ++i) {
        float n = perlin3(x * freq, y * freq, z * freq, seed + i * 101u);
        n = 1.0f - fabsf(n);
        n = n * n;

        sum  += n * amp;
        norm += amp;

        freq *= 2.0f;
        amp  *= 0.5f;
    }

    return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

// ---------------------------------------------------------------------------
// The rock SDF
// ---------------------------------------------------------------------------

/// Domain warp, scaled so |offset| can never exceed warpStrength.
///
/// The 1/sqrt(3) is not cosmetic. Each component of the warp vector is bounded
/// by 1, so an unscaled vector reaches sqrt(3) in length -- and the CPU-side
/// bounds in rockModifier.cpp promise the field reaches no further than
/// radius*(1+ridgeAmplitude) + warpStrength. Overshooting that promise puts
/// geometry in chunks that were never selected, never written, and therefore
/// sliced flat at the chunk plane.
__device__ __forceinline__ void warpPoint(float& x, float& y, float& z,
                                          float strength, float freq, uint32_t seed) {
    if (strength == 0.0f) return;

    const float wx = perlin3(x * freq,          y * freq,          z * freq,          seed ^ 0x1b873593u);
    const float wy = perlin3(x * freq + 31.416f, y * freq - 17.29f, z * freq + 5.813f, seed ^ 0xcc9e2d51u);
    const float wz = perlin3(x * freq - 7.777f,  y * freq + 42.42f, z * freq - 23.05f, seed ^ 0x85ebca6bu);

    const float s = strength * 0.57735027f; // 1/sqrt(3)
    x += wx * s;
    y += wy * s;
    z += wz * s;
}

/// Signed distance to the rock surface, in LOCAL units (negative inside).
///
/// Local space has the transform's scale divided out, so the base shape is a
/// plain sphere here and becomes the authored ellipsoid on the way back to
/// world space. The caller multiplies by `lipschitz` to recover a conservative
/// world distance.
__device__ __forceinline__ float rockSdfLocal(float px, float py, float pz,
                                              const RockGpuParams& p) {
    warpPoint(px, py, pz, p.warpStrength, p.noiseFrequency * 0.5f, p.seed);

    const float len = sqrtf(px * px + py * py + pz * pz);

    // Ridges displace the surface by +/- ridgeAmplitude*radius about the sphere.
    const float r = ridgedFbm(px * p.noiseFrequency,
                              py * p.noiseFrequency,
                              pz * p.noiseFrequency,
                              p.octaves, p.seed);
    const float displacement = p.ridgeAmplitude * p.radius * (2.0f * r - 1.0f);

    return len - p.radius - displacement;
}

// ---------------------------------------------------------------------------
// rock_apply_kernel
//
// One block per chunk, one thread per (x, z) column, marching y -- the same
// shape as voxelize_chunk_kernel, and for the same reason: the density index is
// y*1024 + z*32 + x, so consecutive threadIdx.x are consecutive addresses and
// the writes coalesce.
//
// Writes LOD0 only. LOD1/LOD2 are box-filtered from it afterwards by
// generate_brick_mip_kernel, dispatched by the host over the same chunk list.
// ---------------------------------------------------------------------------
extern "C" __global__ void rock_apply_kernel(
    const ChunkParams* __restrict__ chunkList,
    uint32_t chunkCount,
    uint8_t* pool,
    uint32_t lodDim,
    float worldMinX, float worldMinY, float worldMinZ,
    float voxelSize,
    RockGpuParams params)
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
    // offset because mc.cu samples the field at integer cell corners.
    const float wx = worldMinX + (float)gx * voxelSize;
    const float wz = worldMinZ + (float)gz * voxelSize;

    // How far outside the surface the operator still changes the field. Beyond
    // it the rock's contribution is the identity, so the whole expensive fbm can
    // be skipped -- which is most of the chunk, since the selection box
    // necessarily includes the corners of a round object.
    //
    // The band term is operator-dependent: a smooth blend keeps pulling the
    // surface for blendRadius past it. See densityCsgReach().
    const float bandReach = densityCsgReach(params.blendMode, params.bandMetres, params.blendRadius);
    const float reach = params.radius * (1.0f + fabsf(params.ridgeAmplitude))
                      + fabsf(params.warpStrength);
    const float skipRadius = reach + (bandReach / fmaxf(params.lipschitz, 1e-6f));

    // Intersection clears everything the rock does not contain, so it has no
    // skippable region at all -- and it pays the fbm on every voxel of the
    // chunk to find out. That cost is the operation, not an oversight.
    const bool visitAll = densityCsgVisitsWholeChunk(params.blendMode);

    const float* m = params.worldToLocal;

    for (uint32_t ly = 0u; ly < lodDim; ++ly) {
        const uint32_t gy = (uint32_t)s_chunk.cy * lodDim + ly;
        const float wy = worldMinY + (float)gy * voxelSize;

        const float px = m[0] * wx + m[1] * wy + m[2]  * wz + m[3];
        const float py = m[4] * wx + m[5] * wy + m[6]  * wz + m[7];
        const float pz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];

        // Cheap reject before any noise is evaluated.
        const float lenSq = px * px + py * py + pz * pz;
        if (!visitAll && lenSq > skipRadius * skipRadius) continue;

        const float dLocal = rockSdfLocal(px, py, pz, params);
        const float dWorld = dLocal * params.lipschitz;

        if (!visitAll && dWorld > bandReach) continue; // beyond reach: the identity

        uint8_t* addr = chunkBase + ly * (lodDim * lodDim) + lz * lodDim + lx;
        densityAtomicCsgU8(addr, dWorld, params.blendMode,
                           params.blendRadius, params.bandMetres);
    }
}
