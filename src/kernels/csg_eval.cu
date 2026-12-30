#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#include "density_csg.cuh"
using uint = uint32_t;
#include "../shaders/splineDistance.hlsli"
#include "../shaders/meshDistance.hlsli"
#include "compute/svo/csgProfile.h"
#include "rock_sdf.cuh"

#define CSG_OP_PUSH_EMPTY     0u

#define CSG_OP_PUSH_SPHERE    2u
#define CSG_OP_PUSH_ROCK      3u
#define CSG_OP_PUSH_BOX       4u
#define CSG_OP_PUSH_CYLINDER  5u
#define CSG_OP_PUSH_CAPSULE   6u
#define CSG_OP_PUSH_CANVAS    8u
#define CSG_OP_PUSH_DENSITY   9u
#define CSG_OP_PUSH_CONE      10u
#define CSG_OP_PUSH_TORUS     11u
#define CSG_OP_PUSH_SPLINE    12u
#define CSG_OP_PUSH_MESH      13u
#define CSG_READS_DENSITY     2u

#define CSG_OP_BINARY_BASE      16u
#define CSG_OP_UNION            (CSG_OP_BINARY_BASE + 0u)
#define CSG_OP_SUBTRACT         (CSG_OP_BINARY_BASE + 1u)
#define CSG_OP_INTERSECT        (CSG_OP_BINARY_BASE + 2u)
#define CSG_OP_SMOOTH_UNION     (CSG_OP_BINARY_BASE + 3u)
#define CSG_OP_SMOOTH_SUBTRACT  (CSG_OP_BINARY_BASE + 4u)

#define CSG_MAX_OPS     128u
#define CSG_MAX_LEAVES  32u
#define CSG_MAX_STACK   8u

#define CSG_FAR_AWAY 1e9f

#define CSG_FORM_ACCUMULATOR 0u

struct CsgCanvas {
    const uint8_t* blob;
    CUtexObject height;
    float worldMinX, worldMinZ;
    float worldSpanX, worldSpanZ;
    float densityDistance;
};

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2;
};

struct alignas(16) CsgProgramHeader {
    uint16_t opCount;
    uint16_t leafCount;
    uint8_t  maxStackDepth;
    uint8_t  form;
    uint16_t flags;
    uint32_t programBytes;
    uint32_t hash;
};

struct alignas(16) CsgLeaf {
    float worldToLocal[12];
    float boxMin[3];
    float boxMax[3];
    float centre[3];
    float extents[3];
    float radius;
    float halfHeight;
    float cornerRadius;
    float lipschitz;
    float ridgeAmplitude;
    float noiseFrequency;
    float warpStrength;
    uint32_t octaves;
    uint32_t seed;
    uint32_t shapeOp;
    float secondaryRadius;
    uint32_t _pad;
};

struct alignas(16) CsgProgram {
    CsgProgramHeader header;
    uint32_t ops[CSG_MAX_OPS];
    float    kTable[CSG_MAX_OPS];
    CsgLeaf  leaves[CSG_MAX_LEAVES];
};

__device__ __forceinline__ float csgEvalLeaf(const uint8_t* blob, const CsgLeaf& leaf, uint32_t op,
                                             float wx, float wy, float wz) {
    if (op == CSG_OP_PUSH_EMPTY) return CSG_FAR_AWAY;

    if (wx < leaf.boxMin[0] || wx > leaf.boxMax[0] ||
        wy < leaf.boxMin[1] || wy > leaf.boxMax[1] ||
        wz < leaf.boxMin[2] || wz > leaf.boxMax[2]) {
        return CSG_FAR_AWAY;
    }

    const float* m = leaf.worldToLocal;
    const float px = m[0] * wx + m[1] * wy + m[2]  * wz + m[3];
    const float py = m[4] * wx + m[5] * wy + m[6]  * wz + m[7];
    const float pz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];

    const float ox = px - leaf.centre[0];
    const float oy = py - leaf.centre[1];
    const float oz = pz - leaf.centre[2];

    float dLocal;
    switch (op) {
    case CSG_OP_PUSH_MESH:
        dLocal = meshField(blob+int32_t(leaf._pad),leaf.octaves,CSG_FAR_AWAY,ox,oy,oz);
        break;
    case CSG_OP_PUSH_SPLINE:
        dLocal = sweepField(blob+int32_t(leaf._pad),leaf.octaves,leaf.seed,leaf.cornerRadius,
                            leaf.halfHeight,leaf.extents[0],leaf.extents[1],leaf.radius,ox,oy,oz);
        break;
    case CSG_OP_PUSH_SPHERE:
        dLocal = sdSphere(ox, oy, oz, leaf.radius);
        break;

    case CSG_OP_PUSH_BOX:
        dLocal = (leaf.cornerRadius > 0.0f)
               ? sdRoundBox(ox, oy, oz, leaf.extents[0], leaf.extents[1], leaf.extents[2],
                            leaf.cornerRadius)
               : sdBox(ox, oy, oz, leaf.extents[0], leaf.extents[1], leaf.extents[2]);
        break;

    case CSG_OP_PUSH_CYLINDER:
        dLocal = (leaf.cornerRadius > 0.0f)
               ? sdRoundCylinder(ox, oy, oz, leaf.radius, leaf.halfHeight, leaf.cornerRadius)
               : sdCylinder(ox, oy, oz, leaf.radius, leaf.halfHeight);
        break;

    case CSG_OP_PUSH_CONE:
        dLocal = compute::svo::sdCappedCone(sqrtf(ox*ox + oz*oz), oy, leaf.halfHeight,
                                            leaf.radius, leaf.secondaryRadius);
        break;

    case CSG_OP_PUSH_TORUS: {
        const float dr = sqrtf(ox*ox + oz*oz) - leaf.radius;
        dLocal = sqrtf(dr*dr + oy*oy) - leaf.secondaryRadius;
        break;
    }

    case CSG_OP_PUSH_CAPSULE:
        dLocal = sdCapsule(ox, oy, oz, leaf.radius, leaf.halfHeight);
        break;

    case CSG_OP_PUSH_ROCK:
        dLocal = rockSdfLocal(ox, oy, oz, leaf.radius, leaf.ridgeAmplitude,
                              leaf.noiseFrequency, leaf.warpStrength,
                              leaf.octaves, leaf.seed);
        break;

    default:
        return CSG_FAR_AWAY;
    }

    return dLocal * leaf.lipschitz;
}

__device__ __forceinline__ float csgEvalCanvas(CUtexObject canvasHeight,
                                               float wx, float wy, float wz,
                                               float worldMinX, float worldMinZ,
                                               float worldSpanX, float worldSpanZ) {
    if (canvasHeight == 0 || !(worldSpanX > 0.0f) || !(worldSpanZ > 0.0f)) return CSG_FAR_AWAY;

    const float u = (wx - worldMinX) / worldSpanX;
    const float v = (wz - worldMinZ) / worldSpanZ;

    const float height = tex2DLod<float>(canvasHeight, u, v, 0.0f);
    return wy - height;
}

__device__ __forceinline__ float csgApplyBinary(uint32_t op, float a, float b, float k) {
    switch (op) {
    case CSG_OP_SUBTRACT:        return fmaxf(a, -b);
    case CSG_OP_INTERSECT:       return fmaxf(a,  b);
    case CSG_OP_SMOOTH_UNION:    return densitySmoothMin(a, b, k);
    case CSG_OP_SMOOTH_SUBTRACT: return densitySmoothMax(a, -b, k);
    case CSG_OP_UNION:
    default:                     return fminf(a, b);
    }
}

__device__ __forceinline__ float csgEvalAccumulator(const CsgProgram& program,
                                                    float wx, float wy, float wz,
                                                    const CsgCanvas& canvas) {
    float slot0 = CSG_FAR_AWAY;
    float slot1 = CSG_FAR_AWAY;
    int   sp    = 0;

    for (uint32_t i = 0; i < program.header.opCount; ++i) {
        const uint32_t word = program.ops[i];
        const uint32_t op   = word & 0xFFu;
        const uint32_t idx  = (word >> 8) & 0xFFFFu;

        if (op < CSG_OP_BINARY_BASE) {
            const float value = op == CSG_OP_PUSH_DENSITY ? canvas.densityDistance
                              : op == CSG_OP_PUSH_EMPTY ? CSG_FAR_AWAY
                              : (op == CSG_OP_PUSH_CANVAS)
                              ? csgEvalCanvas(canvas.height, wx, wy, wz,
                                              canvas.worldMinX, canvas.worldMinZ,
                                              canvas.worldSpanX, canvas.worldSpanZ)
                              : csgEvalLeaf(canvas.blob, program.leaves[idx], op, wx, wy, wz);

            if (sp == 0) slot0 = value; else slot1 = value;
            ++sp;
        } else {
            slot0 = csgApplyBinary(op, slot0, slot1, program.kTable[idx]);
            --sp;
        }
    }
    return slot0;
}

__device__ __forceinline__ float csgEvalGeneral(const CsgProgram& program,
                                                float wx, float wy, float wz,
                                                const CsgCanvas& canvas) {
    float stack[CSG_MAX_STACK];
    int   sp = 0;

    for (uint32_t i = 0; i < program.header.opCount; ++i) {
        const uint32_t word = program.ops[i];
        const uint32_t op   = word & 0xFFu;
        const uint32_t idx  = (word >> 8) & 0xFFFFu;

        if (op < CSG_OP_BINARY_BASE) {
            if (sp >= (int)CSG_MAX_STACK) continue;

            stack[sp++] = op == CSG_OP_PUSH_DENSITY ? canvas.densityDistance
                        : op == CSG_OP_PUSH_EMPTY ? CSG_FAR_AWAY
                        : (op == CSG_OP_PUSH_CANVAS)
                        ? csgEvalCanvas(canvas.height, wx, wy, wz,
                                        canvas.worldMinX, canvas.worldMinZ,
                                        canvas.worldSpanX, canvas.worldSpanZ)
                        : csgEvalLeaf(canvas.blob, program.leaves[idx], op, wx, wy, wz);
        } else {
            if (sp < 2) continue;

            const float b = stack[--sp];
            const float a = stack[--sp];
            stack[sp++]   = csgApplyBinary(op, a, b, program.kTable[idx]);
        }
    }
    return (sp > 0) ? stack[0] : CSG_FAR_AWAY;
}

extern "C" __global__ void __launch_bounds__(1024) csg_eval_chunk_kernel(
    const ChunkParams* __restrict__ chunkList,
    uint32_t chunkCount,
    const uint8_t* __restrict__ programBlob,
    uint8_t* pool,
    uint32_t lodDim,
    float worldMinX, float worldMinY, float worldMinZ,
    float voxelSize,
    float bandMetres, uint32_t lod,
    CUtexObject canvasHeight,
    float worldSpanX, float worldSpanZ,

    // Page-local voxel box, inclusive, that this launch owns. A whole page passes
    // (0,0,0)..(lodDim-1). Anything narrower is one piece of a query that did not fit the
    // leaf budget in one program: the host halves the box until it does, and each piece
    // writes only its own voxels so the pieces partition the page instead of overwriting
    // one another.
    uint32_t subMinX, uint32_t subMinY, uint32_t subMinZ,
    uint32_t subMaxX, uint32_t subMaxY, uint32_t subMaxZ)
{
    const uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    extern __shared__ __align__(16) uint8_t s_raw[];
    CsgProgram* s_program = reinterpret_cast<CsgProgram*>(s_raw);

    __shared__ ChunkParams s_chunk;

    {
        const uint32_t threadId  = threadIdx.y * blockDim.x + threadIdx.x;
        const uint32_t threadCnt = blockDim.x * blockDim.y;

        if (threadId == 0) s_chunk = chunkList[chunkIdx];

        const uint32_t bytes = reinterpret_cast<const CsgProgramHeader*>(programBlob)->programBytes;

        const uint32_t words = (bytes + 3u) / 4u;
        const uint32_t* src  = reinterpret_cast<const uint32_t*>(programBlob);
        uint32_t*       dst  = reinterpret_cast<uint32_t*>(s_raw);

        for (uint32_t i = threadId; i < words; i += threadCnt) dst[i] = src[i];
    }
    __syncthreads();

    if (s_chunk.pageIndex == 0xFFFFFFFFu) return;

    const uint32_t lx = threadIdx.x;
    const uint32_t lz = threadIdx.y;
    if (lx >= lodDim || lz >= lodDim) return;
    if (lx < subMinX || lx > subMaxX || lz < subMinZ || lz > subMaxZ) return;

    const uint32_t pageVoxels = lodDim * lodDim * lodDim;
    uint8_t* chunkBase = pool + (size_t)s_chunk.pageIndex * pageVoxels;

    const uint32_t gx = (uint32_t)s_chunk.cx * lodDim + lx;
    const uint32_t gz = (uint32_t)s_chunk.cz * lodDim + lz;

    const float wx = worldMinX + (float)gx * voxelSize;
    const float wz = worldMinZ + (float)gz * voxelSize;

    const bool accumulator = (s_program->header.form == CSG_FORM_ACCUMULATOR);

    CsgCanvas canvas;
    canvas.blob = programBlob;
    canvas.height     = canvasHeight;
    canvas.worldMinX  = worldMinX;
    canvas.worldMinZ  = worldMinZ;
    canvas.worldSpanX = worldSpanX;
    canvas.worldSpanZ = worldSpanZ;

    const uint32_t lyEnd = (subMaxY + 1u < lodDim) ? (subMaxY + 1u) : lodDim;

    for (uint32_t ly = subMinY; ly < lyEnd; ++ly) {
        const uint32_t gy = (uint32_t)s_chunk.cy * lodDim + ly;
        const float wy = worldMinY + (float)gy * voxelSize;

        uint8_t* addr = chunkBase + ly * (lodDim * lodDim) + lz * lodDim + lx;

        // Zero is also the empty-page sentinel. Treat it as the identity
        // for smooth union, never as a phantom surface at +band.
        const uint8_t input = (s_program->header.flags & CSG_READS_DENSITY) ? *addr : 0;
        canvas.densityDistance = input ? densityDequantise(input, bandMetres) : CSG_FAR_AWAY;

        // Match DX12 box quadrature on the final composed, bounded field.
        // Taps depend on world position and step only, including at a split.
        const float r = lod ? voxelSize * 0.288675135f : 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < (lod ? 4 : 1); ++i) {
            const float sx = (i & 1) ? 1.f : -1.f;
            const float sy = (i & 2) ? 1.f : -1.f;
            const float x = wx + r*sx, y = wy + r*sy, z = wz + r*sx*sy;
            const float d = accumulator
                ? csgEvalAccumulator(*s_program, x, y, z, canvas)
                : csgEvalGeneral(*s_program, x, y, z, canvas);
            if (!lod) { *addr = densityQuantise(d, bandMetres); break; }
            sum += fminf(255.f, fmaxf(0.f, 127.f - d / bandMetres * 127.f));
        }
        if (lod) *addr = static_cast<uint8_t>(sum * 0.25f + 0.5f);
    }
}
