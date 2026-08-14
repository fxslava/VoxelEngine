// csg_eval.cu
//
// The AST interpreter: one launch evaluates a whole CSG expression for a group
// of chunks, from postfix bytecode compiled on the host against each chunk's
// AABB.
//
// ===========================================================================
// WHAT THIS REPLACES, AND WHY IT IS ONE KERNEL INSTEAD OF N
// ===========================================================================
//
// The old dispatcher issued one launch per modifier, each doing a
// read-modify-write against whatever the previous launches had left in the
// page. For a chunk with eight modifiers that is nine passes over 32,768
// voxels, eight sets of atomicCAS, and an expression shape fixed at "left-deep
// chain" because the sort order WAS the expression.
//
// Here the whole expression arrives as a program. Three consequences, and all
// three are why the atomics are gone rather than merely optimised:
//
//   1. ONE THREAD OWNS ONE VOXEL and produces its final value in one shot, so
//      there is nothing to race. The entire atomicCAS apparatus existed because
//      N launches read-modify-wrote the same byte.
//   2. NO RESTORE-THEN-RESTAMP. A chunk is written from scratch, so there is no
//      previous state to undo and no smearing when a modifier moves.
//   3. QUANTISATION HAPPENS ONCE, on the root value, immediately before the
//      store. A tree composed in uint8 density would dequantise a saturated
//      byte back into a clamped pseudo-distance at every interior node -- and
//      the clamp is exactly the region a smooth blend cares about, so the
//      fillets would be wrong in a way that is invisible on a hard union and
//      obvious on a smooth one.
//
// ===========================================================================
// NOTHING IS READ BACK. THE PROGRAM IS ABSOLUTE.
// ===========================================================================
//
// There used to be a CSG_OP_PUSH_BASE that read the byte already in the page and
// dequantised it, so every program was a MODIFICATION of whatever the seeding
// pass had left behind. That is gone, and its absence is the fix for shapes
// being clipped in empty space: a chunk with no density and no page had nothing
// to modify, so the expression evaluated to the base -- air -- however much
// geometry the author had put there.
//
// The terrain arrives instead as CSG_OP_PUSH_CANVAS, a heightfield sample. It is
// a leaf like any other, so the expression composes in float from the ground up
// and never round-trips through a byte at all.
//
// Mirrors compute::svo::CsgProgram in src/compute/svo/csgContracts.h. Both
// sides are static_asserted, and a .cu cannot include the C++ header, so the
// layout below is written twice -- keep the two adjacent in review.

#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#include "density_csg.cuh" // Quantisation, smooth min/max, and the exact SDFs
#include "rock_sdf.cuh"    // Shared with rock.cu, so a rock is the same rock

// ---------------------------------------------------------------------------
// THE ISA. Mirror of csgContracts.h.
// ---------------------------------------------------------------------------
#define CSG_OP_PUSH_EMPTY     0u
// 1u is retired -- it was PUSH_BASE. Burned, not reused: a recycled opcode
// produces plausible geometry rather than a crash when a program written by one
// build meets a kernel compiled by another.
#define CSG_OP_PUSH_SPHERE    2u
#define CSG_OP_PUSH_ROCK      3u
#define CSG_OP_PUSH_BOX       4u
#define CSG_OP_PUSH_CYLINDER  5u
#define CSG_OP_PUSH_CAPSULE   6u
#define CSG_OP_PUSH_CANVAS    8u

#define CSG_OP_BINARY_BASE      16u
#define CSG_OP_UNION            (CSG_OP_BINARY_BASE + 0u)
#define CSG_OP_SUBTRACT         (CSG_OP_BINARY_BASE + 1u)
#define CSG_OP_INTERSECT        (CSG_OP_BINARY_BASE + 2u)
#define CSG_OP_SMOOTH_UNION     (CSG_OP_BINARY_BASE + 3u)
#define CSG_OP_SMOOTH_SUBTRACT  (CSG_OP_BINARY_BASE + 4u)

#define CSG_MAX_OPS     128u
#define CSG_MAX_LEAVES  32u
#define CSG_MAX_STACK   8u

// NOT INFINITY. Two EMPTYs can meet at a smooth operator, densitySmoothMin
// computes fabsf(a - b), and INF - INF is NaN -- which reaches densityQuantise
// and produces a byte that is neither air nor solid and differs between
// architectures. A large finite sentinel makes every operator total.
#define CSG_FAR_AWAY 1e9f

#define CSG_FORM_ACCUMULATOR 0u

// The canvas, as the interpreter needs it. Bundled rather than passed as five
// loose parameters because both evaluators take it and a five-argument list is
// five chances to transpose two floats at one of two call sites.
struct CsgCanvas {
    CUtexObject height;
    float worldMinX, worldMinZ;
    float worldSpanX, worldSpanZ;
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
    uint32_t _pad[2];
};

struct alignas(16) CsgProgram {
    CsgProgramHeader header;
    uint32_t ops[CSG_MAX_OPS];
    float    kTable[CSG_MAX_OPS];
    CsgLeaf  leaves[CSG_MAX_LEAVES];
};

// ---------------------------------------------------------------------------
// ONE LEAF
//
// THE SWITCH IS EXPLICIT AND EXHAUSTIVE. A table of function pointers would be
// tidier to read and would cost an indirect call per leaf per voxel on a device
// where that is not free -- and, worse, would make an unknown opcode a jump into
// nothing rather than a value.
//
// The early-out is first and it is the reason a program can afford to carry
// leaves the chunk mostly misses: outside the influence box the leaf's true
// distance exceeds the parent's reach, so min/max/smin/smax against it is the
// identity, which CSG_FAR_AWAY reproduces exactly. For Intersect,
// max(a, FAR) = FAR = air, which is also exactly right -- a voxel outside one
// operand of an intersection IS air -- and is why one sentinel is universally
// safe rather than needing a per-operator identity.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float csgEvalLeaf(const CsgLeaf& leaf, uint32_t op,
                                             float wx, float wy, float wz) {
    if (op == CSG_OP_PUSH_EMPTY) return CSG_FAR_AWAY;

    if (wx < leaf.boxMin[0] || wx > leaf.boxMax[0] ||
        wy < leaf.boxMin[1] || wy > leaf.boxMax[1] ||
        wz < leaf.boxMin[2] || wz > leaf.boxMax[2]) {
        return CSG_FAR_AWAY;
    }

    // World -> local. Row-major 3x4 affine, composed through the WHOLE parent
    // chain on the CPU and already inverted -- the GPU never sees a hierarchy,
    // so a leaf ten levels deep costs exactly what a leaf at the root costs.
    const float* m = leaf.worldToLocal;
    const float px = m[0] * wx + m[1] * wy + m[2]  * wz + m[3];
    const float py = m[4] * wx + m[5] * wy + m[6]  * wz + m[7];
    const float pz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];

    // The authored local centre, applied after the transform so it moves the
    // surface within the entity's own frame rather than moving the frame.
    const float ox = px - leaf.centre[0];
    const float oy = py - leaf.centre[1];
    const float oz = pz - leaf.centre[2];

    float dLocal;
    switch (op) {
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

    case CSG_OP_PUSH_CAPSULE:
        dLocal = sdCapsule(ox, oy, oz, leaf.radius, leaf.halfHeight);
        break;

    case CSG_OP_PUSH_ROCK:
        dLocal = rockSdfLocal(ox, oy, oz, leaf.radius, leaf.ridgeAmplitude,
                              leaf.noiseFrequency, leaf.warpStrength,
                              leaf.octaves, leaf.seed);
        break;

    default:
        // An opcode this build does not know. Air rather than garbage: a
        // program written by a newer compiler must degrade to a missing shape,
        // not to a field full of whatever the switch fell through to.
        return CSG_FAR_AWAY;
    }

    // Local distances are not world distances under a non-uniform scale.
    // `lipschitz` is a conservative (never over-estimating) converter, which is
    // all the narrow band needs -- and is exact under a uniform one.
    return dLocal * leaf.lipschitz;
}

// ---------------------------------------------------------------------------
// THE BASE SUBSTRATE, AS A SIGNED DISTANCE.
//
//     d = wy - height(wx, wz)
//
// Negative below the surface, positive above it, and metres either way -- which
// is what lets it meet a sphere's exact SDF at a smooth operator and produce a
// fillet rather than a step.
//
// It is NOT a true Euclidean distance on a steep slope: the vertical drop to the
// surface over-states the perpendicular one by 1/cos(slope). Over-stating is the
// safe direction for a narrow band (the surface is found no later than it should
// be) and the error is nil on the flat ground that dominates a heightfield.
//
// THE UV MUST MATCH canvas_seed_chunks_kernel EXACTLY, half-texel convention
// included -- see it for why. The canvas is a different resolution from the
// voxel grid (8192 vs 4096), so agreeing on the parameterisation is the only
// thing that makes two consumers of this texture agree on where the ground is.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float csgEvalCanvas(CUtexObject canvasHeight,
                                               float wx, float wy, float wz,
                                               float worldMinX, float worldMinZ,
                                               float worldSpanX, float worldSpanZ) {
    // No canvas in this world. AIR, not solid: a scene that never asked for
    // terrain must not have the entire world below y=0 turn to rock because a
    // texture handle was zero.
    if (canvasHeight == 0 || !(worldSpanX > 0.0f) || !(worldSpanZ > 0.0f)) return CSG_FAR_AWAY;

    const float u = (wx - worldMinX) / worldSpanX;
    const float v = (wz - worldMinZ) / worldSpanZ;

    // ABSOLUTE world metres, not a 0..1 sample: the canvas composites Add, Sub,
    // Max and Min layers against each other and those only mean anything in a
    // common absolute unit.
    const float height = tex2DLod<float>(canvasHeight, u, v, 0.0f);
    return wy - height;
}

/// The operators, in float distance. Every one of them reuses density_csg.cuh's
/// existing functions: the ONLY new thing on this path is that the result stays
/// a float instead of being requantised.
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

// ---------------------------------------------------------------------------
// THE ACCUMULATOR FORM -- stack depth <= 2.
//
// Two named float registers and NO ARRAY AT ALL. `stack[sp]` with a runtime sp
// is a dynamically-indexed local array, which nvcc places in local memory
// rather than registers -- L1-resident given the access pattern, but a real
// cost, and every left-deep expression can avoid it entirely.
//
// A left-deep chain of any length has Ershov number 2, and the root fold
// (base, then each root joined onto the accumulator) is left-deep by
// construction. So this path covers every migrated scene and most authored
// ones; the general machine below is the fallback for genuinely branchy trees.
//
// Both evaluators share one opcode set and one csgApplyBinary(), so they cannot
// drift -- the same argument densityCsgCombine() already makes about "hard is
// smooth with k forced to zero".
// ---------------------------------------------------------------------------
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
            const float value = (op == CSG_OP_PUSH_CANVAS)
                              ? csgEvalCanvas(canvas.height, wx, wy, wz,
                                              canvas.worldMinX, canvas.worldMinZ,
                                              canvas.worldSpanX, canvas.worldSpanZ)
                              : csgEvalLeaf(program.leaves[idx], op, wx, wy, wz);

            // sp is 0 or 1 here by the compiler's own depth proof, so the
            // branch is on a value the whole warp agrees about.
            if (sp == 0) slot0 = value; else slot1 = value;
            ++sp;
        } else {
            slot0 = csgApplyBinary(op, slot0, slot1, program.kTable[idx]);
            --sp;
        }
    }
    return slot0;
}

// ---------------------------------------------------------------------------
// THE GENERAL STACK MACHINE.
//
// Depth is PROVEN at compile time -- the compiler writes the Ershov number into
// the header and refuses anything past CSG_MAX_STACK -- so there is no overflow
// test in the loop. The bound is checked anyway on the push, because this data
// arrives from a device buffer and the cost of being wrong is a write past the
// end of a local array.
// ---------------------------------------------------------------------------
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

            stack[sp++] = (op == CSG_OP_PUSH_CANVAS)
                        ? csgEvalCanvas(canvas.height, wx, wy, wz,
                                        canvas.worldMinX, canvas.worldMinZ,
                                        canvas.worldSpanX, canvas.worldSpanZ)
                        : csgEvalLeaf(program.leaves[idx], op, wx, wy, wz);
        } else {
            if (sp < 2) continue;

            const float b = stack[--sp];
            const float a = stack[--sp];
            stack[sp++]   = csgApplyBinary(op, a, b, program.kTable[idx]);
        }
    }
    return (sp > 0) ? stack[0] : CSG_FAR_AWAY;
}

// ---------------------------------------------------------------------------
// csg_eval_chunk_kernel
//
// Launch shape is UNCHANGED from every other modifier kernel: one block per
// chunk, threads (32, 32), each owning one (x, z) column and marching y. Not
// laziness -- the density index is y*1024 + z*32 + x, so consecutive
// threadIdx.x are consecutive addresses and the stores coalesce, and every
// downstream pass (mips, extraction, encode) already assumes this decomposition.
//
// The program lives in SHARED memory rather than __constant__. Constant memory
// would broadcast better, but it is 64 KB total and set per launch, so a batched
// multi-chunk launch could not give each group its own program. A warp-uniform
// shared read is conflict-free and gets the same broadcast behaviour, costs one
// cooperative load amortised over 32 voxels per thread, and leaves the program
// per-BLOCK -- which is what lets one launch cover a whole chunk group.
//
// Writes LOD0 only. LOD1/LOD2 are box-filtered from it afterwards by
// generate_brick_mip_kernel over the same chunk list.
// ---------------------------------------------------------------------------
extern "C" __global__ void csg_eval_chunk_kernel(
    const ChunkParams* __restrict__ chunkList,
    uint32_t chunkCount,
    const uint8_t* __restrict__ programBlob,
    uint8_t* pool,
    uint32_t lodDim,
    float worldMinX, float worldMinY, float worldMinZ,
    float voxelSize,
    float bandMetres,
    CUtexObject canvasHeight,
    float worldSpanX, float worldSpanZ)
{
    const uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    // __align__(16) is not decoration. The program is read back through
    // CsgProgram*, whose members include float[12] blocks the compiler is free
    // to load as float4 -- and a misaligned vector load on this architecture is
    // a fault, not a slow path. Declaring the extern array as uint8_t gives the
    // language's 1-byte guarantee even though the driver happens to hand out a
    // 16-byte-aligned base, so the guarantee is stated rather than relied upon.
    extern __shared__ __align__(16) uint8_t s_raw[];
    CsgProgram* s_program = reinterpret_cast<CsgProgram*>(s_raw);

    __shared__ ChunkParams s_chunk;

    // Cooperative copy, 4 bytes per thread per stride. The program is at most a
    // few kilobytes and the whole block reads every byte of it, so this is one
    // strided load amortised over the block's 32,768 voxels.
    {
        const uint32_t threadId  = threadIdx.y * blockDim.x + threadIdx.x;
        const uint32_t threadCnt = blockDim.x * blockDim.y;

        if (threadId == 0) s_chunk = chunkList[chunkIdx];

        // The header first, so every thread knows how much there is to copy.
        // Read from global by all of them rather than broadcast through shared,
        // which would need a __syncthreads() in the middle of the copy.
        const uint32_t bytes = reinterpret_cast<const CsgProgramHeader*>(programBlob)->programBytes;

        const uint32_t words = (bytes + 3u) / 4u;
        const uint32_t* src  = reinterpret_cast<const uint32_t*>(programBlob);
        uint32_t*       dst  = reinterpret_cast<uint32_t*>(s_raw);

        for (uint32_t i = threadId; i < words; i += threadCnt) dst[i] = src[i];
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

    // Voxel -> world. Matches VoxelRenderManager::getWorldMatrix() exactly:
    // uniform voxelSize on every axis, translated by worldMin, and NO half-voxel
    // offset because mc.cu samples the field at integer cell corners. A half
    // voxel added here would put every analytic surface half a voxel off the
    // meshed one.
    const float wx = worldMinX + (float)gx * voxelSize;
    const float wz = worldMinZ + (float)gz * voxelSize;

    // Uniform across the entire launch, so the branch is free: every thread in
    // every block runs the same program.
    const bool accumulator = (s_program->header.form == CSG_FORM_ACCUMULATOR);

    CsgCanvas canvas;
    canvas.height     = canvasHeight;
    canvas.worldMinX  = worldMinX;
    canvas.worldMinZ  = worldMinZ;
    canvas.worldSpanX = worldSpanX;
    canvas.worldSpanZ = worldSpanZ;

    for (uint32_t ly = 0u; ly < lodDim; ++ly) {
        const uint32_t gy = (uint32_t)s_chunk.cy * lodDim + ly;
        const float wy = worldMinY + (float)gy * voxelSize;

        uint8_t* addr = chunkBase + ly * (lodDim * lodDim) + lz * lodDim + lx;

        // NO READ AT ALL. The program is the whole density, so whatever is in
        // the page is irrelevant -- which is exactly what makes a chunk of empty
        // air as evaluable as a chunk full of terrain.
        const float d = accumulator
                      ? csgEvalAccumulator(*s_program, wx, wy, wz, canvas)
                      : csgEvalGeneral(*s_program, wx, wy, wz, canvas);

        // A PLAIN STORE. No atomicCAS, no dependence on launch order, and
        // densityQuantise called exactly once -- on the root value, immediately
        // before the write.
        *addr = densityQuantise(d, bandMetres);
    }
}
