/**
 * @file csgContracts.h
 * @brief The CSG bytecode ISA, and the program layout the interpreter reads.
 *
 * Mirror of the structs in src/kernels/csg_eval.cu. The same arrangement
 * rockContracts.h uses and for the same reason: a .cu cannot include a C++
 * header, so the layout is written twice and pinned by static_assert on both
 * sides. Changing a field here without changing csg_eval.cu produces garbage
 * geometry rather than a compile error, so keep the two adjacent in review.
 *
 * ============================================================================
 * WHY A BYTECODE AT ALL
 * ============================================================================
 *
 * The old dispatcher issued one kernel launch per modifier, each doing a
 * read-modify-write against whatever the previous launches left in the density
 * page -- N passes over 32,768 voxels, N sets of atomics, and an expression
 * shape fixed at "left-deep chain" because the sort order WAS the expression.
 *
 * A program is the whole expression for one chunk, compiled against that
 * chunk's AABB, evaluated in ONE pass. Three things fall out:
 *
 *   * No atomics. One thread owns one voxel and produces its final value in one
 *     shot, so there is nothing to race.
 *   * The cull is compiled away. A node the chunk cannot see is not in the
 *     program, so the per-voxel cost is the pruned subtree rather than every
 *     modifier whose AABB overlaps.
 *   * Evaluation is in FLOAT DISTANCE, quantised once at the root. A tree
 *     composed in uint8 density would dequantise a saturated byte back into a
 *     clamped pseudo-distance at every interior node -- and the clamp is exactly
 *     the region a smooth blend cares about.
 *
 * @see docs/astCsg/design.md §4 for the derivation.
 */

#pragma once

#include "scene/sceneComponents.h"

#include <cstddef>
#include <cstdint>

namespace compute::svo {

    // ========================================================================
    // OPCODES
    //
    // One 32-bit word per instruction:
    //
    //     bits  0.. 7   op
    //     bits  8..23   operand index -- into the leaf table (pushes) or the
    //                   k table (smooth binaries)
    //     bits 24..31   reserved for a material id; see design.md §8.2
    //
    // The leaf opcodes are NOT renumbered when a primitive is added: append.
    // A program is a device buffer written by one build and read by a kernel
    // compiled in another, and the two only agree because these numbers are
    // stable.
    // ========================================================================

    inline constexpr uint32_t CSG_OP_PUSH_EMPTY    = 0u;  ///< push kFarAway

    /**
     * @brief RETIRED. Was: push the chunk's existing density, dequantised.
     *
     * The number is burned rather than reused, because a program is a device
     * buffer written by one build and read by a kernel compiled in another, and
     * a recycled opcode is the one kind of drift that produces plausible
     * geometry instead of a crash.
     *
     * It existed because the expression used to be a MODIFICATION of whatever
     * the seeding pass had left in the page, which is precisely what made a
     * shape in empty space impossible: with no density to read and no page
     * allocated, there was nothing for the program to modify, and the shape was
     * clipped to the chunks terrain had already paid for. The tree is absolute
     * now -- its root IS the density -- and the terrain arrives as
     * CSG_OP_PUSH_CANVAS, a leaf like any other.
     */
    inline constexpr uint32_t CSG_OP_PUSH_BASE_RETIRED = 1u;

    inline constexpr uint32_t CSG_OP_PUSH_SPHERE   = 2u;
    inline constexpr uint32_t CSG_OP_PUSH_ROCK     = 3u;
    inline constexpr uint32_t CSG_OP_PUSH_BOX      = 4u;
    inline constexpr uint32_t CSG_OP_PUSH_CYLINDER = 5u;
    inline constexpr uint32_t CSG_OP_PUSH_CAPSULE  = 6u;

    /// Reserved, not emitted. A frozen voxel layer sampled through the page
    /// table; see design.md §11.5. Numbered now so adding it later does not
    /// renumber anything above.
    inline constexpr uint32_t CSG_OP_PUSH_LAYER    = 7u;

    /**
     * @brief THE BASE SUBSTRATE: the terrain heightfield, as a signed distance.
     *
     *     d = p.y - height(p.x, p.z)
     *
     * Sampled straight out of the canvas G-buffer, through the SAME UV
     * parameterisation canvas_seed_chunks_kernel uses -- see it for why the
     * half-texel convention has to match exactly.
     *
     * It carries NO LEAF RECORD. Every other push indexes the leaf table for a
     * transform and an influence box; the canvas is world-spanning and has
     * neither, so its operand index is unread. That is also why it does not
     * count against kCsgMaxLeaves.
     *
     * Making the terrain an opcode rather than a pre-seeded byte is what makes
     * Subtract(Sphere, Canvas) -- a shape with the ground bitten out of it --
     * expressible at all, and is what lets one pipeline draw the whole world.
     */
    inline constexpr uint32_t CSG_OP_PUSH_CANVAS   = 8u;

    // ------------------------------------------------------------------------
    // BINARY OPERATORS.
    //
    // Numbered as CSG_OP_BINARY_BASE + VoxelBlendMode, so the static_asserts
    // rockContracts.h already carries for the enum extend to cover the ISA
    // unchanged. That is not a convenience: renumbering VoxelBlendMode alone
    // turns every Subtract into an Intersect, which does not crash, does not
    // fail to mesh, and deletes the world.
    // ------------------------------------------------------------------------
    inline constexpr uint32_t CSG_OP_BINARY_BASE     = 16u;
    inline constexpr uint32_t CSG_OP_UNION           = CSG_OP_BINARY_BASE + 0u;
    inline constexpr uint32_t CSG_OP_SUBTRACT        = CSG_OP_BINARY_BASE + 1u;
    inline constexpr uint32_t CSG_OP_INTERSECT       = CSG_OP_BINARY_BASE + 2u;
    inline constexpr uint32_t CSG_OP_SMOOTH_UNION    = CSG_OP_BINARY_BASE + 3u;
    inline constexpr uint32_t CSG_OP_SMOOTH_SUBTRACT = CSG_OP_BINARY_BASE + 4u;

    static_assert(CSG_OP_UNION == CSG_OP_BINARY_BASE
                      + static_cast<uint32_t>(core::VoxelBlendMode::Union),
                  "the ISA's binary numbering has drifted from core::VoxelBlendMode");
    static_assert(CSG_OP_SMOOTH_SUBTRACT == CSG_OP_BINARY_BASE
                      + static_cast<uint32_t>(core::VoxelBlendMode::SmoothSubtract),
                  "the ISA's binary numbering has drifted from core::VoxelBlendMode");

    /// The opcode for an authored blend mode.
    inline constexpr uint32_t csgBinaryOpcode(core::VoxelBlendMode mode) {
        return CSG_OP_BINARY_BASE + static_cast<uint32_t>(mode);
    }

    inline constexpr uint32_t csgEncodeOp(uint32_t op, uint32_t index) {
        return (op & 0xFFu) | ((index & 0xFFFFu) << 8);
    }

    // ========================================================================
    // LIMITS
    //
    // Fixed capacities rather than a variable-length encoding, and the reason is
    // the kernel: a program lives in shared memory, and a fixed layout means the
    // leaf table is at a compile-time offset instead of one the interpreter has
    // to chase through a header. The cost is a kilobyte of unused ops/k tables
    // copied per block, which is one strided load amortised over 32,768 voxels.
    // ========================================================================

    /// A tree of 32 leaves emits at most 63 nodes, so 128 is comfortable past
    /// anything kMaxCsgDepth permits to be authored.
    inline constexpr uint32_t kCsgMaxOps = 128u;

    /// Distinct leaves in one chunk's program. A chunk that genuinely overlaps
    /// more than 32 primitives is a scene problem, not a budget one -- and the
    /// compiler reports the overflow rather than silently truncating.
    inline constexpr uint32_t kCsgMaxLeaves = 32u;

    /// Float stack slots. A LEFT-DEEP chain of any length needs 2; a BALANCED
    /// tree needs ceil(log2(leaves)) + 1, so 8 covers 128 leaves.
    inline constexpr uint32_t kCsgMaxStack = 8u;

    /// Sentinel for "air, everywhere". NOT infinity: two EMPTYs can meet at a
    /// smooth operator, smin computes fabsf(a - b), and INF - INF is NaN -- which
    /// reaches densityQuantise and produces a byte that is neither air nor solid
    /// and differs between architectures. A large finite value makes every
    /// operator total.
    inline constexpr float kCsgFarAway = 1e9f;

    /// Which evaluator the kernel selects. Uniform across the whole launch, so
    /// the branch is free.
    enum class CsgProgramForm : uint8_t {
        /// Stack depth <= 2: two named float registers, no array, no local
        /// memory. Every left-deep expression takes this -- which is every
        /// migrated scene and most authored ones.
        Accumulator = 0,

        /// The general stack machine. `stack[sp]` with a runtime sp is a
        /// dynamically-indexed local array, which nvcc places in local memory
        /// rather than registers; L1-resident given the access pattern, but a
        /// real cost, and the reason the form above exists.
        General = 1
    };

    // ========================================================================
    // PROGRAM LAYOUT
    // ========================================================================

    struct alignas(16) CsgProgramHeader {
        uint16_t opCount   = 0;
        uint16_t leafCount = 0;

        /// Proven by the compiler from the Ershov number, not hoped for.
        uint8_t maxStackDepth = 0;

        /// CsgProgramForm.
        uint8_t form = 0;

        /// bit 0: the program samples the terrain canvas (PUSH_CANVAS), and the
        /// launch therefore needs the heightfield texture bound. NO program
        /// reads the chunk's existing density any more -- every program is
        /// absolute and overwrites the chunk outright.
        uint16_t flags = 0;

        /// Total bytes of this program, header included. What the host uploads
        /// and what the kernel copies into shared memory.
        uint32_t programBytes = 0;

        /// FNV-1a over the ops, the k table and the leaves. The dedupe key:
        /// neighbouring chunks overwhelmingly compile to the same program.
        uint32_t hash = 0;
    };
    static_assert(sizeof(CsgProgramHeader) == 16,
                  "CsgProgramHeader must stay 16 bytes and match csg_eval.cu");

    inline constexpr uint16_t kCsgFlagReadsCanvas = 0x1u;

    /**
     * @brief One leaf's parameters. UNIFORM ACROSS SHAPES, on purpose.
     *
     * A per-shape struct would pack tighter and would make the operand index a
     * byte offset rather than an array index -- which the interpreter would then
     * have to chase, and which a compiler bug could point into the middle of a
     * neighbouring leaf. A uniform record makes the address arithmetic
     * `leaves[idx]` and the failure mode of a bad index a wrong shape rather
     * than a misaligned read.
     *
     * The cost is the rock: its noise parameters set the size for everything, so
     * a box carries five floats it does not read. 144 bytes x 32 leaves is 4.6
     * KB of shared memory in the worst case, against a 48 KB budget.
     *
     * EVERY LENGTH HERE IS A HALF-LENGTH, already converted from the authored
     * full sizes. That conversion happens once, in csgCompiler.cpp.
     */
    struct alignas(16) CsgLeaf {
        /// World -> local affine, row-major 3x4, column-vector convention.
        /// Composed through the whole parent chain on the CPU: the GPU never
        /// sees a hierarchy.
        float worldToLocal[12];

        /// influenceBounds in WORLD metres -- the per-leaf early-out. Outside
        /// it the leaf's true distance exceeds the parent's reach, so
        /// min/max/smin/smax against kFarAway is the identity.
        float boxMin[3];
        float boxMax[3];

        /// Local-space centre offset, applied after worldToLocal.
        float centre[3];

        /// Box HALF-extents. Unread by every other shape.
        float extents[3];

        float radius;        ///< sphere, rock, cylinder, capsule
        float halfHeight;    ///< cylinder, capsule
        float cornerRadius;  ///< box, cylinder -- rounds INWARD

        /// Converts the local-space distance into a conservative world one.
        /// Never over-estimating, which is all the narrow band needs.
        float lipschitz;

        // --- rock only --------------------------------------------------------
        float    ridgeAmplitude;
        float    noiseFrequency;
        float    warpStrength;
        uint32_t octaves;
        uint32_t seed;

        /// Redundant with the opcode. Asserted in debug, not read: it is the
        /// cheapest available check that the operand index and the opcode agree.
        uint32_t shapeOp;

        uint32_t _pad[2];
    };
    static_assert(sizeof(CsgLeaf) == 144,
                  "CsgLeaf layout mismatch - must match csg_eval.cu byte for byte");

    /**
     * @brief A whole program, at its maximum size.
     *
     * Only the first `header.programBytes` are meaningful, and only those are
     * uploaded. The leaf table is LAST so that prefix is contiguous.
     */
    struct alignas(16) CsgProgram {
        CsgProgramHeader header;

        uint32_t ops[kCsgMaxOps];

        /// Parallel to `ops`, read only by the smooth binaries. A separate table
        /// rather than a field in the opcode word because k is a float and the
        /// word has 16 bits of index in it.
        float kTable[kCsgMaxOps];

        CsgLeaf leaves[kCsgMaxLeaves];
    };

    static_assert(offsetof(CsgProgram, ops) == 16, "CsgProgram::ops moved");
    static_assert(offsetof(CsgProgram, kTable) == 16 + kCsgMaxOps * 4, "CsgProgram::kTable moved");
    static_assert(offsetof(CsgProgram, leaves) == 16 + kCsgMaxOps * 8, "CsgProgram::leaves moved");
    static_assert(sizeof(CsgProgram) == 16 + kCsgMaxOps * 8 + kCsgMaxLeaves * 144,
                  "CsgProgram layout mismatch - must match csg_eval.cu");

    /// Bytes a program with `leafCount` leaves occupies. The leaf table is last,
    /// so everything before it is a fixed prefix and one memcpy covers both.
    inline constexpr uint32_t csgProgramBytes(uint32_t leafCount) {
        return static_cast<uint32_t>(offsetof(CsgProgram, leaves))
             + leafCount * static_cast<uint32_t>(sizeof(CsgLeaf));
    }

    /// One chunk the interpreter should visit. Byte-identical to
    /// RockChunkParams, so the same uploaded list drives the terrain rebuild,
    /// the interpreter and the mip generation without three buffers.
    struct alignas(16) CsgChunkParams {
        uint16_t cx, cy, cz, _pad;
        uint32_t pageIndex;
        uint32_t _pad2;
    };
    static_assert(sizeof(CsgChunkParams) == 16,
                  "CsgChunkParams must match ChunkParams in the kernels");

} // namespace compute::svo
