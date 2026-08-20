/**
 * @file csgEvaluator.h
 * @brief Compiles a chunk list into deduplicated programs and dispatches them.
 *
 * The replacement for the old N-launch stamping loop, and the whole of what the
 * GPU side of the AST pivot amounts to on the host.
 *
 * ============================================================================
 * WHAT THIS DOES INSTEAD OF WHAT IT REPLACES
 * ============================================================================
 *
 * The old dispatcher sorted every placement whose AABB overlapped the chunk
 * list by (layerOrder, uuid) and issued one launch per placement, each doing a
 * read-modify-write against whatever the last one left behind. For a 32-chunk
 * job with eight modifiers that is nine launches, nine passes over each chunk's
 * 32,768 voxels, and up to 8 x 32,768 atomicCAS operations per chunk.
 *
 * Here each chunk is compiled against its own AABB, identical programs are
 * folded together, and one launch covers every chunk sharing a program:
 *
 *   1. COMPILE per chunk. The prune happens on the CPU, so a modifier the chunk
 *      cannot see is not in the program rather than being tested per voxel.
 *   2. DEDUPE by content hash. Neighbouring chunks in open terrain compile to
 *      the same program; in practice a whole edit collapses to a handful.
 *   3. SKIP the base-only chunks entirely -- no launch, no upload, nothing. In
 *      open terrain that is almost every chunk in the list.
 *   4. LAUNCH once per distinct program, over that program's chunk group.
 *
 * ============================================================================
 * WHY THE SCRATCH CHUNK BUFFER CAN BE REUSED BETWEEN GROUPS
 * ============================================================================
 *
 * Every upload and every launch goes on ONE stream, and a stream serialises. So
 * the host-to-device copy that fills the buffer for group N+1 is ordered after
 * the kernel reading it for group N has completed. Issuing the groups on
 * different streams would need one buffer each, and would buy nothing: the
 * groups all write the same density pool.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    class CsgEvaluator {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo);
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr; }

        /// Re-derives the tree from the registry. Cheap -- three linear passes
        /// over tens of nodes -- and called whenever the scene may have changed
        /// rather than being carefully scheduled behind a dirty flag.
        void setTree(const entt::registry& registry, const CsgTreeContext& context);

        /**
         * @brief Adopts an already-built tree instead of deriving one.
         *
         * ⚠️ FOR A CALLER THAT MUST NOT TOUCH THE REGISTRY -- which today means
         * the offline bake, running on a worker thread against a snapshot taken
         * on the tick thread. `setTree()` above reads the live scene and is
         * therefore only legal where the scene is owned.
         *
         * A COPY, once per bake. The alternative is borrowing, and a borrowed
         * tree is a lifetime the evaluator cannot see: `evaluateInto()` compiles
         * against `m_tree` on every dispatch, so a dangling one is a compile
         * against freed nodes, which produces shapes rather than a crash.
         */
        void adoptTree(const CsgTree& tree) { m_tree = tree; }

        const CsgTree& tree() const { return m_tree; }
        CsgTree&       tree()       { return m_tree; }

        /// True when the tree has anything that could write density. A world
        /// with no CSG nodes at all takes the legacy path unchanged.
        bool hasWork() const { return m_tree.nodeCount() != 0; }

        struct DispatchStats {
            uint32_t chunks       = 0;  ///< considered
            uint32_t skipped      = 0;  ///< folded to the base field: no launch
            uint32_t emptyChunks  = 0;  ///< provably air
            uint32_t programs     = 0;  ///< distinct, after dedupe
            uint32_t launches     = 0;
            uint32_t overflowed   = 0;  ///< trees past a fixed capacity
            uint32_t programBytes = 0;  ///< uploaded this call
        };

        /**
         * @brief Where an evaluation writes, and at what scale.
         *
         * ══ THE COARSE FILL IS THIS STRUCT AND NOTHING ELSE ══════════════════
         *
         * §0.8.5 assumed a CSG-at-scale fill would need a new kernel. It does
         * not, and the reason is one line of csg_eval_chunk_kernel:
         *
         *     wx = worldMinX + (chunk.cx * lodDim + lx) * voxelSize
         *
         * There is no chunk term beyond the multiply -- density is a pure
         * function of world position. So handing the kernel a different pool, a
         * lodDim of 32, a voxelSize scaled by the cascade's span, and a
         * ChunkParams whose cx/cy/cz are the GROUP's coordinates produces
         * exactly the coarse page. Everything else about the launch is
         * unchanged, which is why this is a parameter block rather than a second
         * dispatch path.
         *
         * Default-constructed means THE FINE CASCADE: the LOD0 pool, a 32^3
         * page, the world's own voxel size. Every pre-existing caller therefore
         * keeps its exact behaviour without naming any of this.
         */
        struct CsgFillTarget {
            /// Device pool to write into. Zero means SvoManager's LOD0 pool.
            CUdeviceptr pool = 0;

            /// The kernel's `lodDim`. Zero means SVO_PAGE_DIM. Always 32 in
            /// practice -- uniform pages are the point -- but it is passed
            /// rather than assumed because the kernel derives its page stride
            /// (`lodDim^3`) from it, and a pool whose stride disagreed with its
            /// page size would write one page's tail into the next.
            uint32_t pageDim = 0;

            /// World size of one voxel. Zero means the world's own, i.e.
            /// coarseWorldStep(base, 0). At LOD1/LOD2 this is 2x/4x that.
            float voxelStep = 0.0f;

            /// Which cascade the query boxes are compiled against. 0 uses
            /// csgChunkQueryBounds() over the refs' chunk coordinates; a coarse
            /// cascade uses csgCoarseQueryBounds() over their GROUP
            /// coordinates, whose dilation scales with the step.
            ///
            /// ⚠️ AT A COARSE CASCADE THE ChunkRefs CARRY GROUP COORDINATES.
            /// Both the compile (here) and the launch (ChunkParams::c{x,y,z})
            /// want the group index, and they must be the same numbers or the
            /// program is pruned against one volume and evaluated over another
            /// -- which is real geometry standing where nothing was authored.
            uint32_t lod = 0;

            /// 0 -- the default -- evaluates the WHOLE layer stack, which is what
            /// every live path wants: a global page is the world. Naming one
            /// procedural layer evaluates that layer's content alone, against
            /// air, which is what a BAKE wants and what no live path ever does.
            ///
            /// It sits in the fill target rather than in a second parameter
            /// because it is the same kind of thing as `lod` -- a property of the
            /// destination, not of the scene. A page filled with the world and a
            /// page filled with one layer are different DESTINATIONS: the first
            /// is the arena's canvas, the second is a layer's own bytes.
            ///
            /// @see compileCsgProgram()'s `onlyLayerUuid`.
            uint64_t onlyLayerUuid = 0;
        };

        /**
         * @brief Compiles and dispatches over @p chunkParams.
         *
         * @param chunkParams Materialised chunks, page indices resolved. Host
         *                    side: the evaluator uploads its own per-group
         *                    sub-lists rather than indexing into the caller's
         *                    device buffer, because a group is a scattered
         *                    subset and a kernel cannot take a stride list.
         * @param chunks      Parallel to @p chunkParams, and the reason both are
         *                    passed: the params carry the page index the kernel
         *                    needs and the refs carry the grid coordinates the
         *                    COMPILER needs, and neither struct has both.
         * @param bandMetres  Quantisation half-width. Must be the value the tree
         *                    was built with, or the bounds and the field
         *                    disagree by exactly the difference.
         */
        DispatchStats evaluateInto(const std::vector<RockChunkParams>& chunkParams,
                                   const std::vector<ChunkRef>& chunks,
                                   float bandMetres,
                                   CUstream stream,
                                   const CsgFillTarget& target = {});

        const DispatchStats& lastStats() const { return m_lastStats; }

    private:
        /// Grows the device scratch buffers. Both grow monotonically: an edit
        /// footprint is bounded by what a user can author in one drag, so the
        /// reallocation settles after the first few frames.
        bool ensureChunkCapacity(uint32_t count);
        bool ensureProgramCapacity(uint32_t bytes);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        CsgTree m_tree;

        /// Programs staged for this call, packed back to back. Rebuilt per
        /// dispatch rather than persisted, because a tree edit invalidates every
        /// program in it and a stale-entry check would cost more than the
        /// compile it saves -- the compile is a few hundred nanoseconds.
        std::vector<uint8_t> m_programBlob;

        /// hash -> byte offset into m_programBlob. THE dedupe.
        std::unordered_map<uint32_t, uint32_t> m_programByHash;

        /// Chunk lists per distinct program, indexed by the same offset.
        std::unordered_map<uint32_t, std::vector<RockChunkParams>> m_groups;

        CUdeviceptr m_dChunkList = 0;
        uint32_t    m_chunkCapacity = 0;

        CUdeviceptr m_dPrograms = 0;
        uint32_t    m_programCapacity = 0;

        DispatchStats m_lastStats;
    };

} // namespace compute::svo
