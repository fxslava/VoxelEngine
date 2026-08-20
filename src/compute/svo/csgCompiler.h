/**
 * @file csgCompiler.h
 * @brief Turns the global CSG tree into one chunk's postfix program.
 *
 * CPU-side, non-CUDA, and beside the other geometry code so it is testable
 * without a GPU (tests/suites/test_csg_compiler.cpp).
 *
 * ============================================================================
 * WHAT THE COMPILER IS FOR, AND IT IS NOT CODE GENERATION
 * ============================================================================
 *
 * The bytecode is the easy half. The valuable half is the PRUNE: one post-order
 * pass per chunk that folds away every node the chunk cannot see, so the
 * program the interpreter runs is the subtree that survives rather than every
 * modifier whose AABB happens to overlap.
 *
 * That is what replaces per-placement chunk culling. There is no runtime test
 * of "does this modifier reach this chunk?" because a modifier that does not is
 * NOT IN THE PROGRAM -- the chunk's program *is* the cull, decided once on the
 * CPU instead of per voxel on the GPU.
 *
 * Two folds are worth naming because they are what make it more than a filter:
 *
 *   * A chunk whose program folds to nothing but the base needs no launch at
 *     all. In open terrain that is almost every chunk.
 *   * A chunk whose program folds to EMPTY is provably air, which generalises
 *     page reclamation from "no placement covers this" to a statement that
 *     holds in a world with terrain in it.
 *
 * ============================================================================
 * THE ASYMMETRY THAT MUST NOT BE SMOOTHED OVER
 * ============================================================================
 *
 * For Union and Subtract, a chunk that misses operand B simplifies to A.
 * For INTERSECT, a chunk that misses operand B simplifies to EMPTY.
 *
 * Getting that backwards produces a world that is solid everywhere the
 * intersection is not, which reads as "the CSG deleted itself" rather than as a
 * pruning bug. The lattice below is written as one table for exactly that
 * reason, and tests/suites/test_csg_compiler.cpp is that table as a test matrix.
 *
 * @see docs/astCsg/design.md §3.
 */

#pragma once

#include "compute/svo/csgContracts.h"
#include "compute/svo/csgTree.h"

#include <cstdint>

namespace compute::svo {

    /// One chunk's compiled program, plus what the dispatcher needs to decide
    /// whether to launch anything at all.
    struct CsgProgramBuild {
        /// Only the first `program.header.programBytes` are meaningful.
        CsgProgram program{};

        /**
         * @brief The whole expression folded to air.
         *
         * A PROOF that the chunk is empty, not an observation: every node that
         * could have written to it was pruned or muted. That is stronger than
         * the old "no placement covers this chunk", which was only a proof of
         * air in a world with no terrain -- so page reclamation can act on it in
         * every world.
         */
        bool isEmpty = false;

        /**
         * @brief The expression folded to nothing but the base field.
         *
         * The common case by an enormous margin: open terrain far from every
         * modifier. Nothing has to be launched -- the chunk already holds
         * exactly what the program would write.
         */
        bool isBaseOnly = false;

        /// The tree overflowed a fixed capacity (leaves, ops or stack). The
        /// program is still valid and still conservative -- the overflowing
        /// subtree compiles to EMPTY -- but it is not the authored expression,
        /// so the caller logs once per tree version rather than per chunk.
        bool overflowed = false;

        /// Distinct leaves emitted. Zero for an empty or base-only program.
        uint32_t leafCount() const { return program.header.leafCount; }
    };

    /**
     * @brief Compiles the tree against one chunk's world box.
     *
     * @param tree        Rebuilt and current. The compiler reads its resolved
     *                    globals and bounds and never touches the registry.
     * @param chunkQuery  The chunk's world AABB, ALREADY DILATED by one voxel.
     *
     * THE DILATION IS THE CALLER'S JOB and it is not slack. Marching Cubes reads
     * the eight corners of each cell, so a surface sitting exactly on a chunk's
     * last voxel plane is reconstructed from densities one voxel into the NEXT
     * chunk. Compiling against an undilated box prunes the node that owns those
     * densities and the shape develops a seam precisely at the chunk boundary --
     * which looks like a mesher bug and is not one. collectOverlappedChunks()
     * applies the same dilation on the other side of this contract.
     */
    /**
     * @param onlyLayerUuid  0 -- the default -- compiles the WHOLE layer stack,
     *        which is the world. Naming a procedural layer instead compiles that
     *        layer's CONTENT ALONE, against air, with no substrate beneath it and
     *        no stack join on top.
     *
     * ⚠️ ISOLATION IS WHAT "VOXELIZE THIS LAYER" MEANS, and getting it from the
     * world program is not possible. A baked `VoxelLayer` carries its ancestor's
     * blend mode and is composited by `DensityCompositor` AFTER the CSG stack --
     * so the bytes it holds must be the layer's own contribution and nothing
     * else. The old pass took its density from the global arena, i.e. from the
     * finished composite, which meant a voxelized layer contained the terrain and
     * every other layer inside its box: harmless-looking under Union over static
     * ground, and destructive the moment the layer's mode is Subtract, because
     * the frozen copy fills back in exactly what the subtraction removed.
     *
     * The stack join is deliberately NOT applied here. `Subtract` alone at the
     * bottom of a stack folds to EMPTY (see run()), which is right for the world
     * and wrong for a bake: the volume a Subtract layer removes is precisely what
     * has to be stored, and the compositor subtracts it later using the mode
     * recorded on the layer.
     *
     * @see offlineVoxelizer.h -- the one caller that passes a non-zero uuid.
     */
    CsgProgramBuild compileCsgProgram(const CsgTree& tree, const WorldBounds& chunkQuery,
                                      uint64_t onlyLayerUuid = 0);

    /**
     * @brief The chunk's world AABB, dilated for the Marching Cubes stencil.
     *
     * The query box compileCsgProgram() expects. Here rather than at each call
     * site so the dilation cannot be applied twice or forgotten once.
     */
    WorldBounds csgChunkQueryBounds(const SvoWorldConfig& config,
                                    int32_t cx, int32_t cy, int32_t cz);

    /**
     * @brief The same query box for a COARSE GROUP: the volume one uniform 32^3
     *        page covers at @p lod, dilated by one voxel OF THAT CASCADE.
     *
     * ⚠️ THE DILATION SCALES WITH THE CASCADE AND THAT IS THE WHOLE POINT OF A
     * SEPARATE FUNCTION. The stencil is one voxel wide in VOXELS, so at LOD2 it
     * is four metres wide, not one. Dilating a 128 m box by a LOD0 voxel prunes
     * the node that owns the densities the mesher reads across the group seam,
     * and the far field seams at exactly the group boundaries -- which reads as
     * a broken LOD transition and is a pruning bug.
     *
     * @param gx,gy,gz THE GROUP'S coordinates, not its anchor chunk's. Same
     *        convention as CoarseFillLaunch, and for the same reason: the anchor
     *        is `group * span`, so passing it puts the box `span` times too far
     *        from the origin.
     */
    WorldBounds csgCoarseQueryBounds(const SvoWorldConfig& config,
                                     int32_t gx, int32_t gy, int32_t gz, uint32_t lod);

} // namespace compute::svo
