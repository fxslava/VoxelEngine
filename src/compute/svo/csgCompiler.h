#pragma once

#include "compute/svo/csgContracts.h"
#include "compute/svo/csgTree.h"

#include <cstdint>

namespace compute::svo {
    struct CsgProgramBuild {
        CsgProgram program{};

        bool isEmpty = false;

        bool isBaseOnly = false;

        // The program did not fit kCsgMaxLeaves / kCsgMaxOps / kCsgMaxStack. `isBaseOnly`
        // is set alongside it because there is no runnable program -- but the two mean
        // opposite things about the world, and reading them as the same thing is what
        // deleted the far field: base-only means "nothing of this tree reaches the box",
        // overflowed means "too much of it does". Check this FIRST at every site that
        // treats base-only as empty.
        bool overflowed = false;

        uint32_t leafCount() const { return program.header.leafCount; }
    };

    CsgProgramBuild compileCsgProgram(const CsgTree& tree, const WorldBounds& chunkQuery,
                                      uint64_t onlyLayerUuid = 0, bool seedDensity = false);

    // One page's worth of query, in the terms the fill kernel already works in: the world
    // position of voxel (0,0,0), the step between voxels and how many of them there are.
    // The splitter needs these rather than a finished WorldBounds because it has to be able
    // to name the world box of an arbitrary sub-range of the page.
    struct CsgPageQuery {
        float    originWorld[3] = { 0.0f, 0.0f, 0.0f };
        float    voxelStep      = 0.0f;
        uint32_t dim            = 0;
    };

    // A program plus the page-local voxel box, inclusive, that it is valid over. A page
    // that compiles in one piece gets exactly one of these, spanning [0, dim-1]^3.
    struct CsgProgramPiece {
        CsgProgram program{};

        uint32_t min[3] = { 0, 0, 0 };
        uint32_t max[3] = { 0, 0, 0 };

        // The piece still overflowed at the finest split the budget allowed, so its
        // program is a TRUNCATED CSG and its density is wrong rather than missing. Counted
        // and reported; never a reason to drop the piece.
        bool truncated = false;
    };

    // Compile a whole page, splitting the query box until every piece fits the leaf budget.
    //
    // A box that overflows is HALVED, never dropped. The compiler culls leaves by overlap
    // with the query, so a sub-box's program is the exact CSG restricted to that sub-box,
    // and the pieces partition the page -- their union is therefore the exact CSG over the
    // page, for any tree, with no union-only assumption.
    //
    // This exists because overflow used to be reported as `isBaseOnly` and every caller
    // read that as "this box is empty". A coarse cascade's query box is 2^lod times the
    // width of a chunk's, so it captures 2^lod times as many primitives: on a scene with a
    // field of them the far field overflowed, was recorded as air, and the cascades above
    // it were deleted from the world. See the note on `overflowed` in CsgProgramBuild.
    //
    // Returns the number of pieces written. Zero means the page genuinely holds nothing.
    uint32_t compileCsgPageProgram(const CsgTree& tree, const CsgPageQuery& page,
                                   uint64_t onlyLayerUuid, uint32_t maxPieces,
                                   std::vector<CsgProgramPiece>& out, bool seedDensity = false);

    WorldBounds csgChunkQueryBounds(const SvoWorldConfig& config,
                                    int32_t cx, int32_t cy, int32_t cz);

    WorldBounds csgCoarseQueryBounds(const SvoWorldConfig& config,
                                     int32_t gx, int32_t gy, int32_t gz, uint32_t lod);

}
