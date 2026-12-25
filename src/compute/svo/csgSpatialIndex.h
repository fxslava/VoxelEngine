#pragma once

// ============================================================================
// THE SVO-ALIGNED SPATIAL INDEX.
//
// "Does anything reach this box" used to be answered by unioning the influence
// bounds of every node in the CSG tree, per call. On CraterLandscape that is 1,681
// bounds per query and the vista traversal asks ~4,000 times a frame -- 6.9 M
// unions, 72 ms, and the answer is one AABB overlap test at the end of it.
//
// This replaces the union with a lookup, and the partitioner is THE SVO ITSELF.
// There is no free-floating BVH here: the cells are exactly the cascade units
// coarsePageSpace.h already defines, so a unit index the traversal is holding is
// the key, with no coordinate conversion and no second spatial convention that
// could disagree with the one the pages are stored under.
//
// SHAPE OF THE INDEX. LOD0's macro-chunk grid holds the real content: for each
// occupied chunk, the list of primitives whose reach covers it. Every coarser
// cascade holds a sparse set of occupied units, built by AGGREGATING LOD0's keys
// upward -- a unit is occupied exactly when one of the chunks inside it is. That is
// a mip pyramid over occupancy, it costs |occupied chunks| x cascades to build
// rather than |primitives| x |cells|, and it is conservative by construction:
// a box that overlaps a coarse unit overlaps at least one chunk within it, because
// the chunks tile the unit.
//
// ⚠️ CONSERVATISM IS THE WHOLE CONTRACT. VistaRenderManager takes a false "empty"
// as permission to stop descending and never asks again -- the hole does not heal.
// Two places this is easy to get wrong:
//
//   * A LEAF'S REACH IS NOT ITS OWN BOUNDS. A blend pulls matter outward at every
//     operator between the leaf and the root, so what is indexed is the leaf's solid
//     bounds dilated by the SUM of the join dilations along its whole path up. Summing
//     over-counts (blends do not compose additively) and that is the safe direction.
//   * A BAKED LAYER IS WORLD. Voxelizing destroys the primitives it baked, so a tree
//     that has been fully baked is EMPTY and indexing only the AST would answer "air"
//     for the entire scene. Layer footprints are indexed as cover boxes alongside the
//     primitives. See the note on build().
// ============================================================================

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/proceduralPrimitive.h"
#include "compute/svo/svoWorldConfig.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace compute::svo {

    struct CsgSpatialIndexStats {
        uint64_t treeVersion      = 0;
        uint64_t layerGeneration  = 0;

        uint32_t leaves      = 0;   // CSG leaves indexed
        uint32_t primitives  = 0;   // of those, ones with an IProceduralPrimitive
        uint32_t coverBoxes  = 0;   // baked layers and the canvas substrate

        uint32_t occupiedChunks = 0;
        uint32_t occupiedUnits[SVO_MAX_LODS] = {};

        uint64_t entries     = 0;   // total (chunk, leaf) insertions at LOD0
        uint64_t buildMicros = 0;
    };

    class CsgSpatialIndex {
    public:
        // Rebuild from scratch. `bakedFootprints` are the world boxes of every resident
        // VoxelLayer -- see the note at the top about why the AST alone is not the world.
        void build(const CsgTree& tree,
                   const SvoWorldConfig& world,
                   const std::vector<WorldBounds>& bakedFootprints,
                   uint64_t layerGeneration);

        void clear();

        bool isBuilt() const { return m_built; }

        // The key the refresh is gated on. Both halves matter: a bake changes the world
        // without touching the tree, and an edit changes the tree without touching a bake.
        bool isCurrentFor(uint64_t treeVersion, uint64_t layerGeneration) const {
            return m_built && m_stats.treeVersion == treeVersion
                           && m_stats.layerGeneration == layerGeneration;
        }

        // THE QUERY THE ORACLE MAKES. O(1) at every cascade above 0; at LOD0 it is O(1)
        // plus a bounded walk of the chunk's own primitive list.
        bool mayHoldGeometry(uint32_t lod, uint32_t unitIdx) const;

        // Box form, for a caller holding no unit index (VistaManager works in world
        // boxes). Walks the chunk range the box covers and stops at the first hit.
        bool mayHoldGeometry(const WorldBounds& box) const;

        // The primitives reaching one LOD0 chunk -- the "localized BVH node" the SVO cell
        // links to. A view into the CSR arrays, not a copy; valid until the next build().
        struct ChunkLeaves {
            const uint32_t* data = nullptr;
            uint32_t        count = 0;

            const uint32_t* begin() const { return data; }
            const uint32_t* end()   const { return data + count; }
            bool empty() const { return count == 0; }
        };

        ChunkLeaves primitivesInChunk(uint32_t macroIdx) const;

        const IProceduralPrimitive* primitive(uint32_t leafIndex) const;

        // The world box of one cascade unit, in the same arithmetic VistaManager uses.
        WorldBounds unitBounds(uint32_t lod, uint32_t unitIdx) const;

        const CsgSpatialIndexStats& stats() const { return m_stats; }

        // Beyond this many primitives in one chunk the analytical refinement is skipped
        // and the chunk answers from the AABB test alone. A cap rather than a curve: the
        // refinement is a per-primitive interval, and a chunk that hundreds of shapes
        // reach is going to answer "occupied" anyway.
        static constexpr uint32_t kMaxAnalyticalPerChunk = 64;

    private:
        struct Leaf {
            WorldBounds box;                              // solid, dilated by the path reach
            float reach = 0.0f;
            std::unique_ptr<IProceduralPrimitive> shape;  // null for a cover box
        };

        void aggregateUpward();

        bool chunkRangeOf(const WorldBounds& box,
                          int32_t& x0, int32_t& y0, int32_t& z0,
                          int32_t& x1, int32_t& y1, int32_t& z1) const;

        std::vector<Leaf> m_leaves;

        // LOD0, as CSR: m_chunkLeaf[m_chunkOffset[i] .. m_chunkOffset[i+1]) are the leaves
        // reaching chunk i.
        //
        // Deliberately not a hash map keyed by chunk. The first version was, and building
        // it cost 122 ms for this scene's 1.52 M (chunk, leaf) pairs -- a hitch on every
        // edit, since an edit bumps the tree version. Two counting passes over the same
        // pairs into a flat array cost a fraction of that and make the query an index
        // rather than a probe.
        std::vector<uint32_t> m_chunkOffset;   // gridCells + 1
        std::vector<uint32_t> m_chunkLeaf;     // entries

        // LOD1..: one byte per unit of that cascade, aggregated from LOD0's occupancy.
        // Dense because a cascade's grid is 8^lod smaller than LOD0's -- all ten together
        // come to about 14% of the chunk count.
        std::vector<uint8_t> m_occupied[SVO_MAX_LODS];

        // Set only when there is no grid to index against -- a world with no dimensions.
        // A leaf that genuinely covers everything needs no flag: the CSR lists it in every
        // chunk, which is correct and costs one entry each rather than a special case.
        bool m_worldIsCovered = false;

        SvoWorldConfig m_world{};
        float          m_chunkSpan = 0.0f;

        bool m_built = false;

        CsgSpatialIndexStats m_stats;
    };
}
