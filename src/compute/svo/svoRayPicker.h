#pragma once

#include "compute/svo/svoManager.h"

#include <DirectXMath.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace compute::svo {

    // Tool B's geometry half: a ray, and the macro chunks it crosses in order.
    //
    // Deliberately free of the caches, of CUDA and of D3D12. What a chunk CONTAINS is a
    // separate question asked by the annotating layer above this -- keeping the two apart
    // is what lets the traversal itself be asserted without a device, and what stops a
    // picker that agrees with the renderer because it asked the renderer.
    struct PickRay {
        DirectX::XMFLOAT3 origin{ 0.0f, 0.0f, 0.0f };

        // Normalised by rayFromNdc; marchChunks normalises defensively anyway, because a
        // t in metres is only meaningful against a unit direction.
        DirectX::XMFLOAT3 direction{ 0.0f, 0.0f, 1.0f };
    };

    struct RayChunkHit {
        int32_t  cx = 0, cy = 0, cz = 0;
        uint32_t macroIdx = 0;

        // Metres along the ray. tEnter is where the ray crosses into this chunk, so a hit
        // list is ordered by it and the first hit is the nearest matter the ray could meet.
        //
        // This IS the AABB intersection: for an axis-aligned grid cell the DDA's span and
        // the slab test give the same two roots, so [tEnter, tExit] is exact rather than
        // an approximation of the box.
        float tEnter = 0.0f;
        float tExit  = 0.0f;

        // The chunk's world box, and where the ray crosses it. Reported rather than left
        // to the caller because a seam is a disagreement between two boxes, and comparing
        // them by eye needs both stated in the same units.
        DirectX::XMFLOAT3 aabbMin{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 aabbMax{ 0.0f, 0.0f, 0.0f };

        DirectX::XMFLOAT3 enterPoint{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 exitPoint{ 0.0f, 0.0f, 0.0f };

        // Which face the ray came in through: 0/1/2 = the X/Y/Z slab, 3 = it began inside
        // this chunk (the camera's own cell). enterSign is -1 for the low face, +1 high.
        uint8_t enterAxis = 3;
        int8_t  enterSign = 0;

        const char* enterFaceName() const {
            switch (enterAxis) {
            case 0: return enterSign < 0 ? "+X face" : "-X face";
            case 1: return enterSign < 0 ? "+Y face" : "-Y face";
            case 2: return enterSign < 0 ? "+Z face" : "-Z face";
            default: return "started inside";
            }
        }
    };

    // The world box the CHUNK GRID actually covers, which is not worldMax.
    //
    // The grid is X-uniform: every axis steps by getVoxelSizeX(), so the Y extent is
    // gridY * SVO_PAGE_DIM * voxelSizeX and over-covers worldMax.y whenever the authored
    // box does not divide evenly. Using getVoxelSizeY() here misplaces every chunk on the
    // Y axis by up to a whole row.
    struct ChunkGridSpace {
        DirectX::XMFLOAT3 worldMin{ 0.0f, 0.0f, 0.0f };

        float chunkWorldSize = 0.0f;
        float voxelSize      = 0.0f;

        uint32_t gridX = 0, gridY = 0, gridZ = 0;

        DirectX::XMFLOAT3 worldMaxCovered() const {
            return DirectX::XMFLOAT3(worldMin.x + chunkWorldSize * static_cast<float>(gridX),
                                     worldMin.y + chunkWorldSize * static_cast<float>(gridY),
                                     worldMin.z + chunkWorldSize * static_cast<float>(gridZ));
        }

        bool contains(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= 0 && cy >= 0 && cz >= 0
                && static_cast<uint32_t>(cx) < gridX
                && static_cast<uint32_t>(cy) < gridY
                && static_cast<uint32_t>(cz) < gridZ;
        }

        // Y-MAJOR: cy * gridX * gridZ + cz * gridX + cx. Matches collectOverlappedChunks,
        // svoLayerTopology and the decode in voxelRenderManager, none of which share a
        // helper -- so this is asserted against the engine's own producer in the tests
        // rather than restated from memory. Getting it wrong does not fail loudly: every
        // cache lookup simply misses, and the picker reports an empty world.
        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>(cy) * gridX * gridZ
                 + static_cast<uint32_t>(cz) * gridX
                 + static_cast<uint32_t>(cx);
        }

        DirectX::XMFLOAT3 chunkMin(int32_t cx, int32_t cy, int32_t cz) const {
            return DirectX::XMFLOAT3(worldMin.x + chunkWorldSize * static_cast<float>(cx),
                                     worldMin.y + chunkWorldSize * static_cast<float>(cy),
                                     worldMin.z + chunkWorldSize * static_cast<float>(cz));
        }

        // The exact inverse of chunkMin, in constant time. A world point that came off the
        // GBuffer is already the answer a march was approximating, so the chunk it lies in
        // is one subtract, one divide and one floor per axis -- no traversal, no cache
        // lookup, and no dependence on what happens to be resident.
        //
        // FLOOR, NOT TRUNCATE. A cast to int32_t rounds toward zero, so every point in
        // (-chunkWorldSize, 0) would land in chunk 0 alongside the whole first positive
        // chunk, making cell 0 twice as tall as every other one. Positions below worldMin
        // are outside the grid and must stay negative for contains() to reject them.
        void chunkAt(const DirectX::XMFLOAT3& world,
                     int32_t& cx, int32_t& cy, int32_t& cz) const {
            const auto axis = [this](float value, float minimum) {
                if (chunkWorldSize <= 0.0f) return static_cast<int32_t>(0);
                return static_cast<int32_t>(
                    std::floor((value - minimum) / chunkWorldSize));
            };

            cx = axis(world.x, worldMin.x);
            cy = axis(world.y, worldMin.y);
            cz = axis(world.z, worldMin.z);
        }
    };

    ChunkGridSpace chunkGridSpaceOf(const SvoWorldConfig& config);

    // Unprojects a viewport pick. `ndc` is [-1,1] with +Y UP, which is the convention
    // EditorCamera::screenPointToRay already uses.
    bool rayFromNdc(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection,
                    float ndcX, float ndcY, PickRay& out);

    // Clips the ray to the grid box and returns the t-range that survives. False when the
    // ray misses the world entirely -- which is a real answer for a camera looking at sky,
    // not an error.
    bool clipRayToGrid(const ChunkGridSpace& space, const PickRay& ray,
                       float& tNear, float& tFar);

    // Amanatides & Woo over the macro chunk grid. Ordered by tEnter, no chunk repeated,
    // and it clips first -- the camera is normally OUTSIDE the grid, so a DDA seeded from
    // an unclipped origin starts in a cell that does not exist.
    uint32_t marchChunks(const ChunkGridSpace& space, const PickRay& ray,
                         float tMax, uint32_t maxHits, std::vector<RayChunkHit>& out);

    // What one chunk on the ray holds, according to every oracle in the engine, asked
    // separately and reported side by side. The point is DISAGREEMENT: "empty has three
    // answers" -- AST-empty, meshed-empty and missing -- and collapsing any two of them
    // into one column is how a hole becomes invisible.
    struct RayPickChunkReport {
        // The cell the ray crossed, at the cascade the ray was marched on. At L0 that is a
        // chunk; at L it is a UNIT 2^L chunks wide, and hit.cx/cy/cz are unit coordinates
        // with hit.macroIdx the unit index -- the same address the 3D cursor uses.
        RayChunkHit hit;

        // Which cascade's grid was marched, and the chunk the crossed unit is filed under.
        // Every per-chunk oracle below is asked at this anchor, because that is where a
        // group's geometry and its record actually live.
        uint32_t lod        = 0;
        uint32_t spanChunks = 1;
        int32_t  anchorCx = 0, anchorCy = 0, anchorCz = 0;
        uint32_t anchorMacroIdx = 0;

        // The oracle the vista actually culls with: does the CSG tree's overall world box
        // overlap this chunk. It is a HULL test over the whole tree, so a true here means
        // "inside the authored region", not "there is matter at this address".
        bool astHull = false;

        // Sharper, and independent of the vista: how many individual CSG primitives have
        // solid bounds overlapping this chunk. Zero with astHull set is the interesting
        // case -- inside the hull, but no shape actually reaches here.
        uint32_t csgPrimitives = 0;

        // Per cascade. unitIdx is the GROUP this chunk belongs to at that cascade, which
        // is the address every one of these oracles is keyed by.
        //
        // Cascades 1..10 are grouped, so a group's geometry is filed ONCE, under the
        // group's anchor chunk -- every other chunk in the group has no record of its own
        // and is still covered. Asking each chunk about itself reports nine tenths of a
        // drawn world as missing, which is exactly the wrong answer for a hole hunt.
        struct Cascade {
            uint32_t unitIdx     = 0xFFFFFFFFu;
            uint32_t anchorMacro = 0xFFFFFFFFu;

            // The GROUP's world box at this cascade -- the box the block drawn here
            // actually covers. A LOD seam is this box disagreeing with the neighbouring
            // cascade's box about where the surface between them belongs, so both have to
            // be readable side by side.
            DirectX::XMFLOAT3 unitAabbMin{ 0.0f, 0.0f, 0.0f };
            DirectX::XMFLOAT3 unitAabbMax{ 0.0f, 0.0f, 0.0f };
            uint32_t          unitSpanChunks = 0;

            bool vistaOccupied   = false;
            bool meshedEmpty     = false;
            bool densityResident = false;

            // The GROUP's run at this cascade, looked up at the anchor. This is what
            // decides whether the volume containing this chunk can be drawn.
            bool     groupStoredRun   = false;
            bool     groupResolvedRun = false;
            uint32_t groupVertices    = 0;
        };
        Cascade cascade[SVO_MAX_LODS];

        // The mesh cache's record for this chunk, if it has one at all.
        bool     recordFound   = false;
        uint8_t  state         = 0;
        uint16_t storedMask    = 0;
        uint16_t resolvedMask  = 0;
        uint16_t fallbackMask  = 0;

        // The cascade the bands ask for at this chunk's distance, and the finest cascade
        // that actually resolved. desired < finest is detail owed; finest == SVO_MAX_LODS
        // with matter present is a hole.
        uint32_t desiredLod = SVO_MAX_LODS;
        uint32_t finestLod  = SVO_MAX_LODS;
    };

    // The GROUP grid at one cascade, and where a group sits in the world.
    //
    // A unit at cascade L spans coarseGroupSpan(L) chunks per axis, so this -- not the
    // chunk grid -- is the address space the 3D cursor steps through. Stepping the chunk
    // grid at a coarse cascade would move the cursor a fraction of its own size.
    struct UnitGridSpace {
        ChunkGridSpace chunks;

        uint32_t lod        = 0;
        uint32_t spanChunks = 1;
        float    worldSize  = 0.0f;

        uint32_t gx = 0, gy = 0, gz = 0;

        bool contains(int32_t x, int32_t y, int32_t z) const {
            return x >= 0 && y >= 0 && z >= 0
                && static_cast<uint32_t>(x) < gx
                && static_cast<uint32_t>(y) < gy
                && static_cast<uint32_t>(z) < gz;
        }

        uint32_t unitIndex(int32_t x, int32_t y, int32_t z) const {
            return static_cast<uint32_t>(y) * gx * gz
                 + static_cast<uint32_t>(z) * gx
                 + static_cast<uint32_t>(x);
        }

        DirectX::XMFLOAT3 unitMin(int32_t x, int32_t y, int32_t z) const {
            return chunks.chunkMin(x * static_cast<int32_t>(spanChunks),
                                   y * static_cast<int32_t>(spanChunks),
                                   z * static_cast<int32_t>(spanChunks));
        }

        // The unit grid stated as a CELL grid, so the DDA can march this cascade with no
        // knowledge of cascades at all: a unit at L is just a cell 2^L chunks wide.
        //
        // The two index formulas are the same expression, so the marched cell index IS
        // unitIndex() and the marched cell box IS unitMin() -- which is what makes a ray
        // at L2 and the 3D cursor at L2 agree by construction rather than by arithmetic
        // repeated in two places.
        ChunkGridSpace asCellSpace() const {
            ChunkGridSpace cells;
            cells.worldMin       = chunks.worldMin;
            cells.voxelSize      = chunks.voxelSize;
            cells.chunkWorldSize = worldSize;
            cells.gridX = gx;
            cells.gridY = gy;
            cells.gridZ = gz;
            return cells;
        }

        // The chunk a unit is filed under: its low corner, which is the address every
        // per-chunk oracle in the engine is keyed by.
        int32_t anchorAxis(int32_t unitAxis) const {
            return unitAxis * static_cast<int32_t>(spanChunks);
        }
    };

    UnitGridSpace unitGridSpaceOf(const SvoWorldConfig& config, uint32_t lod);

    // What one UNIT at one cascade holds, for the 3D cursor. Same oracles the ray asks,
    // addressed by group rather than arrived at by crossing one.
    struct SvoUnitReport {
        bool valid = false;

        uint32_t lod = 0;
        int32_t  gx = 0, gy = 0, gz = 0;

        uint32_t unitIdx     = 0xFFFFFFFFu;
        uint32_t anchorMacro = 0xFFFFFFFFu;
        int32_t  anchorCx = 0, anchorCy = 0, anchorCz = 0;

        uint32_t spanChunks = 1;
        DirectX::XMFLOAT3 aabbMin{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 aabbMax{ 0.0f, 0.0f, 0.0f };

        uint32_t csgPrimitives = 0;

        bool vistaOccupied   = false;
        bool meshedEmpty     = false;
        bool densityResident = false;

        bool     groupStoredRun   = false;
        bool     groupResolvedRun = false;
        uint32_t groupVertices    = 0;

        // EVERY cascade over this same volume, each asked at ITS OWN anchor -- which is the
        // only place that cascade's run is filed. A bitmask could say a run exists; only
        // the vertex count says what is actually there, and "L2 has 3156 and L1 has none"
        // is the shape of every detail stall this engine produces.
        bool     cascadeStored[SVO_MAX_LODS]   = {};
        bool     cascadeResolved[SVO_MAX_LODS] = {};
        uint32_t cascadeVertices[SVO_MAX_LODS] = {};
        bool     cascadeDensity[SVO_MAX_LODS]  = {};
        bool     cascadeEmpty[SVO_MAX_LODS]    = {};
        uint32_t cascadeUnitIdx[SVO_MAX_LODS]  = {};

        // What the bake queues think of this unit RIGHT NOW. A unit with no run that
        // nothing has queued is stalled; the same unit with an addition pending is merely
        // late, and the two look identical in a bitmask.
        bool queueNeeded     = false;
        bool queueAdding     = false;
        bool queueEvicting   = false;
        bool queueBatching   = false;
        bool queueGuaranteed = false;

        // Only populated with --trace-holes; the journal is not kept otherwise.
        bool     journalKnown     = false;
        uint32_t journalBatched   = 0;
        uint32_t journalPublished = 0;
        uint32_t journalEmpty     = 0;
        uint32_t journalEvicted   = 0;
        uint32_t journalBudgetEvicted = 0;
        uint32_t journalWithheld  = 0;
        uint32_t journalAllocFail = 0;
        uint32_t journalRefused   = 0;
        uint32_t journalVertices  = 0;

        bool     anchorRecordFound = false;
        uint8_t  anchorState  = 0;
        uint16_t storedMask   = 0;
        uint16_t resolvedMask = 0;

        // Metres from the eye to the unit's centre, and the cascade the bands would ask
        // for there -- so "you are looking at L2 where the camera wants L0" is legible.
        float    distanceMetres = 0.0f;
        uint32_t desiredLod     = SVO_MAX_LODS;
    };

    // The per-cascade flag string the log lines and the Picker panel both show:
    //   d density resident | S the group holds a run | R the pool still resolves it
    //   e the mesher measured this group empty | o the AST oracle calls it solid
    // Shared so the panel and the log can never drift into two vocabularies.
    std::string formatCascades(const RayPickChunkReport& report);

    // ONE LINE THAT SAYS WHAT formatCascades() JUST PRINTED. It is not decoration: the
    // flags are five unlabelled characters, and two of them read as their own opposite to
    // anyone who has not opened this file. `e` is a POSITIVE measurement -- the mesher ran
    // and found no surface -- not "unknown" and not "missing"; `o` says the unit is INSIDE
    // the vista's drawn set, so `[---eo]` is a healthy chunk of air, not a fault. That
    // exact string has been read as "empty and outside the window" and filed as a
    // streaming bug.
    const char* cascadeFlagLegend();

    struct RayPickResult {
        PickRay ray;

        // The cascade whose grid was marched. The step size, every reported coordinate and
        // every reported box are this cascade's, so a result carries the cascade with it
        // rather than leaving a reader to infer it from the box sizes.
        uint32_t lod        = 0;
        uint32_t spanChunks = 1;
        float    cellMetres = 0.0f;

        bool  hitWorld = false;
        float tNear    = 0.0f;
        float tFar     = 0.0f;

        uint32_t chunksCrossed = 0;

        std::vector<RayPickChunkReport> chunks;

        // The first chunk on the ray with any matter by ANY oracle, and the first that
        // actually had drawable geometry. The two differing is the whole question.
        int32_t firstWithMatter   = -1;
        int32_t firstWithGeometry = -1;
    };

}
