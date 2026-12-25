#pragma once

#include "core/renderContracts.h"

#include <DirectXMath.h>
#include <cstdint>
#include <iterator>
#include <vector>

namespace editor {
    // THE TOROIDAL CLIPMAP VIEW'S ARITHMETIC, with no ImGui in it.
    //
    // Split off the panel for the same reason isoTileLayout was split off the picker: the
    // PICTURE cannot be checked without a window, but the claims it makes are arithmetic --
    // where a cell lands in world space, which cells a slice keeps -- and those are
    // asserted directly in test_toroidal_cache_layout.cpp. The panel below this is then
    // only controls and a table.

    enum class ToroidalSliceMode : uint32_t {
        Volume = 0,   // everything, in 3D
        PlaneXY,      // one Z slab through the camera
        PlaneXZ,      // one Y slab through the camera

        Count
    };

    enum class ToroidalColorMode : uint32_t {
        Cascade = 0,  // the engine's one LOD ramp, shared with every other debug surface
        Bytes,        // heat map over container size
        SectorId,     // hashed, so a duplicate sector shows up as a repeated colour

        Count
    };

    inline constexpr const char* kToroidalSliceModeNames[] = { "3D", "XY Plane", "XZ Plane" };
    inline constexpr const char* kToroidalColorModeNames[] = { "LOD Level", "Bitstream Size",
                                                               "Sector ID" };

    static_assert(std::size(kToroidalSliceModeNames) == (size_t)ToroidalSliceMode::Count, "");
    static_assert(std::size(kToroidalColorModeNames) == (size_t)ToroidalColorMode::Count, "");

    // ---- what the shell pushes in ---------------------------------------------------
    //
    // Flattened deliberately: the panel takes no compute:: headers, so a change to the
    // cache's internals cannot ripple into the UI layer.

    struct ToroidalWindowRow {
        uint32_t lod = 0;

        // The window's low corner and extent in SECTORS at this cascade.
        int32_t  originSx = 0, originSy = 0, originSz = 0;
        uint32_t dimSectors = 0;

        // Where the camera actually is, in the same sector units, so the panel can state
        // the offset rather than leaving it to be eyeballed off two coordinate triples.
        int32_t  cameraSx = 0, cameraSy = 0, cameraSz = 0;

        // THE WHOLE ADDRESSABLE SECTOR SPACE at this cascade, in sectors. The window is a
        // few cells; this is every cell that EXISTS -- which is what turns the flat view
        // from "is the wrap right" into "is the window in the right PART of the world".
        // A window correctly wrapped and correctly clamped onto the wrong region looks
        // perfect in index space and obviously wrong against this.
        uint32_t sectorGridX = 0, sectorGridY = 0, sectorGridZ = 0;

        // Cells whose compressed container is still in the VRAM ring. NOT the number
        // streamed in -- see ToroidalCellRow::hasContainer.
        uint32_t populated = 0;
        uint64_t bytes = 0;

        // WHAT THE WINDOW ACTUALLY HOLDS. `answered` is cells the sweep has dealt with,
        // `resident` is cells with at least one decoded page behind them, and the two chunk
        // counts are over the whole window -- `residentChunks` of `bakedChunks` is the one
        // ratio that says whether streaming is keeping up.
        uint32_t cells          = 0;
        uint32_t answered       = 0;
        uint32_t resident       = 0;
        uint32_t withContainer  = 0;
        uint32_t residentChunks = 0;
        uint32_t bakedChunks    = 0;
    };

    struct ToroidalCellRow {
        uint32_t lod = 0;
        int32_t  sx = 0, sy = 0, sz = 0;
        uint32_t sectorIndex = 0;
        uint64_t key = 0;
        uint64_t bytes = 0;
        uint32_t chunks = 0;

        // ⚠️ THESE THREE ARE NOT THE SAME QUESTION, and the panel must never collapse them.
        //
        //   answered      -- the sweep has dealt with this cell: decoded it, or proved the
        //                    bake wrote nothing here. An unanswered cell inside the window
        //                    is the ONLY state that means streaming still owes you this.
        //   hasContainer  -- the compressed bytes are still in the VRAM ring. A cache, and
        //                    absent for three reasons that say nothing about residency:
        //                    the staging ring was full at decode time, the container was
        //                    RAW, or the ring's bump allocator lapped it.
        //   residentChunks-- one bit per chunk of the sector, set when that page is decoded
        //                    and resident RIGHT NOW. This is "is the density there".
        //
        // `occupancy` is what the bake wrote, same bit order. A sparse sector legitimately
        // has bits clear in both; occupancy 0 with answered set is a sector proved absent.
        bool     answered       = false;
        bool     hasContainer   = false;
        uint64_t occupancy      = 0;
        uint64_t residentChunks = 0;
    };

    struct ToroidalCacheView {
        bool available = false;

        uint32_t cascades = 0;
        int32_t  cameraChunk[3] = { 0, 0, 0 };

        // World placement, so the panel can project a cell without an engine pointer.
        DirectX::XMFLOAT3 worldMin{ 0.0f, 0.0f, 0.0f };

        // World units across one LOD0 chunk. X-uniform -- see [[world-grid-is-x-uniform]].
        float chunkSpan = 0.0f;

        // Chunks per sector edge at a cascade's own scale (kSectorEdge).
        uint32_t sectorEdge = 4;

        std::vector<ToroidalWindowRow> windows;
        std::vector<ToroidalCellRow>   cells;

        // Set when the snapshot was truncated, so the panel says "showing N of M" rather
        // than quietly drawing a partial clipmap that looks like a partial cache.
        uint32_t droppedCells = 0;
    };

    struct ToroidalCacheSettings {
        bool open = false;

        ToroidalSliceMode slice = ToroidalSliceMode::Volume;
        ToroidalColorMode color = ToroidalColorMode::Cascade;

        // -1 shows every cascade; 0..SVO_MAX_LODS-1 isolates one.
        int lodFilter = -1;

        bool drawWindows = true;
        bool drawCells   = true;

        bool  depthTest = true;
        float thickness = 2.0f;

        // How much of a cell's world extent the fill occupies, so neighbouring cells stay
        // visually separate. 1.0 makes the clipmap a solid brick.
        float cellScale = 0.72f;

        float fillAlpha = 0.28f;
    };

    // ---- projection ------------------------------------------------------------------
    //
    // ⚠️ THE ONE PIECE OF ARITHMETIC HERE THAT CAN BE WRONG AND STILL LOOK RIGHT.
    //
    // A cell is addressed in SECTORS of its own cascade. One sector is `sectorEdge` units,
    // and one unit at cascade `lod` is (1 << lod) LOD0 chunks -- so the scale from a
    // cell coordinate to a chunk coordinate is `sectorEdge << lod`, and dropping the
    // `<< lod` draws all eleven cascades stacked on top of each other at LOD0's scale,
    // which looks like a plausible clipmap and is one.
    //
    // Both are free functions taking explicit world parameters so they can be checked
    // without an engine.
    // ---- THE MEMORY LAYOUT: toroidal index <-> sector coordinate --------------------
    //
    // A toroidal table is `coord mod dim` on each axis, which is TOTAL: every sector in the
    // world maps to some slot, including sectors the window has never covered. That is what
    // makes the mapping worth a view of its own -- a slot index alone cannot say whether
    // what is in it is the cell that was asked for, and the whole class of bug here is a
    // slot answering for a cell it does not hold.
    //
    // These four are the arithmetic the 2D inspector draws, kept here rather than in the
    // panel because they can be asserted and a picture cannot.

    // Floor-mod, so a NEGATIVE sector wraps the way the table wraps it. C++ % truncates
    // toward zero: -1 % 8 is -1, not 7, and a view using it puts every cell left of the
    // world origin in the wrong column -- which is exactly the mapping this view exists
    // to check, broken by the checker.
    inline int32_t toroidalWrap(int32_t coord, int32_t dim) {
        if (dim <= 0) return 0;
        const int32_t m = coord % dim;
        return m < 0 ? m + dim : m;
    }

    // THE REVERSE MAP, and the reason the tooltip can name a world sector at all.
    //
    // Within a window at `origin` of `dim` cells, exactly one sector coordinate has this
    // toroidal index -- the congruence class has one representative per window -- so the
    // index un-modulos without ambiguity: origin + ((index - origin) mod dim).
    inline int32_t toroidalCoveredCoord(int32_t origin, int32_t dim, int32_t index) {
        if (dim <= 0) return origin;
        return origin + toroidalWrap(index - origin, dim);
    }

    // The flat slot a cell occupies, in the table's own order: x fastest, then z, then y.
    // Mirrors ToroidalTable::slotOf -- the two must agree, and ToroidalMemoryLayoutTest
    // is what says so.
    inline int32_t toroidalSlotIndex(int32_t tx, int32_t ty, int32_t tz, int32_t dim) {
        if (dim <= 0) return 0;
        return ty * (dim * dim) + tz * dim + tx;
    }

    // ---- the chunks inside one sector ------------------------------------------------
    //
    // A sector is `edge`^3 chunks and its container packs them in ONE order: x fastest,
    // then z, then y. That is SectorSpace::pageAt's order and the order
    // ToroidalPageCache::claimSector binds its slots in, and the occupancy and residency
    // masks are both indexed by it. A breakdown drawn in any other order is a plausible
    // grid with the wrong chunk under the cursor, which is worse than no grid at all.
    inline uint32_t toroidalChunkSlot(uint32_t lx, uint32_t ly, uint32_t lz, uint32_t edge) {
        if (edge == 0) return 0;
        return ly * (edge * edge) + lz * edge + lx;
    }

    struct ToroidalChunkOffset {
        uint32_t x = 0, y = 0, z = 0;
    };

    inline ToroidalChunkOffset toroidalChunkOffset(uint32_t slot, uint32_t edge) {
        ToroidalChunkOffset out;
        if (edge == 0) return out;
        out.x = slot % edge;
        out.z = (slot / edge) % edge;
        out.y = slot / (edge * edge);
        return out;
    }

    inline uint32_t toroidalPopcount(uint64_t mask) {
        uint32_t n = 0;
        while (mask) { mask &= mask - 1ull; ++n; }
        return n;
    }

    // Which axis of the 3D table each axis of a 2D slice is. Horizontal, vertical, depth.
    enum class Toroidal2DPlane : uint32_t {
        XY = 0,
        XZ,
        YZ,

        Count
    };

    inline constexpr const char* kToroidal2DPlaneNames[] = { "XY", "XZ", "YZ" };

    static_assert(std::size(kToroidal2DPlaneNames) == (size_t)Toroidal2DPlane::Count, "");

    // For plane "AB": horizontal is A, vertical is B, depth is whatever is left. Returned
    // as indices into an (x, y, z) triple so the caller never has to switch on the plane
    // twice and get the two switches out of step.
    struct Toroidal2DAxes {
        uint32_t horizontal = 0;
        uint32_t vertical   = 1;
        uint32_t depth      = 2;
    };

    inline Toroidal2DAxes toroidal2DAxes(Toroidal2DPlane plane) {
        switch (plane) {
            case Toroidal2DPlane::XZ: return Toroidal2DAxes{ 0, 2, 1 };
            case Toroidal2DPlane::YZ: return Toroidal2DAxes{ 1, 2, 0 };
            case Toroidal2DPlane::XY:
            default:                  return Toroidal2DAxes{ 0, 1, 2 };
        }
    }

    // WHICH SPACE THE FLAT GRID'S AXES ARE IN. Two different questions, and neither
    // answers the other:
    //
    //   * ToroidalIndices -- axes are [0, dim). This is the MEMORY: it shows the wrap, the
    //     seam, and whether a slot holds what the window says it holds. It cannot show
    //     WHERE the window is, because in this space the window is the whole picture.
    //   * SvoSpace -- axes are the cascade's full sector grid. This shows the window as a
    //     small rectangle inside everything that exists, which is the only view that can
    //     show it sitting in the wrong place, clamped to the wrong edge, or hanging off
    //     the world.
    //   * AllLods -- axes are LOD0 SECTOR coordinates, and every cascade is drawn into
    //     them at once. This is the only view that can show the cascades' RELATIONSHIP:
    //     a coarse window is meant to enclose the finer one inside it, and an origin
    //     rule that is a sector out on one cascade puts a crack along one face that no
    //     single-cascade view can show, because each window is individually correct.
    enum class Toroidal2DSpace : uint32_t {
        ToroidalIndices = 0,
        SvoSpace,
        AllLods,

        Count
    };

    inline constexpr const char* kToroidal2DSpaceNames[] = { "Toroidal indices",
                                                             "Full SVO space",
                                                             "All LODs" };

    static_assert(std::size(kToroidal2DSpaceNames) == (size_t)Toroidal2DSpace::Count, "");

    struct Toroidal2DSettings {
        bool open = false;

        Toroidal2DSpace space = Toroidal2DSpace::SvoSpace;

        uint32_t lod = 0;

        Toroidal2DPlane plane = Toroidal2DPlane::XZ;

        // Index along the depth axis, in TOROIDAL indices [0, dim).
        int sliceDepth = 0;

        ToroidalColorMode color = ToroidalColorMode::Bytes;

        float cellPixels = 28.0f;

        bool showEmpty = true;

        // In SVO space the grid can be 32 cells an axis at LOD0 and one at LOD10, so the
        // cell size is fitted to the window rather than dialled in by hand. The slider
        // above stays the ceiling.
        bool fitToWindow = true;

        // Margin, in sectors, drawn OUTSIDE the world grid in SVO space. Not decoration:
        // a window whose origin has gone negative or run off the far edge is invisible if
        // the view stops exactly at the world bounds, and that is the mapping bug most
        // worth seeing.
        int margin = 2;

        // ---- All-LODs overlay ----------------------------------------------------

        // Populated cells, projected into LOD0 sector space and filled. Off leaves just
        // the window outlines, which is the reading for alignment; on adds what is
        // actually resident, which is the reading for coverage.
        bool overlayCells = true;

        float overlayFillAlpha = 0.16f;

        // Cascades to draw, as a bit per LOD. All of them by default -- a cascade hidden
        // by accident is a crack that cannot be seen.
        uint32_t overlayLodMask = 0xFFFFFFFFu;
    };

    // ---- projecting a cascade onto LOD0 ------------------------------------------
    //
    // A sector at cascade N spans 2^N times the chunks a LOD0 sector does, so cell X at
    // cascade N covers LOD0 sectors [X << N, (X + 1) << N). That single shift is the
    // whole of the overlay's arithmetic, and getting it wrong draws eleven perfectly
    // nested rectangles that agree with nothing.
    inline int32_t toroidalToLod0Sector(int32_t sectorCoord, uint32_t lod) {
        return sectorCoord * static_cast<int32_t>(1u << lod);
    }

    // A window as a half-open box in LOD0 sector units.
    struct ToroidalLod0Span {
        int32_t lo[3] = { 0, 0, 0 };
        int32_t hi[3] = { 0, 0, 0 };
    };

    ToroidalLod0Span toroidalWindowInLod0Sectors(const ToroidalWindowRow& window);

    // THE CRACK TEST, and the reason this mode exists. In LOD0 sector units a coarser
    // cascade's window must contain the next finer one's outright: the finer cascade is
    // the cutout of the coarser, so a face the coarse window does not reach is terrain
    // that neither cascade is resident for.
    //
    // Reports the FIRST failing face rather than a bool, so the overlay can draw that one
    // edge red instead of the whole rectangle -- "L2 is a sector short on -X" is
    // actionable and "L2 is wrong" is not. outSide is -1 for the low face, +1 for the
    // high one; both are left alone when the windows nest.
    bool toroidalWindowEncloses(const ToroidalWindowRow& coarse, const ToroidalWindowRow& fine,
                                uint32_t& outAxis, int& outSide);

    // The engine's ONE cascade ramp, shared with every other debug surface -- see
    // core::pageIdCascadeColour. A second ramp here would make two debug views disagree
    // about which colour LOD3 is, which is worse than either being wrong.
    DirectX::XMFLOAT4 toroidalCascadeColour(uint32_t lod, uint32_t cascades, float alpha);

    bool toroidalPassesLodFilter(const ToroidalCacheSettings& settings, uint32_t lod);

    // THE SLICE. A box survives when the plane through the camera passes through it --
    // which for an axis-aligned box is one interval test, not an intersection.
    bool toroidalPassesSlice(ToroidalSliceMode mode, const DirectX::XMFLOAT3& boxMin,
                             const DirectX::XMFLOAT3& boxMax,
                             const DirectX::XMFLOAT3& camera);

    void toroidalCellBounds(const ToroidalCacheView& view, uint32_t lod,
                            int32_t sx, int32_t sy, int32_t sz, float scale,
                            DirectX::XMFLOAT3& outMin, DirectX::XMFLOAT3& outMax);

    void toroidalWindowBounds(const ToroidalCacheView& view, const ToroidalWindowRow& window,
                              DirectX::XMFLOAT3& outMin, DirectX::XMFLOAT3& outMax);

    // Everything the settings ask for, as world boxes ready for DebugBoxPass. `camera` is
    // what the slice modes cut through.
    renderer::DebugBoxSettings buildToroidalDebugBoxes(const ToroidalCacheView& view,
                                                       const ToroidalCacheSettings& settings,
                                                       const DirectX::XMFLOAT3& camera);
}
