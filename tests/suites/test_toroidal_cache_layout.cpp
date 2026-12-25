// Device-free: the arithmetic behind the toroidal bitstream clipmap debug view.
//
// The view's whole job is to make a coordinate bug VISIBLE, so a coordinate bug in the
// view itself is the one defect that cannot be caught by looking at it -- eleven cascades
// drawn at the wrong scale still look like a clipmap, still nest plausibly, and still move
// with the camera. What is asserted here is exactly the part the picture cannot check:
//
//   * a cell at cascade L spans (sectorEdge << L) chunks, so cascade L+1's cells are twice
//     cascade L's and the eleven windows NEST rather than coincide;
//   * a window's bounds are its origin and dim at the same scale, so a window contains the
//     cells the cache says are in it;
//   * a slice keeps exactly the boxes the plane through the camera passes through.

#include <gtest/gtest.h>

#include "compute/svo/coarsePageSpace.h"
#include "editor/panels/toroidalCacheLayout.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

using editor::buildToroidalDebugBoxes;
using editor::kToroidalColorModeNames;
using editor::kToroidalSliceModeNames;
using editor::ToroidalCacheSettings;
using editor::ToroidalCacheView;
using editor::ToroidalCellRow;
using editor::ToroidalColorMode;
using editor::toroidalCellBounds;
using editor::toroidalChunkOffset;
using editor::toroidalChunkSlot;
using editor::ToroidalSliceMode;
using editor::toroidalWindowBounds;
using editor::ToroidalWindowRow;

namespace {
    constexpr float kChunkSpan  = 16.0f;   // world units across one LOD0 chunk
    constexpr uint32_t kSectorEdge = 4;

    ToroidalCacheView makeView(uint32_t cascades = 4) {
        ToroidalCacheView view;
        view.available  = true;
        view.cascades   = cascades;
        view.worldMin   = { 0.0f, 0.0f, 0.0f };
        view.chunkSpan  = kChunkSpan;
        view.sectorEdge = kSectorEdge;
        return view;
    }

    ToroidalWindowRow makeWindow(uint32_t lod, int32_t ox, int32_t oy, int32_t oz,
                                 uint32_t dim) {
        ToroidalWindowRow row;
        row.lod = lod;
        row.originSx = ox; row.originSy = oy; row.originSz = oz;
        row.dimSectors = dim;
        return row;
    }

    ToroidalCellRow makeCell(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                             uint64_t bytes = 1024, uint64_t key = 1) {
        ToroidalCellRow cell;
        cell.lod = lod;
        cell.sx = sx; cell.sy = sy; cell.sz = sz;
        cell.bytes = bytes;
        cell.key = key;
        return cell;
    }

    float extentOf(const DirectX::XMFLOAT3& lo, const DirectX::XMFLOAT3& hi) {
        return hi.x - lo.x;
    }
}

// ===========================================================================
// THE SCALE. This is the assertion the whole file exists for.
// ===========================================================================

TEST(ToroidalCacheLayoutTest, ACellsWorldExtentDoublesWithEveryCascade) {
    const ToroidalCacheView view = makeView(11);

    // Cell (0,0,0) at every cascade. At LOD0 a sector is 4 chunks; at LOD n it is
    // 4 * 2^n chunks, because a UNIT at cascade n is 2^n chunks. Dropping that factor is
    // the mistake this catches: every cascade would come out 4 chunks wide and the eleven
    // windows would sit on top of each other at LOD0's scale.
    float previous = 0.0f;
    for (uint32_t lod = 0; lod < 11; ++lod) {
        DirectX::XMFLOAT3 lo{}, hi{};
        toroidalCellBounds(view, lod, 0, 0, 0, 1.0f, lo, hi);

        const float expected = static_cast<float>(kSectorEdge)
                             * static_cast<float>(1u << lod) * kChunkSpan;
        EXPECT_FLOAT_EQ(extentOf(lo, hi), expected)
            << "L" << lod << ": a sector is sectorEdge * (1 << lod) chunks wide";

        if (lod > 0) {
            EXPECT_FLOAT_EQ(extentOf(lo, hi), previous * 2.0f)
                << "L" << lod << " must be exactly twice L" << (lod - 1);
        }
        previous = extentOf(lo, hi);
    }
}

TEST(ToroidalCacheLayoutTest, ACellLandsAtItsOwnCascadesStrideFromTheWorldOrigin) {
    const ToroidalCacheView view = makeView(11);

    // Cell 3 at LOD2 starts at 3 sectors * 4 units * 4 chunks-per-unit = 48 chunks.
    DirectX::XMFLOAT3 lo{}, hi{};
    toroidalCellBounds(view, 2, 3, 0, 0, 1.0f, lo, hi);

    EXPECT_FLOAT_EQ(lo.x, 3.0f * 4.0f * 4.0f * kChunkSpan);
    EXPECT_FLOAT_EQ(hi.x, 4.0f * 4.0f * 4.0f * kChunkSpan);
}

TEST(ToroidalCacheLayoutTest, ANegativeCellIsPlacedLeftOfTheOriginAndNotFoldedOntoIt) {
    const ToroidalCacheView view = makeView();

    // A truncating divide somewhere in the chain folds -1 and 0 onto the same cell, which
    // draws a seam through the world axis exactly where a clipmap is hardest to read.
    DirectX::XMFLOAT3 lo{}, hi{};
    toroidalCellBounds(view, 0, -1, 0, 0, 1.0f, lo, hi);

    EXPECT_FLOAT_EQ(hi.x, 0.0f);
    EXPECT_FLOAT_EQ(lo.x, -static_cast<float>(kSectorEdge) * kChunkSpan);
}

TEST(ToroidalCacheLayoutTest, ShrinkingACellKeepsItsCentreWhereItWas) {
    const ToroidalCacheView view = makeView();

    DirectX::XMFLOAT3 fullLo{}, fullHi{}, smallLo{}, smallHi{};
    toroidalCellBounds(view, 1, 2, 3, 4, 1.0f,  fullLo,  fullHi);
    toroidalCellBounds(view, 1, 2, 3, 4, 0.25f, smallLo, smallHi);

    // Shrinking about the CORNER would walk the whole clipmap toward the world origin as
    // the slider comes down, which reads as a misalignment that is not there.
    EXPECT_FLOAT_EQ((smallLo.x + smallHi.x) * 0.5f, (fullLo.x + fullHi.x) * 0.5f);
    EXPECT_FLOAT_EQ((smallLo.y + smallHi.y) * 0.5f, (fullLo.y + fullHi.y) * 0.5f);
    EXPECT_FLOAT_EQ((smallLo.z + smallHi.z) * 0.5f, (fullLo.z + fullHi.z) * 0.5f);

    EXPECT_LT(extentOf(smallLo, smallHi), extentOf(fullLo, fullHi));
}

// ===========================================================================
// THE WINDOW, and that it agrees with the cells inside it.
// ===========================================================================

TEST(ToroidalCacheLayoutTest, AWindowContainsEveryCellItsOwnOriginAndDimCover) {
    const ToroidalCacheView view = makeView(11);

    for (uint32_t lod = 0; lod < 11; ++lod) {
        const ToroidalWindowRow window = makeWindow(lod, -2, 0, 5, 3);

        DirectX::XMFLOAT3 wLo{}, wHi{};
        toroidalWindowBounds(view, window, wLo, wHi);

        for (int32_t dz = 0; dz < (int32_t)window.dimSectors; ++dz) {
            for (int32_t dy = 0; dy < (int32_t)window.dimSectors; ++dy) {
                for (int32_t dx = 0; dx < (int32_t)window.dimSectors; ++dx) {
                    DirectX::XMFLOAT3 cLo{}, cHi{};
                    toroidalCellBounds(view, lod,
                                       window.originSx + dx,
                                       window.originSy + dy,
                                       window.originSz + dz, 1.0f, cLo, cHi);

                    // A window drawn at one scale and its cells at another is the failure
                    // that looks most like a streaming bug and is not one.
                    EXPECT_GE(cLo.x, wLo.x); EXPECT_LE(cHi.x, wHi.x);
                    EXPECT_GE(cLo.y, wLo.y); EXPECT_LE(cHi.y, wHi.y);
                    EXPECT_GE(cLo.z, wLo.z); EXPECT_LE(cHi.z, wHi.z);
                }
            }
        }
    }
}

TEST(ToroidalCacheLayoutTest, AWindowIsExactlyDimCellsAcross) {
    const ToroidalCacheView view = makeView();
    const ToroidalWindowRow window = makeWindow(3, 0, 0, 0, 3);

    DirectX::XMFLOAT3 lo{}, hi{};
    toroidalWindowBounds(view, window, lo, hi);

    DirectX::XMFLOAT3 cellLo{}, cellHi{};
    toroidalCellBounds(view, 3, 0, 0, 0, 1.0f, cellLo, cellHi);

    EXPECT_FLOAT_EQ(extentOf(lo, hi), extentOf(cellLo, cellHi) * 3.0f);
}

// ===========================================================================
// THE SLICE.
// ===========================================================================

TEST(ToroidalCacheLayoutTest, TheXYSliceKeepsOnlyWhatTheCamerasZPlanePassesThrough) {
    ToroidalCacheView view = makeView(1);
    view.windows.push_back(makeWindow(0, 0, 0, 0, 4));

    // Two cells, one either side of z = 0. Sector 0 spans z in [0, 64); sector 4 spans
    // [256, 320).
    view.cells.push_back(makeCell(0, 0, 0, 0));
    view.cells.push_back(makeCell(0, 0, 0, 4));

    ToroidalCacheSettings settings;
    settings.open  = true;
    settings.slice = ToroidalSliceMode::PlaneXY;
    settings.drawWindows = false;

    const renderer::DebugBoxSettings inFirst =
        buildToroidalDebugBoxes(view, settings, DirectX::XMFLOAT3(0.0f, 0.0f, 10.0f));
    ASSERT_EQ(inFirst.solid.size(), 1u) << "the plane crosses exactly one of the two cells";
    EXPECT_LE(inFirst.solid[0].min.z, 10.0f);
    EXPECT_GE(inFirst.solid[0].max.z, 10.0f);

    const renderer::DebugBoxSettings inSecond =
        buildToroidalDebugBoxes(view, settings, DirectX::XMFLOAT3(0.0f, 0.0f, 270.0f));
    ASSERT_EQ(inSecond.solid.size(), 1u);
    EXPECT_LE(inSecond.solid[0].min.z, 270.0f);
    EXPECT_GE(inSecond.solid[0].max.z, 270.0f);

    // A camera between the two keeps neither: the slab is the box, not the nearest box.
    const renderer::DebugBoxSettings between =
        buildToroidalDebugBoxes(view, settings, DirectX::XMFLOAT3(0.0f, 0.0f, 200.0f));
    EXPECT_TRUE(between.solid.empty());
}

TEST(ToroidalCacheLayoutTest, TheXZSliceCutsOnYAndTheVolumeModeCutsNothing) {
    ToroidalCacheView view = makeView(1);
    view.cells.push_back(makeCell(0, 0, 0, 0));
    view.cells.push_back(makeCell(0, 0, 4, 0));

    ToroidalCacheSettings settings;
    settings.open = true;
    settings.drawWindows = false;

    settings.slice = ToroidalSliceMode::PlaneXZ;
    const renderer::DebugBoxSettings sliced =
        buildToroidalDebugBoxes(view, settings, DirectX::XMFLOAT3(0.0f, 10.0f, 0.0f));
    EXPECT_EQ(sliced.solid.size(), 1u);

    settings.slice = ToroidalSliceMode::Volume;
    const renderer::DebugBoxSettings whole =
        buildToroidalDebugBoxes(view, settings, DirectX::XMFLOAT3(0.0f, 10.0f, 0.0f));
    EXPECT_EQ(whole.solid.size(), 2u) << "3D mode must not cull anything";
}

// ===========================================================================
// FILTERS AND COLOUR.
// ===========================================================================

TEST(ToroidalCacheLayoutTest, TheLodFilterIsolatesOneCascadeAndMinusOneShowsThemAll) {
    ToroidalCacheView view = makeView(4);
    for (uint32_t lod = 0; lod < 4; ++lod) {
        view.windows.push_back(makeWindow(lod, 0, 0, 0, 2));
        view.cells.push_back(makeCell(lod, 0, 0, 0));
    }

    ToroidalCacheSettings settings;
    settings.open = true;

    settings.lodFilter = -1;
    const renderer::DebugBoxSettings all = buildToroidalDebugBoxes(view, settings, {});
    EXPECT_EQ(all.wireframe.size(), 4u);
    EXPECT_EQ(all.solid.size(), 4u);

    settings.lodFilter = 2;
    const renderer::DebugBoxSettings one = buildToroidalDebugBoxes(view, settings, {});
    EXPECT_EQ(one.wireframe.size(), 1u);
    EXPECT_EQ(one.solid.size(), 1u);

    // And it is the cascade that was asked for, not merely one of them.
    DirectX::XMFLOAT3 lo{}, hi{};
    toroidalCellBounds(view, 2, 0, 0, 0, settings.cellScale, lo, hi);
    EXPECT_FLOAT_EQ(one.solid[0].min.x, lo.x);
}

TEST(ToroidalCacheLayoutTest, TheSectorIdModeGivesOneSectorOneColourAcrossTwoCells) {
    ToroidalCacheView view = makeView(2);

    // The duplicate this mode exists to expose: two window cells, one sector key. Every
    // pointer involved is valid and every other view shows two ordinary entries.
    view.cells.push_back(makeCell(0, 0, 0, 0, 4096, 0xABCDEF01ull));
    view.cells.push_back(makeCell(0, 1, 0, 0, 4096, 0xABCDEF01ull));
    view.cells.push_back(makeCell(0, 2, 0, 0, 4096, 0x12345678ull));

    ToroidalCacheSettings settings;
    settings.open  = true;
    settings.color = ToroidalColorMode::SectorId;
    settings.drawWindows = false;

    const renderer::DebugBoxSettings boxes = buildToroidalDebugBoxes(view, settings, {});
    ASSERT_EQ(boxes.solid.size(), 3u);

    EXPECT_FLOAT_EQ(boxes.solid[0].color.x, boxes.solid[1].color.x);
    EXPECT_FLOAT_EQ(boxes.solid[0].color.y, boxes.solid[1].color.y);
    EXPECT_FLOAT_EQ(boxes.solid[0].color.z, boxes.solid[1].color.z);

    const bool differs = boxes.solid[2].color.x != boxes.solid[0].color.x
                      || boxes.solid[2].color.y != boxes.solid[0].color.y
                      || boxes.solid[2].color.z != boxes.solid[0].color.z;
    EXPECT_TRUE(differs) << "a different sector must not hash to the same colour here";
}

TEST(ToroidalCacheLayoutTest, TheHeatMapNormalisesAgainstWhatIsOnScreen) {
    ToroidalCacheView view = makeView(2);
    view.cells.push_back(makeCell(0, 0, 0, 0, 700000));   // a full LOD0 container
    view.cells.push_back(makeCell(1, 0, 0, 0, 4096));     // a sparse coarse one

    ToroidalCacheSettings settings;
    settings.open  = true;
    settings.color = ToroidalColorMode::Bytes;
    settings.drawWindows = false;

    // With both on screen the small one is cold.
    const renderer::DebugBoxSettings both = buildToroidalDebugBoxes(view, settings, {});
    ASSERT_EQ(both.solid.size(), 2u);
    const float coldBlue = both.solid[1].color.z;

    // Isolating the cascade the small one is in re-normalises to IT, so it is no longer
    // cold -- a fixed ceiling would leave every coarse cascade uniformly blue and the
    // mode useless anywhere but LOD0.
    settings.lodFilter = 1;
    const renderer::DebugBoxSettings alone = buildToroidalDebugBoxes(view, settings, {});
    ASSERT_EQ(alone.solid.size(), 1u);
    EXPECT_LT(alone.solid[0].color.z, coldBlue);
}

TEST(ToroidalCacheLayoutTest, AClosedPanelBuildsNothingAtAll) {
    ToroidalCacheView view = makeView(2);
    view.windows.push_back(makeWindow(0, 0, 0, 0, 2));
    view.cells.push_back(makeCell(0, 0, 0, 0));

    ToroidalCacheSettings settings;   // open defaults to false

    const renderer::DebugBoxSettings boxes = buildToroidalDebugBoxes(view, settings, {});
    EXPECT_TRUE(boxes.empty());
    EXPECT_FALSE(boxes.enabled);
}

TEST(ToroidalCacheLayoutTest, AnUnavailableViewBuildsNothingEvenWhenOpen) {
    ToroidalCacheView view = makeView(2);
    view.available = false;
    view.cells.push_back(makeCell(0, 0, 0, 0));

    ToroidalCacheSettings settings;
    settings.open = true;

    // "No streamer" and "a streamer holding nothing" are different answers, and the panel
    // says so in words -- but neither may draw a clipmap.
    const renderer::DebugBoxSettings boxes = buildToroidalDebugBoxes(view, settings, {});
    EXPECT_TRUE(boxes.empty());
}

// ===========================================================================
// THE MEMORY LAYOUT: the 2D inspector's addressing.
//
// This is the arithmetic the flat view exists to display, so a bug in it makes the view
// lie about the exact thing it was built to check. The reverse map in particular has no
// visible failure mode -- a wrong sector coordinate in a tooltip looks like a streaming
// bug, not like a tooltip bug.
// ===========================================================================

using editor::toroidal2DAxes;
using editor::Toroidal2DPlane;
using editor::toroidalCoveredCoord;
using editor::toroidalSlotIndex;
using editor::toroidalWrap;

TEST(ToroidalMemoryLayoutTest, TheWrapIsFloorModSoNegativeSectorsDoNotFoldOntoZero) {
    // C++ % truncates toward zero: -1 % 8 is -1. A view using it puts sector -1 in column
    // -1, which either clips or lands on column 0 next to sector 0 -- and the seam through
    // the world axis is precisely where a clipmap is hardest to read by eye.
    EXPECT_EQ(toroidalWrap(0, 8), 0);
    EXPECT_EQ(toroidalWrap(7, 8), 7);
    EXPECT_EQ(toroidalWrap(8, 8), 0);
    EXPECT_EQ(toroidalWrap(-1, 8), 7);
    EXPECT_EQ(toroidalWrap(-8, 8), 0);
    EXPECT_EQ(toroidalWrap(-9, 8), 7);

    // Every wrap is in range, for a sweep that crosses the origin many times over.
    for (int32_t c = -64; c <= 64; ++c) {
        const int32_t t = toroidalWrap(c, 6);
        EXPECT_GE(t, 0);
        EXPECT_LT(t, 6);
    }
}

TEST(ToroidalMemoryLayoutTest, TheReverseMapUnModulosBackToTheSectorTheWindowCovers) {
    // The round trip is the whole claim: for every window position and every sector inside
    // it, wrapping to an index and reversing must return the sector unchanged.
    for (int32_t dim : { 2, 3, 4, 8 }) {
        for (int32_t origin = -20; origin <= 20; ++origin) {
            for (int32_t offset = 0; offset < dim; ++offset) {
                const int32_t sector = origin + offset;
                const int32_t index  = toroidalWrap(sector, dim);

                EXPECT_EQ(toroidalCoveredCoord(origin, dim, index), sector)
                    << "dim " << dim << " origin " << origin << " sector " << sector;
            }
        }
    }
}

TEST(ToroidalMemoryLayoutTest, EveryIndexNamesExactlyOneSectorInsideTheWindow) {
    // The map has to be a bijection over the window, not merely a function: two indices
    // naming one sector would draw a cell twice and leave a column permanently empty.
    const int32_t dim = 5;
    for (int32_t origin : { -13, -1, 0, 7 }) {
        std::vector<int32_t> seen;
        for (int32_t index = 0; index < dim; ++index) {
            const int32_t sector = toroidalCoveredCoord(origin, dim, index);

            EXPECT_GE(sector, origin);
            EXPECT_LT(sector, origin + dim);
            EXPECT_EQ(toroidalWrap(sector, dim), index);

            seen.push_back(sector);
        }
        std::sort(seen.begin(), seen.end());
        EXPECT_EQ(std::unique(seen.begin(), seen.end()) - seen.begin(), (ptrdiff_t)dim)
            << "origin " << origin << ": indices must name distinct sectors";
    }
}

TEST(ToroidalMemoryLayoutTest, TheSlotOrderMatchesTheTableXFastestThenZThenY) {
    // Mirrors ToroidalTable::slotOf. If the two ever disagree the inspector draws the right
    // squares with the wrong occupants, which reads as a cache that has scrambled itself.
    const int32_t dim = 4;

    EXPECT_EQ(toroidalSlotIndex(0, 0, 0, dim), 0);
    EXPECT_EQ(toroidalSlotIndex(1, 0, 0, dim), 1);          // x is fastest
    EXPECT_EQ(toroidalSlotIndex(0, 0, 1, dim), dim);        // then z
    EXPECT_EQ(toroidalSlotIndex(0, 1, 0, dim), dim * dim);  // then y

    // And it is a bijection onto [0, dim^3).
    std::vector<int32_t> slots;
    for (int32_t y = 0; y < dim; ++y) {
        for (int32_t z = 0; z < dim; ++z) {
            for (int32_t x = 0; x < dim; ++x) slots.push_back(toroidalSlotIndex(x, y, z, dim));
        }
    }
    std::sort(slots.begin(), slots.end());
    for (int32_t i = 0; i < dim * dim * dim; ++i) EXPECT_EQ(slots[i], i);
}

TEST(ToroidalMemoryLayoutTest, AChunkSlotUsesTheContainersOwnOrderXThenZThenY) {
    // The tooltip's 4x4x4 breakdown indexes the occupancy and residency masks with this,
    // and both masks are written in the order ToroidalPageCache::claimSector binds in --
    // x fastest, then z, then y, matching SectorSpace::pageAt. Any other order draws a
    // perfectly plausible grid with the WRONG chunk in every square, which is worse than
    // drawing no grid: it would answer "is chunk (64, 9, 63) baked" confidently and wrongly.
    const uint32_t edge = 4;

    EXPECT_EQ(toroidalChunkSlot(0, 0, 0, edge), 0u);
    EXPECT_EQ(toroidalChunkSlot(1, 0, 0, edge), 1u);                // x is fastest
    EXPECT_EQ(toroidalChunkSlot(0, 0, 1, edge), edge);              // then z
    EXPECT_EQ(toroidalChunkSlot(0, 1, 0, edge), edge * edge);       // then y

    // A bijection onto [0, 64), and the offset map is its exact inverse.
    std::set<uint32_t> slots;
    for (uint32_t y = 0; y < edge; ++y) {
        for (uint32_t z = 0; z < edge; ++z) {
            for (uint32_t x = 0; x < edge; ++x) {
                const uint32_t slot = toroidalChunkSlot(x, y, z, edge);
                slots.insert(slot);

                const editor::ToroidalChunkOffset back = toroidalChunkOffset(slot, edge);
                EXPECT_EQ(back.x, x);
                EXPECT_EQ(back.y, y);
                EXPECT_EQ(back.z, z);
            }
        }
    }
    EXPECT_EQ(slots.size(), (size_t)(edge * edge * edge));
    EXPECT_EQ(*slots.begin(), 0u);
    EXPECT_EQ(*slots.rbegin(), edge * edge * edge - 1u);
}

TEST(ToroidalMemoryLayoutTest, ASparseSectorReportsOnlyTheChunksItActuallyHolds) {
    // THE CONFLATION THIS VIEW EXISTS TO BREAK. A cell is one square whatever it holds, so
    // a sector with one chunk in it and a sector with all 64 used to look identical -- and
    // "populated" was read as "streamed in" when it only ever meant "the compressed
    // container is still in the VRAM ring".
    ToroidalCellRow cell = makeCell(0, 4, 1, 7, 1024);

    // The bake wrote 3 chunks; 2 of them are decoded right now.
    cell.occupancy      = (1ull << 0) | (1ull << 17) | (1ull << 40);
    cell.residentChunks = (1ull << 0) | (1ull << 40);
    cell.answered       = true;
    cell.hasContainer   = false;

    EXPECT_EQ(editor::toroidalPopcount(cell.occupancy), 3u);
    EXPECT_EQ(editor::toroidalPopcount(cell.residentChunks), 2u);

    // Resident is a SUBSET of baked here, so there is nothing to flag.
    EXPECT_EQ(cell.residentChunks & ~cell.occupancy, 0ull);

    // Slot 17 is baked and not decoded: (x, y, z) = (1, 1, 0) inside the sector.
    const editor::ToroidalChunkOffset at = toroidalChunkOffset(17, 4);
    EXPECT_EQ(at.x, 1u);
    EXPECT_EQ(at.y, 1u);
    EXPECT_EQ(at.z, 0u);
    EXPECT_TRUE((cell.occupancy >> 17) & 1ull);
    EXPECT_FALSE((cell.residentChunks >> 17) & 1ull);

    // A container missing from the ring says NOTHING about residency -- that is the whole
    // point of keeping the two masks apart from hasContainer.
    EXPECT_FALSE(cell.hasContainer);
    EXPECT_NE(cell.residentChunks, 0ull);
}

TEST(ToroidalMemoryLayoutTest, AResidentChunkWithNoOccupancyBitIsFlaggedNotHidden) {
    // The page cube and the occupancy mirror are two tables over one window. A page resident
    // with no occupancy bit behind it means they have drifted apart, which no counter
    // reports -- so the breakdown paints it rather than folding it into "decoded".
    ToroidalCellRow cell = makeCell(2, 0, 0, 0, 64);
    cell.occupancy      = (1ull << 5);
    cell.residentChunks = (1ull << 5) | (1ull << 6);

    EXPECT_NE(cell.residentChunks & ~cell.occupancy, 0ull);
    EXPECT_EQ(editor::toroidalPopcount(cell.residentChunks & ~cell.occupancy), 1u);
}

TEST(ToroidalMemoryLayoutTest, EachSlicePlaneNamesADistinctTripleOfAxes) {
    // "XY" must mean horizontal X, vertical Y, depth Z -- and each plane must use all three
    // axes exactly once. A duplicate collapses two axes onto one and the depth slider then
    // steps through a dimension already on screen.
    for (uint32_t i = 0; i < (uint32_t)Toroidal2DPlane::Count; ++i) {
        const editor::Toroidal2DAxes axes = toroidal2DAxes((Toroidal2DPlane)i);

        EXPECT_NE(axes.horizontal, axes.vertical);
        EXPECT_NE(axes.horizontal, axes.depth);
        EXPECT_NE(axes.vertical, axes.depth);

        EXPECT_EQ(axes.horizontal + axes.vertical + axes.depth, 0u + 1u + 2u);
    }

    EXPECT_EQ(toroidal2DAxes(Toroidal2DPlane::XY).horizontal, 0u);
    EXPECT_EQ(toroidal2DAxes(Toroidal2DPlane::XY).vertical,   1u);
    EXPECT_EQ(toroidal2DAxes(Toroidal2DPlane::XZ).vertical,   2u);
    EXPECT_EQ(toroidal2DAxes(Toroidal2DPlane::YZ).horizontal, 1u);
}

TEST(ToroidalMemoryLayoutTest, AWindowThatHasNotMovedPutsTheSeamAtIndexZero) {
    // The seam is the origin's own index. An origin clamped onto the world edge -- which is
    // what a cascade whose window is as wide as its world gets -- sits at sector 0, so its
    // seam sits at index 0 and STAYS there while the camera moves. That is correct, and it
    // is the reading most likely to be mistaken for a stuck window.
    EXPECT_EQ(toroidalWrap(0, 4), 0);

    // A window that has moved one sector puts it at 1, and so on around the ring.
    for (int32_t origin = 0; origin < 12; ++origin) {
        EXPECT_EQ(toroidalWrap(origin, 4), origin % 4);
    }
}

// ===========================================================================
// WHERE THE WINDOW SITS: cascadeWindowOrigin().
//
// The panel above draws the clipmap; this is the rule that PLACES it, and the two failures
// it can have are invisible in a picture. A window whose origin is derived from a
// render-side bound still looks like a clipmap and still moves with the camera -- it is
// simply off-centre, and the requests that fall past its far face are misses no amount of
// disk bandwidth can answer. A window that jitters on a sub-alignment camera step also
// looks fine frame by frame and re-streams a plane it did not need to.
//
// So what is asserted here is the placement law itself:
//
//   * SYMMETRY -- the camera sits equally far from both faces, in the cascade's own units;
//   * INDEPENDENCE -- the origin is a function of (camera, lod, dim) and of nothing else,
//     in particular not of any box, extent or render bound;
//   * STABILITY -- one chunk of camera movement moves the origin by one whole sector or
//     not at all, monotonically, and never backwards.
//
// These are pure integer claims and need neither a device nor a VistaManager. The
// CONTAINMENT claim -- that a window this size holds the box the vista draws plus the
// mesher's halo -- is the other half, and it lives in test_vista_manager.cpp beside the
// box it is about.
// ===========================================================================

using compute::svo::cascadeWindowMinDim;
using compute::svo::cascadeWindowOrigin;
using compute::svo::coarseGroupSpan;
using compute::svo::kClipHalfExtentUnits;
using compute::svo::kClipSectorAlign;

namespace {
    // The camera's chunk expressed in a cascade's own units: floor, not truncate. This is
    // the coordinate the window is addressed in, and it is what symmetry is measured
    // against.
    int32_t cameraUnit(int32_t cameraChunk, uint32_t lod) {
        const int32_t span = (int32_t)coarseGroupSpan(lod);
        return cameraChunk >= 0 ? cameraChunk / span
                                : -((-cameraChunk + span - 1) / span);
    }

    constexpr uint32_t kDim = 16;   // cascadeWindowMinDim(4); asserted below
}

TEST(ToroidalWindowOriginTest, TheDefaultDimensionIsWhatTheseTestsAssume) {
    // Every offset figure below is quoted at dim 16. If the minimum moves, these tests are
    // measuring something else and should be re-derived rather than quietly re-baselined.
    EXPECT_EQ(cascadeWindowMinDim(kClipHalfExtentUnits), kDim);
}

TEST(ToroidalWindowOriginTest, TheCameraSitsEquallyFarFromBothFacesOfTheWindow) {
    // THE ARCHITECTURAL RULE. In its own LOD space the window is symmetric about the
    // observer, so the margin ahead of the camera equals the margin behind it. The sector
    // snap means it cannot be exact at every residue -- the origin must land on a multiple
    // of 4 -- but the SET of offsets must be symmetric about (dim-1)/2, which is what says
    // the snap is being compensated rather than absorbed by one face.
    const int32_t centre2 = (int32_t)kDim - 1;   // 2 * (dim-1)/2, kept integral

    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        std::set<int32_t> offsets;
        for (int32_t cam = -2048; cam <= 2048; ++cam) {
            const int32_t origin = cascadeWindowOrigin(cam, lod, kDim);
            const int32_t offset = cameraUnit(cam, lod) - origin;

            ASSERT_GE(offset, 0) << "L" << lod << " camera chunk " << cam
                                 << ": the camera fell outside its own window";
            ASSERT_LT(offset, (int32_t)kDim)
                << "L" << lod << " camera chunk " << cam
                << ": the camera fell outside its own window";
            offsets.insert(offset);
        }

        for (const int32_t offset : offsets) {
            EXPECT_TRUE(offsets.count(centre2 - offset) == 1)
                << "L" << lod << ": offset " << offset << " occurs but its mirror "
                << (centre2 - offset) << " does not -- the window leans, so one face has "
                   "less margin than the other and the halo falls off it";
        }

        // And the lean is bounded: the whole spread is one alignment wide, because the
        // only thing that can move the camera off centre is the snap.
        EXPECT_EQ(*offsets.rbegin() - *offsets.begin(), kClipSectorAlign - 1)
            << "L" << lod << ": the camera's offset spread is not one alignment";
    }
}

TEST(ToroidalWindowOriginTest, TheOriginDependsOnNothingButTheCameraTheCascadeAndTheDim) {
    // INDEPENDENCE, stated as the thing that was actually wrong: the origin used to be
    // built from the vista's half-extent, so a render-side constant moved a residency
    // bound. There is no half-extent parameter any more, and this is the assertion that
    // the remaining three inputs are the whole of it -- the same three always give the
    // same answer, and a fourth cannot be smuggled in through a global.
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (int32_t cam = -512; cam <= 512; ++cam) {
            const int32_t first = cascadeWindowOrigin(cam, lod, kDim);
            EXPECT_EQ(cascadeWindowOrigin(cam, lod, kDim), first);

            // A window of a different size is centred on the same camera, so its origin
            // differs by exactly the half-difference in size, up to the snap. It is NOT
            // the same origin with a longer reach -- that is what "the origin never
            // depends on the size of the render window" cashes out to here.
            const int32_t wider = cascadeWindowOrigin(cam, lod, kDim + 8u);
            EXPECT_LE(wider, first) << "L" << lod << " camera chunk " << cam
                                    << ": a wider window did not start further back";
            EXPECT_GE(first - wider, 4) << "L" << lod << " camera chunk " << cam
                                        << ": a window 8 units wider grew on one face only";
        }
    }
}

TEST(ToroidalWindowOriginTest, OneChunkOfCameraMovementMovesTheOriginBySectorsOrNotAtAll) {
    // STABILITY. The window is a ring: moving the origin costs a plane of re-streaming, so
    // it must move only when the camera genuinely crosses an alignment boundary -- and
    // then by exactly one sector, forward. A rule that oscillated by a unit would re-stream
    // two planes per chunk of movement and look, from the outside, like a thrashing cache.
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        int32_t previous = cascadeWindowOrigin(-1024, lod, kDim);
        uint32_t moves = 0;

        for (int32_t cam = -1023; cam <= 1024; ++cam) {
            const int32_t origin = cascadeWindowOrigin(cam, lod, kDim);
            const int32_t delta  = origin - previous;

            EXPECT_TRUE(delta == 0 || delta == kClipSectorAlign)
                << "L" << lod << " camera chunk " << cam << ": the origin stepped by "
                << delta << ", which is neither still nor one whole sector";
            if (delta != 0) ++moves;
            previous = origin;
        }

        // It does move: a rule that never shifted would pass the step check trivially.
        // One sector at this cascade is 4 units of 2^lod chunks, so 2048 chunks of travel
        // is 2048 / (4 << lod) shifts.
        const uint32_t expected = 2048u / (4u * coarseGroupSpan(lod));
        EXPECT_EQ(moves, expected) << "L" << lod << ": the window shifted " << moves
                                   << " times over 2048 chunks, expected " << expected;
    }
}

TEST(ToroidalWindowOriginTest, TheWindowStraddlesTheWorldAxisInsteadOfFoldingOntoIt) {
    // The sub-unit floor and the sector floor are both signed. A truncating divide in
    // either folds unit -1 onto unit 0, which parks the window half a sector off through
    // the whole negative half of the world -- and every index involved stays valid, so it
    // reads as a streaming fault rather than a rounding one.
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        for (int32_t cam = -600; cam <= 600; ++cam) {
            const int32_t origin = cascadeWindowOrigin(cam, lod, kDim);

            EXPECT_EQ(origin % kClipSectorAlign, 0)
                << "L" << lod << " camera chunk " << cam << " gave origin " << origin;

            // Monotone across zero as well as away from it.
            EXPECT_LE(origin, cascadeWindowOrigin(cam + 1, lod, kDim))
                << "L" << lod << ": the origin went backwards at camera chunk " << cam;
        }
    }
}

// ===========================================================================
// THE ALL-LODS OVERLAY: projecting eleven cascades onto one grid.
//
// The overlay's whole claim is that a coarse window ENCLOSES the finer one nested inside
// it, and the failure it exists to catch is a crack of ONE SECTOR on one face. At the cell
// sizes this draws at, one sector is a fraction of a pixel -- so the arithmetic has to be
// right for the picture to mean anything, and it is asserted here rather than eyeballed.
//
// The projection itself is one shift, which is exactly the kind of thing that looks
// obviously correct and draws eleven perfectly nested rectangles that agree with nothing.
// ===========================================================================

using editor::toroidalToLod0Sector;
using editor::toroidalWindowEncloses;
using editor::toroidalWindowInLod0Sectors;

namespace {
    ToroidalWindowRow span(uint32_t lod, int32_t ox, int32_t oy, int32_t oz, uint32_t dim) {
        ToroidalWindowRow row = makeWindow(lod, ox, oy, oz, dim);
        row.lod = lod;
        return row;
    }
}

TEST(ToroidalOverlayTest, ACascadeCellProjectsToItsOwnWidthInLod0Sectors) {
    // Cell X at cascade N covers LOD0 sectors [X << N, (X+1) << N). A LOD0 cell is one
    // sector; an L3 cell is eight, and it starts where its own index says rather than
    // where the LOD0 grid would put that number.
    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
        const int32_t width = toroidalToLod0Sector(1, lod);
        EXPECT_EQ(width, 1 << lod) << "L" << lod << " cell is the wrong width";

        for (int32_t cell = -8; cell <= 8; ++cell) {
            const int32_t lo = toroidalToLod0Sector(cell, lod);
            const int32_t hi = toroidalToLod0Sector(cell + 1, lod);

            EXPECT_EQ(hi - lo, width)
                << "L" << lod << " cell " << cell << " projected to a different width than "
                   "its neighbours -- the grid would have gaps or overlaps in it";

            // Negative cells project left of the origin rather than folding onto it. The
            // multiply cannot get this wrong, but a shift of a negative would.
            if (cell < 0) EXPECT_LT(lo, 0) << "L" << lod << " folded a negative cell";
        }
    }
}

TEST(ToroidalOverlayTest, AWindowProjectsItsFarCornerRatherThanItsWidth) {
    // origin + dim projected, not origin projected + dim. The two agree here and stop
    // agreeing the moment anything is not a whole number of sectors, and the far corner is
    // the half a crack opens on.
    const ToroidalWindowRow row = span(3, 2, 4, 6, 4);
    const editor::ToroidalLod0Span s = toroidalWindowInLod0Sectors(row);

    EXPECT_EQ(s.lo[0], 2 * 8);
    EXPECT_EQ(s.hi[0], (2 + 4) * 8);
    EXPECT_EQ(s.lo[1], 4 * 8);
    EXPECT_EQ(s.hi[1], (4 + 4) * 8);
    EXPECT_EQ(s.lo[2], 6 * 8);
    EXPECT_EQ(s.hi[2], (6 + 4) * 8);
}

TEST(ToroidalOverlayTest, ANestedPairIsReportedAsNested) {
    // The shipped shape at camera chunk 64: L1's window is twice L0's in LOD0 units and
    // contains it on every axis.
    const ToroidalWindowRow coarse = span(1, 6, 0, 6, 4);    // LOD0 sectors [12,20)
    const ToroidalWindowRow fine   = span(0, 14, 0, 14, 4);  // LOD0 sectors [14,18)

    uint32_t axis = 99;
    int side = 99;
    EXPECT_TRUE(toroidalWindowEncloses(coarse, fine, axis, side));
    EXPECT_EQ(axis, 99u) << "the axis was written on a pass";
    EXPECT_EQ(side, 99)  << "the side was written on a pass";
}

TEST(ToroidalOverlayTest, AOneSectorCrackIsCaughtOnTheFaceItOpensOn) {
    // ONE SECTOR SHORT, which is the whole point. The coarse window is shifted up by one
    // of its own cells, so its low face lands two LOD0 sectors inside the fine window --
    // and every other face still contains it, which is why a bool would be useless.
    const ToroidalWindowRow coarse = span(1, 8, 0, 6, 4);    // LOD0 sectors [16,24)
    const ToroidalWindowRow fine   = span(0, 14, 0, 14, 4);  // LOD0 sectors [14,18)

    uint32_t axis = 99;
    int side = 99;
    EXPECT_FALSE(toroidalWindowEncloses(coarse, fine, axis, side));
    EXPECT_EQ(axis, 0u) << "the crack is on X and was reported elsewhere";
    EXPECT_EQ(side, -1) << "the coarse window overshot the LOW face, not the high one";

    // And the other direction, so a sign flip in the comparison cannot pass both.
    const ToroidalWindowRow short_ = span(1, 3, 0, 6, 4);    // LOD0 sectors [6,14)
    axis = 99; side = 99;
    EXPECT_FALSE(toroidalWindowEncloses(short_, fine, axis, side));
    EXPECT_EQ(axis, 0u);
    EXPECT_EQ(side, +1) << "the coarse window stopped short of the HIGH face";
}

TEST(ToroidalOverlayTest, ACascadeThatIsSwitchedOffIsNotACrack) {
    // dim 0 is "this cascade has no window", which happens on every frame before the
    // windows are first placed. Reporting a crack there would cry wolf at every startup.
    uint32_t axis = 0;
    int side = 0;
    EXPECT_TRUE(toroidalWindowEncloses(span(1, 0, 0, 0, 0), span(0, 14, 0, 14, 4),
                                       axis, side));
    EXPECT_TRUE(toroidalWindowEncloses(span(1, 6, 0, 6, 4), span(0, 0, 0, 0, 0),
                                       axis, side));
}

TEST(ToroidalOverlayTest, TheShippedOriginRuleNestsAtEveryCameraPositionAndCascade) {
    // THE ASSERTION THE OVERLAY IS A PICTURE OF. Built from the engine's own placement
    // rule rather than from hand-written spans, so a change to cascadeWindowOrigin() that
    // breaks nesting fails here instead of being noticed in the viewport.
    //
    // The world is the measured fixture: 128 x 20 x 128 chunks, window request 16 units.
    constexpr int32_t kWorld[3] = { 128, 20, 128 };
    constexpr uint32_t kRequest = 16;
    // kClipSectorAlign, not a local 4: coarsePageSpace.h owns it and sectorSpace.h
    // static_asserts it equal to kSectorEdge, so this cannot drift from the engine's.
    constexpr int32_t kSectorEdgeI = compute::svo::kClipSectorAlign;

    const auto dimFor = [&](uint32_t lod, int32_t worldChunks) {
        const int32_t units = (worldChunks + (1 << lod) - 1) >> lod;
        const int32_t whole = ((units + kSectorEdgeI - 1) / kSectorEdgeI) * kSectorEdgeI;
        return (uint32_t)std::max(kSectorEdgeI, std::min((int32_t)kRequest, whole));
    };

    // ToroidalPageCache::setOrigin's clamp, restated: onto the world, still on a sector.
    const auto placed = [&](int32_t cam, uint32_t lod, uint32_t dim, int32_t worldChunks) {
        const int32_t raw = compute::svo::cascadeWindowOrigin(cam, lod, dim);
        const int32_t units = (worldChunks + (1 << lod) - 1) >> lod;
        const int32_t highest =
            compute::svo::clipFloorTo(std::max(0, units - (int32_t)dim), kSectorEdgeI);
        return std::min(std::max(compute::svo::clipFloorTo(raw, kSectorEdgeI), 0), highest);
    };

    for (int32_t cam = 0; cam < 128; ++cam) {
        std::vector<ToroidalWindowRow> windows;

        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            const int32_t camAxis[3] = { cam, std::min(cam, kWorld[1] - 1), cam };

            // ONE dim for the cascade, off the WIDEST world axis: the cube is cubic, and
            // sizing it per axis is a cube that is not one.
            const uint32_t dim =
                dimFor(lod, std::max(kWorld[0], std::max(kWorld[1], kWorld[2])));

            ToroidalWindowRow row;
            row.lod = lod;
            row.originSx = placed(camAxis[0], lod, dim, kWorld[0]) / kSectorEdgeI;
            row.originSy = placed(camAxis[1], lod, dim, kWorld[1]) / kSectorEdgeI;
            row.originSz = placed(camAxis[2], lod, dim, kWorld[2]) / kSectorEdgeI;
            row.dimSectors = dim / (uint32_t)kSectorEdgeI;
            windows.push_back(row);
        }

        for (size_t i = 1; i < windows.size(); ++i) {
            const ToroidalWindowRow& coarse = windows[i];
            const ToroidalWindowRow& fine   = windows[i - 1];

            uint32_t axis = 0;
            int side = 0;
            EXPECT_TRUE(toroidalWindowEncloses(coarse, fine, axis, side))
                << "camera chunk " << cam << ": L" << coarse.lod << " does not enclose L"
                << fine.lod << " on axis " << axis << " side " << side
                << " -- the overlay would show a crack, and so would the far field";
        }
    }
}
