// Device-free, ImGui-free: the isometric tile view's projection.
//
// The picture itself cannot be checked without a window, so what is asserted here is what
// the picture CLAIMS: that a cascade is a height and a finer one stands taller, that cubes
// are spaced apart rather than fused, that near faces paint after far ones, and that a
// tile outside the render target contributes nothing at all. Each of those, gotten wrong,
// produces a drawing that still looks plausible and says the wrong thing about the frame.

#include <gtest/gtest.h>

#include "editor/panels/isoTileLayout.h"

#include <algorithm>
#include <cmath>
#include <vector>

using editor::IsoFace;
using editor::IsoLayout;
using editor::IsoLayoutParams;
using editor::IsoTileCell;
using editor::buildIsoLayout;

namespace {
    IsoTileCell solid(int32_t dx, int32_t dy, uint32_t lod) {
        IsoTileCell cell;
        cell.dx = dx;
        cell.dy = dy;
        cell.inGrid   = true;
        cell.geometry = true;
        cell.lod      = lod;
        return cell;
    }

    IsoTileCell sky(int32_t dx, int32_t dy) {
        IsoTileCell cell;
        cell.dx = dx;
        cell.dy = dy;
        cell.inGrid   = true;
        cell.geometry = false;
        return cell;
    }

    IsoTileCell offGrid(int32_t dx, int32_t dy) {
        IsoTileCell cell;
        cell.dx = dx;
        cell.dy = dy;
        cell.inGrid = false;
        return cell;
    }


    // Do two convex quads share no point at all? Separating-axis test: two convex polygons
    // are disjoint exactly when some edge normal of one separates their projections.
    // Touching counts as NOT separated, which is what makes the zero-inset case meaningful.
    bool separated(const IsoFace& a, const IsoFace& b) {
        const IsoFace* polys[2] = { &a, &b };

        for (const IsoFace* poly : polys) {
            for (int e = 0; e < 4; ++e) {
                const int next = (e + 1) % 4;

                const float ex = poly->x[next] - poly->x[e];
                const float ey = poly->y[next] - poly->y[e];
                const float nx = -ey;
                const float ny =  ex;

                if (std::fabs(nx) < 1e-9f && std::fabs(ny) < 1e-9f) continue;

                float aMin =  1.0e30f, aMax = -1.0e30f;
                float bMin =  1.0e30f, bMax = -1.0e30f;

                for (int i = 0; i < 4; ++i) {
                    const float pa = a.x[i] * nx + a.y[i] * ny;
                    aMin = std::min(aMin, pa);
                    aMax = std::max(aMax, pa);

                    const float pb = b.x[i] * nx + b.y[i] * ny;
                    bMin = std::min(bMin, pb);
                    bMax = std::max(bMax, pb);
                }

                // A strict gap on this axis proves disjointness.
                if (aMax < bMin - 1e-4f || bMax < aMin - 1e-4f) return true;
            }
        }
        return false;
    }

    // The topmost point of a cell's faces, in screen terms -- smaller y is higher up.
    float highestY(const IsoLayout& layout, int32_t /*dx*/, int32_t /*dy*/) {
        float best = 1.0e30f;
        for (const IsoFace& face : layout.faces) {
            for (int i = 0; i < 4; ++i) best = std::min(best, face.y[i]);
        }
        return best;
    }
}

// A SOLID CELL IS A CUBE: three faces, because a parallel projection of a box never shows
// more. A void cell is one quad, and it is never filled -- that is the whole visual
// distinction between "the rasterizer drew something here" and "it did not".
TEST(IsoTileLayoutTest, ASolidCellIsThreeFacesAndAVoidCellIsOneOutline) {
    IsoLayoutParams params;
    params.radius = 2;

    IsoLayout solidOnly = buildIsoLayout({ solid(0, 0, 0) }, params);
    EXPECT_EQ(3u, solidOnly.faces.size());
    EXPECT_EQ(1u, solidOnly.cubesDrawn);
    EXPECT_EQ(0u, solidOnly.cubesEmpty);
    for (const IsoFace& face : solidOnly.faces) EXPECT_TRUE(face.filled);

    IsoLayout voidOnly = buildIsoLayout({ sky(0, 0) }, params);
    EXPECT_EQ(1u, voidOnly.faces.size());
    EXPECT_EQ(0u, voidOnly.cubesDrawn);
    EXPECT_EQ(1u, voidOnly.cubesEmpty);
    EXPECT_FALSE(voidOnly.faces.front().filled)
        << "a void cell must never be filled, or a hole reads as a surface";
}

// HEIGHT IS THE CASCADE, AND FINER IS TALLER. This is the entire reason the view is 3D
// rather than a flat grid of squares: a step in the surface is a cascade change. Getting
// the sign backwards would draw the coarse blocks towering over the detailed ones.
TEST(IsoTileLayoutTest, AFinerCascadeStandsTallerThanACoarserOne) {
    IsoLayoutParams params;
    params.radius = 4;
    params.height = 10.0f;

    const IsoLayout fine   = buildIsoLayout({ solid(0, 0, 0), solid(0, 0, 3) }, params);
    ASSERT_FALSE(fine.faces.empty());

    // Build them separately so each layout's own top can be measured.
    const IsoLayout onlyL0 = buildIsoLayout({ solid(0, 0, 0), solid(1, 0, 0) }, params);
    const IsoLayout onlyL3 = buildIsoLayout({ solid(0, 0, 3), solid(1, 0, 3) }, params);

    // With one cascade present the ramp collapses, so both sit at the same height; the
    // comparison that matters is within ONE layout holding both.
    EXPECT_FLOAT_EQ(highestY(onlyL0, 0, 0), highestY(onlyL3, 0, 0));

    const IsoLayout mixed = buildIsoLayout({ solid(0, 0, 0), solid(2, 0, 3) }, params);
    ASSERT_EQ(3u, mixed.maxLod);

    float topOfL0 =  1.0e30f;
    float topOfL3 =  1.0e30f;
    for (const IsoFace& face : mixed.faces) {
        for (int i = 0; i < 4; ++i) {
            if (face.lod == 0) topOfL0 = std::min(topOfL0, face.y[i]);
            if (face.lod == 3) topOfL3 = std::min(topOfL3, face.y[i]);
        }
    }

    EXPECT_LT(topOfL0, topOfL3)
        << "L0 is the finest cascade present and must stand taller (smaller screen y) "
           "than L3; a taller coarse block inverts the whole reading of the surface";
}

// THE GAP. Two adjacent cells must not share an edge, or a run of same-cascade tiles
// fuses into one slab and the tile count stops being countable by eye.
//
// Measured as real separation between the projected quads, by the separating-axis test.
// Screen-axis extents are NOT the right instrument here: in an isometric basis two
// adjacent cells overlap in x by construction and are pulled apart diagonally, so an
// axis-aligned comparison reports an overlap that is not there.
TEST(IsoTileLayoutTest, NeighbouringCellsAreSeparatedByAGap) {
    IsoLayoutParams params;
    params.radius = 3;
    params.scale  = 20.0f;
    params.inset  = 0.16f;

    // Sky cells, so each contributes exactly one quad -- its floor diamond -- and the
    // comparison is between two polygons rather than two stacks of three.
    const IsoLayout left  = buildIsoLayout({ sky(0, 0) }, params);
    const IsoLayout right = buildIsoLayout({ sky(1, 0) }, params);
    const IsoLayout below = buildIsoLayout({ sky(0, 1) }, params);

    ASSERT_EQ(1u, left.faces.size());
    ASSERT_EQ(1u, right.faces.size());
    ASSERT_EQ(1u, below.faces.size());

    EXPECT_TRUE(separated(left.faces.front(), right.faces.front()))
        << "cells at dx=0 and dx=1 touch or overlap; the inset is not producing a gap";
    EXPECT_TRUE(separated(left.faces.front(), below.faces.front()))
        << "the gap has to exist on the dy axis too, not just dx";

    // And with the inset removed they do NOT separate, which proves the gap above comes
    // from the inset rather than from an accident of the basis.
    IsoLayoutParams fused = params;
    fused.inset = 0.0f;

    const IsoLayout fusedLeft  = buildIsoLayout({ sky(0, 0) }, fused);
    const IsoLayout fusedRight = buildIsoLayout({ sky(1, 0) }, fused);

    EXPECT_FALSE(separated(fusedLeft.faces.front(), fusedRight.faces.front()))
        << "with no inset the cells must tessellate exactly; if they are separated here "
           "the basis is not the 2:1 isometric one the view assumes";
}

// PAINTER'S ORDER. The list is drawn front to back as it stands, so it has to come out
// sorted by depth; an unsorted list lets a far cube paint over a near one and the surface
// stops being readable as a surface.
TEST(IsoTileLayoutTest, FacesComeOutSortedFarToNear) {
    IsoLayoutParams params;
    params.radius = 3;

    std::vector<IsoTileCell> cells;
    for (int32_t y = -2; y <= 2; ++y) {
        for (int32_t x = -2; x <= 2; ++x) {
            cells.push_back(solid(x, y, static_cast<uint32_t>((x + y + 4) % 3)));
        }
    }

    const IsoLayout layout = buildIsoLayout(cells, params);
    ASSERT_FALSE(layout.faces.empty());

    EXPECT_TRUE(std::is_sorted(layout.faces.begin(), layout.faces.end(),
                               [](const IsoFace& a, const IsoFace& b) {
                                   return a.depth < b.depth;
                               }));
}

// A cube's own top must be emitted after its walls, or the walls' fills overdraw the top's
// outline and the cube loses its near edge. The stable sort is what preserves this, so
// this is really a test that the sort is stable.
TEST(IsoTileLayoutTest, ACubesTopFaceIsDrawnAfterItsWalls) {
    IsoLayoutParams params;
    params.radius = 1;

    const IsoLayout layout = buildIsoLayout({ solid(0, 0, 0) }, params);
    ASSERT_EQ(3u, layout.faces.size());

    // The top is the brightest face by construction.
    EXPECT_FLOAT_EQ(1.0f, layout.faces.back().shade)
        << "the last face emitted for a cube must be its top";

    EXPECT_LT(layout.faces[0].shade, layout.faces[2].shade);
    EXPECT_LT(layout.faces[1].shade, layout.faces[2].shade);
}

// A TILE OUTSIDE THE RENDER TARGET IS NOT A VOID CUBE. Nothing was ever drawn there to be
// absent, so drawing one would invent geometry past the screen edge -- and it would be
// indistinguishable from a real hole, which is the one thing this view exists to show.
TEST(IsoTileLayoutTest, OffGridCellsContributeNothing) {
    IsoLayoutParams params;
    params.radius = 3;

    const IsoLayout layout = buildIsoLayout(
        { offGrid(-1, 0), offGrid(0, -1), solid(0, 0, 2), sky(1, 0) }, params);

    EXPECT_EQ(1u, layout.cubesDrawn);
    EXPECT_EQ(1u, layout.cubesEmpty)
        << "only the sky cell counts as void; the off-grid cells must not";

    // Three faces for the cube plus one outline for the sky, and nothing else.
    EXPECT_EQ(4u, layout.faces.size());
}

// The radius trims the neighbourhood without a re-pick, so the ASCII map stays free to be
// wide. A cell beyond it must be dropped entirely rather than clamped onto the edge, which
// would pile several tiles onto one cube.
TEST(IsoTileLayoutTest, TheRadiusDropsDistantCellsRatherThanClampingThem) {
    IsoLayoutParams params;
    params.radius = 1;

    const IsoLayout layout = buildIsoLayout(
        { solid(0, 0, 0), solid(1, 1, 0), solid(5, 0, 0), solid(0, -4, 0) }, params);

    EXPECT_EQ(2u, layout.cubesDrawn) << "only the cells within radius 1 survive";
    EXPECT_EQ(6u, layout.faces.size());
}

// The extent is what the panel centres the drawing with, so it has to bound every point
// actually emitted. A stale or partial extent puts the drawing off-centre or clips it.
TEST(IsoTileLayoutTest, TheReportedExtentBoundsEveryEmittedPoint) {
    IsoLayoutParams params;
    params.radius = 2;

    std::vector<IsoTileCell> cells;
    for (int32_t y = -2; y <= 2; ++y) {
        for (int32_t x = -2; x <= 2; ++x) {
            cells.push_back((x + y) % 2 == 0 ? solid(x, y, static_cast<uint32_t>(x + 2))
                                             : sky(x, y));
        }
    }

    const IsoLayout layout = buildIsoLayout(cells, params);
    ASSERT_FALSE(layout.faces.empty());

    for (const IsoFace& face : layout.faces) {
        for (int i = 0; i < 4; ++i) {
            EXPECT_GE(face.x[i], layout.minX);
            EXPECT_LE(face.x[i], layout.maxX);
            EXPECT_GE(face.y[i], layout.minY);
            EXPECT_LE(face.y[i], layout.maxY);
        }
    }

    EXPECT_GT(layout.maxX, layout.minX);
    EXPECT_GT(layout.maxY, layout.minY);
}

// An empty input must not leave the extent at its sentinel, or the panel centres the
// drawing using +/-1e30 and lays out nothing anywhere near the canvas.
TEST(IsoTileLayoutTest, AnEmptyLayoutReportsAZeroedExtent) {
    IsoLayoutParams params;

    const IsoLayout layout = buildIsoLayout({}, params);

    EXPECT_TRUE(layout.faces.empty());
    EXPECT_FLOAT_EQ(0.0f, layout.minX);
    EXPECT_FLOAT_EQ(0.0f, layout.minY);
    EXPECT_FLOAT_EQ(0.0f, layout.maxX);
    EXPECT_FLOAT_EQ(0.0f, layout.maxY);
}

// maxLod is what the colour ramp is stretched over, and it must come from the cells that
// are actually DRAWN. Counting a sky cell's zeroed lod, or a cell outside the radius,
// would stretch the ramp over cascades the view never shows.
TEST(IsoTileLayoutTest, MaxLodComesOnlyFromDrawnCells) {
    IsoLayoutParams params;
    params.radius = 1;

    const IsoLayout layout = buildIsoLayout(
        { solid(0, 0, 2), sky(1, 0), offGrid(0, 1), solid(4, 4, 9) }, params);

    EXPECT_EQ(2u, layout.maxLod)
        << "L9 is outside the radius and must not stretch the ramp";
}
