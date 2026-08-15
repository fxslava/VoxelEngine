/**
 * @file test_treemap_layout.cpp
 * @brief The squarified layout behind the Geometry Cache profiler's WizTree view.
 *
 * Device-free, and the ONLY headless-provable part of that panel. Everything
 * above this file is a picture: whether a hue reads as "LOD1" or whether the
 * legend is where the eye looks first are questions no assertion can answer.
 * What a machine CAN check is the one claim the picture makes -- that a
 * rectangle's area is proportional to that block's VRAM -- plus the two
 * structural properties without which the picture would be lying:
 *
 *   1. AREA IS PROPORTIONAL TO WEIGHT. If this fails the map is decoration.
 *   2. CELLS DO NOT OVERLAP. Overlapping cells double-count the pool, and the
 *      part of the map that is hidden is invisibly wrong rather than visibly.
 *   3. CELLS STAY INSIDE THE BOUNDS. A cell escaping the canvas draws over the
 *      panel's own widgets, which in an immediate-mode UI means over whatever
 *      happens to be submitted after it.
 *
 * The aspect-ratio test is the reason the algorithm is squarified rather than
 * the four-line slice-and-dice, and it is written as a comparison against that
 * naive layout so it fails loudly if anyone ever "simplifies" it back.
 */

#include <gtest/gtest.h>

#include "editor/treemapLayout.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

using editor::TreemapRect;
using editor::layoutIsSorted;
using editor::squarifiedTreemap;

namespace {

    const TreemapRect kCanvas{0.0f, 0.0f, 400.0f, 300.0f};

    std::vector<double> descending(std::vector<double> weights) {
        std::sort(weights.begin(), weights.end(), std::greater<double>());
        return weights;
    }

    double sum(const std::vector<double>& weights) {
        return std::accumulate(weights.begin(), weights.end(), 0.0);
    }

    bool overlaps(const TreemapRect& a, const TreemapRect& b) {
        // Shared edges are not overlaps -- adjacent cells are SUPPOSED to touch,
        // and a strict test would fail on every correct layout.
        const float epsilon = 1e-3f;
        return a.x0 < b.x1 - epsilon && b.x0 < a.x1 - epsilon
            && a.y0 < b.y1 - epsilon && b.y0 < a.y1 - epsilon;
    }

    /// Worst aspect ratio over the cells that have area. The figure the
    /// algorithm exists to keep small.
    double worstAspect(const std::vector<TreemapRect>& rects) {
        double worst = 1.0;
        for (const TreemapRect& r : rects) {
            if (r.area() <= 0.0f) continue;
            const double w = r.width(), h = r.height();
            worst = std::max(worst, std::max(w / h, h / w));
        }
        return worst;
    }

} // namespace

// ============================================================================
// AREA -- the claim the whole panel rests on
// ============================================================================

TEST(TreemapLayout, AreaIsProportionalToWeight) {
    const std::vector<double> weights = descending({120.0, 75.0, 60.0, 41.0, 33.0, 20.0, 12.5, 6.0, 3.0, 1.0});
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    ASSERT_EQ(rects.size(), weights.size());

    const double canvasArea = static_cast<double>(kCanvas.area());
    const double total = sum(weights);

    for (size_t i = 0; i < weights.size(); ++i) {
        const double expected = canvasArea * weights[i] / total;
        // Relative, because the cells span two orders of magnitude here and a
        // fixed tolerance would be vacuous for the big ones and impossible for
        // the small ones.
        EXPECT_NEAR(rects[i].area(), expected, expected * 0.02)
            << "cell " << i << " has the wrong area for its weight";
    }
}

TEST(TreemapLayout, CellsTileTheCanvasExactly) {
    const std::vector<double> weights = descending({9.0, 8.0, 7.0, 5.0, 4.0, 4.0, 2.0, 1.0});
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    double covered = 0.0;
    for (const TreemapRect& r : rects) covered += r.area();

    // Every pixel of the canvas is somebody's, and nobody's twice. Combined
    // with the overlap test below, this is what makes the map a partition of
    // the pool rather than an arrangement of boxes in it.
    EXPECT_NEAR(covered, static_cast<double>(kCanvas.area()), kCanvas.area() * 0.001);
}

TEST(TreemapLayout, CellsDoNotOverlap) {
    const std::vector<double> weights = descending({50.0, 30.0, 22.0, 19.0, 12.0, 9.0, 8.0, 5.0, 4.0, 2.0, 1.0});
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    for (size_t i = 0; i < rects.size(); ++i) {
        for (size_t j = i + 1; j < rects.size(); ++j) {
            EXPECT_FALSE(overlaps(rects[i], rects[j]))
                << "cells " << i << " and " << j << " overlap";
        }
    }
}

TEST(TreemapLayout, CellsStayInsideTheBounds) {
    const TreemapRect offset{120.5f, 64.25f, 520.5f, 364.25f};
    const std::vector<double> weights = descending({33.0, 21.0, 13.0, 8.0, 5.0, 3.0, 2.0, 1.0, 1.0});

    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, offset, rects);

    for (const TreemapRect& r : rects) {
        EXPECT_GE(r.x0, offset.x0);
        EXPECT_GE(r.y0, offset.y0);
        EXPECT_LE(r.x1, offset.x1);
        EXPECT_LE(r.y1, offset.y1);
        EXPECT_LE(r.x0, r.x1);
        EXPECT_LE(r.y0, r.y1);
    }
}

// ============================================================================
// SHAPE -- why this is squarified and not slice-and-dice
// ============================================================================

TEST(TreemapLayout, EqualWeightsProduceNearSquareCells) {
    std::vector<double> weights(64, 1.0);
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, TreemapRect{0.0f, 0.0f, 320.0f, 320.0f}, rects);

    // 64 equal cells in a square canvas is the easy case; anything worse than
    // 2:1 here would mean the row-packing is not working at all.
    EXPECT_LT(worstAspect(rects), 2.0);
}

TEST(TreemapLayout, BeatsSliceAndDiceOnASkewedDistribution) {
    // A long tail, which is the shape a real cache has: a few big chunks and a
    // great many small ones. This is precisely the input on which the naive
    // layout produces unhoverable slivers.
    std::vector<double> weights;
    for (int i = 0; i < 120; ++i) weights.push_back(1.0 / static_cast<double>(i + 1));

    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    // Slice-and-dice on this input: cut the full height off the left edge for
    // each item in turn. The last cells end up thousands to one.
    std::vector<TreemapRect> naive;
    {
        const double total = sum(weights);
        float x = kCanvas.x0;
        for (const double w : weights) {
            const float width = static_cast<float>(kCanvas.width() * (w / total));
            naive.push_back(TreemapRect{x, kCanvas.y0, x + width, kCanvas.y1});
            x += width;
        }
    }

    const double squarifiedWorst = worstAspect(rects);
    const double naiveWorst      = worstAspect(naive);

    EXPECT_LT(squarifiedWorst, 12.0) << "the layout stopped being squarified";
    EXPECT_LT(squarifiedWorst * 20.0, naiveWorst)
        << "squarified " << squarifiedWorst << " vs slice-and-dice " << naiveWorst;
}

TEST(TreemapLayout, ThinCanvasStillLaysOut) {
    // The panel is narrow and the user can make it narrower. A layout that
    // divides by a zero-length short side here would take the editor down.
    const std::vector<double> weights = descending({8.0, 5.0, 3.0, 2.0, 1.0});
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, TreemapRect{0.0f, 0.0f, 6.0f, 300.0f}, rects);

    ASSERT_EQ(rects.size(), weights.size());
    double covered = 0.0;
    for (const TreemapRect& r : rects) {
        EXPECT_TRUE(std::isfinite(r.x0) && std::isfinite(r.y1));
        covered += r.area();
    }
    EXPECT_NEAR(covered, 6.0 * 300.0, 6.0 * 300.0 * 0.001);
}

// ============================================================================
// DEGENERATE INPUT -- all of it reachable from the panel
// ============================================================================

TEST(TreemapLayout, EmptyInputProducesNoCells) {
    std::vector<TreemapRect> rects{TreemapRect{1.0f, 2.0f, 3.0f, 4.0f}};  // must be cleared
    squarifiedTreemap({}, kCanvas, rects);
    EXPECT_TRUE(rects.empty());
}

TEST(TreemapLayout, OneItemFillsTheCanvas) {
    std::vector<TreemapRect> rects;
    squarifiedTreemap({5.0}, kCanvas, rects);

    ASSERT_EQ(rects.size(), 1u);
    EXPECT_FLOAT_EQ(rects[0].x0, kCanvas.x0);
    EXPECT_FLOAT_EQ(rects[0].y0, kCanvas.y0);
    EXPECT_FLOAT_EQ(rects[0].x1, kCanvas.x1);
    EXPECT_FLOAT_EQ(rects[0].y1, kCanvas.y1);
}

TEST(TreemapLayout, ZeroWeightsGetDegenerateCellsAndTheRestStillTile) {
    // A block with zero bytes should be unhoverable, not merely small -- and
    // the cells around it must not inherit its share. The panel filters these
    // out before it gets here; this covers the case where it stops doing so.
    const std::vector<double> weights = {10.0, 6.0, 0.0, 4.0, 0.0};
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    ASSERT_EQ(rects.size(), weights.size());
    EXPECT_FLOAT_EQ(rects[2].area(), 0.0f);
    EXPECT_FLOAT_EQ(rects[4].area(), 0.0f);
    EXPECT_FALSE(rects[2].contains(kCanvas.x0 + 1.0f, kCanvas.y0 + 1.0f));

    double covered = 0.0;
    for (const TreemapRect& r : rects) covered += r.area();
    EXPECT_NEAR(covered, static_cast<double>(kCanvas.area()), kCanvas.area() * 0.001);
}

TEST(TreemapLayout, AllZeroWeightsIsNotADivideByZero) {
    std::vector<TreemapRect> rects;
    squarifiedTreemap({0.0, 0.0, 0.0}, kCanvas, rects);

    ASSERT_EQ(rects.size(), 3u);
    for (const TreemapRect& r : rects) EXPECT_FLOAT_EQ(r.area(), 0.0f);
}

TEST(TreemapLayout, EmptyCanvasProducesDegenerateCells) {
    // A collapsed panel, or a dock tab dragged to nothing.
    std::vector<TreemapRect> rects;
    squarifiedTreemap({3.0, 2.0, 1.0}, TreemapRect{40.0f, 40.0f, 40.0f, 90.0f}, rects);

    ASSERT_EQ(rects.size(), 3u);
    for (const TreemapRect& r : rects) EXPECT_FLOAT_EQ(r.area(), 0.0f);
}

// ============================================================================
// THE HIT TEST -- a cell the panel cannot aim at is a cell that does not exist
// ============================================================================

TEST(TreemapLayout, EveryInteriorPointBelongsToExactlyOneCell) {
    const std::vector<double> weights = descending({40.0, 25.0, 18.0, 11.0, 9.0, 6.0, 5.0, 3.0, 2.0, 1.0});
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    // A deterministic sweep rather than random points: this has to be
    // reproducible when it fails, and a shared edge landing exactly on a sample
    // is the interesting case rather than one to avoid.
    int unclaimed = 0;
    for (float y = kCanvas.y0 + 0.5f; y < kCanvas.y1; y += 3.0f) {
        for (float x = kCanvas.x0 + 0.5f; x < kCanvas.x1; x += 3.0f) {
            int owners = 0;
            for (const TreemapRect& r : rects) {
                if (r.contains(x, y)) ++owners;
            }
            EXPECT_LE(owners, 1) << "point (" << x << ", " << y << ") is in " << owners << " cells";
            if (owners == 0) ++unclaimed;
        }
    }
    EXPECT_EQ(unclaimed, 0);
}

// ============================================================================
// THE PRECONDITION
// ============================================================================

TEST(TreemapLayout, SortednessHelperMatchesItsContract) {
    EXPECT_TRUE(layoutIsSorted({}));
    EXPECT_TRUE(layoutIsSorted({5.0}));
    EXPECT_TRUE(layoutIsSorted({5.0, 5.0, 2.0, 0.0}));
    EXPECT_FALSE(layoutIsSorted({1.0, 2.0}));
}

TEST(TreemapLayout, UnsortedInputStillPartitionsTheCanvas) {
    // Descending order is the caller's job and the panel does it. If it ever
    // stops, the cells should get uglier -- never overlap, never escape, never
    // lose area. That distinction is what keeps a sorting mistake a cosmetic
    // bug rather than a wrong readout.
    const std::vector<double> weights = {1.0, 40.0, 3.0, 22.0, 7.0};
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    double covered = 0.0;
    for (size_t i = 0; i < rects.size(); ++i) {
        covered += rects[i].area();
        for (size_t j = i + 1; j < rects.size(); ++j) {
            EXPECT_FALSE(overlaps(rects[i], rects[j]));
        }
    }
    EXPECT_NEAR(covered, static_cast<double>(kCanvas.area()), kCanvas.area() * 0.001);
}
