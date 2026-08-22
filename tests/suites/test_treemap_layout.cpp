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
        const float epsilon = 1e-3f;
        return a.x0 < b.x1 - epsilon && b.x0 < a.x1 - epsilon
            && a.y0 < b.y1 - epsilon && b.y0 < a.y1 - epsilon;
    }

    double worstAspect(const std::vector<TreemapRect>& rects) {
        double worst = 1.0;
        for (const TreemapRect& r : rects) {
            if (r.area() <= 0.0f) continue;
            const double w = r.width(), h = r.height();
            worst = std::max(worst, std::max(w / h, h / w));
        }
        return worst;
    }

}

TEST(TreemapLayout, AreaIsProportionalToWeight) {
    const std::vector<double> weights = descending({120.0, 75.0, 60.0, 41.0, 33.0, 20.0, 12.5, 6.0, 3.0, 1.0});
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

    ASSERT_EQ(rects.size(), weights.size());

    const double canvasArea = static_cast<double>(kCanvas.area());
    const double total = sum(weights);

    for (size_t i = 0; i < weights.size(); ++i) {
        const double expected = canvasArea * weights[i] / total;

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

TEST(TreemapLayout, EqualWeightsProduceNearSquareCells) {
    std::vector<double> weights(64, 1.0);
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, TreemapRect{0.0f, 0.0f, 320.0f, 320.0f}, rects);

    EXPECT_LT(worstAspect(rects), 2.0);
}

TEST(TreemapLayout, BeatsSliceAndDiceOnASkewedDistribution) {
    std::vector<double> weights;
    for (int i = 0; i < 120; ++i) weights.push_back(1.0 / static_cast<double>(i + 1));

    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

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

TEST(TreemapLayout, EmptyInputProducesNoCells) {
    std::vector<TreemapRect> rects{TreemapRect{1.0f, 2.0f, 3.0f, 4.0f}};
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
    std::vector<TreemapRect> rects;
    squarifiedTreemap({3.0, 2.0, 1.0}, TreemapRect{40.0f, 40.0f, 40.0f, 90.0f}, rects);

    ASSERT_EQ(rects.size(), 3u);
    for (const TreemapRect& r : rects) EXPECT_FLOAT_EQ(r.area(), 0.0f);
}

TEST(TreemapLayout, EveryInteriorPointBelongsToExactlyOneCell) {
    const std::vector<double> weights = descending({40.0, 25.0, 18.0, 11.0, 9.0, 6.0, 5.0, 3.0, 2.0, 1.0});
    std::vector<TreemapRect> rects;
    squarifiedTreemap(weights, kCanvas, rects);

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

TEST(TreemapLayout, SortednessHelperMatchesItsContract) {
    EXPECT_TRUE(layoutIsSorted({}));
    EXPECT_TRUE(layoutIsSorted({5.0}));
    EXPECT_TRUE(layoutIsSorted({5.0, 5.0, 2.0, 0.0}));
    EXPECT_FALSE(layoutIsSorted({1.0, 2.0}));
}

TEST(TreemapLayout, UnsortedInputStillPartitionsTheCanvas) {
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
