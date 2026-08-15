/**
 * @file treemapLayout.h
 * @brief Squarified treemap layout -- the geometry behind the Geometry Cache
 *        panel's WizTree view.
 *
 * WHY SQUARIFIED AND NOT SLICE-AND-DICE
 *
 * The naive layout (cut the rect at each item's share, alternating axis) is four
 * lines and produces slivers: with a hundred items the last ones are one pixel
 * wide and a thousand pixels tall. A treemap whose cells cannot be aimed at with
 * a mouse is a picture, not an instrument, and the whole point of this panel is
 * hovering a block to find out what it is.
 *
 * Bruls, Huizing & van Wijk's squarified algorithm instead greedily fills the
 * short side of the remaining rectangle with a ROW of items, extending the row
 * only while doing so improves the worst aspect ratio in it. That keeps cells
 * near-square at every scale, which is what makes the map readable and
 * clickable.
 *
 * WHAT THIS FILE GUARANTEES, AND WHAT IT DOES NOT
 *
 *   - Each cell's AREA is exactly proportional to its weight (up to float
 *     rounding). This is the property the panel's claim rests on: a rectangle
 *     twice the size is twice the VRAM.
 *   - Cells tile the bounds without overlapping.
 *   - Output order matches input order, so the caller keeps its own indices.
 *
 * It does NOT sort. Squarified layout is only well behaved on weights in
 * DESCENDING order and sorting here would mean either reordering the caller's
 * data or returning a permutation it then has to thread through every lookup --
 * so the ordering requirement is the caller's to meet, and layoutIsSorted() is
 * provided to assert it in tests.
 *
 * NO IMGUI AND NO ENGINE HEADERS. This is arithmetic on rectangles; keeping it
 * that way is what lets the test binary compile it (see TEST_EDITOR_SOURCES).
 */

#pragma once

#include <cstddef>
#include <vector>

namespace editor {

    /// An axis-aligned cell, in whatever space the bounds were given in.
    /// Half-open in spirit: adjacent cells share an edge coordinate exactly, so
    /// a hit test must not count both.
    struct TreemapRect {
        float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;

        float width()  const { return x1 - x0; }
        float height() const { return y1 - y0; }
        float area()   const { return width() * height(); }

        /// Edge-inclusive on the low side, exclusive on the high side, so a
        /// point on a shared border belongs to exactly one of the two cells.
        bool contains(float px, float py) const {
            return px >= x0 && px < x1 && py >= y0 && py < y1;
        }
    };

    /**
     * @brief Lays @p weights out over @p bounds, squarified.
     *
     * @param weights Item weights, which must be in descending order. Values
     *        <= 0 are legal and are given a degenerate (zero-area) cell at the
     *        origin of the bounds rather than being dropped -- the caller's
     *        index-for-index correspondence with its own data survives, and a
     *        zero-area cell can never be hovered.
     * @param bounds The rectangle to fill. A non-positive extent yields all
     *        degenerate cells.
     * @param out Overwritten with exactly `weights.size()` cells, in the same
     *        order. Reused across frames by the panel, which is why it is an
     *        out-parameter rather than a return value.
     */
    void squarifiedTreemap(const std::vector<double>& weights,
                           const TreemapRect& bounds,
                           std::vector<TreemapRect>& out);

    /// True when @p weights is non-increasing. For assertions; the layout does
    /// not call it.
    bool layoutIsSorted(const std::vector<double>& weights);

} // namespace editor
