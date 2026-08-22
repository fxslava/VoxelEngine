#pragma once

#include <cstddef>
#include <vector>

namespace editor {
    struct TreemapRect {
        float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;

        float width()  const { return x1 - x0; }
        float height() const { return y1 - y0; }
        float area()   const { return width() * height(); }

        bool contains(float px, float py) const {
            return px >= x0 && px < x1 && py >= y0 && py < y1;
        }
    };

    void squarifiedTreemap(const std::vector<double>& weights,
                           const TreemapRect& bounds,
                           std::vector<TreemapRect>& out);

    bool layoutIsSorted(const std::vector<double>& weights);

}
