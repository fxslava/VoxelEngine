#include "editor/treemapLayout.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace editor {
    namespace {
        double worstAspect(double sum, double minArea, double maxArea, double side) {
            const double s2 = sum * sum;
            const double w2 = side * side;
            if (s2 <= 0.0 || minArea <= 0.0) return std::numeric_limits<double>::infinity();
            return std::max((w2 * maxArea) / s2, s2 / (w2 * minArea));
        }

    }

    bool layoutIsSorted(const std::vector<double>& weights) {
        for (size_t i = 1; i < weights.size(); ++i) {
            if (weights[i] > weights[i - 1]) return false;
        }
        return true;
    }

    void squarifiedTreemap(const std::vector<double>& weights,
                           const TreemapRect& bounds,
                           std::vector<TreemapRect>& out) {
        const TreemapRect degenerate{bounds.x0, bounds.y0, bounds.x0, bounds.y0};
        out.assign(weights.size(), degenerate);

        const double boundsW = static_cast<double>(bounds.width());
        const double boundsH = static_cast<double>(bounds.height());
        if (weights.empty() || boundsW <= 0.0 || boundsH <= 0.0) return;

        std::vector<size_t> live;
        live.reserve(weights.size());
        double total = 0.0;
        for (size_t i = 0; i < weights.size(); ++i) {
            if (weights[i] > 0.0) {
                live.push_back(i);
                total += weights[i];
            }
        }
        if (live.empty() || total <= 0.0) return;

        const double scale = (boundsW * boundsH) / total;

        double x = bounds.x0, y = bounds.y0, w = boundsW, h = boundsH;

        size_t i = 0;
        while (i < live.size()) {
            const double side = std::min(w, h);
            if (side <= 0.0) break;

            const size_t rowStart = i;
            double rowSum = 0.0;
            double rowMin = std::numeric_limits<double>::infinity();
            double rowMax = 0.0;
            double best   = std::numeric_limits<double>::infinity();

            while (i < live.size()) {
                const double a = weights[live[i]] * scale;
                const double newSum = rowSum + a;
                const double newMin = std::min(rowMin, a);
                const double newMax = std::max(rowMax, a);
                const double candidate = worstAspect(newSum, newMin, newMax, side);

                if (i != rowStart && candidate > best) break;

                rowSum = newSum;
                rowMin = newMin;
                rowMax = newMax;
                best   = candidate;
                ++i;
            }

            const double thickness = rowSum / side;

            if (w >= h) {
                double pos = y;
                for (size_t k = rowStart; k < i; ++k) {
                    const double len = (weights[live[k]] * scale) / thickness;
                    TreemapRect& r = out[live[k]];
                    r.x0 = static_cast<float>(x);
                    r.y0 = static_cast<float>(pos);
                    r.x1 = static_cast<float>(x + thickness);
                    r.y1 = static_cast<float>(pos + len);
                    pos += len;
                }

                if (i > rowStart) out[live[i - 1]].y1 = static_cast<float>(y + h);
                x += thickness;
                w -= thickness;
            } else {
                double pos = x;
                for (size_t k = rowStart; k < i; ++k) {
                    const double len = (weights[live[k]] * scale) / thickness;
                    TreemapRect& r = out[live[k]];
                    r.x0 = static_cast<float>(pos);
                    r.y0 = static_cast<float>(y);
                    r.x1 = static_cast<float>(pos + len);
                    r.y1 = static_cast<float>(y + thickness);
                    pos += len;
                }
                if (i > rowStart) out[live[i - 1]].x1 = static_cast<float>(x + w);
                y += thickness;
                h -= thickness;
            }
        }

        for (TreemapRect& r : out) {
            r.x0 = std::clamp(r.x0, bounds.x0, bounds.x1);
            r.x1 = std::clamp(r.x1, bounds.x0, bounds.x1);
            r.y0 = std::clamp(r.y0, bounds.y0, bounds.y1);
            r.y1 = std::clamp(r.y1, bounds.y0, bounds.y1);
        }
    }

}
