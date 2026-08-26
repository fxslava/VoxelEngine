#include "editor/panels/isoTileLayout.h"

#include <algorithm>

namespace editor {
    namespace {
        // A TRUE ISOMETRIC BASIS, in the 2:1 form every tile engine uses: one step along
        // the tile grid moves 2 across and 1 down, so the cell diamonds tessellate exactly
        // and no seam appears between neighbours. The third axis is straight up the
        // screen, which is what makes a cascade step read as height rather than as another
        // sideways move.
        constexpr float kIsoAxisX = 2.0f;
        constexpr float kIsoAxisY = 1.0f;

        struct Point {
            float x = 0.0f, y = 0.0f;
        };

        Point project(float gx, float gy, float gz, float scale, float height) {
            Point out;
            out.x = (gx - gy) * kIsoAxisX * scale * 0.5f;
            out.y = (gx + gy) * kIsoAxisY * scale * 0.5f - gz * height;
            return out;
        }
    }

    IsoLayout buildIsoLayout(const std::vector<IsoTileCell>& cells,
                             const IsoLayoutParams& params) {
        IsoLayout layout;

        const int32_t limit = params.radius < 0 ? 0 : params.radius;
        const float   inset = std::min(std::max(params.inset, 0.0f), 0.49f);

        // The ramp is STRETCHED over the cascades actually in range, the same way every
        // other consumer stretches it. A fixed eleven would squash a scene drawing three
        // cascades into one end of the ramp and lose the contrast the view exists for.
        for (const IsoTileCell& cell : cells) {
            if (cell.dx < -limit || cell.dx > limit) continue;
            if (cell.dy < -limit || cell.dy > limit) continue;
            if (!cell.inGrid || !cell.geometry) continue;

            if (cell.lod > layout.maxLod) layout.maxLod = cell.lod;
        }

        float minX =  1.0e30f, minY =  1.0e30f;
        float maxX = -1.0e30f, maxY = -1.0e30f;

        const auto emit = [&](Point a, Point b, Point c, Point d,
                              float shade, float depth, bool filled,
                              uint32_t lod, bool picked) {
            IsoFace face;
            face.x[0] = a.x; face.y[0] = a.y;
            face.x[1] = b.x; face.y[1] = b.y;
            face.x[2] = c.x; face.y[2] = c.y;
            face.x[3] = d.x; face.y[3] = d.y;

            face.shade  = shade;
            face.depth  = depth;
            face.filled = filled;
            face.lod    = lod;
            face.picked = picked;

            for (int i = 0; i < 4; ++i) {
                minX = std::min(minX, face.x[i]);
                maxX = std::max(maxX, face.x[i]);
                minY = std::min(minY, face.y[i]);
                maxY = std::max(maxY, face.y[i]);
            }

            layout.faces.push_back(face);
        };

        for (const IsoTileCell& cell : cells) {
            if (cell.dx < -limit || cell.dx > limit) continue;
            if (cell.dy < -limit || cell.dy > limit) continue;
            if (!cell.inGrid) continue;

            const float x0 = static_cast<float>(cell.dx) + inset;
            const float x1 = static_cast<float>(cell.dx) + 1.0f - inset;
            const float y0 = static_cast<float>(cell.dy) + inset;
            const float y1 = static_cast<float>(cell.dy) + 1.0f - inset;

            // HEIGHT IS THE CASCADE, inverted: a FINE cascade stands tall. L0 is the most
            // detail, so the eye should be drawn to it, and a coarse block should read as
            // the low, flat thing it is. Sky sits on the floor at zero.
            const float top = cell.geometry
                            ? static_cast<float>(layout.maxLod - std::min(cell.lod, layout.maxLod)) + 1.0f
                            : 0.0f;

            if (cell.geometry) ++layout.cubesDrawn; else ++layout.cubesEmpty;

            // Cells further along +x/+y are nearer the viewer in this basis, and a taller
            // cube's faces must beat a shorter neighbour's.
            const float depth = static_cast<float>(cell.dx + cell.dy) * 4.0f + top;

            if (!cell.geometry) {
                // The floor diamond alone. There is no volume to draw -- the rasterizer
                // saw nothing here -- so an outline of the cell is the honest figure.
                emit(project(x0, y0, 0.0f, params.scale, params.height),
                     project(x1, y0, 0.0f, params.scale, params.height),
                     project(x1, y1, 0.0f, params.scale, params.height),
                     project(x0, y1, 0.0f, params.scale, params.height),
                     1.0f, depth, false, 0, cell.picked);
                continue;
            }

            // THREE FACES, which is all a parallel projection of a cube ever shows. Order
            // matters within the cube as well as between cubes: the two walls first and
            // the top last, or the top's outline is overdrawn by the walls' fills.
            emit(project(x0, y1, 0.0f, params.scale, params.height),
                 project(x1, y1, 0.0f, params.scale, params.height),
                 project(x1, y1, top,  params.scale, params.height),
                 project(x0, y1, top,  params.scale, params.height),
                 0.62f, depth, true, cell.lod, cell.picked);

            emit(project(x1, y0, 0.0f, params.scale, params.height),
                 project(x1, y1, 0.0f, params.scale, params.height),
                 project(x1, y1, top,  params.scale, params.height),
                 project(x1, y0, top,  params.scale, params.height),
                 0.80f, depth + 0.5f, true, cell.lod, cell.picked);

            emit(project(x0, y0, top, params.scale, params.height),
                 project(x1, y0, top, params.scale, params.height),
                 project(x1, y1, top, params.scale, params.height),
                 project(x0, y1, top, params.scale, params.height),
                 1.0f, depth + 1.0f, true, cell.lod, cell.picked);
        }

        // STABLE, so the within-cube order emitted above survives: the three faces of one
        // cube share a depth ordering that a plain sort would be free to shuffle.
        std::stable_sort(layout.faces.begin(), layout.faces.end(),
                         [](const IsoFace& a, const IsoFace& b) { return a.depth < b.depth; });

        if (layout.faces.empty()) {
            layout.minX = layout.minY = layout.maxX = layout.maxY = 0.0f;
            return layout;
        }

        layout.minX = minX;
        layout.minY = minY;
        layout.maxX = maxX;
        layout.maxY = maxY;
        return layout;
    }
}
