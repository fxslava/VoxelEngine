#pragma once

#include "editor/panels/toroidalCacheLayout.h"

namespace editor {
    // THE TOROIDAL ARRAY AS A TABLE OF SQUARES -- a MEMORY view, not a world view.
    //
    // The 3D clipmap view shows where the windows are; this shows what the modulo is doing.
    // Its axes are the table's own indices [0, dim), so a cell's position on screen is
    // `coord mod dim` and nothing else -- which is the only place the two bugs this was
    // asked for can be seen:
    //
    //   * NEGATIVE COORDINATES. C++ % truncates toward zero, so a naive wrap puts sector -1
    //     in column -1 and folds it onto column 0. In world space that is a seam somewhere
    //     off the edge of the terrain; here it is a column that never fills.
    //   * ORIGIN CLAMPING. The seam -- the row and column where the window wraps -- is drawn
    //     explicitly, so an origin that is stuck, snapped to the wrong multiple, or clamped
    //     onto the world edge is a marker that does not move with the camera.
    //
    // A slot whose occupant is NOT the sector the window covers at that index is called out
    // as STALE, because that is the one failure the addressing scheme is supposed to make
    // impossible and the one that no counter reports.
    class Toroidal2DInspector {
    public:
        void setView(const ToroidalCacheView* view) { data = view; }

        bool wantsSnapshot() const { return settings.open; }

        bool* openFlag() { return &settings.open; }

        void open(uint32_t lod, Toroidal2DPlane plane) {
            settings.open  = true;
            settings.lod   = lod;
            settings.plane = plane;
        }

        void render();

    private:
        // ALL ELEVEN CASCADES IN LOD0 SECTOR SPACE. Split out because it shares nothing
        // with the single-cascade grid above but the header controls: there is no one
        // `dim`, no seam (the seam is per cascade and they do not line up), and the axes
        // are a projection rather than a table's own indices.
        void renderAllLodsOverlay(const ToroidalCacheView& view);

    public:

        const Toroidal2DSettings& state() const { return settings; }

    private:
        // BORROWED, not copied. The 3D panel already owns a snapshot and this draws the
        // same one; a second copy could be a frame apart from it, and two debug views
        // disagreeing about the same table is worse than either being wrong.
        const ToroidalCacheView* data = nullptr;

        Toroidal2DSettings settings;
    };
}
