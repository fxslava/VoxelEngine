#pragma once

#include <cstdint>
#include <vector>

namespace editor {

    // The isometric tile view's GEOMETRY, apart from its picture.
    //
    // Same split as treemapLayout: everything above this is ImGui and taste, and none of
    // it can be checked without a window. What CAN be checked is the projection -- that a
    // cascade maps to a height, that cubes do not overlap the neighbours they are supposed
    // to be spaced away from, and that the painter's order puts near faces after far ones.
    // Those are the claims the drawing makes, so they live here where a test can reach
    // them, free of ImGui and of every engine header.

    struct IsoTileCell {
        // Offset from the picked tile, in tiles.
        int32_t dx = 0, dy = 0;

        bool inGrid   = false;
        bool geometry = false;

        // Meaningless unless `geometry`; a sky tile carries no cascade at all.
        uint32_t lod = 0;

        bool picked = false;
    };

    struct IsoLayoutParams {
        // Pixels across one tile cell, and pixels one cascade step lifts a cube.
        float scale  = 15.0f;
        float height = 7.0f;

        // Tiles either side of the pick to include. Cells beyond this are dropped.
        int32_t radius = 6;

        // How far each cube is pulled inside its own cell, as a fraction of the cell. This
        // is the GAP: at zero, a run of same-cascade tiles fuses into one slab and the
        // count stops being readable.
        float inset = 0.16f;
    };

    // One quadrilateral of the drawing: a cube face, or the floor outline of a void cell.
    // Already projected into panel-local 2D -- the panel adds a canvas origin and nothing
    // else, so scrolling and moving the window recompute nothing.
    struct IsoFace {
        float x[4] = {};
        float y[4] = {};

        // Painter's order. Larger is nearer; the builder sorts on it, so a consumer can
        // draw the list front to back as it stands.
        float depth = 0.0f;

        // Flat shading by face: 1.0 top, and less for the two walls, so the three visible
        // sides of a cube read as three planes. The hue still names the cascade -- this
        // only says which way the face points.
        float shade = 1.0f;

        // False for a void cell, which is drawn as an outline and never filled.
        bool filled = false;

        // Which cascade this face's colour should come from. Only meaningful when filled.
        uint32_t lod = 0;

        bool picked = false;
    };

    struct IsoLayout {
        std::vector<IsoFace> faces;

        // The extent of `faces`, so a consumer can centre them without walking the list.
        float minX = 0.0f, minY = 0.0f, maxX = 0.0f, maxY = 0.0f;

        uint32_t cubesDrawn = 0, cubesEmpty = 0;

        // The finest cascade in range, which is what the colour ramp is stretched over.
        uint32_t maxLod = 0;
    };

    // Cells outside `radius`, and cells outside the render target, contribute nothing.
    // An out-of-grid cell is NOT a void cube: nothing was ever drawn there to be absent,
    // and inventing one would put geometry beyond the screen edge.
    IsoLayout buildIsoLayout(const std::vector<IsoTileCell>& cells,
                             const IsoLayoutParams& params);

}
