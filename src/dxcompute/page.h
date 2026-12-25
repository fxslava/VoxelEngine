#pragma once
namespace dxcompute {
    // Coordinates in this cascade, never LOD0 anchors. The slot is the stable
    // mesh handle and the density page index for the lifetime of the mapping.
    struct Page {
        int x, y, z;
        // Bit 0 enables the draw. Bits 1..6 name cross-cascade faces
        // in -X,+X,-Y,+Y,-Z,+Z order, for transient contour closure.
        unsigned lod, slot, visible;
    };
    static_assert(sizeof(Page) == 24);
}
