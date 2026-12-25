#pragma once
namespace dxcompute {
    // Coordinates in this cascade, never LOD0 anchors. The slot is the stable
    // mesh handle and the density page index for the lifetime of the mapping.
    struct Page {
        int x, y, z;
        // Bit 0 enables the draw. Bits 1..6 name cross-cascade faces
        // in -X,+X,-Y,+Y,-Z,+Z order, for transient contour closure.
        // Bit 7 marks a covering ancestor for a pressure fallback. Bits
        // 8..18 on a draw list which ancestor levels have staged density.
        unsigned lod, slot, visible;
        static constexpr unsigned Cover = 1u << 7;
        static constexpr unsigned Available = 1u << 8;
    };
    static_assert(sizeof(Page) == 24);
}
