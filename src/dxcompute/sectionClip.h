#pragma once
#include "core/fields.h"
#include "compute/svo/svoWorldConfig.h"
#include <cmath>

namespace dxcompute {
inline DirectX::XMFLOAT4 sectionClip(const core::fields::Overlay& view = core::fields::overlay()) {
    if (!view.clips() || view.axis < 0 || view.axis > 2 || !std::isfinite(view.plane)) return {};
    const float sign = view.clipSign();
    return {view.axis == 0 ? sign : 0.f, view.axis == 1 ? sign : 0.f,
            view.axis == 2 ? sign : 0.f, -sign * view.plane};
}

// Marching cubes emits vertices in the closed interval [32*k,32*(k+1)]
// in cascade space. Convert the section to LOD0 page boundaries once.
// All cascades change membership only at these boundaries. Keep both
// owners on a shared face, including a small transform roundoff margin.
struct SectionPartition {
    enum Location { Rejected, Crossing, Retained };
    int axis = -1;
    bool positive = false;
    double low = 0, high = 0;

    static SectionPartition from(const core::fields::Overlay& view, const compute::svo::SvoWorldConfig& world) {
        if (!view.clips() || view.axis < 0 || view.axis > 2 || !std::isfinite(view.plane)) return {};
        const double origin = view.axis == 0 ? world.worldMin.x : view.axis == 1 ? world.worldMin.y : world.worldMin.z;
        const double size = world.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;
        const double offset = double(view.plane) - origin;
        const double margin = (std::abs(offset) + std::abs(origin) + size) * 4.0e-7;
        return {view.axis, view.keepPositive, std::ceil((offset-margin)/size), std::floor((offset+margin)/size)};
    }
    bool operator==(const SectionPartition& b) const {
        return axis == b.axis && positive == b.positive && low == b.low && high == b.high;
    }
    Location classify(int x, int y, int z, unsigned lod) const {
        if (axis < 0) return Retained;
        const double span = double(1u << lod);
        const double start = (axis == 0 ? x : axis == 1 ? y : z) * span;
        if (start + span < low) return positive ? Rejected : Retained;
        if (start > high) return positive ? Retained : Rejected;
        return Crossing;
    }
};
}
