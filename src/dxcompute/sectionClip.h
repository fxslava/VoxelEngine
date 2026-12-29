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

// Share one encoding across the camera mesh, feedback, fields and grass.
// Positive keeps the interior, negative keeps the exterior. Invalid preview
// bounds are treated as inactive, even during direct numeric entry.
struct BoxClip {
    DirectX::XMFLOAT4 lo{}, hi{};

    BoxClip() = default;
    explicit BoxClip(const core::fields::IsolationBox& box) {
        if (!box.enabled) return;
        const auto& a = box.bounds.lo;
        const auto& b = box.bounds.hi;
        for (int i=0; i<3; ++i)
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || a[i]>=b[i]) return;
        lo = {a[0], a[1], a[2], box.inverted ? -1.f : 1.f};
        hi = {b[0], b[1], b[2], 0};
    }
};
static_assert(sizeof(BoxClip)==32);

// Marching cubes emits vertices in the closed interval [32*k,32*(k+1)]
// in cascade space. Convert boundaries to LOD0 pages once. Preserve both
// owners at exact contacts and allow for world transform roundoff.
struct SectionPartition {
    enum Location { Rejected, Crossing, Retained };
    struct Boundary {
        double low=0, high=0;

        bool operator==(const Boundary& b) const { return low==b.low && high==b.high; }
        Location classify(double start, double span, bool positive) const {
            if (start + span < low) return positive ? Rejected : Retained;
            if (start > high) return positive ? Retained : Rejected;
            return Crossing;
        }
    };
    int axis = -1;
    bool positive = false;
    Boundary cut;
    int boxSign = 0;
    std::array<Boundary,6> faces{};

    static SectionPartition from(const core::fields::Overlay& view, const compute::svo::SvoWorldConfig& world) {
        SectionPartition result;
        const double size = world.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;
        const auto boundary = [&](int i, float coordinate) {
            const double origin = i == 0 ? world.worldMin.x : i == 1 ? world.worldMin.y : world.worldMin.z;
            const double offset = double(coordinate) - origin;
            const double margin = (std::abs(offset) + std::abs(origin) + size) * 4.0e-7;
            return Boundary{std::ceil((offset-margin)/size), std::floor((offset+margin)/size)};
        };
        if (view.clips() && view.axis>=0 && view.axis<3 && std::isfinite(view.plane)) {
            result.axis = view.axis;
            result.positive = view.keepPositive;
            result.cut = boundary(view.axis,view.plane);
        }
        result.boxSign = int(BoxClip(view.box).lo.w);
        if (result.boxSign) {
            for (int i=0; i<3; ++i) {
                result.faces[i*2] = boundary(i,view.box.bounds.lo[i]);
                result.faces[i*2+1] = boundary(i,view.box.bounds.hi[i]);
            }
        }
        return result;
    }
    bool sameOrientation(const SectionPartition& b) const {
        return axis==b.axis && positive==b.positive && boxSign==b.boxSign;
    }
    bool operator==(const SectionPartition& b) const {
        return sameOrientation(b) && cut==b.cut && faces==b.faces;
    }
    Location classify(int x, int y, int z, unsigned lod) const {
        const double span = double(1u << lod);
        const int coord[3]{x,y,z};
        const auto plane = axis<0 ? Retained : cut.classify(coord[axis]*span,span,positive);
        if (!boxSign || plane==Rejected) return plane;
        bool crosses=false;
        for (int i=0; i<3; ++i) {
            const auto lower = faces[2*i].classify(coord[i]*span,span,true);
            const auto upper = faces[2*i+1].classify(coord[i]*span,span,false);
            if (lower==Rejected || upper==Rejected)
                return boxSign>0 ? Rejected : plane;
            crosses |= lower==Crossing || upper==Crossing;
        }
        if (crosses) return Crossing; // can contain a cap, even with no MC vertices
        return boxSign>0 ? plane : Rejected;
    }
};
}
