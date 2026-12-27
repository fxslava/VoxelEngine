#pragma once
#include <array>
#include <cstdint>

namespace compute::svo {
// Closed world-space bounds, in metres. Clipped separately at every cascade.
struct TerrainBounds {
    std::array<double,3> low, high;
};

using VistaHandle = uint64_t;
struct VistaRequest {
    uint64_t owner = 0;
    TerrainBounds bounds{};
    unsigned priority = 0, target = 0;
    uint64_t throughRevision = 0; // zero keeps the request live until released
    enum Resource : unsigned { Density=1, Geometry=2 };
    unsigned resources = Density | Geometry;
};

// Closed changed-sample bounds in fine voxel coordinates. A boundary
// sample belongs to the cells on both sides, at every cascade. No page
// handles or fabricated visibility observations cross this boundary.
struct SpatialInterest {
    std::array<double,3> low{}, high{};
    uint64_t revision=0;
    unsigned priority=0, target=0;
    uint64_t owner=0;
    unsigned resources=VistaRequest::Density | VistaRequest::Geometry;
    bool pending=false;

    bool overlaps(int x,int y,int z,unsigned lod) const {
        if (!revision) return false;
        const double edge=32.*(1u<<lod);
        const int coord[]={x,y,z};
        for(int i=0;i<3;++i)
            if (low[i]>edge*(coord[i]+1) || high[i]<edge*coord[i]) return false;
        return true;
    }
};
}
