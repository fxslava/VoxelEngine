#pragma once
#include <array>
#include <cstdint>

namespace compute::svo {
// Closed changed-sample bounds in fine voxel coordinates. A boundary
// sample belongs to the cells on both sides, at every cascade. No page
// handles or fabricated visibility observations cross this boundary.
struct SpatialInterest {
    std::array<double,3> low{}, high{};
    uint64_t revision=0;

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
