#pragma once
#include "compute/svo/csgTree.h"
#include "compute/svo/splineSweep.h"

namespace compute::svo {
    // A cached, bilinearly sampled section of the resolved source CSG.
    // The guard samples carry a positive distance outside the section.
    struct SplineSlice {
        static constexpr unsigned dim = 257;
        float values[dim * dim];
        float sample(float x, float y) const {
            auto texel=[](float v){return std::clamp(v*128.f+128.f,0.f,256.f);};
            const float u=texel(x), v=texel(y);
            const unsigned i=std::min(unsigned(u),255u), j=std::min(unsigned(v),255u);
            const float* p=values+i+j*dim;
            const float a=p[0]+(p[1]-p[0])*(u-i);
            const float b=p[dim]+(p[dim+1]-p[dim])*(u-i);
            return a+(b-a)*(v-j)+std::hypot(std::max(0.f,std::abs(x)-1),std::max(0.f,std::abs(y)-1));
        }
    };

    inline WorldBounds mapBox(const Affine3x4& frame, const WorldBounds& box) {
        WorldBounds result;
        if (!box.isEmpty()) for (int i=0;i<8;++i) {
            const auto v=affineTransformPoint(frame,{(i&1?box.min:box.max).x,
                (i&2?box.min:box.max).y,(i&4?box.min:box.max).z});
            result=boundsHull(result,{v,v});
        }
        return result;
    }
}
