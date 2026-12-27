#pragma once
#include <cmath>

namespace compute::svo {
    // Exact distance in the radial cross-section. The axis is internal,
    // so only the cap discs and sloped side are boundary candidates.
    // The compiler guarantees a positive full height and nonnegative radii.
#ifdef __CUDACC__
    __host__ __device__
#endif
    inline float sdCappedCone(float radial, float y, float halfHeight, float lower, float upper) {
        const float h = 2.0f * halfHeight;
        const float dr = upper - lower;
        const float u = radial - lower, v = y + halfHeight;
        const float t = fminf(1.0f, fmaxf(0.0f, (u * dr + v * h) / (dr * dr + h * h)));
        const float dx = u - t * dr, dy = v - t * h;
        const float bottom = fmaxf(0.0f, u);
        const float top = fmaxf(0.0f, radial - upper);
        const float cap2 = fminf(bottom*bottom + v*v, top*top + (y-halfHeight)*(y-halfHeight));
        const float distance = sqrtf(fminf(cap2, dx*dx + dy*dy));
        return fabsf(y) <= halfHeight && u * h <= v * dr ? -distance : distance;
    }
}
