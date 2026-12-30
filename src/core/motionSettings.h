#pragma once
#include <algorithm>
#include <cmath>

namespace core {
// Shutter angle refers to a fixed camera frame rate, not the current
// presentation interval. 180 degrees at 60 fps is a 1/120 s exposure.
struct MotionSettings {
    bool enabled=false;
    int angle=180;
    int radius=24;
    int samples=12;
    int fps=60;

    bool valid() const {
        return angle>=0 && angle<=360 && radius>=1 && radius<=64 &&
               samples>=4 && samples<=32 && fps>=24 && fps<=120;
    }

    float exposureRatio(float seconds) const {
        if(!enabled || !valid() || !angle || !std::isfinite(seconds) ||
           seconds<.00025f || seconds>.125f) return 0.f;
        return float(angle)/(360.f*float(fps)*seconds);
    }
};
inline MotionSettings motion;
}
