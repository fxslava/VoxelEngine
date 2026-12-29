#pragma once
#include <atomic>
#include <cstdlib>

namespace wave6::readout {
// Immutable label for the opt-in visual player. No per-frame file writes.
inline const char* label() {
    static const char* value=std::getenv("ISOLITH_GEO_DEMO");
    return value;
}
inline std::atomic<float> generationUs{0},validPercent{-1};
inline double elapsed=-1;
}
