#pragma once
#include <array>
#include <cmath>

namespace core {
struct AlphaMapping {
    bool world=false;
    std::array<float,2> offset{}; // metres on the two world projection axes
    bool valid() const {
        return std::abs(offset[0])<=100000 && std::abs(offset[1])<=100000;
    }
};
}
