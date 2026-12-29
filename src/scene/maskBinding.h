#pragma once
#include "core/voxelMasks.h"
#include <vector>

namespace core::masks {
// Metadata lives with the scene, separate from the open immutable reader.
// A committed Save As owns its payload in the same generation as terrain.vta.
struct Binding {
    std::string file;
    std::vector<std::string> channelNames;
    bool snapshot=false;
};
using Reader = std::shared_ptr<Store>;
struct ColorBinding {
    std::string file;
    std::array<float,3> fallback{};
    bool snapshot=false;
};
struct ColorReader { Reader store; };
}
