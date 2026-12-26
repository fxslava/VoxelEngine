#pragma once
#include "compute/svo/terrainAuthoring.h"
#include <filesystem>
#include <memory>

namespace editor {
using Alpha = std::shared_ptr<const compute::svo::AlphaMask>;

// The zero entry uses the unprojected constant-one fast path in both kernels.
inline constexpr int builtinAlphaCount = 10;
Alpha builtinAlpha(int index);

// Raw gray samples only. Color conversion, gamma and display transforms would
// change the strength of the brush.
Alpha readAlphaPng(const std::filesystem::path& path);
}
