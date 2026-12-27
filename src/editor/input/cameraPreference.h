#pragma once
#include <filesystem>

namespace editor {
// Independent of scene saves and keymap imports. A missing file means
// the interactive editor starts with terrain collision requested.
bool loadCameraCollision(const std::filesystem::path& path);
bool saveCameraCollision(const std::filesystem::path& path, bool enabled);
}
