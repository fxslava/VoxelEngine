#pragma once
#include <filesystem>
#include <optional>

namespace editor {
// Shared editor preference, separate from scene data and keymap imports.
std::filesystem::path graphicsProfile();
std::optional<bool> loadVsync(const std::filesystem::path& path);
bool saveVsync(const std::filesystem::path& path, bool enabled);
}
