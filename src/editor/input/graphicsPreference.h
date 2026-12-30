#pragma once
#include "core/motionSettings.h"
#include <filesystem>
#include <optional>

namespace wave6 { struct Settings; }

namespace editor {
// Shared editor preference, separate from scene data and keymap imports.
std::filesystem::path graphicsProfile();
std::optional<bool> loadVsync(const std::filesystem::path& path);
core::MotionSettings loadMotion(const std::filesystem::path& path);
bool saveMotion(const std::filesystem::path& path, const core::MotionSettings& settings);
bool saveVsync(const std::filesystem::path& path, bool enabled);

// Startup overrides are session-only. An explicit menu choice can replace
// the override and is the only action that writes this preference.
class LightingPreference {
public:
    void initialize(wave6::Settings& settings, const std::filesystem::path& path,
                    bool interactive, std::optional<bool> startup);
    void select(wave6::Settings& settings, bool simplified);

    bool fromEnvironment() const { return startupOverride; }
    bool saveFailed() const { return failed; }

private:
    std::filesystem::path profile;
    bool persistent = false;
    bool startupOverride = false;
    bool failed = false;
};
}
