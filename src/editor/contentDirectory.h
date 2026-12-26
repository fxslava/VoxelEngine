#pragma once
#include "rhi/dxHelper.h"
#include <filesystem>

namespace editor {
inline void selectContentDirectory() {
    namespace fs = std::filesystem;
    // Both the logger and the editor resolve writable paths from here.
    // D3D loads its DLLs and shaders relative to the executable independently.
    const fs::path home = core::getAssetFullPath(L"");
    if (fs::is_regular_file(home / "config/isolith.version")) {
        wchar_t local[32768];
        const auto size = GetEnvironmentVariableW(L"LOCALAPPDATA", local, ARRAYSIZE(local));
        if (!size || size >= ARRAYSIZE(local) || !fs::path(local).is_absolute())
            throw std::runtime_error("LOCALAPPDATA must specify an absolute directory.");
        const auto data = fs::path(local) / "ISOLITH/Editor";
        const auto seed = home / "seed/assets";
        if (!fs::is_regular_file(seed / "scenes/Foundry.scene"))
            throw std::runtime_error("Missing Foundry sample. Repair the ISOLITH Editor installation.");
        fs::create_directories(data);
        fs::copy(seed, data / "assets", fs::copy_options::recursive | fs::copy_options::skip_existing);
        fs::current_path(data);
    } else if (fs::is_directory(home / "seed/assets")) {
        throw std::runtime_error("Missing config/isolith.version. Repair the ISOLITH Editor installation.");
    } else if (fs::is_regular_file(home / "assets/scenes/Foundry.scene")) {
        // Original standalone packages keep their local scenes and preferences.
        fs::current_path(home);
    }
}

} // namespace editor
