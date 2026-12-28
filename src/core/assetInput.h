#pragma once
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

namespace core {
// Resolve reads only. A local save always takes precedence over the shared input.
// Paths outside the map (including new snapshot generations) remain private.
inline std::filesystem::path assetInput(const std::filesystem::path& input) {
    namespace fs = std::filesystem;
    static const auto assets = [] {
        std::map<fs::path, fs::path> result;
#ifdef _WIN32
        wchar_t* env = nullptr;
        size_t length = 0;
        if (_wdupenv_s(&env, &length, L"ISOLITH_ASSET_MAP") || !env) return result;
        fs::path manifest(env);
        std::free(env);
        std::ifstream file(manifest);
        if (!file) throw std::runtime_error("Cannot open ISOLITH_ASSET_MAP");
        std::string line;
        while (std::getline(file, line)) {
            const auto tab = line.find('\t');
            if (tab == std::string::npos) throw std::runtime_error("Invalid asset map");
            auto key = manifest.parent_path() / fs::u8path(line.substr(0, tab));
            result.emplace(key.lexically_normal(), fs::u8path(line.substr(tab + 1)));
        }
#endif
        return result;
    }();
    if (assets.empty() || input.empty() || fs::exists(input)) return input;
    const auto it = assets.find(fs::absolute(input).lexically_normal());
    return it == assets.end() ? input : it->second;
}
}
