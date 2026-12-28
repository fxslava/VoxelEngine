#include "core/assetInput.h"
#pragma once
#include "material/contract.h"
#include "core/logger.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace editor::material {
namespace fs = std::filesystem;
inline std::string message;
inline bool authored = false;
inline bool unresolved = false;

inline fs::path sidecar(const std::string& scene) {
    return fs::absolute(scene).lexically_normal().replace_extension(".w6.json");
}

inline void validateField(const fs::path& path) {
    if (path.empty()) return;
    std::ifstream input(path, std::ios::binary);
    char magic[4]{};
    if (!input.read(magic, 4) || std::string(magic, 4) != "W6F1" ||
        fs::file_size(path) != 100 + 64*(129*129 + 65*65 + 33*33))
        throw std::runtime_error("Expected a complete W6F1 field");
}

inline std::string variable(const char* key) {
    char* value = nullptr;
    size_t length = 0;
    if (_dupenv_s(&value, &length, key) || !value) return {};
    std::string result(value);
    std::free(value);
    return result;
}

inline void validate(const wave6::Settings& s) {
    if (s.lod<5 || s.lod>7 || (s.components!=32 && s.components!=256) ||
        s.view<0 || s.view>15 || !(s.gain>=0 && s.gain<=3))
        throw std::runtime_error("Invalid material settings");
    validateField(s.field);
}

// The scene document is the atomic save. Legacy scenes use their sibling
// recipe. An explicit "Save recipe" can override only its own generation.
inline nlohmann::json read(const std::string& scene, const nlohmann::json& embedded,
                           const std::string& snapshot) {
    if (scene.empty()) return {};
    try {
        const auto path = core::assetInput(sidecar(scene));
        if (!fs::exists(path)) return embedded;
        if (fs::file_size(path)>65536) throw std::runtime_error("Oversized material recipe");
        std::ifstream input(path);
        auto j = nlohmann::json::parse(input);
        if (!j.is_object()) throw std::runtime_error("Malformed material recipe");
        if (embedded.is_null() || (!snapshot.empty() && j.value("overrideSnapshot","") == snapshot))
            return j;
    } catch (const std::exception& e) {
        if (embedded.is_null()) throw;
        LOG_WARN("[Materials] Using embedded recipe for {}. {}",scene,e.what());
    }
    return embedded;
}

// Invoked only after a successful scene switch, including a reopen of the same path.
inline void load(const std::string& scene, const nlohmann::json& embedded = nullptr,
                 const std::string& snapshot = {}) {
    using namespace wave6;
    Settings next;
    message.clear();
    authored = false;
    unresolved = false;
    try {
        const auto j = read(scene, embedded, snapshot);
        if (!j.is_null()) {
            const auto path = sidecar(scene);
            if (j.value("version",1)!=1) throw std::runtime_error("Unknown material recipe");
            next.enabled = j.value("enabled",true);
            next.lod = j.value("lod",next.lod);
            next.components = j.value("components",next.components);
            next.seed = j.value("seed",next.seed);
            next.gain = j.value("gain",next.gain);
            next.view = j.value("view",next.view);
            auto field = j.value("field",std::string{});
            if (!field.empty()) next.field = core::assetInput((path.parent_path()/field).lexically_normal()).string();
            authored = true;
        }
        auto number = [](const char* name,int& n) {
            if (auto v=variable(name); !v.empty()) n=std::stoi(v);
        };
        if (auto v=variable("ISOLITH_MATERIALS"); !v.empty()) next.enabled=std::stoi(v)!=0;
        number("ISOLITH_MATERIAL_VIEW",next.view);
        number("ISOLITH_MATERIAL_SEED",next.seed);
        number("ISOLITH_MATERIAL_LOD",next.lod);
        number("ISOLITH_MATERIAL_COMPONENTS",next.components);
        if (auto v=variable("ISOLITH_MATERIAL_GAIN"); !v.empty()) next.gain=std::stof(v);
        if (auto v=variable("ISOLITH_MATERIAL_FIELD"); !v.empty()) next.field=fs::absolute(v).string();
        validate(next);
    } catch (const std::exception& e) {
        next = {};
        authored = false;
        unresolved = true;
        message = e.what();
        LOG_ERROR("[Materials] {} in {}", message, scene);
    }
    next.scene = settings.scene+1;
    next.source = settings.source+1;
    settings = std::move(next);
    if (settings.enabled)
        LOG_INFO("[Materials] Scene {} seed {} L{} features {} gain {} view {} field '{}'",
                 settings.scene, settings.seed, settings.lod, settings.components,
                 settings.gain, settings.view, settings.field);
}

// Capture on the scene owner. File workers never read mutable renderer state.
inline nlohmann::json capture(const std::string& scene) {
    if (unresolved)
        throw std::runtime_error("Resolve the missing or invalid virtual material before saving. " + message);
    const auto& s = wave6::settings;
    const auto path = sidecar(scene);
    validate(s);
    std::string field;
    if (!s.field.empty()) {
        auto source = fs::absolute(s.field).lexically_normal();
        auto rel = source.lexically_relative(path.parent_path());
        field = (rel.empty() ? source : rel).generic_string();
    }
    return {
        {"version",1},{"enabled",s.enabled},{"field",field},{"lod",s.lod},
        {"components",s.components},{"seed",s.seed},{"gain",s.gain},{"view",s.view}
    };
}

inline void writeSidecar(const std::string& scene, const nlohmann::json& j) {
    const auto path = sidecar(scene);
    auto temp = path;
    temp += ".saving";
    if (fs::exists(temp)) throw std::runtime_error("Pending recipe save exists");
    try {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(temp,std::ios::binary);
        out << j.dump(2) << '\n';
        out.close();
        fs::rename(temp,path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temp,ignored);
        throw;
    }
}

// Standalone recipe edits never rewrite the terrain journal or scene manifest.
inline bool save(const std::string& scene) {
    try {
        if (scene.empty()) throw std::runtime_error("Save the scene first");
        auto j = capture(scene);
        std::ifstream input(core::assetInput(scene), std::ios::binary);
        const auto document = nlohmann::json::parse(input);
        if (document.contains("virtualMaterial"))
            j["overrideSnapshot"] = document.at("voxelSnapshot").at("id");
        writeSidecar(scene, j);
        authored = true;
        message = "Recipe saved";
        return true;
    } catch (const std::exception& e) {
        message = e.what();
        LOG_WARN("[Materials] Failed to save recipe for {}. {}",scene,message);
        return false;
    }
}
}
