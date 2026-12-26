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

inline fs::path sidecar(const std::string& scene) {
    return fs::absolute(scene).replace_extension(".w6.json");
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

// Invoked only after a successful scene switch, including a reopen of the same path.
inline void load(const std::string& scene) {
    using namespace wave6;
    Settings next;
    message.clear();
    authored = false;
    try {
        if (!scene.empty() && fs::exists(sidecar(scene))) {
            const auto path = sidecar(scene);
            if (fs::file_size(path)>65536) throw std::runtime_error("Oversized material recipe");
            std::ifstream input(path);
            const auto j = nlohmann::json::parse(input);
            if (j.value("version",1)!=1) throw std::runtime_error("Unknown material recipe");
            next.enabled = j.value("enabled",true);
            next.lod = j.value("lod",next.lod);
            next.components = j.value("components",next.components);
            next.seed = j.value("seed",next.seed);
            next.gain = j.value("gain",next.gain);
            next.view = j.value("view",next.view);
            auto field = j.value("field",std::string{});
            if (!field.empty()) next.field = (path.parent_path()/field).lexically_normal().string();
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
        if (next.lod<5 || next.lod>7 || (next.components!=32 && next.components!=256) ||
            next.view<0 || next.view>15 || !(next.gain>=0 && next.gain<=3))
            throw std::runtime_error("Invalid material settings");
        validateField(next.field);
    } catch (const std::exception& e) {
        next = {};
        authored = false;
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

// Saving a recipe never marks geometry dirty or rewrites the terrain journal.
inline bool save(const std::string& scene) {
    const auto& s = wave6::settings;
    try {
        if (scene.empty()) throw std::runtime_error("Save the scene first");
        const auto path = sidecar(scene);
        validateField(s.field);
        std::string field;
        if (!s.field.empty()) {
            auto rel = fs::path(s.field).lexically_relative(path.parent_path());
            field = rel.empty() ? s.field : rel.generic_string();
        }
        const nlohmann::json j = {
            {"version",1},{"enabled",s.enabled},{"field",field},{"lod",s.lod},
            {"components",s.components},{"seed",s.seed},{"gain",s.gain},{"view",s.view}
        };
        auto temp = path;
        temp += ".saving";
        if (fs::exists(temp)) throw std::runtime_error("Pending recipe save exists");
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(temp,std::ios::binary);
        out << j.dump(2) << '\n';
        out.close();
        fs::rename(temp,path);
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
