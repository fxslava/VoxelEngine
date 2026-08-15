#include "core/engineConfig.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>

using json = nlohmann::json;

namespace core {

    namespace {
        // Same discipline as sceneSerializer's readers: one missing or
        // mistyped field defaults on its own rather than taking the whole file
        // down with it. This file is small enough to hand-edit, which means it
        // WILL be hand-edited.
        uint32_t readUint(const json& node, const char* key, uint32_t fallback) {
            const auto it = node.find(key);
            return (it != node.end() && it->is_number_unsigned()) ? it->get<uint32_t>() : fallback;
        }
    }

    void EngineConfig::clamp() {
        voxelMemory.meshPoolMB   = std::clamp(voxelMemory.meshPoolMB,   kVoxelPoolMinMB, kVoxelPoolMaxMB);
        voxelMemory.cubesPoolMB  = std::clamp(voxelMemory.cubesPoolMB,  kVoxelPoolMinMB, kVoxelPoolMaxMB);
        voxelMemory.smoothPoolMB = std::clamp(voxelMemory.smoothPoolMB, kVoxelPoolMinMB, kVoxelPoolMaxMB);
    }

    bool EngineConfig::load(const std::string& path) {
        std::ifstream file(path);
        if (!file.is_open()) return false;

        json root;
        try {
            file >> root;
        } catch (const json::parse_error&) {
            // Left at whatever the caller had. See the header: a broken file is
            // the same case as no file, and the next save fixes it.
            return false;
        }
        if (!root.is_object()) return false;

        const auto cache = root.find("voxelMemory");
        if (cache != root.end() && cache->is_object()) {
            voxelMemory.meshPoolMB   = readUint(*cache, "meshPoolMB",   voxelMemory.meshPoolMB);
            voxelMemory.cubesPoolMB  = readUint(*cache, "cubesPoolMB",  voxelMemory.cubesPoolMB);
            voxelMemory.smoothPoolMB = readUint(*cache, "smoothPoolMB", voxelMemory.smoothPoolMB);
        }

        clamp();
        return true;
    }

    bool EngineConfig::save(const std::string& path) const {
        // Clamped through a copy rather than in place: save() is const because
        // writing a file is not a change to the settings, and a caller holding
        // an out-of-range value wants to see the clamp happen on load like
        // everybody else.
        EngineConfig clamped = *this;
        clamped.clamp();

        json root;
        root["voxelMemory"] = {
            { "meshPoolMB",   clamped.voxelMemory.meshPoolMB   },
            { "cubesPoolMB",  clamped.voxelMemory.cubesPoolMB  },
            { "smoothPoolMB", clamped.voxelMemory.smoothPoolMB },
        };

        std::ofstream file(path);
        if (!file.is_open()) return false;

        file << std::setw(4) << root << std::endl;
        return file.good();
    }

} // namespace core
