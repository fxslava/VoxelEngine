#include "core/engineConfig.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <string>

using json = nlohmann::json;

namespace core {
    namespace {
        uint32_t readUint(const json& node, const char* key, uint32_t fallback) {
            const auto it = node.find(key);
            return (it != node.end() && it->is_number_unsigned()) ? it->get<uint32_t>() : fallback;
        }

        bool readBool(const json& node, const char* key, bool fallback) {
            const auto it = node.find(key);
            return (it != node.end() && it->is_boolean()) ? it->get<bool>() : fallback;
        }
    }

    void EngineConfig::clamp() {
        voxelMemory.meshPoolMB   = std::clamp(voxelMemory.meshPoolMB,   kVoxelPoolMinMB, kVoxelPoolMaxMB);
        voxelMemory.cubesPoolMB  = std::clamp(voxelMemory.cubesPoolMB,  kVoxelPoolMinMB, kVoxelPoolMaxMB);
        voxelMemory.smoothPoolMB = std::clamp(voxelMemory.smoothPoolMB, kVoxelPoolMinMB, kVoxelPoolMaxMB);

        voxelMemory.smoothPoolMB = std::max(voxelMemory.smoothPoolMB,
                                            smoothPoolFloorFor(voxelMemory.meshPoolMB));

        voxelMemory.densityArenaSlots =
            std::clamp(voxelMemory.densityArenaSlots, kDensityArenaMinSlots, kDensityArenaMaxSlots);

        voxelMemory.maxInFlightBakes =
            std::clamp(voxelMemory.maxInFlightBakes, kBakeInFlightMin, kBakeInFlightMax);

        voxelMemory.coarsePages[0] = 0;
        for (uint32_t lod = 1; lod < VoxelMemoryBudget::kCascades; ++lod) {
            voxelMemory.coarsePages[lod] = std::min(voxelMemory.coarsePages[lod], kCoarsePagesMax);
        }
    }

    bool EngineConfig::load(const std::string& path) {
        std::ifstream file(path);
        if (!file.is_open()) return false;

        json root;
        try {
            file >> root;
        } catch (const json::parse_error&) {
            return false;
        }
        if (!root.is_object()) return false;

        const auto cache = root.find("voxelMemory");
        if (cache != root.end() && cache->is_object()) {
            voxelMemory.meshPoolMB   = readUint(*cache, "meshPoolMB",   voxelMemory.meshPoolMB);
            voxelMemory.cubesPoolMB  = readUint(*cache, "cubesPoolMB",  voxelMemory.cubesPoolMB);
            voxelMemory.smoothPoolMB = readUint(*cache, "smoothPoolMB", voxelMemory.smoothPoolMB);
            voxelMemory.densityArenaSlots =
                readUint(*cache, "densityArenaSlots", voxelMemory.densityArenaSlots);
            voxelMemory.maxInFlightBakes =
                readUint(*cache, "maxInFlightBakes", voxelMemory.maxInFlightBakes);
            voxelMemory.densityPagingEnabled =
                readBool(*cache, "densityPagingEnabled", voxelMemory.densityPagingEnabled);

            voxelMemory.coarsePages[1] =
                readUint(*cache, "coarsePagesLod1", voxelMemory.coarsePages[1]);
            voxelMemory.coarsePages[2] =
                readUint(*cache, "coarsePagesLod2", voxelMemory.coarsePages[2]);

            for (uint32_t lod = 1; lod < VoxelMemoryBudget::kCascades; ++lod) {
                const std::string key = "coarsePagesLod" + std::to_string(lod);
                voxelMemory.coarsePages[lod] =
                    readUint(*cache, key.c_str(), voxelMemory.coarsePages[lod]);
            }
        }

        const auto storage = root.find("voxelStorage");
        if (storage != root.end() && storage->is_object()) {
            voxelStorage.enableCompression =
                readBool(*storage, "enableCompression", voxelStorage.enableCompression);
        }

        clamp();
        return true;
    }

    bool EngineConfig::save(const std::string& path) const {
        EngineConfig clamped = *this;
        clamped.clamp();

        json root;
        root["voxelMemory"] = {
            { "meshPoolMB",   clamped.voxelMemory.meshPoolMB   },
            { "cubesPoolMB",  clamped.voxelMemory.cubesPoolMB  },
            { "smoothPoolMB", clamped.voxelMemory.smoothPoolMB },
            { "densityArenaSlots",    clamped.voxelMemory.densityArenaSlots    },
            { "maxInFlightBakes",     clamped.voxelMemory.maxInFlightBakes     },
            { "densityPagingEnabled", clamped.voxelMemory.densityPagingEnabled },
        };

        for (uint32_t lod = 1; lod < VoxelMemoryBudget::kCascades; ++lod) {
            root["voxelMemory"]["coarsePagesLod" + std::to_string(lod)] =
                clamped.voxelMemory.coarsePages[lod];
        }

        root["voxelStorage"] = {
            { "enableCompression", clamped.voxelStorage.enableCompression },
        };

        std::ofstream file(path);
        if (!file.is_open()) return false;

        file << std::setw(4) << root << std::endl;
        return file.good();
    }

}
