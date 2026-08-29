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

        voxelMemory.coarseCascades =
            std::min(voxelMemory.coarseCascades, VoxelMemoryBudget::kCascades);

        voxelStreaming.pageCubeDim =
            std::clamp(voxelStreaming.pageCubeDim, kStreamCubeMinDim, kStreamCubeMaxDim);
        voxelStreaming.pageCubeDim -= (voxelStreaming.pageCubeDim % 4u);

        voxelStreaming.bitstreamCacheMB =
            std::clamp(voxelStreaming.bitstreamCacheMB, kVoxelPoolMinMB, kVoxelPoolMaxMB);

        voxelStreaming.ioThreads = std::clamp(voxelStreaming.ioThreads, 1u, 8u);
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

            voxelMemory.coarseCascades =
                readUint(*cache, "coarseCascades", voxelMemory.coarseCascades);
        }

        const auto storage = root.find("voxelStorage");
        if (storage != root.end() && storage->is_object()) {
            voxelStorage.enableCompression =
                readBool(*storage, "enableCompression", voxelStorage.enableCompression);
        }

        const auto streaming = root.find("voxelStreaming");
        if (streaming != root.end() && streaming->is_object()) {
            voxelStreaming.pageCubeDim =
                readUint(*streaming, "pageCubeDim", voxelStreaming.pageCubeDim);
            voxelStreaming.bitstreamCacheMB =
                readUint(*streaming, "bitstreamCacheMB", voxelStreaming.bitstreamCacheMB);
            voxelStreaming.ioThreads =
                readUint(*streaming, "ioThreads", voxelStreaming.ioThreads);
        }

        const auto trace = root.find("editorTrace");
        if (trace != root.end() && trace->is_object()) {
            editorTrace.recordOnStartup =
                readBool(*trace, "recordOnStartup", editorTrace.recordOnStartup);

            const auto directory = trace->find("directory");
            if (directory != trace->end() && directory->is_string()) {
                std::string value = directory->get<std::string>();
                if (!value.empty()) editorTrace.directory = std::move(value);
            }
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

        root["voxelMemory"]["coarseCascades"] = clamped.voxelMemory.coarseCascades;

        root["voxelStorage"] = {
            { "enableCompression", clamped.voxelStorage.enableCompression },
        };

        root["voxelStreaming"] = {
            { "pageCubeDim",      clamped.voxelStreaming.pageCubeDim      },
            { "bitstreamCacheMB", clamped.voxelStreaming.bitstreamCacheMB },
            { "ioThreads",        clamped.voxelStreaming.ioThreads        },
        };

        root["editorTrace"] = {
            { "recordOnStartup", clamped.editorTrace.recordOnStartup },
            { "directory",       clamped.editorTrace.directory       },
        };

        std::ofstream file(path);
        if (!file.is_open()) return false;

        file << std::setw(4) << root << std::endl;
        return file.good();
    }

}
