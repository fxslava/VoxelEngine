#pragma once

#include <cstdint>
#include <string>

namespace core {
    struct VoxelMemoryBudget {
        uint32_t meshPoolMB = 384;

        uint32_t cubesPoolMB = 32;

        uint32_t smoothPoolMB = 256;

        uint32_t densityArenaSlots = 2048;

        uint32_t maxInFlightBakes = 16;

        bool densityPagingEnabled = true;

        static constexpr uint32_t kCascades = 11;

        uint32_t coarsePages[kCascades] = {
            0,
            2048,
            1024,
            512,
            256,
            128,
            64,
            32,
            16,
            8,
            8,
        };

        bool operator==(const VoxelMemoryBudget& other) const {
            for (uint32_t lod = 0; lod < kCascades; ++lod) {
                if (coarsePages[lod] != other.coarsePages[lod]) return false;
            }
            return meshPoolMB   == other.meshPoolMB
                && cubesPoolMB  == other.cubesPoolMB
                && smoothPoolMB == other.smoothPoolMB
                && densityArenaSlots == other.densityArenaSlots
                && maxInFlightBakes == other.maxInFlightBakes
                && densityPagingEnabled == other.densityPagingEnabled;
        }
        bool operator!=(const VoxelMemoryBudget& other) const { return !(*this == other); }

        bool anyCoarseCascade() const {
            for (uint32_t lod = 1; lod < kCascades; ++lod) {
                if (coarsePages[lod] > 0) return true;
            }
            return false;
        }
    };

    inline constexpr uint32_t kVoxelPoolMinMB = 8;
    inline constexpr uint32_t kVoxelPoolMaxMB = 16384;

    inline constexpr uint32_t kSmoothPoolCacheDivisor = 4;

    inline constexpr uint32_t smoothPoolFloorFor(uint32_t meshPoolMB) {
        const uint32_t floorMB = meshPoolMB / kSmoothPoolCacheDivisor;
        return (floorMB < kVoxelPoolMinMB) ? kVoxelPoolMinMB
             : (floorMB > kVoxelPoolMaxMB) ? kVoxelPoolMaxMB
             : floorMB;
    }

    inline constexpr uint32_t kDensityArenaMinSlots = 16;

    inline constexpr uint32_t kDensityArenaMaxSlots = 32768;

    inline constexpr uint32_t kBakeInFlightMin = 1;

    inline constexpr uint32_t kBakeInFlightMax = 64;

    inline constexpr uint32_t kCoarsePagesMax = 32768;

    struct VoxelStorageSettings {
        bool enableCompression = true;

        bool operator==(const VoxelStorageSettings& other) const {
            return enableCompression == other.enableCompression;
        }
        bool operator!=(const VoxelStorageSettings& other) const { return !(*this == other); }
    };

    struct EngineConfig {
        VoxelMemoryBudget voxelMemory;

        VoxelStorageSettings voxelStorage;

        static const char* defaultPath() { return "engineConfig.json"; }

        bool load(const std::string& path);

        bool save(const std::string& path) const;

        void clamp();
    };

}
