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

        uint32_t coarseCascades = kCascades;

        bool operator==(const VoxelMemoryBudget& other) const {
            return coarseCascades == other.coarseCascades
                && meshPoolMB   == other.meshPoolMB
                && cubesPoolMB  == other.cubesPoolMB
                && smoothPoolMB == other.smoothPoolMB
                && densityArenaSlots == other.densityArenaSlots
                && maxInFlightBakes == other.maxInFlightBakes
                && densityPagingEnabled == other.densityPagingEnabled;
        }
        bool operator!=(const VoxelMemoryBudget& other) const { return !(*this == other); }

        bool anyCoarseCascade() const { return coarseCascades > 1; }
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


    // HOW BIG THE TOROIDAL WINDOW IS -- not whether there is one.
    //
    // The spatial clipmap is the engine's only streaming path. There was a
    // `spatialStreaming` switch here while the two paths ran side by side; it is gone, and
    // with it the second path. What is left is sizing, which is a measurement question and
    // still an open one -- see docs/architecture/10-open-questions.md Q5.
    struct VoxelStreamingSettings {
        // Chunks per axis in each cascade's window; rounded down to a multiple of 4. VRAM
        // is cascades * dim^3 * 32 KiB, so 8 over eleven cascades is 176 MiB.
        uint32_t pageCubeDim = 8;

        uint32_t bitstreamCacheMB = 128;

        uint32_t ioThreads = 2;

        bool operator==(const VoxelStreamingSettings& other) const {
            return pageCubeDim      == other.pageCubeDim
                && bitstreamCacheMB == other.bitstreamCacheMB
                && ioThreads        == other.ioThreads;
        }
        bool operator!=(const VoxelStreamingSettings& other) const { return !(*this == other); }
    };

    inline constexpr uint32_t kStreamCubeMinDim = 4;
    inline constexpr uint32_t kStreamCubeMaxDim = 32;

    struct VoxelStorageSettings {
        bool enableCompression = true;

        bool operator==(const VoxelStorageSettings& other) const {
            return enableCompression == other.enableCompression;
        }
        bool operator!=(const VoxelStorageSettings& other) const { return !(*this == other); }
    };

    // The Record-on-startup arming the viewport's trace controls own. It has to survive
    // the restart it arms, which is the only reason a UI toggle lives in the engine config
    // at all: a trace that begins on frame 1 cannot be begun by a button.
    struct EditorTraceSettings {
        bool recordOnStartup = false;

        std::string directory = "logs/traces";

        bool operator==(const EditorTraceSettings& other) const {
            return recordOnStartup == other.recordOnStartup && directory == other.directory;
        }
        bool operator!=(const EditorTraceSettings& other) const { return !(*this == other); }
    };

    struct EngineConfig {
        VoxelMemoryBudget voxelMemory;

        VoxelStorageSettings voxelStorage;

        VoxelStreamingSettings voxelStreaming;

        EditorTraceSettings editorTrace;

        static const char* defaultPath() { return "engineConfig.json"; }

        bool load(const std::string& path);

        bool save(const std::string& path) const;

        void clamp();
    };

}
