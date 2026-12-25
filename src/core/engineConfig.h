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
        // ⚠️ UNITS per axis in each cascade's window; rounded down to a multiple of 4 and
        // RAISED to 16 if it is set lower -- see cascadeWindowMinDim(). Two values have
        // been too small here and both read as a world with no far field:
        //
        //   8  under-covered the vista's BOX by two units on every axis, which put 95% of
        //      coarse residency requests outside the window;
        //   12 covered the box exactly and left no room for the MESHER'S HALO, the unit
        //      either side that the boundary sample needs -- so the outermost ring of
        //      every cascade fell outside on one face at every camera residue.
        //
        // VRAM is the sum over cascades of dim^3 * 32 KiB, with each cascade capped at its
        // own world extent -- so 16 over eleven cascades of a 128-chunk world is ~540 MiB
        // against 12's ~244, not the 1408 MiB a uniform cube would cost.
        uint32_t pageCubeDim = 16;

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
