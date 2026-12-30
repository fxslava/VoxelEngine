#pragma once
#include "compute/svo/svoWorldConfig.h"
#include "core/fields.h"
#include "dxcompute/terrainSampler.h"
#include <optional>

namespace geometry {
    struct TerrainExportOptions {
        std::optional<core::fields::WorldBounds> bounds; // nullopt covers the full world
        uint32_t lod = 0;
        double scale = 1;
        bool closed = false, local = false, weld = true; // Closed solids always weld.
        enum class Axis { YUp, ZUp, FlipZ };
        Axis axis = Axis::YUp;
        // Worker callback. False aborts and leaves the destination unchanged.
        std::function<bool(uint64_t done, uint64_t total, uint64_t bytes)> progress;
    };

    struct TerrainEstimate {
        uint64_t chunks = 0, cells = 0, estimatedBytes = 0;
    };

    struct TerrainExportResult {
        bool ok = false, cancelled = false;
        std::string error;
        uint64_t vertices = 0, triangles = 0, bytes = 0, chunks = 0;
    };

    // The byte estimate assumes a single terrain sheet. Invalid bounds return zeros.
    TerrainEstimate estimateTerrain(const compute::svo::SvoWorldConfig&, const TerrainExportOptions&);

    // Caller owns the captured scene and provider throughout. Pass captureSampler with
    // terrain and procedural enabled. Run off the render thread on a stable revision.
    TerrainExportResult exportTerrainObj(const std::filesystem::path&, const compute::svo::SvoWorldConfig&,
                                         const dxcompute::TerrainSampler&, const TerrainExportOptions&);
}
