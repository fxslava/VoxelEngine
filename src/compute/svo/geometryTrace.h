#pragma once

#include "compute/svo/cascadeBudgetCoordinator.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace compute::svo {

    struct TraceNeeded {
        PageKey key    = kInvalidPageKey;
        float   distSq = 0.0f;
        uint8_t guaranteed = 0;
    };

    struct TraceEviction {
        PageKey  key  = kInvalidPageKey;
        uint32_t slot = 0;
    };

    // One chunk that reached Phase 4, with what the estimate measured and whether the
    // publish stuck. `published == 0` with `vertices != 0` is a withheld refusal, which is
    // the only way a batched chunk can leave the frame owing geometry.
    struct TraceBatched {
        PageKey  addKey    = kInvalidPageKey;
        PageKey  evictKey  = kInvalidPageKey;
        uint32_t vertices  = 0;
        uint8_t  published = 0;
    };

    // The cache record as the draw walk saw it. `resolvedMask` is `storedMask` filtered
    // through the pool, so the two differing is a run that outlived its block.
    struct TraceRecord {
        uint32_t macroIdx = 0;
        uint32_t cx = 0, cy = 0, cz = 0;
        uint16_t storedMask   = 0;
        uint16_t resolvedMask = 0;
        uint16_t fallbackMask = 0;
        uint8_t  state        = 0;
    };

    struct TraceDrawHole {
        uint32_t macroIdx   = 0;
        uint32_t cx = 0, cy = 0, cz = 0;
        uint32_t desired    = SVO_MAX_LODS;
        uint32_t finestMesh = SVO_MAX_LODS;

        uint16_t storedMask     = 0;
        uint16_t resolvedMask   = 0;
        uint16_t coarseMask     = 0;
        uint16_t groupValidMask = 0;
        uint16_t needsFinerMask = 0;
        uint16_t anchorRunMask  = 0;
    };

    // The pose that produced a traced frame, in the units the editor camera keeps it in.
    // Voxel-space `camVox*` alone cannot drive a replay: it carries no orientation, so a
    // camera restored from it looks wherever it happened to be looking.
    struct TraceCameraPose {
        float eyeX = 0.0f, eyeY = 0.0f, eyeZ = 0.0f;

        float yaw = 0.0f, pitch = 0.0f;

        float pivotDistance = 0.0f;

        float fovY = 0.0f, nearPlane = 0.0f, farPlane = 0.0f;
    };

    struct GeometryTraceFrame {
        uint64_t frame = 0;

        float camVoxX = 0.0f, camVoxY = 0.0f, camVoxZ = 0.0f;

        // False for a version-1 trace, which recorded no pose. A reader must check it
        // before steering anything by `camera`.
        bool            hasCamera = false;
        TraceCameraPose camera;

        float lodMinDist[SVO_MAX_LODS] = {};
        float lodMaxDist[SVO_MAX_LODS] = {};

        uint32_t coarseMask = 0;

        // The true counts, which the capped vectors below may not reach.
        uint32_t drawHoleUnits = 0;
        uint32_t vistaHoleUnits = 0;

        std::vector<TraceNeeded>   needed;
        std::vector<TraceNeeded>   additions;
        std::vector<TraceEviction> evictions;
        std::vector<TraceBatched>  batched;

        // Written only on frames that reported a hole: the record table is the bulk of the
        // file and it is only the holed frames a replay has to reconstruct.
        std::vector<TraceRecord>   records;
        std::vector<TraceDrawHole> holes;
    };

    struct GeometryTrace {
        uint32_t gridX = 0, gridY = 0, gridZ = 0;
        std::vector<GeometryTraceFrame> frames;
    };

    // The vectors above are written to disk with their in-memory layout, so a change to
    // any of these sizes silently invalidates every trace already recorded. Pin them.
    static_assert(sizeof(TraceCameraPose) == 36, "trace layout changed; bump kVersion");
    static_assert(sizeof(TraceNeeded)   == 16, "trace layout changed; bump kVersion");
    static_assert(sizeof(TraceEviction) == 16, "trace layout changed; bump kVersion");
    static_assert(sizeof(TraceBatched)  == 24, "trace layout changed; bump kVersion");
    static_assert(sizeof(TraceRecord)   == 24, "trace layout changed; bump kVersion");
    static_assert(sizeof(TraceDrawHole) == 36, "trace layout changed; bump kVersion");

    class GeometryTraceWriter {
    public:
        ~GeometryTraceWriter();

        bool open(const std::string& path, uint32_t gridX, uint32_t gridY, uint32_t gridZ);
        void writeFrame(const GeometryTraceFrame& frame);
        void close();

        bool isOpen() const { return m_file != nullptr; }
        uint64_t framesWritten() const { return m_frames; }
        const std::string& path() const { return m_path; }

    private:
        std::FILE*  m_file   = nullptr;
        std::string m_path;
        uint64_t    m_frames = 0;
    };

    bool readGeometryTrace(const std::string& path, GeometryTrace& out);

}
