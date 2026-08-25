#pragma once

#include "compute/svo/geometryTrace.h"

#include <cstdint>
#include <string>

namespace editor {
    // Playback half of the record/replay harness, for a person rather than for a test.
    // tests/suites/test_cache_replay.cpp reconstructs a recorded frame device-free; this
    // walks the same file with a GPU attached and steers ONE thing, the camera. What it
    // reproduces is the route, so the live cache can be watched answering the same
    // vantages the recorded one answered.
    //
    // A version-1 trace carries no pose. hasCameraPose() is false for one, and tick()
    // refuses rather than parking the camera at the origin.
    class TraceReplay {
    public:
        bool load(const std::string& path);
        void close();

        bool isLoaded() const { return !m_trace.frames.empty(); }

        const std::string& path() const { return m_path; }
        const std::string& error() const { return m_error; }

        bool hasCameraPose() const { return m_hasCameraPose; }

        uint64_t frameCount() const { return static_cast<uint64_t>(m_trace.frames.size()); }
        uint64_t currentFrame() const { return m_cursor; }

        void seek(uint64_t frame);
        void step(int64_t delta);

        bool isPlaying() const { return m_playing; }
        void setPlaying(bool playing);

        float speed() const { return m_speed; }
        void setSpeed(float tracePerEditorFrame);

        // Called once per editor frame. Advances the cursor when playing and writes the
        // pose the recorded frame was drawn from. False means there is nothing to steer
        // by -- no trace, or a trace that predates the pose.
        bool tick(compute::svo::TraceCameraPose& outPose);

        const compute::svo::GeometryTraceFrame* current() const;

    private:
        compute::svo::GeometryTrace m_trace;

        std::string m_path;
        std::string m_error;

        bool m_hasCameraPose = false;

        uint64_t m_cursor = 0;

        // Fractional so a speed below 1 holds a frame for several editor frames instead of
        // rounding to a standstill.
        float m_carry = 0.0f;

        bool  m_playing = false;
        float m_speed   = 1.0f;
    };
}
