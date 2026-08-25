#include "editor/traceReplay.h"

#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace editor {
    namespace {
        constexpr float kMinSpeed = 0.05f;
        constexpr float kMaxSpeed = 16.0f;
    }

    bool TraceReplay::load(const std::string& path) {
        close();

        if (!compute::svo::readGeometryTrace(path, m_trace)) {
            m_trace = compute::svo::GeometryTrace{};
            m_error = "Could not read a geometry trace from '" + path + "'.";
            LOG_WARN("[TraceReplay] {}", m_error);
            return false;
        }

        m_path = path;

        // The frames of one trace all come from one recorder, so the first frame settles
        // this for the file.
        m_hasCameraPose = m_trace.frames.front().hasCamera;

        if (!m_hasCameraPose) {
            m_error = "This trace predates the recorded camera pose (version 1), so it can "
                      "be inspected but not flown. Record a new one.";
            LOG_WARN("[TraceReplay] {}", m_error);
        }

        LOG_INFO("[TraceReplay] Loaded '{}' -- {} frame(s), grid {}x{}x{}, pose {}.",
                 path, m_trace.frames.size(), m_trace.gridX, m_trace.gridY, m_trace.gridZ,
                 m_hasCameraPose ? "recorded" : "absent");
        return true;
    }

    void TraceReplay::close() {
        m_trace = compute::svo::GeometryTrace{};
        m_path.clear();
        m_error.clear();
        m_hasCameraPose = false;
        m_cursor  = 0;
        m_carry   = 0.0f;
        m_playing = false;
    }

    void TraceReplay::seek(uint64_t frame) {
        if (!isLoaded()) return;

        m_cursor = std::min(frame, frameCount() - 1);
        m_carry  = 0.0f;
    }

    void TraceReplay::step(int64_t delta) {
        if (!isLoaded()) return;

        const int64_t last = static_cast<int64_t>(frameCount()) - 1;
        const int64_t next = std::clamp(static_cast<int64_t>(m_cursor) + delta, int64_t{0}, last);

        m_cursor = static_cast<uint64_t>(next);
        m_carry  = 0.0f;
    }

    void TraceReplay::setPlaying(bool playing) {
        if (!isLoaded()) {
            m_playing = false;
            return;
        }

        // Pressing play on a finished replay restarts it rather than doing nothing, which
        // is what a single toggle button has to mean at the last frame.
        if (playing && !m_playing && m_cursor + 1 >= frameCount()) {
            m_cursor = 0;
            m_carry  = 0.0f;
        }

        m_playing = playing;
    }

    void TraceReplay::setSpeed(float tracePerEditorFrame) {
        m_speed = std::clamp(tracePerEditorFrame, kMinSpeed, kMaxSpeed);
    }

    const compute::svo::GeometryTraceFrame* TraceReplay::current() const {
        if (!isLoaded()) return nullptr;
        return &m_trace.frames[static_cast<size_t>(std::min(m_cursor, frameCount() - 1))];
    }

    bool TraceReplay::tick(compute::svo::TraceCameraPose& outPose) {
        if (!isLoaded() || !m_hasCameraPose) return false;

        const uint64_t last = frameCount() - 1;

        if (m_playing) {
            m_carry += m_speed;

            const float whole = std::floor(m_carry);
            if (whole >= 1.0f) {
                m_carry -= whole;
                m_cursor += static_cast<uint64_t>(whole);
            }

            // The end pauses rather than wrapping: a replay that silently restarted would
            // be read as the route repeating itself in the recording.
            if (m_cursor >= last) {
                m_cursor  = last;
                m_carry   = 0.0f;
                m_playing = false;
            }
        }

        outPose = m_trace.frames[static_cast<size_t>(m_cursor)].camera;
        return true;
    }
}
