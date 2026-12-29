#pragma once

// ============================================================================
// The frame profiler's STORE: lanes, a ring of frames, and the RAII CPU scope.
//
// Device-free on purpose. The two GPU halves cannot live here -- one needs the
// CUDA driver and the other needs a D3D12 queue, and engine_core links neither --
// so they sit in their own targets (compute/cuda/cudaGpuProfiler.h and
// rhi/device/gpuTimestampProfiler.h) and push their results back in through
// submitEvent(). What that buys is that the ring, the interning and the depth
// bookkeeping are one implementation shared by every lane, rather than three.
//
// TIME BASE. Everything is stored as milliseconds RELATIVE TO THE FRAME ORIGIN --
// the instant beginFrame() was called. The absolute clock is steady_clock, and
// nowNs() is the only place it is read, so a lane that has to translate some other
// clock (D3D12 timestamps are QPC-calibrated) has exactly one thing to agree with.
//
// A GPU result for frame N arrives during frame N+2 or later, so submitEvent()
// names the frame it belongs to and is DROPPED if the ring has already reused that
// slot. A late result is worth less than a corrupted frame.
// ============================================================================

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace core {

    // The Y axis of the timeline. Fixed rather than dynamic because the panel draws a
    // header per lane and the instrumentation names one by symbol -- a lane that can
    // appear and disappear turns both of those into lookups for no gain.
    enum class ProfileLane : uint8_t {
        MainThread = 0,   // the frame loop
        Render,           // render submission, still on the main thread
        Worker,           // bake / boot / voxelize threads
        GpuCompute,       // CUDA, via events
        GpuGraphics,      // D3D12, via timestamp queries
        Count
    };

    inline constexpr uint32_t kProfileLaneCount = static_cast<uint32_t>(ProfileLane::Count);

    const char* profileLaneName(ProfileLane lane);

    // True for the lanes whose times come off a device clock. The panel says so, because
    // a GPU lane's zero is not the CPU frame origin -- see cudaGpuProfiler.h.
    bool profileLaneIsGpu(ProfileLane lane);

    struct ProfileEvent {
        uint32_t nameId  = 0;
        float    startMs = 0.0f;
        float    endMs   = 0.0f;
        uint8_t  lane    = 0;
        uint8_t  depth   = 0;

        float durationMs() const { return endMs - startMs; }
    };

    struct ProfileFrame {
        uint64_t index = 0;

        // False for a slot that has never been written.
        bool valid = false;

        // Wall time between beginFrame() and endFrame().
        float cpuFrameMs = 0.0f;

        std::vector<ProfileEvent> events;

        void clear() {
            index = 0;
            valid = false;
            cpuFrameMs = 0.0f;
            events.clear();
        }
    };

    // One column of the frame-time strip. Cheap enough to rebuild every UI frame for the
    // whole ring, which is what lets the strip stay live while the timeline is paused.
    struct ProfileFrameSummary {
        uint64_t index = 0;
        bool     valid = false;
        float    cpuMs = 0.0f;
        float    gpuComputeMs  = 0.0f;
        float    gpuGraphicsMs = 0.0f;
    };

    class Profiler {
    public:
        static constexpr uint32_t kRingFrames = 384;

        static Profiler& get();

        // Absolute nanoseconds on the profiler's clock. The one reader of steady_clock.
        static int64_t nowNs();

        void setEnabled(bool on);
        bool enabled() const { return m_enabled; }

        // Paused holds the ring still so a past frame can be inspected. Late GPU results
        // for frames already in the ring still land -- they name their frame.
        void setPaused(bool on);
        bool paused() const { return m_paused; }

        void beginFrame(uint64_t frameIndex);
        void endFrame();

        uint64_t currentFrame() const { return m_currentFrame; }

        // Nanoseconds at which `frameIndex` began, or 0 if the ring no longer holds it.
        int64_t frameOriginNs(uint64_t frameIndex) const;

        // ---- names -----------------------------------------------------------------
        // Call sites intern once through a function-local static, so this is not on any
        // hot path; it is a mutex and a map, deliberately.
        uint32_t intern(const char* name);
        std::string nameOf(uint32_t id) const;

        // Packed 0xAABBGGRR, which is ImU32's layout. Derived from the name so the same
        // scope keeps its colour between runs and between frames.
        uint32_t colourOf(uint32_t id) const;

        // ---- emission --------------------------------------------------------------
        void setThreadLane(ProfileLane lane);
        ProfileLane threadLane() const;

        // Depth is per (thread, lane): the render lane's scopes are emitted from the main
        // thread, so one counter per thread would nest them under the frame loop's.
        uint8_t pushDepth(ProfileLane lane);
        void    popDepth(ProfileLane lane);

        void emitCpu(ProfileLane lane, uint32_t nameId, uint8_t depth,
                     int64_t beginNs, int64_t endNs);

        // A result that belongs to a frame that has already closed. Dropped if the ring
        // has moved on. Times are milliseconds from that frame's origin.
        void submitEvent(uint64_t frameIndex, ProfileLane lane, uint32_t nameId,
                         float startMs, float endMs, uint8_t depth);

        // ---- lane status -----------------------------------------------------------
        // What a lane can and cannot say about itself, published by whoever owns it. The
        // panel draws this rather than inferring "the lane is empty" from an empty lane,
        // which is the difference between "nothing happened" and "nothing was measured".
        struct LaneStatus {
            bool active = false;

            // The lane's zero is the CPU frame origin. False means it is the frame's own
            // first device timestamp -- true of CUDA always, and of D3D12 without a
            // clock calibration.
            bool cpuAligned = false;

            std::string note;
        };

        void setLaneStatus(ProfileLane lane, const LaneStatus& status);
        LaneStatus laneStatus(ProfileLane lane) const;

        // ---- reading ---------------------------------------------------------------
        bool copyFrame(uint64_t index, ProfileFrame& out) const;

        void copySummaries(std::vector<ProfileFrameSummary>& out) const;

        // Aggregates the whole ring by (lane, depth, scope) and writes it as text. This is
        // the unattended face of the panel: a headless run cannot be looked at, and a
        // question like "where did the frame go" should not need a throwaway LOG_INFO
        // patched in every time it is asked. A .frames.csv sidecar retains individual
        // timings for percentiles. Returns false if either file could not be written.
        bool writeReport(const std::string& path) const;

        // The newest frame endFrame() has closed. 0 when nothing has been recorded.
        uint64_t newestClosedFrame() const;

        uint64_t oldestFrame() const;

        // Diagnostics for the panel's footer: events the ring refused, which is how a
        // GPU half that is resolving too late makes itself visible.
        uint32_t droppedEvents() const { return m_droppedEvents; }

        void reset();

    private:
        Profiler() = default;

        ProfileFrame*       slotFor(uint64_t frameIndex);
        const ProfileFrame* slotFor(uint64_t frameIndex) const;

        mutable std::mutex m_mutex;

        std::array<ProfileFrame, kRingFrames> m_ring;
        std::array<int64_t, kRingFrames>      m_originNs{};

        std::vector<std::string> m_names;
        std::vector<uint32_t>    m_colours;
        std::unordered_map<std::string, uint32_t> m_nameIds;

        std::array<LaneStatus, kProfileLaneCount> m_laneStatus{};

        uint64_t m_currentFrame = 0;
        uint64_t m_newestClosed = 0;
        int64_t  m_frameOrigin  = 0;

        bool m_enabled   = true;
        bool m_paused    = false;
        bool m_recording = false;

        uint32_t m_droppedEvents = 0;
    };

    // Closes on scope exit. Holds the begin timestamp and nothing else a compiler
    // cannot keep in registers.
    class ProfileScope {
    public:
        ProfileScope(ProfileLane lane, uint32_t nameId)
            : m_lane(lane), m_nameId(nameId) {
            Profiler& p = Profiler::get();
            if (!p.enabled()) return;
            m_live    = true;
            m_depth   = p.pushDepth(lane);
            m_beginNs = Profiler::nowNs();
        }

        explicit ProfileScope(uint32_t nameId)
            : ProfileScope(Profiler::get().threadLane(), nameId) {}

        ~ProfileScope() {
            if (!m_live) return;
            Profiler& p = Profiler::get();
            p.emitCpu(m_lane, m_nameId, m_depth, m_beginNs, Profiler::nowNs());
            p.popDepth(m_lane);
        }

        ProfileScope(const ProfileScope&) = delete;
        ProfileScope& operator=(const ProfileScope&) = delete;

    private:
        ProfileLane m_lane;
        uint32_t    m_nameId;
        int64_t     m_beginNs = 0;
        uint8_t     m_depth   = 0;
        bool        m_live    = false;
    };
}

#define PROFILE_CONCAT_INNER(a, b) a##b
#define PROFILE_CONCAT(a, b) PROFILE_CONCAT_INNER(a, b)

#if defined(ENGINE_PROFILING)

// The name is interned ONCE per call site through a function-local static, so the
// per-hit cost is two clock reads and a push_back under a mutex.
#define PROFILE_CPU_LANE(laneExpr, nameLiteral)                                        \
    static const uint32_t PROFILE_CONCAT(kProfName_, __LINE__) =                       \
        ::core::Profiler::get().intern(nameLiteral);                                   \
    ::core::ProfileScope PROFILE_CONCAT(profScope_, __LINE__)(                         \
        (laneExpr), PROFILE_CONCAT(kProfName_, __LINE__))

// Lands on whatever lane this thread was registered as.
#define PROFILE_CPU(nameLiteral)                                                       \
    static const uint32_t PROFILE_CONCAT(kProfName_, __LINE__) =                       \
        ::core::Profiler::get().intern(nameLiteral);                                   \
    ::core::ProfileScope PROFILE_CONCAT(profScope_, __LINE__)(                         \
        PROFILE_CONCAT(kProfName_, __LINE__))

#else

#define PROFILE_CPU_LANE(laneExpr, nameLiteral) ((void)0)
#define PROFILE_CPU(nameLiteral)                ((void)0)

#endif
