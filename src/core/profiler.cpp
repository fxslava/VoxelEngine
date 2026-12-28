#include "core/profiler.h"
#include "core/vgTrace.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <tuple>

namespace core {

    namespace {
        // Optional longer in-memory replay. Preserve retired slots without
        // synchronizing the queues or writing files in the measured loop.
        struct RetiredFrame { ProfileFrame frame; int64_t origin; };
        std::vector<RetiredFrame> retired;
        const bool retainReplay = std::getenv("ISOLITH_LONG_PROFILE") != nullptr;

        // Per (thread, lane) nesting. A thread emits into more than one lane -- render
        // submission is main-thread work on the Render lane -- so one counter per thread
        // would nest the render scopes under whatever frame-loop scope happened to be open.
        thread_local uint8_t     t_depth[kProfileLaneCount] = {};
        thread_local ProfileLane t_lane = ProfileLane::Worker;

        // Golden-ratio hue walk over the name's hash: adjacent scopes get well separated
        // hues, and a scope keeps its colour between runs because the hash is the input.
        uint32_t colourFromHash(uint32_t hash) {
            const float hue = std::fmod(static_cast<float>(hash % 997u) * 0.618033988f, 1.0f);
            const float sat = 0.55f;
            const float val = 0.92f;

            const float h = hue * 6.0f;
            const int   i = static_cast<int>(h) % 6;
            const float f = h - std::floor(h);
            const float p = val * (1.0f - sat);
            const float q = val * (1.0f - sat * f);
            const float t = val * (1.0f - sat * (1.0f - f));

            float r = 0.0f, g = 0.0f, b = 0.0f;
            switch (i) {
            case 0: r = val; g = t;   b = p;   break;
            case 1: r = q;   g = val; b = p;   break;
            case 2: r = p;   g = val; b = t;   break;
            case 3: r = p;   g = q;   b = val; break;
            case 4: r = t;   g = p;   b = val; break;
            default: r = val; g = p;  b = q;   break;
            }

            const uint32_t ri = static_cast<uint32_t>(r * 255.0f);
            const uint32_t gi = static_cast<uint32_t>(g * 255.0f);
            const uint32_t bi = static_cast<uint32_t>(b * 255.0f);

            // ImU32 layout: 0xAABBGGRR.
            return 0xFF000000u | (bi << 16) | (gi << 8) | ri;
        }

        uint32_t fnv1a(const char* text) {
            uint32_t hash = 2166136261u;
            for (const char* c = text; *c; ++c) {
                hash ^= static_cast<uint32_t>(static_cast<unsigned char>(*c));
                hash *= 16777619u;
            }
            return hash;
        }
    }

    const char* profileLaneName(ProfileLane lane) {
        switch (lane) {
        case ProfileLane::MainThread:  return "Main Thread";
        case ProfileLane::Render:      return "Render";
        case ProfileLane::Worker:      return "Worker Threads";
        case ProfileLane::GpuCompute:  return "GPU Compute (CUDA)";
        case ProfileLane::GpuGraphics: return "GPU Graphics (D3D12)";
        default: return "?";
        }
    }

    bool profileLaneIsGpu(ProfileLane lane) {
        return lane == ProfileLane::GpuCompute || lane == ProfileLane::GpuGraphics;
    }

    Profiler& Profiler::get() {
        static Profiler instance;
        return instance;
    }

    int64_t Profiler::nowNs() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void Profiler::setEnabled(bool on) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_enabled == on) return;
        m_enabled = on;
        if (!on) m_recording = false;
    }

    void Profiler::setPaused(bool on) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_paused = on;
        if (on) m_recording = false;
    }

    void Profiler::beginFrame(uint64_t frameIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);

        if (!m_enabled || m_paused) {
            m_recording = false;
            return;
        }

        m_currentFrame = frameIndex;
        vgtrace::frame = frameIndex;
        m_frameOrigin  = nowNs();
        m_recording    = true;

        const uint32_t slot = static_cast<uint32_t>(frameIndex % kRingFrames);
        if (retainReplay && m_ring[slot].valid && m_ring[slot].index != frameIndex && retired.size()<512)
            retired.push_back({std::move(m_ring[slot]),m_originNs[slot]});
        m_ring[slot].clear();
        m_ring[slot].index = frameIndex;
        m_ring[slot].valid = true;
        m_ring[slot].events.reserve(128);
        m_originNs[slot] = m_frameOrigin;
    }

    void Profiler::endFrame() {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_recording) return;

        const uint32_t slot = static_cast<uint32_t>(m_currentFrame % kRingFrames);
        if (m_ring[slot].index != m_currentFrame) return;

        m_ring[slot].cpuFrameMs =
            static_cast<float>(static_cast<double>(nowNs() - m_frameOrigin) * 1e-6);

        m_newestClosed = m_currentFrame;
        if (vgtrace::stream())
            vgtrace::span(m_currentFrame,"Main","Frame",m_frameOrigin/1000,nowNs()/1000);
    }

    int64_t Profiler::frameOriginNs(uint64_t frameIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        const uint32_t slot = static_cast<uint32_t>(frameIndex % kRingFrames);
        if (!m_ring[slot].valid || m_ring[slot].index != frameIndex) return 0;
        return m_originNs[slot];
    }

    uint32_t Profiler::intern(const char* name) {
        if (!name) name = "?";

        std::lock_guard<std::mutex> lock(m_mutex);

        auto it = m_nameIds.find(name);
        if (it != m_nameIds.end()) return it->second;

        const uint32_t id = static_cast<uint32_t>(m_names.size());
        m_names.emplace_back(name);
        m_colours.push_back(colourFromHash(fnv1a(name)));
        m_nameIds.emplace(name, id);
        return id;
    }

    std::string Profiler::nameOf(uint32_t id) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (id >= m_names.size()) return std::string("?");
        return m_names[id];
    }

    uint32_t Profiler::colourOf(uint32_t id) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (id >= m_colours.size()) return 0xFF808080u;
        return m_colours[id];
    }

    void Profiler::setThreadLane(ProfileLane lane) { t_lane = lane; }
    ProfileLane Profiler::threadLane() const { return t_lane; }

    uint8_t Profiler::pushDepth(ProfileLane lane) {
        const uint32_t idx = static_cast<uint32_t>(lane);
        if (idx >= kProfileLaneCount) return 0;
        const uint8_t depth = t_depth[idx];
        if (t_depth[idx] < 255) ++t_depth[idx];
        return depth;
    }

    void Profiler::popDepth(ProfileLane lane) {
        const uint32_t idx = static_cast<uint32_t>(lane);
        if (idx >= kProfileLaneCount) return;
        if (t_depth[idx] > 0) --t_depth[idx];
    }

    void Profiler::emitCpu(ProfileLane lane, uint32_t nameId, uint8_t depth,
                           int64_t beginNs, int64_t endNs) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_recording) return;

        const uint32_t slot = static_cast<uint32_t>(m_currentFrame % kRingFrames);
        ProfileFrame& frame = m_ring[slot];
        if (!frame.valid || frame.index != m_currentFrame) return;

        // A runaway scope inside one frame would grow the ring without bound; the cap is
        // generous enough that hitting it means the instrumentation is in a hot loop.
        if (frame.events.size() >= 4096) {
            ++m_droppedEvents;
            return;
        }

        ProfileEvent event;
        event.nameId  = nameId;
        event.startMs = static_cast<float>(static_cast<double>(beginNs - m_frameOrigin) * 1e-6);
        event.endMs   = static_cast<float>(static_cast<double>(endNs   - m_frameOrigin) * 1e-6);
        if (vgtrace::stream() && nameId<m_names.size())
            vgtrace::span(m_currentFrame,profileLaneName(lane),m_names[nameId].c_str(),
                          beginNs/1000,endNs/1000,depth);
        event.lane    = static_cast<uint8_t>(lane);
        event.depth   = depth;
        frame.events.push_back(event);
    }

    void Profiler::submitEvent(uint64_t frameIndex, ProfileLane lane, uint32_t nameId,
                               float startMs, float endMs, uint8_t depth) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_enabled) return;

        const uint32_t slot = static_cast<uint32_t>(frameIndex % kRingFrames);
        ProfileFrame& frame = m_ring[slot];

        // The ring has already reused this slot for a newer frame. A late result is worth
        // less than one drawn against somebody else's timeline.
        if (!frame.valid || frame.index != frameIndex) {
            ++m_droppedEvents;
            return;
        }

        if (frame.events.size() >= 4096) {
            ++m_droppedEvents;
            return;
        }

        ProfileEvent event;
        event.nameId  = nameId;
        event.startMs = startMs;
        event.endMs   = endMs;
        if (vgtrace::stream() && nameId<m_names.size())
            vgtrace::span(frameIndex,profileLaneName(lane),m_names[nameId].c_str(),
                          m_originNs[slot]/1000+int64_t(startMs*1000),
                          m_originNs[slot]/1000+int64_t(endMs*1000),depth);
        event.lane    = static_cast<uint8_t>(lane);
        event.depth   = depth;
        frame.events.push_back(event);
    }

    void Profiler::setLaneStatus(ProfileLane lane, const LaneStatus& status) {
        const uint32_t idx = static_cast<uint32_t>(lane);
        if (idx >= kProfileLaneCount) return;

        std::lock_guard<std::mutex> lock(m_mutex);
        m_laneStatus[idx] = status;
    }

    Profiler::LaneStatus Profiler::laneStatus(ProfileLane lane) const {
        const uint32_t idx = static_cast<uint32_t>(lane);
        if (idx >= kProfileLaneCount) return LaneStatus{};

        std::lock_guard<std::mutex> lock(m_mutex);
        return m_laneStatus[idx];
    }

    ProfileFrame* Profiler::slotFor(uint64_t frameIndex) {
        const uint32_t slot = static_cast<uint32_t>(frameIndex % kRingFrames);
        ProfileFrame& frame = m_ring[slot];
        if (!frame.valid || frame.index != frameIndex) return nullptr;
        return &frame;
    }

    const ProfileFrame* Profiler::slotFor(uint64_t frameIndex) const {
        const uint32_t slot = static_cast<uint32_t>(frameIndex % kRingFrames);
        const ProfileFrame& frame = m_ring[slot];
        if (!frame.valid || frame.index != frameIndex) return nullptr;
        return &frame;
    }

    bool Profiler::copyFrame(uint64_t index, ProfileFrame& out) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        const ProfileFrame* frame = slotFor(index);
        if (!frame) {
            out.clear();
            return false;
        }
        out = *frame;
        return true;
    }

    void Profiler::copySummaries(std::vector<ProfileFrameSummary>& out) const {
        std::lock_guard<std::mutex> lock(m_mutex);

        out.clear();
        out.reserve(kRingFrames);

        for (const ProfileFrame& frame : m_ring) {
            ProfileFrameSummary summary;
            summary.index = frame.index;
            summary.valid = frame.valid;
            summary.cpuMs = frame.cpuFrameMs;

            // Depth 0 only: a GPU lane's total is its top-level zones, so a nested zone is
            // not counted twice into the strip its parent already accounts for.
            for (const ProfileEvent& event : frame.events) {
                if (event.depth != 0) continue;
                if (event.lane == static_cast<uint8_t>(ProfileLane::GpuCompute)) {
                    summary.gpuComputeMs += event.durationMs();
                } else if (event.lane == static_cast<uint8_t>(ProfileLane::GpuGraphics)) {
                    summary.gpuGraphicsMs += event.durationMs();
                }
            }

            out.push_back(summary);
        }

        std::sort(out.begin(), out.end(),
                  [](const ProfileFrameSummary& a, const ProfileFrameSummary& b) {
                      return a.index < b.index;
                  });
    }

    bool Profiler::writeReport(const std::string& path) const {
        std::lock_guard<std::mutex> lock(m_mutex);

        std::ofstream out(path, std::ios::trunc);
        if (!out) return false;

        struct Row {
            uint32_t calls = 0;
            double   totalMs = 0.0;
            double   maxMs = 0.0;
        };

        // Keyed by (lane, depth, name) so a scope that appears at two depths -- the same
        // function reached down two different paths -- is not silently merged into one row.
        std::map<std::tuple<uint8_t, uint8_t, uint32_t>, Row> rows;

        uint32_t frames = 0;
        double   cpuTotalMs = 0.0;
        uint64_t oldest = UINT64_MAX, newest = 0;

        std::vector<ProfileFrame> report;
        std::ofstream origins;
        if (retainReplay) {
            origins.open(path+".origins.csv");
            if (!origins) return false;
            origins << "frame,origin_ns\n";
            for (const auto& r : retired) {
                report.push_back(r.frame);
                origins << r.frame.index << ',' << r.origin << '\n';
            }
        }
        for (const auto& f : m_ring) if (f.valid) {
            report.push_back(f);
            if (retainReplay) origins << f.index << ',' << m_originNs[f.index%kRingFrames] << '\n';
        }
        for (const ProfileFrame& frame : report) {
            if (!frame.valid) continue;
            ++frames;
            cpuTotalMs += frame.cpuFrameMs;
            oldest = std::min(oldest, frame.index);
            newest = std::max(newest, frame.index);

            for (const ProfileEvent& event : frame.events) {
                Row& row = rows[std::make_tuple(event.lane, event.depth, event.nameId)];
                ++row.calls;
                row.totalMs += event.durationMs();
                row.maxMs = std::max(row.maxMs, static_cast<double>(event.durationMs()));
            }
        }

        if (frames == 0) {
            out << "no frames recorded\n";
            return true;
        }

        out << "frames " << frames << " (" << oldest << ".." << newest << ")\n";
        out << "cpu frame avg " << (cpuTotalMs / frames) << " ms\n";
        out << "dropped events " << m_droppedEvents << "\n\n";

        out << "lane,depth,scope,calls,total_ms,avg_ms,max_ms,per_frame_ms\n";
        for (const auto& entry : rows) {
            const uint8_t  lane  = std::get<0>(entry.first);
            const uint8_t  depth = std::get<1>(entry.first);
            const uint32_t id    = std::get<2>(entry.first);
            const Row&     row   = entry.second;

            out << profileLaneName(static_cast<ProfileLane>(lane)) << ','
                << static_cast<uint32_t>(depth) << ','
                << (id < m_names.size() ? m_names[id] : std::string("?")) << ','
                << row.calls << ','
                << row.totalMs << ','
                << (row.totalMs / row.calls) << ','
                << row.maxMs << ','
                << (row.totalMs / frames) << '\n';
        }

        // Averages lose the GPU frame distribution. Export the same bounded
        // ring once, on explicit --profile-dump. Never wait for in-flight
        // timestamps or treat unresolved frames as zero-duration samples.
        std::ofstream samples(path + ".frames.csv", std::ios::trunc);
        if (!samples) return false;
        samples << "frame,lane,depth,scope,start_ms,end_ms,duration_ms\n" << std::setprecision(9);
        for (const ProfileFrame& frame : report) {
            if (!frame.valid) continue;
            samples << frame.index << ",CPU,0,Frame,0," << frame.cpuFrameMs << ',' << frame.cpuFrameMs << '\n';
            for (const ProfileEvent& event : frame.events) {
                const auto lane = static_cast<ProfileLane>(event.lane);
                samples << frame.index << ',' << profileLaneName(lane) << ','
                        << static_cast<unsigned>(event.depth) << ",\"";
                if (event.nameId < m_names.size()) {
                    for (char ch : m_names[event.nameId]) {
                        if (ch == '"') samples << '"';
                        samples << ch;
                    }
                } else {
                    samples << '?';
                }
                samples << "\"," << event.startMs << ',' << event.endMs << ',' << event.durationMs() << '\n';
            }
        }
        samples.close();
        out.close();
        return samples.good() && out.good();
    }

    uint64_t Profiler::newestClosedFrame() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_newestClosed;
    }

    uint64_t Profiler::oldestFrame() const {
        std::lock_guard<std::mutex> lock(m_mutex);

        uint64_t oldest = UINT64_MAX;
        for (const ProfileFrame& frame : m_ring) {
            if (!frame.valid) continue;
            oldest = std::min(oldest, frame.index);
        }
        return oldest == UINT64_MAX ? 0 : oldest;
    }

    void Profiler::reset() {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (ProfileFrame& frame : m_ring) frame.clear();
        m_originNs.fill(0);
        m_currentFrame  = 0;
        m_newestClosed  = 0;
        m_recording     = false;
        m_droppedEvents = 0;
    }
}
