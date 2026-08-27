#pragma once

// ============================================================================
// The GPU COMPUTE lane: CUDA event pairs, harvested without ever stalling.
//
// HOW A ZONE IS PLACED ON THE TIMELINE. CUDA events cannot be read against the
// CPU clock -- cuEventElapsedTime only ever answers "how far apart are these two",
// so every zone is measured against a per-frame ORIGIN event recorded on the same
// stream before any of them. The lane's zero is therefore the frame's first launch
// on that stream, NOT the CPU frame origin. Queue latency ahead of that first
// launch is not shown and cannot be; the panel says so in the lane tooltip. Within
// the lane the ordering and the durations are exact, which is what a "why is this
// batch 80 ms" question is actually made of.
//
// A ZONE MUST BRACKET SUBMISSIONS AND NOTHING ELSE.
// The events are recorded INTO THE STREAM, so a zone measures the distance between two
// markers on the device timeline -- including any stretch where the device had nothing to
// do because the host had not enqueued it yet. A zone wrapped around a host function that
// sorts a vector before it launches can therefore bill the sort as GPU time. Put the zone
// around the launches, inside the function, or do not put one there at all.
//
// The corollary is worth knowing before reading a big bar as an artifact: the compaction's
// zone was moved inside compactAndSwap for exactly this reason and its number did NOT move
// (~71 ms/run either way, agreeing with the m_compactBegin/m_compactEnd pair the cache has
// always recorded). Tight placement is what makes a bar trustworthy -- not small.
//
// NON-BLOCKING BY CONSTRUCTION. collect() only ever calls cuEventQuery, never
// cuEventSynchronize. A block whose last event has not landed is left alone and
// retried next frame; a block that is older than the ring is recycled and its
// result dropped. Nothing in here can make the frame loop wait for the device --
// which is the whole reason the estimate's own cuEventSynchronize is measured as
// a CPU scope rather than being imitated here.
// ============================================================================

#include "core/profiler.h"

#include <cstdint>
#include <cuda.h>
#include <vector>

namespace compute {

    class CudaGpuProfiler {
    public:
        // `zonesPerFrame` pairs of events are allocated per in-flight block, and
        // `framesInFlight` blocks. Zones past the cap in one frame are ignored rather
        // than reallocating on the frame path.
        bool initialize(uint32_t zonesPerFrame = 32, uint32_t framesInFlight = 4);
        void destroy();

        bool isReady() const { return m_ready; }

        // Opens a block for `frameIndex` and records its origin on `stream`. Silently does
        // nothing if every block is still waiting on the device -- that is back pressure,
        // and dropping a frame of GPU capture is the correct response to it.
        void beginFrame(uint64_t frameIndex, CUstream stream);

        // Closes the open block so collect() may harvest it. Safe with no open block.
        void endFrame();

        // Returns a token for endZone(), or -1 when the zone could not be opened.
        int32_t beginZone(const char* name, CUstream stream);
        void    endZone(int32_t token, CUstream stream);

        // Harvests every block whose events have completed and pushes them into the
        // profiler's ring. Call once a frame; never blocks.
        void collect();

    private:
        struct Zone {
            uint32_t nameId = 0;
            uint8_t  depth  = 0;
            bool     closed = false;
            CUevent  begin  = nullptr;
            CUevent  end    = nullptr;
        };

        struct Block {
            uint64_t frameIndex = 0;
            CUevent  origin     = nullptr;

            bool open      = false;
            bool pending   = false;   // closed, waiting on the device
            uint32_t used  = 0;

            std::vector<Zone> zones;
        };

        void harvest(Block& block);

        std::vector<Block> m_blocks;

        int32_t  m_openBlock   = -1;
        uint32_t m_zonesPerFrame = 0;
        uint8_t  m_depth       = 0;

        bool m_ready = false;
    };

    // RAII over beginZone/endZone. The stream is captured because a zone must close on
    // the stream it opened on -- two streams would make the pair meaningless.
    class CudaGpuZone {
    public:
        CudaGpuZone(CudaGpuProfiler* profiler, const char* name, CUstream stream)
            : m_profiler(profiler), m_stream(stream) {
            if (m_profiler) m_token = m_profiler->beginZone(name, stream);
        }

        ~CudaGpuZone() {
            if (m_profiler && m_token >= 0) m_profiler->endZone(m_token, m_stream);
        }

        CudaGpuZone(const CudaGpuZone&) = delete;
        CudaGpuZone& operator=(const CudaGpuZone&) = delete;

    private:
        CudaGpuProfiler* m_profiler = nullptr;
        CUstream m_stream = nullptr;
        int32_t  m_token  = -1;
    };
}

#if defined(ENGINE_PROFILING)

#define PROFILE_GPU_CUDA(profilerPtr, nameLiteral, streamExpr)                          \
    ::compute::CudaGpuZone PROFILE_CONCAT(cudaZone_, __LINE__)(                         \
        (profilerPtr), (nameLiteral), (streamExpr))

#else

#define PROFILE_GPU_CUDA(profilerPtr, nameLiteral, streamExpr) ((void)0)

#endif
