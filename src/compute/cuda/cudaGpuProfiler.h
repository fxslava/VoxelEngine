#pragma once

// Each frame block has a stream origin. Zone timestamps are event offsets from
// that origin and exclude queue latency before it. Host submission gaps between
// the events count toward elapsed time, so bracket submissions after CPU setup.
// collect() polls closed zones. Pending blocks remain reserved until complete.
// If all blocks are busy, beginFrame skips capture.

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
