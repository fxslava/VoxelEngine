#include "compute/cuda/cudaGpuProfiler.h"

#include "compute/cudaHelper.h"
#include "core/logger.h"

namespace compute {

    bool CudaGpuProfiler::initialize(uint32_t zonesPerFrame, uint32_t framesInFlight) {
        destroy();

        if (zonesPerFrame == 0 || framesInFlight == 0) return false;

        m_zonesPerFrame = zonesPerFrame;
        m_blocks.resize(framesInFlight);

        for (Block& block : m_blocks) {
            // CU_EVENT_DEFAULT, not DISABLE_TIMING: the elapsed time IS the measurement.
            if (cuEventCreate(&block.origin, CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
                LOG_ERROR("[CudaGpuProfiler] cuEventCreate failed -- the GPU Compute lane "
                          "will stay empty.");
                destroy();
                return false;
            }

            block.zones.resize(zonesPerFrame);
            for (Zone& zone : block.zones) {
                if (cuEventCreate(&zone.begin, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
                    cuEventCreate(&zone.end,   CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
                    LOG_ERROR("[CudaGpuProfiler] cuEventCreate failed for a zone pair.");
                    destroy();
                    return false;
                }
            }
        }

        m_ready = true;

        core::Profiler::LaneStatus status;
        status.active     = true;
        status.cpuAligned = false;
        status.note = "Zero is this frame's first launch on the geometry stream. CUDA events "
                      "measure against each other only, so time spent queued ahead of that "
                      "launch is not shown -- durations and ordering within the lane are exact.";
        core::Profiler::get().setLaneStatus(core::ProfileLane::GpuCompute, status);

        LOG_INFO("[CudaGpuProfiler] {} blocks x {} zones, {} events.",
                 framesInFlight, zonesPerFrame, framesInFlight * (zonesPerFrame * 2 + 1));
        return true;
    }

    void CudaGpuProfiler::destroy() {
        for (Block& block : m_blocks) {
            if (block.origin) cuEventDestroy(block.origin);
            for (Zone& zone : block.zones) {
                if (zone.begin) cuEventDestroy(zone.begin);
                if (zone.end)   cuEventDestroy(zone.end);
            }
        }
        m_blocks.clear();
        m_openBlock = -1;
        m_depth     = 0;

        if (m_ready) {
            core::Profiler::get().setLaneStatus(core::ProfileLane::GpuCompute,
                                                core::Profiler::LaneStatus{});
        }
        m_ready = false;
    }

    void CudaGpuProfiler::beginFrame(uint64_t frameIndex, CUstream stream) {
        if (!m_ready || !core::Profiler::get().enabled()) return;

        endFrame();

        for (uint32_t i = 0; i < static_cast<uint32_t>(m_blocks.size()); ++i) {
            Block& block = m_blocks[i];
            if (block.open || block.pending) continue;

            block.frameIndex = frameIndex;
            block.used       = 0;
            block.open       = true;
            m_openBlock      = static_cast<int32_t>(i);
            m_depth          = 0;

            CUDA_CHECK(cuEventRecord(block.origin, stream));
            return;
        }

        // Every block is still on the device. Skipping this frame's capture is the right
        // answer -- the alternative is waiting on the device from the frame loop.
    }

    void CudaGpuProfiler::endFrame() {
        if (m_openBlock < 0) return;

        Block& block = m_blocks[static_cast<size_t>(m_openBlock)];
        block.open    = false;
        block.pending = block.used > 0;

        // A frame that opened no zone leaves nothing to harvest; free the block at once.
        m_openBlock = -1;
        m_depth     = 0;
    }

    int32_t CudaGpuProfiler::beginZone(const char* name, CUstream stream) {
        if (m_openBlock < 0) return -1;

        Block& block = m_blocks[static_cast<size_t>(m_openBlock)];
        if (block.used >= m_zonesPerFrame) return -1;

        const uint32_t slot = block.used++;
        Zone& zone = block.zones[slot];
        zone.nameId = core::Profiler::get().intern(name);
        zone.depth  = m_depth;
        zone.closed = false;

        if (m_depth < 255) ++m_depth;

        CUDA_CHECK(cuEventRecord(zone.begin, stream));

        // The token carries the block so a zone opened before a frame flip cannot close
        // against whatever block replaced it.
        return static_cast<int32_t>((static_cast<uint32_t>(m_openBlock) << 16) | slot);
    }

    void CudaGpuProfiler::endZone(int32_t token, CUstream stream) {
        if (token < 0) return;

        const uint32_t blockIdx = static_cast<uint32_t>(token) >> 16;
        const uint32_t slot     = static_cast<uint32_t>(token) & 0xFFFFu;

        if (blockIdx >= m_blocks.size()) return;

        Block& block = m_blocks[blockIdx];
        if (slot >= block.zones.size()) return;

        Zone& zone = block.zones[slot];
        if (zone.closed) return;

        CUDA_CHECK(cuEventRecord(zone.end, stream));
        zone.closed = true;

        if (m_depth > 0) --m_depth;
    }

    void CudaGpuProfiler::collect() {
        if (!m_ready) return;

        for (Block& block : m_blocks) {
            if (!block.pending) continue;

            // The last event recorded is the last one to land, so one query settles the
            // whole block. cuEventQuery never blocks -- that is the contract this class
            // is built on.
            bool complete = true;
            for (uint32_t i = 0; i < block.used; ++i) {
                const Zone& zone = block.zones[i];
                if (!zone.closed) continue;
                if (cuEventQuery(zone.end) != CUDA_SUCCESS) {
                    complete = false;
                    break;
                }
            }

            if (!complete) continue;

            harvest(block);
            block.pending = false;
            block.used    = 0;
        }
    }

    void CudaGpuProfiler::harvest(Block& block) {
        core::Profiler& profiler = core::Profiler::get();

        for (uint32_t i = 0; i < block.used; ++i) {
            const Zone& zone = block.zones[i];
            if (!zone.closed) continue;

            float beginMs = 0.0f;
            float endMs   = 0.0f;

            // Both measured from the block's own origin, which is what puts them on one
            // axis with each other. See the header for what that axis's zero is.
            if (cuEventElapsedTime(&beginMs, block.origin, zone.begin) != CUDA_SUCCESS) continue;
            if (cuEventElapsedTime(&endMs,   block.origin, zone.end)   != CUDA_SUCCESS) continue;

            profiler.submitEvent(block.frameIndex, core::ProfileLane::GpuCompute,
                                 zone.nameId, beginMs, endMs, zone.depth);
        }
    }
}
