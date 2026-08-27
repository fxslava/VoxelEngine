#pragma once

// ============================================================================
// The GPU GRAPHICS lane: D3D12 timestamp queries, read back behind a fence.
//
// UNLIKE THE CUDA LANE, THIS ONE IS CORRELATED TO THE CPU CLOCK.
// ID3D12CommandQueue::GetClockCalibration hands back a (GPU ticks, QPC ticks)
// pair taken at the same instant, and steady_clock on MSVC is QPC scaled -- so one
// calibration pair plus GetTimestampFrequency converts a timestamp into the same
// nanoseconds core::Profiler stamps its CPU scopes with. The GPU bars therefore sit
// under the CPU bars that submitted them, which is the whole point of a Gantt view.
// Calibration is refreshed periodically because the two clocks drift.
//
// If the queue refuses to calibrate (some drivers do), the lane falls back to
// measuring against the frame's own first timestamp, exactly like the CUDA lane,
// and reports that through calibrated().
//
// READBACK IS NEVER WAITED ON. endFrame() resolves the block's queries into a
// readback buffer; markSubmitted() takes a fence value off the queue; collect()
// maps a block only once isFenceComplete() says so. A block whose fence has not
// passed is retried next frame.
// ============================================================================

#include "core/profiler.h"
#include "rhi/device/d3d12CommandQueue.h"
#include "rhi/dxHelper.h"

#include <cstdint>
#include <vector>

namespace rhi {

    class GpuTimestampProfiler {
    public:
        bool initialize(ID3D12Device* device, d3d12CommandQueue* queue,
                        uint32_t zonesPerFrame = 48, uint32_t framesInFlight = 3);
        void destroy();

        bool isReady() const { return m_ready; }

        // False when the queue would not hand over a clock pair: the lane is still
        // correct about durations, but its zero is the frame's first GPU timestamp.
        bool calibrated() const { return m_calibrated; }

        void beginFrame(uint64_t frameIndex, ID3D12GraphicsCommandList* list);

        int32_t beginZone(const char* name, ID3D12GraphicsCommandList* list);
        void    endZone(int32_t token, ID3D12GraphicsCommandList* list);

        // Records the block's closing timestamp and resolves its queries. Must be called
        // while `list` is still open.
        void endFrame(ID3D12GraphicsCommandList* list);

        // Called right after the list has been executed: takes the fence value the block's
        // readback is guarded by. Without it the block is never collected.
        void markSubmitted();

        void collect();

    private:
        struct Zone {
            uint32_t nameId = 0;
            uint8_t  depth  = 0;
            bool     closed = false;
        };

        struct Block {
            uint64_t frameIndex = 0;
            uint64_t fenceValue = 0;

            bool open       = false;
            bool resolved   = false;   // queries resolved, waiting on the fence
            uint32_t used   = 0;

            std::vector<Zone> zones;
        };

        void refreshCalibration();
        void harvest(const Block& block, const uint64_t* timestamps);

        // Slot layout inside the heap, per block: [origin][z0.begin][z0.end]...
        uint32_t blockBase(uint32_t blockIdx) const {
            return blockIdx * (m_zonesPerFrame * 2u + 1u);
        }
        uint32_t blockSlots() const { return m_zonesPerFrame * 2u + 1u; }

        Microsoft::WRL::ComPtr<ID3D12QueryHeap> m_queryHeap;
        Microsoft::WRL::ComPtr<ID3D12Resource>  m_readback;

        d3d12CommandQueue* m_queue = nullptr;

        std::vector<Block> m_blocks;

        int32_t  m_openBlock     = -1;
        uint32_t m_zonesPerFrame = 0;
        uint8_t  m_depth         = 0;

        uint64_t m_gpuFrequency = 0;

        // The calibration pair, already reduced to the profiler's nanoseconds.
        uint64_t m_calGpuTicks = 0;
        int64_t  m_calCpuNs    = 0;
        uint32_t m_calAge      = 0;

        bool m_ready      = false;
        bool m_calibrated = false;
    };

    // RAII over beginZone/endZone on one command list.
    class GpuTimestampZone {
    public:
        GpuTimestampZone(GpuTimestampProfiler* profiler, const char* name,
                         ID3D12GraphicsCommandList* list)
            : m_profiler(profiler), m_list(list) {
            if (m_profiler && m_list) m_token = m_profiler->beginZone(name, list);
        }

        ~GpuTimestampZone() {
            if (m_profiler && m_token >= 0) m_profiler->endZone(m_token, m_list);
        }

        GpuTimestampZone(const GpuTimestampZone&) = delete;
        GpuTimestampZone& operator=(const GpuTimestampZone&) = delete;

    private:
        GpuTimestampProfiler* m_profiler = nullptr;
        ID3D12GraphicsCommandList* m_list = nullptr;
        int32_t m_token = -1;
    };
}

#if defined(ENGINE_PROFILING)

#define PROFILE_GPU_D3D12(profilerPtr, nameLiteral, listPtr)                            \
    ::rhi::GpuTimestampZone PROFILE_CONCAT(gfxZone_, __LINE__)(                         \
        (profilerPtr), (nameLiteral), (listPtr))

#else

#define PROFILE_GPU_D3D12(profilerPtr, nameLiteral, listPtr) ((void)0)

#endif
