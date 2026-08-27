#include "rhi/device/gpuTimestampProfiler.h"

#include "core/logger.h"

namespace rhi {

    namespace {
        // steady_clock and QueryPerformanceCounter are the same counter on MSVC, so one
        // sample pins the offset between them for the life of the process. Taken lazily so
        // no static initialiser order can get in front of it.
        int64_t qpcToProfilerNs(int64_t qpcTicks) {
            static const int64_t s_qpcFrequency = [] {
                LARGE_INTEGER frequency{};
                QueryPerformanceFrequency(&frequency);
                return frequency.QuadPart;
            }();

            static const int64_t s_qpcAtSample = [] {
                LARGE_INTEGER counter{};
                QueryPerformanceCounter(&counter);
                return counter.QuadPart;
            }();

            static const int64_t s_nsAtSample = core::Profiler::nowNs();

            if (s_qpcFrequency == 0) return s_nsAtSample;

            const int64_t deltaTicks = qpcTicks - s_qpcAtSample;
            const double  deltaNs = static_cast<double>(deltaTicks) * 1e9
                                  / static_cast<double>(s_qpcFrequency);
            return s_nsAtSample + static_cast<int64_t>(deltaNs);
        }
    }

    bool GpuTimestampProfiler::initialize(ID3D12Device* device, d3d12CommandQueue* queue,
                                          uint32_t zonesPerFrame, uint32_t framesInFlight) {
        destroy();

        if (!device || !queue || zonesPerFrame == 0 || framesInFlight == 0) return false;

        m_queue         = queue;
        m_zonesPerFrame = zonesPerFrame;
        m_blocks.resize(framesInFlight);
        for (Block& block : m_blocks) block.zones.resize(zonesPerFrame);

        const uint32_t totalSlots = framesInFlight * blockSlots();

        D3D12_QUERY_HEAP_DESC heapDesc = {};
        heapDesc.Type  = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        heapDesc.Count = totalSlots;
        if (FAILED(device->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&m_queryHeap)))) {
            LOG_ERROR("[GpuTimestampProfiler] CreateQueryHeap failed -- the GPU Graphics "
                      "lane will stay empty.");
            destroy();
            return false;
        }

        D3D12_HEAP_PROPERTIES heapProps = {};
        heapProps.Type = D3D12_HEAP_TYPE_READBACK;

        D3D12_RESOURCE_DESC bufferDesc = {};
        bufferDesc.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
        bufferDesc.Width            = static_cast<UINT64>(totalSlots) * sizeof(uint64_t);
        bufferDesc.Height           = 1;
        bufferDesc.DepthOrArraySize = 1;
        bufferDesc.MipLevels        = 1;
        bufferDesc.Format           = DXGI_FORMAT_UNKNOWN;
        bufferDesc.SampleDesc.Count = 1;
        bufferDesc.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        if (FAILED(device->CreateCommittedResource(
                &heapProps, D3D12_HEAP_FLAG_NONE, &bufferDesc,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&m_readback)))) {
            LOG_ERROR("[GpuTimestampProfiler] The timestamp readback buffer could not be "
                      "created.");
            destroy();
            return false;
        }

        if (FAILED(queue->getNativeQueue()->GetTimestampFrequency(&m_gpuFrequency))
            || m_gpuFrequency == 0) {
            LOG_ERROR("[GpuTimestampProfiler] GetTimestampFrequency failed -- this queue "
                      "does not report timestamps.");
            destroy();
            return false;
        }

        m_ready = true;
        refreshCalibration();

        core::Profiler::LaneStatus status;
        status.active     = true;
        status.cpuAligned = m_calibrated;
        status.note = m_calibrated
            ? "GPU ticks are converted through GetClockCalibration, so these bars sit on the "
              "same axis as the CPU scopes that submitted them."
            : "This queue would not report a clock calibration, so the lane's zero is the "
              "frame's first GPU timestamp rather than the CPU frame origin.";
        core::Profiler::get().setLaneStatus(core::ProfileLane::GpuGraphics, status);

        LOG_INFO("[GpuTimestampProfiler] {} blocks x {} zones ({} timestamps), {} Hz, "
                 "clock calibration {}.",
                 framesInFlight, zonesPerFrame, totalSlots, m_gpuFrequency,
                 m_calibrated ? "available" : "UNAVAILABLE (lane is frame-relative)");
        return true;
    }

    void GpuTimestampProfiler::destroy() {
        m_queryHeap.Reset();
        m_readback.Reset();
        m_blocks.clear();
        m_queue         = nullptr;
        m_openBlock     = -1;
        m_zonesPerFrame = 0;
        m_depth         = 0;
        m_gpuFrequency  = 0;
        m_calibrated    = false;

        if (m_ready) {
            core::Profiler::get().setLaneStatus(core::ProfileLane::GpuGraphics,
                                                core::Profiler::LaneStatus{});
        }
        m_ready = false;
    }

    void GpuTimestampProfiler::refreshCalibration() {
        if (!m_ready || !m_queue) return;

        uint64_t gpuTicks = 0;
        uint64_t cpuTicks = 0;
        if (FAILED(m_queue->getNativeQueue()->GetClockCalibration(&gpuTicks, &cpuTicks))) {
            m_calibrated = false;
            return;
        }

        m_calGpuTicks = gpuTicks;
        m_calCpuNs    = qpcToProfilerNs(static_cast<int64_t>(cpuTicks));
        m_calibrated  = true;
        m_calAge      = 0;
    }

    void GpuTimestampProfiler::beginFrame(uint64_t frameIndex, ID3D12GraphicsCommandList* list) {
        if (!m_ready || !list || !core::Profiler::get().enabled()) return;

        // The two clocks drift, so the pair is re-taken periodically rather than once. A
        // second of drift is worth more than the driver call this costs.
        if (++m_calAge >= 120u) refreshCalibration();

        m_openBlock = -1;

        for (uint32_t i = 0; i < static_cast<uint32_t>(m_blocks.size()); ++i) {
            Block& block = m_blocks[i];
            if (block.open || block.resolved) continue;

            block.frameIndex = frameIndex;
            block.used       = 0;
            block.open       = true;
            m_openBlock      = static_cast<int32_t>(i);
            m_depth          = 0;

            list->EndQuery(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, blockBase(i));
            return;
        }

        // Every block is still waiting on its fence. Skipping the capture keeps the frame
        // loop free of the readback.
    }

    int32_t GpuTimestampProfiler::beginZone(const char* name, ID3D12GraphicsCommandList* list) {
        if (m_openBlock < 0 || !list) return -1;

        Block& block = m_blocks[static_cast<size_t>(m_openBlock)];
        if (block.used >= m_zonesPerFrame) return -1;

        const uint32_t slot = block.used++;
        Zone& zone = block.zones[slot];
        zone.nameId = core::Profiler::get().intern(name);
        zone.depth  = m_depth;
        zone.closed = false;

        if (m_depth < 255) ++m_depth;

        const uint32_t query = blockBase(static_cast<uint32_t>(m_openBlock)) + 1u + slot * 2u;
        list->EndQuery(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, query);

        return static_cast<int32_t>((static_cast<uint32_t>(m_openBlock) << 16) | slot);
    }

    void GpuTimestampProfiler::endZone(int32_t token, ID3D12GraphicsCommandList* list) {
        if (token < 0 || !list) return;

        const uint32_t blockIdx = static_cast<uint32_t>(token) >> 16;
        const uint32_t slot     = static_cast<uint32_t>(token) & 0xFFFFu;

        if (blockIdx >= m_blocks.size()) return;
        Block& block = m_blocks[blockIdx];
        if (slot >= block.zones.size()) return;

        Zone& zone = block.zones[slot];
        if (zone.closed) return;

        const uint32_t query = blockBase(blockIdx) + 1u + slot * 2u + 1u;
        list->EndQuery(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, query);
        zone.closed = true;

        if (m_depth > 0) --m_depth;
    }

    void GpuTimestampProfiler::endFrame(ID3D12GraphicsCommandList* list) {
        if (m_openBlock < 0 || !list) return;

        const uint32_t blockIdx = static_cast<uint32_t>(m_openBlock);
        Block& block = m_blocks[blockIdx];
        block.open = false;
        m_openBlock = -1;
        m_depth     = 0;

        if (block.used == 0) return;

        // Resolve the whole block in one go, origin included -- ResolveQueryData works on a
        // contiguous range and the slot layout is what makes that possible.
        const uint32_t base  = blockBase(blockIdx);
        const uint32_t count = 1u + block.used * 2u;

        list->ResolveQueryData(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                               base, count, m_readback.Get(),
                               static_cast<UINT64>(base) * sizeof(uint64_t));

        block.resolved = true;
    }

    void GpuTimestampProfiler::markSubmitted() {
        if (!m_ready || !m_queue) return;

        for (Block& block : m_blocks) {
            if (!block.resolved || block.fenceValue != 0) continue;
            block.fenceValue = m_queue->signal();
        }
    }

    void GpuTimestampProfiler::collect() {
        if (!m_ready || !m_queue || !m_readback) return;

        for (uint32_t i = 0; i < static_cast<uint32_t>(m_blocks.size()); ++i) {
            Block& block = m_blocks[i];
            if (!block.resolved || block.fenceValue == 0) continue;
            if (!m_queue->isFenceComplete(block.fenceValue)) continue;

            const uint32_t base  = blockBase(i);
            const uint32_t count = 1u + block.used * 2u;

            D3D12_RANGE readRange{};
            readRange.Begin = static_cast<SIZE_T>(base) * sizeof(uint64_t);
            readRange.End   = readRange.Begin + static_cast<SIZE_T>(count) * sizeof(uint64_t);

            void* mapped = nullptr;
            if (SUCCEEDED(m_readback->Map(0, &readRange, &mapped)) && mapped) {
                harvest(block, static_cast<const uint64_t*>(mapped) + base);

                D3D12_RANGE written{ 0, 0 };
                m_readback->Unmap(0, &written);
            }

            block.resolved   = false;
            block.fenceValue = 0;
            block.used       = 0;
        }
    }

    void GpuTimestampProfiler::harvest(const Block& block, const uint64_t* timestamps) {
        core::Profiler& profiler = core::Profiler::get();

        const double ticksToMs = 1000.0 / static_cast<double>(m_gpuFrequency);
        const uint64_t origin  = timestamps[0];

        // Where the lane's zero sits. With a calibration pair the GPU ticks convert into
        // the profiler's own nanoseconds and the bars line up under the CPU work that
        // submitted them; without one the frame's first timestamp has to serve as zero.
        double baseMs = 0.0;

        if (m_calibrated) {
            const int64_t frameOriginNs = profiler.frameOriginNs(block.frameIndex);
            if (frameOriginNs != 0) {
                const double sinceCalMs =
                    (static_cast<double>(origin) - static_cast<double>(m_calGpuTicks)) * ticksToMs;
                const double originNs = static_cast<double>(m_calCpuNs) + sinceCalMs * 1e6;
                baseMs = (originNs - static_cast<double>(frameOriginNs)) * 1e-6;
            }
        }

        for (uint32_t i = 0; i < block.used; ++i) {
            const Zone& zone = block.zones[i];
            if (!zone.closed) continue;

            const uint64_t beginTicks = timestamps[1 + i * 2];
            const uint64_t endTicks   = timestamps[1 + i * 2 + 1];

            // A disjoint query (a driver reset, or a queue that idled through a power
            // transition) shows up as a timestamp before the block's own origin.
            if (beginTicks < origin || endTicks < beginTicks) continue;

            const double beginMs = baseMs + static_cast<double>(beginTicks - origin) * ticksToMs;
            const double endMs   = baseMs + static_cast<double>(endTicks   - origin) * ticksToMs;

            profiler.submitEvent(block.frameIndex, core::ProfileLane::GpuGraphics,
                                 zone.nameId, static_cast<float>(beginMs),
                                 static_cast<float>(endMs), zone.depth);
        }
    }
}
