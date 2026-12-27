#pragma once
#include "compute/svo/cudaTransferTrace.h"

#include "compute/svo/voxelDataProvider.h"
#include <cuda.h>
#include <array>
#include <cstdint>

namespace compute::svo {
    struct RenderUploadStats {
        uint64_t bytes = 0;
        uint64_t deferred = 0;
        uint64_t failures = 0;
        size_t allocatedBytes = 0;
    };

    // Render-owned staging, separate from the author's queues and pinned buffers.
    // The consumer stream orders HtoD before meshing. Events protect only CPU reuse.
    class RenderPageUploads {
    public:
        RenderPageUploads() = default;
        RenderPageUploads(const RenderPageUploads&) = delete;
        RenderPageUploads& operator=(const RenderPageUploads&) = delete;

        bool initialize() {
            if (m_host) return true;
            const size_t bytes = m_slots.size() * VoxelDataProvider::pageBytes;
            if (cuMemAllocHost(&m_host, bytes) != CUDA_SUCCESS) return false;
            for (auto& slot : m_slots) {
                if (cuEventCreate(&slot.done, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
                    destroy();
                    return false;
                }
            }
            m_stats.allocatedBytes = bytes;
            return true;
        }

        void destroy() {
            for (auto& slot : m_slots) {
                if (slot.inFlight) traffic::eventSync(traffic::Staging, 701, slot.done);
                if (slot.done) cuEventDestroy(slot.done);
                slot = {};
            }
            if (m_host) cuMemFreeHost(m_host);
            m_host = nullptr;
            m_cursor = 0;
            m_stats = {};
        }

        // Both operations run on the render thread. A refused grant can abandon a
        // prepared copy safely because the provider retains its authoritative copy.
        bool prepare(VoxelDataProvider& provider, VoxelChunkKey key, uint64_t revision) {
            if (!m_host) { ++m_stats.failures; return false; }
            auto& slot = m_slots[m_cursor];
            if (slot.inFlight && traffic::poll(traffic::Staging, 702, slot.done) != CUDA_SUCCESS) {
                ++m_stats.deferred;
                return false;
            }
            slot.inFlight = false;
            uint64_t observed = 0;
            const auto result = provider.read(key, source(), &observed);
            if (result == VoxelRead::Failed) ++m_stats.failures;
            if (result != VoxelRead::Ready || observed != revision) {
                ++m_stats.deferred;
                return false;
            }
            return true;
        }

        bool upload(CUdeviceptr destination, CUstream stream) {
            auto& slot = m_slots[m_cursor];
            if (!stream || traffic::h2d(traffic::Staging, 703, destination, source(), VoxelDataProvider::pageBytes,
                                              stream) != CUDA_SUCCESS) {
                ++m_stats.failures;
                return false;
            }
            if (cuEventRecord(slot.done, stream) != CUDA_SUCCESS) {
                // Error recovery only. Never reuse memory still owned by the driver.
                traffic::streamSync(traffic::Staging, 704, stream);
                ++m_stats.failures;
                return false;
            }
            slot.inFlight = true;
            m_cursor = (m_cursor + 1) % m_slots.size();
            m_stats.bytes += VoxelDataProvider::pageBytes;
            return true;
        }

        const RenderUploadStats& stats() const { return m_stats; }

    private:
        void* source() const {
            return static_cast<uint8_t*>(m_host) + m_cursor * VoxelDataProvider::pageBytes;
        }
        struct Slot {
            CUevent done = nullptr;
            bool inFlight = false;
        };
        std::array<Slot, 32> m_slots{};
        void* m_host = nullptr;
        size_t m_cursor = 0;
        RenderUploadStats m_stats;
    };
}
