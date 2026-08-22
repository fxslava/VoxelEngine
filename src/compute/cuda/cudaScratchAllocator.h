#pragma once
#include <cuda.h>
#include <vector>
#include <bit>
#include "compute/cudaManager.h"
#include "core/logger.h"

namespace compute::memory {
    class CudaScratchAllocator {
    public:
        static constexpr size_t MIN_BLOCK_SIZE = 256;
        static constexpr size_t NUM_BUCKETS = 32;

        bool initialize(size_t capacityBytes) {
            m_capacity = capacityBytes;
            CUresult res = cuMemAlloc(&m_basePointer, m_capacity);
            if (res != CUDA_SUCCESS) {
                LOG_CRITICAL("[CudaScratchAllocator] OOM! Failed to allocate {} MB", m_capacity / (1024 * 1024));
                return false;
            }
            return true;
        }

        void destroy() {
            if (m_basePointer) {
                cuMemFree(m_basePointer);
                m_basePointer = 0;
            }
            m_offset = 0;
            for (auto& bucket : m_buckets) {
                bucket.clear();
            }
        }

        void reset() {
            m_offset = 0;
            for (auto& bucket : m_buckets) {
                bucket.clear();
            }
        }

        CUdeviceptr alloc(size_t size) {
            size_t allocSize = getAlignedPowerOfTwo(size);
            uint32_t bucketIdx = getBucketIndex(allocSize);

            if (!m_buckets[bucketIdx].empty()) {
                CUdeviceptr ptr = m_buckets[bucketIdx].back();
                m_buckets[bucketIdx].pop_back();
                return ptr;
            }

            if (m_offset + allocSize > m_capacity) {
                LOG_ERROR("[CudaScratchAllocator] Arena exhausted! Requested {}, free {}", allocSize, m_capacity - m_offset);
                return 0;
            }

            CUdeviceptr ptr = m_basePointer + m_offset;
            m_offset += allocSize;
            return ptr;
        }

        void free(CUdeviceptr ptr, size_t size) {
            if (!ptr) return;

            size_t allocSize = getAlignedPowerOfTwo(size);
            uint32_t bucketIdx = getBucketIndex(allocSize);

            m_buckets[bucketIdx].push_back(ptr);
        }

    private:
        size_t getAlignedPowerOfTwo(size_t size) const {
            size_t s = std::max(size, MIN_BLOCK_SIZE);

            s--;
            s |= s >> 1;
            s |= s >> 2;
            s |= s >> 4;
            s |= s >> 8;
            s |= s >> 16;
            s |= s >> 32;
            s++;
            return s;
        }

        uint32_t getBucketIndex(size_t size) const {
            return std::countr_zero(size) - 8;
        }

        CUdeviceptr m_basePointer = 0;
        size_t m_capacity = 0;
        size_t m_offset = 0;

        std::vector<CUdeviceptr> m_buckets[NUM_BUCKETS];
    };

}
