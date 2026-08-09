#pragma once
#include <cuda.h>
#include <vector>
#include <bit> // For std::bit_width (C++20); a manual equivalent could be written instead
#include "compute/cudaManager.h"
#include "core/logger.h"

namespace compute::memory {

    class CudaScratchAllocator {
    public:
        // Minimum block size — 256 bytes (due to CUDA alignment requirements)
        static constexpr size_t MIN_BLOCK_SIZE = 256;
        static constexpr size_t NUM_BUCKETS = 32; // Enough for sizes up to gigabytes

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

        // Frame-start reset: rewind the arena and clear all buckets
        void reset() {
            m_offset = 0;
            for (auto& bucket : m_buckets) {
                bucket.clear();
            }
        }

        // O(1) allocation
        CUdeviceptr alloc(size_t size) {
            // 1. Round the size up to the nearest power of two (minimum 256 bytes)
            size_t allocSize = getAlignedPowerOfTwo(size);
            uint32_t bucketIdx = getBucketIndex(allocSize);

            // 2. Check whether a free block of this size already exists
            if (!m_buckets[bucketIdx].empty()) {
                CUdeviceptr ptr = m_buckets[bucketIdx].back();
                m_buckets[bucketIdx].pop_back();
                return ptr; // Reuse the memory!
            }

            // 3. No free blocks — carve a new piece out of the main arena
            if (m_offset + allocSize > m_capacity) {
                LOG_ERROR("[CudaScratchAllocator] Arena exhausted! Requested {}, free {}", allocSize, m_capacity - m_offset);
                return 0; 
            }

            CUdeviceptr ptr = m_basePointer + m_offset;
            m_offset += allocSize;
            return ptr;
        }

        // O(1) deallocation.
        // IMPORTANT: size must be exactly the same value that was passed to alloc!
        void free(CUdeviceptr ptr, size_t size) {
            if (!ptr) return;

            size_t allocSize = getAlignedPowerOfTwo(size);
            uint32_t bucketIdx = getBucketIndex(allocSize);

            // Put the block into a bucket for reuse within this frame
            m_buckets[bucketIdx].push_back(ptr);
        }

    private:
        // Helper for rounding up to a power of two
        size_t getAlignedPowerOfTwo(size_t size) const {
            size_t s = std::max(size, MIN_BLOCK_SIZE);
            // If you're on a standard < C++20, use bit shifts instead
            // In C++20 this works: return std::has_single_bit(s) ? s : std::bit_ceil(s);
            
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

        // Get the bucket index from the size (size is expected to be a power of two)
        uint32_t getBucketIndex(size_t size) const {
            // Compute the base-2 logarithm
            // std::countr_zero(size) from <bit> does this instantly in hardware
            // Subtract 8 because the minimum block is 2^8 = 256 bytes
            return std::countr_zero(size) - 8;
        }

        CUdeviceptr m_basePointer = 0;
        size_t m_capacity = 0;
        size_t m_offset = 0;

        // Buckets for free blocks. Array index = log2(size) - 8
        std::vector<CUdeviceptr> m_buckets[NUM_BUCKETS];
    };

} // namespace compute::memory