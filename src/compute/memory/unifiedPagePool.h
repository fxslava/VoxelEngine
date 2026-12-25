#pragma once

#include "compute/svo/coarsePageSpace.h"

#ifndef VOXEL_DX12_ONLY
#include <cuda.h>
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

namespace compute::memory {
    inline constexpr uint32_t kInvalidPage = 0xFFFFFFFFu;

    struct UnifiedPagePoolStats {
        uint32_t pageCount  = 0;
        uint32_t pagesInUse = 0;
        uint32_t freePages  = 0;
        uint32_t peakInUse  = 0;

        uint32_t pagesByCascade[svo::SVO_MAX_LODS] = { 0 };

        uint64_t acquires = 0;
        uint64_t releases = 0;

        uint64_t acquireFailures = 0;

        uint64_t badReleases = 0;
    };

    class UnifiedPagePool {
    public:
        static constexpr uint32_t kPageBytes = svo::kCoarsePageBytes;

        static_assert(kPageBytes == 32768u,
                      "an arena slot, a codec data block and a packet chunk are all this constant");

        static constexpr uint8_t kNoOwner = 0xFFu;

        static_assert(svo::SVO_MAX_LODS < kNoOwner,
                      "the owner tag must be able to name every cascade AND 'free'");

#ifndef VOXEL_DX12_ONLY
        bool initialize(uint32_t pageCount);
#endif

        void adopt(uint64_t base, uint32_t pageCount);

        void destroy();

        bool isReady() const { return m_pageCount != 0; }

        uint32_t acquire(uint32_t cascade);

        bool release(uint32_t pageIndex);

        uint64_t base() const { return m_base; }

        uint64_t pageAddress(uint32_t pageIndex) const {
            return m_base + pageOffsetBytes(pageIndex);
        }

        static size_t pageOffsetBytes(uint32_t pageIndex) {
            return static_cast<size_t>(pageIndex) * kPageBytes;
        }

        size_t   capacityBytes() const { return pageOffsetBytes(m_pageCount); }
        uint32_t pageCount()  const { return m_pageCount; }
        uint32_t freePages()  const { return m_freeCount; }
        uint32_t pagesInUse() const { return m_pageCount - m_freeCount; }

        bool isHeld(uint32_t pageIndex) const {
            return pageIndex < m_pageCount && m_owner[pageIndex] != kNoOwner;
        }

        uint8_t ownerOf(uint32_t pageIndex) const {
            return pageIndex < m_pageCount ? m_owner[pageIndex] : kNoOwner;
        }

#ifndef VOXEL_DX12_ONLY
        bool clearPageAsync(uint32_t pageIndex, CUstream stream) const;
#endif

        const UnifiedPagePoolStats& stats() const { return m_stats; }

        bool validate() const;

    private:
        std::vector<uint32_t> m_ring;
        uint32_t m_head      = 0;
        uint32_t m_freeCount = 0;

        std::vector<uint8_t> m_owner;

        uint64_t m_base       = 0;
        bool        m_ownsMemory = false;
        uint32_t    m_pageCount  = 0;

        UnifiedPagePoolStats m_stats;
    };

}
