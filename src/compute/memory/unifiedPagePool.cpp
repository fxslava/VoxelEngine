#include "compute/memory/unifiedPagePool.h"

#include "core/logger.h"

#include <vector>

namespace compute::memory {

bool UnifiedPagePool::initialize(uint32_t pageCount) {
    destroy();
    if (pageCount == 0) return false;

    const size_t bytes = pageOffsetBytes(pageCount);

    CUdeviceptr base = 0;
    if (CUresult res = cuMemAlloc(&base, bytes); res != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(res, &name);
        LOG_ERROR("[UnifiedPagePool] cuMemAlloc of {} pages ({:.1f} MiB) failed: {}",
                  pageCount, static_cast<double>(bytes) / (1024.0 * 1024.0),
                  name ? name : "unknown");
        return false;
    }

    adopt(base, pageCount);
    m_ownsMemory = true;

    LOG_INFO("[UnifiedPagePool] {} pages of {} KiB ({:.1f} MiB), one region for all {} cascades",
             pageCount, kPageBytes / 1024,
             static_cast<double>(bytes) / (1024.0 * 1024.0), svo::SVO_MAX_LODS);
    return true;
}

void UnifiedPagePool::adopt(CUdeviceptr base, uint32_t pageCount) {
    destroy();

    m_base       = base;
    m_pageCount  = pageCount;
    m_ownsMemory = false;

    m_owner.assign(pageCount, kNoOwner);

    // Seeded in ascending order so a fresh pool hands out page 0 first: the
    // cascade census, a memory dump and the page table then agree about which
    // pages a bring-up touched.
    m_ring.resize(pageCount);
    for (uint32_t i = 0; i < pageCount; ++i) m_ring[i] = i;
    m_head      = 0;
    m_freeCount = pageCount;

    m_stats = UnifiedPagePoolStats{};
    m_stats.pageCount = pageCount;
    m_stats.freePages = pageCount;
}

void UnifiedPagePool::destroy() {
    if (m_ownsMemory && m_base) cuMemFree(m_base);

    m_base       = 0;
    m_ownsMemory = false;
    m_pageCount  = 0;
    m_head       = 0;
    m_freeCount  = 0;

    m_ring.clear();
    m_owner.clear();
    m_stats = UnifiedPagePoolStats{};
}

uint32_t UnifiedPagePool::acquire(uint32_t cascade) {
    if (cascade >= svo::SVO_MAX_LODS) {
        LOG_ERROR("[UnifiedPagePool] acquire() for cascade {}, which is not a cascade", cascade);
        return kInvalidPage;
    }

    if (m_freeCount == 0) {
        ++m_stats.acquireFailures;
        return kInvalidPage;
    }

    const uint32_t page = m_ring[m_head];
    m_head = (m_head + 1u) % m_pageCount;
    --m_freeCount;

    m_owner[page] = static_cast<uint8_t>(cascade);

    ++m_stats.acquires;
    ++m_stats.pagesByCascade[cascade];
    m_stats.pagesInUse = pagesInUse();
    m_stats.freePages  = m_freeCount;
    if (m_stats.pagesInUse > m_stats.peakInUse) m_stats.peakInUse = m_stats.pagesInUse;

    return page;
}

bool UnifiedPagePool::release(uint32_t pageIndex) {
    if (pageIndex >= m_pageCount) {
        ++m_stats.badReleases;
        LOG_ERROR("[UnifiedPagePool] release({}) is past the {}-page region", pageIndex, m_pageCount);
        return false;
    }

    const uint8_t owner = m_owner[pageIndex];
    if (owner == kNoOwner) {
        ++m_stats.badReleases;
        LOG_ERROR("[UnifiedPagePool] release({}) of a page that is already free -- "
                  "two owners believe they hold it", pageIndex);
        return false;
    }

    m_owner[pageIndex] = kNoOwner;

    const uint32_t tail = (m_head + m_freeCount) % m_pageCount;
    m_ring[tail] = pageIndex;
    ++m_freeCount;

    ++m_stats.releases;
    if (m_stats.pagesByCascade[owner] > 0) --m_stats.pagesByCascade[owner];
    m_stats.pagesInUse = pagesInUse();
    m_stats.freePages  = m_freeCount;

    return true;
}

bool UnifiedPagePool::clearPageAsync(uint32_t pageIndex, CUstream stream) const {
    if (!isHeld(pageIndex) || m_base == 0) return false;
    return cuMemsetD8Async(pageAddress(pageIndex), 0, kPageBytes, stream) == CUDA_SUCCESS;
}

bool UnifiedPagePool::validate() const {
    if (m_ring.size() != m_pageCount || m_owner.size() != m_pageCount) return false;
    if (m_freeCount > m_pageCount) return false;

    std::vector<uint8_t> seen(m_pageCount, 0);

    for (uint32_t i = 0; i < m_freeCount; ++i) {
        const uint32_t page = m_ring[(m_head + i) % m_pageCount];
        if (page >= m_pageCount)            return false;  // corrupt entry
        if (seen[page])                     return false;  // the same page twice
        if (m_owner[page] != kNoOwner)      return false;  // free AND held
        seen[page] = 1;
    }

    uint32_t held = 0;
    for (uint32_t page = 0; page < m_pageCount; ++page) {
        if (m_owner[page] == kNoOwner) {
            if (!seen[page]) return false;                 // free but unreachable: leaked
        } else {
            if (m_owner[page] >= svo::SVO_MAX_LODS) return false;
            ++held;
        }
    }

    return held == pagesInUse();
}

} // namespace compute::memory
