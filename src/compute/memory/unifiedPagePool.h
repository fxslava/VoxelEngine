#pragma once
/**
 * @file unifiedPagePool.h
 * @brief One contiguous VRAM region of uniform 32 KiB pages, serving every cascade.
 *
 * Zero external fragmentation by construction: every page is the same size, so a
 * released page fits any later request whatever cascade asked for it. LOD0's fine
 * arena and the ten coarse cascades draw from this one region instead of from
 * eleven independently sized allocations, which is what lets
 * CascadeBudgetCoordinator move capacity between cascades without reallocating
 * anything.
 *
 * The pool hands out INDICES, never pointers. A page's device address is always
 * `base() + index * kPageBytes` and nothing may derive it another way -- the page
 * table, the encoder's batch layout and the decoder's scatter all assume that
 * stride.
 *
 * Every page carries the cascade that acquired it. That is what makes the
 * per-cascade census free, and it is what lets release() refuse a page that is
 * already free instead of pushing a second copy of its index into the free list --
 * the double-free that ends with one page handed to two owners, and one chunk's
 * density appearing inside another chunk.
 *
 * Not thread-safe. Driven from the tick that owns density paging.
 */

#include "compute/svo/coarsePageSpace.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace compute::memory {

    /// No page. Distinct from page 0, which is a perfectly good page.
    inline constexpr uint32_t kInvalidPage = 0xFFFFFFFFu;

    struct UnifiedPagePoolStats {
        uint32_t pageCount  = 0;
        uint32_t pagesInUse = 0;
        uint32_t freePages  = 0;
        uint32_t peakInUse  = 0;

        /// Pages currently held, by the cascade that acquired them. The cascade
        /// census, maintained incrementally rather than by walking the pool.
        uint32_t pagesByCascade[svo::SVO_MAX_LODS] = { 0 };

        uint64_t acquires = 0;
        uint64_t releases = 0;

        /// Acquires that found the pool empty. Non-zero means the coordinator's
        /// eviction pass had nothing left to take, not that the pool is leaking.
        uint64_t acquireFailures = 0;

        /// Releases refused: out of range, or a page that was already free.
        /// MUST STAY ZERO. A non-zero value is a page-ownership bug upstream, and
        /// the pool has just stopped it from becoming data corruption.
        uint64_t badReleases = 0;
    };

    /**
     * @brief The density pipeline's whole VRAM budget, as uniform pages.
     *
     * initialize() owns its allocation; adopt() borrows a region the caller has
     * already made, which is how a test exercises the free list with no device and
     * how a tool lays the pool over memory it obtained elsewhere.
     */
    class UnifiedPagePool {
    public:
        /// One page, at every cascade. A coarse page differs from a fine one only
        /// in how much world it covers.
        static constexpr uint32_t kPageBytes = svo::kCoarsePageBytes;

        static_assert(kPageBytes == 32768u,
                      "an arena slot, a codec data block and a packet chunk are all this constant");

        /// Not a legal cascade, and therefore usable as the free marker in a
        /// uint8_t owner tag.
        static constexpr uint8_t kNoOwner = 0xFFu;

        static_assert(svo::SVO_MAX_LODS < kNoOwner,
                      "the owner tag must be able to name every cascade AND 'free'");

        /**
         * @brief Allocates `pageCount * 32768` bytes and marks every page free.
         *
         * The allocation is NOT zeroed. Callers fill a page before reading it --
         * by decoding, by evaluating the CSG stack, or via clearPageAsync() -- and
         * a gigabyte-wide memset at bring-up buys nothing but start-up latency.
         */
        bool initialize(uint32_t pageCount);

        /**
         * @brief Lays the pool over a region the caller owns.
         *
         * @p base may be zero: the free list is pure index arithmetic and is
         * exercised without a device that way. Nothing here dereferences it.
         */
        void adopt(CUdeviceptr base, uint32_t pageCount);

        /// Frees the region if this pool allocated it, and forgets every page.
        void destroy();

        bool isReady() const { return m_pageCount != 0; }

        /**
         * @brief Takes the page at the head of the free ring for @p cascade.
         * @return kInvalidPage if the pool is empty or @p cascade is not a cascade.
         *
         * O(1). The contents are whatever the previous owner left; the caller
         * fills the page before anything reads it.
         */
        uint32_t acquire(uint32_t cascade);

        /**
         * @brief Returns a page to the tail of the free ring.
         * @return false if the page is out of range or was already free, in which
         *         case nothing changes and badReleases counts it.
         *
         * O(1).
         */
        bool release(uint32_t pageIndex);

        /// Base of the region. Zero for an adopted host-only pool.
        CUdeviceptr base() const { return m_base; }

        /// THE ONLY WAY A PAGE ADDRESS IS DERIVED.
        CUdeviceptr pageAddress(uint32_t pageIndex) const {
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

        /// The cascade holding @p pageIndex, or kNoOwner if it is free.
        uint8_t ownerOf(uint32_t pageIndex) const {
            return pageIndex < m_pageCount ? m_owner[pageIndex] : kNoOwner;
        }

        /// Zeroes one page on @p stream. Fails for a free or out-of-range page.
        bool clearPageAsync(uint32_t pageIndex, CUstream stream) const;

        const UnifiedPagePoolStats& stats() const { return m_stats; }

        /**
         * @brief Checks the free ring against the owner tags.
         *
         * The ring must hold exactly the free pages, each of them once. Tests call
         * it after a workload; nothing on the hot path does.
         */
        bool validate() const;

    private:
        // --- The free list: a FIFO ring of page indices ---
        //
        // FIFO rather than a LIFO stack, for two reasons that both outweigh the
        // stack's marginally warmer reuse. It is the tie-break rule the eviction
        // policy is specified in terms of, so a page released now is the LAST to
        // be handed out again; and that delay is what turns a kernel still reading
        // a page it no longer owns into stale-but-harmless data rather than a read
        // of another cascade's live density.
        //
        // Capacity is fixed at pageCount, so the ring never overruns itself and
        // never allocates after bring-up.
        std::vector<uint32_t> m_ring;
        uint32_t m_head      = 0;   ///< Index into m_ring of the next page out.
        uint32_t m_freeCount = 0;   ///< Live entries, starting at m_head.

        /// Cascade holding each page, kNoOwner when free. Doubles as the
        /// double-release guard.
        std::vector<uint8_t> m_owner;

        CUdeviceptr m_base       = 0;
        bool        m_ownsMemory = false;
        uint32_t    m_pageCount  = 0;

        UnifiedPagePoolStats m_stats;
    };

} // namespace compute::memory
