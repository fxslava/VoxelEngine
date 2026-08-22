/**
 * @file meshBlockAllocator.h
 * @brief Segregated free-list sub-allocator for the persistent mesh pool.
 *
 * WHY SIZE CLASSES RATHER THAN A HEAP
 *
 * The pool holds one block per (macro-chunk, LOD) that has geometry, and those
 * blocks die in no relation to each other -- a block is freed when the user
 * edits that chunk, which says nothing about its neighbours in the pool. That is
 * the worst case for a best-fit heap: holes appear in the middle of the pool,
 * each one a different size, and none of them fits the next request. Rounding
 * every request up to a fixed class makes every hole exactly reusable, so
 * external fragmentation cannot happen at all.
 *
 * The price is internal fragmentation, and it is a MEASURED price rather than an
 * assumed one. tests/suites/test_mesh_cache_sizing.cpp meshes a multi-chunk
 * scene and reports what each candidate table would waste:
 *
 *     power-of-two steps   (12 classes)   1.48x
 *     1.5x steps           (23 classes)   1.22x
 *     1.25x steps          (45 classes)   1.09x   <-- kSizeClasses
 *
 * 45 free lists is nothing, and 9% is close enough to a perfect allocator that
 * the remaining difference is not worth a coalescing heap. Re-run that test
 * before changing the table.
 *
 * WHY OFFSETS ARE IN VERTICES, NOT BYTES
 *
 * The pool is bound as a vertex buffer with a 60-byte stride and drawn with
 * StartVertexLocation, which counts vertices. Keeping the allocator's unit the
 * same as the draw call's removes every opportunity to divide by the stride in
 * the wrong place. A 4 GiB pool is 71 million vertices, so uint32 is ample.
 *
 * NO CUDA AND NO D3D12 HERE. This is pure bookkeeping so it can be tested
 * without a device; PingPongMeshCache is what owns the memory the offsets refer to.
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace compute::memory {

    /// One sub-allocation. `sizeClass` is what free() needs, and it is not
    /// derivable from `vertexCount` -- a request can be served out of a larger
    /// class when its own is empty, and returning it to the wrong list would
    /// hand a short block to a later caller that asked for a long one.
    struct MeshBlockAlloc {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;  ///< What the caller asked for.
        uint32_t sizeClass   = 0;  ///< Index into the class table.
        uint32_t capacity    = 0;  ///< What it actually got. >= vertexCount.

        bool valid() const { return capacity > 0; }
    };

    class MeshBlockAllocator {
    public:
        /// Returned by allocate() when the pool cannot serve the request.
        static constexpr uint32_t kInvalidOffset = 0xFFFFFFFFu;
        static constexpr uint32_t kNoClass       = 0xFFFFFFFFu;

        /**
         * @brief The class table: four steps per octave, 64 .. 131,072 vertices.
         *
         * The floor is 64 because the smallest real block is one triangle (3
         * vertices) and a table that tracked those exactly would be mostly empty
         * lists. The ceiling is 131,072 because a 32^3 chunk cannot exceed
         * 31^3 * 15 = 446,865 vertices in theory but tops out near 19,000 in
         * practice (see the sizing test); 131,072 leaves seven times the measured
         * worst case and is still only one class wide at the top.
         */
        static constexpr uint32_t kClassCount = 45;
        static const std::array<uint32_t, kClassCount>& sizeClasses();

        /// First class that can hold @p vertexCount, or kNoClass if none can.
        static uint32_t classIndexFor(uint32_t vertexCount);

        /// Capacity of a class, in vertices. 0 for kNoClass.
        static uint32_t classCapacity(uint32_t classIndex);

        struct Stats {
            uint64_t poolVertices     = 0; ///< Total capacity.
            uint64_t liveVertices     = 0; ///< Sum of what callers asked for.
            uint64_t reservedVertices = 0; ///< Sum of the capacities handed out.
            uint64_t freeListVertices = 0; ///< Capacity sitting in free lists.
            uint64_t tailVertices     = 0; ///< Capacity never yet handed out.
            uint32_t liveBlocks       = 0;
            uint32_t freeBlocks       = 0;
            uint32_t failedRequests   = 0; ///< Cumulative; a non-zero value means eviction is overdue.

            /// reservedVertices / liveVertices -- the internal fragmentation the
            /// class table is costing right now. Compare against the sizing test.
            double overhead() const {
                return liveVertices ? static_cast<double>(reservedVertices) / static_cast<double>(liveVertices) : 1.0;
            }

            /// Fraction of the pool that is neither live nor in the tail. What
            /// the compactor exists to bring down.
            double fragmentation() const {
                return poolVertices ? static_cast<double>(freeListVertices) / static_cast<double>(poolVertices) : 0.0;
            }
        };

        /// @param poolVertices Capacity of the pool this allocator carves up.
        void initialize(uint32_t poolVertices);

        /// Forgets every allocation without touching the memory behind them.
        /// The caller is responsible for having made sure nothing is still
        /// reading from the pool -- see PingPongMeshCache::destroy().
        void reset();

        /**
         * @brief Reserves room for @p vertexCount vertices.
         *
         * Search order, and the order matters:
         *   1. the free list of the exact class -- a recycled block of the right
         *      size is the cheapest possible outcome and keeps the tail intact;
         *   2. the tail -- fresh capacity, no waste beyond the class rounding;
         *   3. the free list of the next larger class that has anything, which
         *      accepts extra internal waste rather than failing.
         *
         * Step 3 deliberately does NOT split the block. Splitting leaves a
         * remainder that is not itself a class size, which either has to be
         * decomposed greedily (leaking a sub-minimum sliver every time) or
         * tracked as a special case in free(). Taking the whole larger block and
         * remembering which class it came from is leak-free, and the extra waste
         * only occurs once the tail is exhausted, i.e. when the governor should
         * already be evicting.
         *
         * @return An invalid MeshBlockAlloc when the request cannot be served.
         *         Not an error: it is the signal to evict and retry.
         */
        MeshBlockAlloc allocate(uint32_t vertexCount);

        /// Returns a block to its class's free list. Safe to call with an
        /// invalid block, which is what makes the caller's teardown loops simple.
        void free(const MeshBlockAlloc& block);

        const Stats& stats() const { return m_stats; }

        /// Vertices that could still be handed out without evicting anything:
        /// the tail plus every free list. NOT contiguous, so a single request
        /// larger than the biggest free block can fail while this is large.
        uint64_t availableVertices() const { return m_stats.tailVertices + m_stats.freeListVertices; }

    private:
        uint32_t m_poolVertices = 0;
        uint32_t m_tail         = 0;

        /// Offsets of free blocks, per class. A stack rather than a queue: the
        /// most recently freed block is the one most likely to still be in the
        /// caches of whatever is about to write it.
        std::array<std::vector<uint32_t>, kClassCount> m_freeLists;

        Stats m_stats;
    };

} // namespace compute::memory
