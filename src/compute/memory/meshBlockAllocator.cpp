#include "compute/memory/meshBlockAllocator.h"

#include <algorithm>

namespace compute::memory {

    namespace {
        /// 64, 80, 96, 112, 128, 160, 192, 224, 256, ... -- four additive quarter
        /// steps per octave. Built once at first use rather than spelled out, so
        /// the progression cannot acquire a typo in the middle of it.
        std::array<uint32_t, MeshBlockAllocator::kClassCount> buildSizeClasses() {
            std::array<uint32_t, MeshBlockAllocator::kClassCount> classes{};
            size_t i = 0;
            for (uint32_t octave = 64; octave <= 131072 && i < classes.size(); octave *= 2) {
                for (uint32_t step = 0; step < 4 && i < classes.size(); ++step) {
                    const uint32_t c = octave + (octave / 4) * step;
                    if (c > 131072) break;
                    classes[i++] = c;
                }
            }
            // The loop above stops at 131,072 partway through its last octave.
            if (i < classes.size()) classes[i++] = 131072;
            return classes;
        }
    }

    const std::array<uint32_t, MeshBlockAllocator::kClassCount>& MeshBlockAllocator::sizeClasses() {
        static const std::array<uint32_t, kClassCount> kClasses = buildSizeClasses();
        return kClasses;
    }

    uint32_t MeshBlockAllocator::classIndexFor(uint32_t vertexCount) {
        if (vertexCount == 0) return kNoClass;

        const auto& classes = sizeClasses();
        const auto it = std::lower_bound(classes.begin(), classes.end(), vertexCount);
        if (it == classes.end()) return kNoClass;
        return static_cast<uint32_t>(std::distance(classes.begin(), it));
    }

    uint32_t MeshBlockAllocator::classCapacity(uint32_t classIndex) {
        if (classIndex >= kClassCount) return 0;
        return sizeClasses()[classIndex];
    }

    void MeshBlockAllocator::initialize(uint32_t poolVertices) {
        m_poolVertices = poolVertices;
        reset();
    }

    void MeshBlockAllocator::reset() {
        for (auto& list : m_freeLists) list.clear();
        m_tail = 0;

        m_stats = Stats{};
        m_stats.poolVertices = m_poolVertices;
        m_stats.tailVertices = m_poolVertices;
    }

    MeshBlockAlloc MeshBlockAllocator::allocate(uint32_t vertexCount) {
        MeshBlockAlloc block;

        const uint32_t wanted = classIndexFor(vertexCount);
        if (wanted == kNoClass) {
            // Larger than the biggest class. The caller cannot cache this chunk
            // at this LOD at all, which is a real outcome the sizing test bounds
            // rather than one to paper over by growing the block silently.
            ++m_stats.failedRequests;
            return block;
        }

        auto take = [&](uint32_t classIndex, uint32_t offset) {
            block.firstVertex = offset;
            block.vertexCount = vertexCount;
            block.sizeClass   = classIndex;
            block.capacity    = classCapacity(classIndex);

            m_stats.liveVertices     += vertexCount;
            m_stats.reservedVertices += block.capacity;
            ++m_stats.liveBlocks;
        };

        // 1. Exact class, recycled.
        if (!m_freeLists[wanted].empty()) {
            const uint32_t offset = m_freeLists[wanted].back();
            m_freeLists[wanted].pop_back();

            m_stats.freeListVertices -= classCapacity(wanted);
            --m_stats.freeBlocks;
            take(wanted, offset);
            return block;
        }

        // 2. Fresh capacity off the tail.
        const uint32_t capacity = classCapacity(wanted);
        if (m_tail + capacity <= m_poolVertices) {
            const uint32_t offset = m_tail;
            m_tail += capacity;
            m_stats.tailVertices -= capacity;
            take(wanted, offset);
            return block;
        }

        // 3. A larger recycled block, taken whole. See the header for why this
        //    does not split.
        for (uint32_t c = wanted + 1; c < kClassCount; ++c) {
            if (m_freeLists[c].empty()) continue;

            const uint32_t offset = m_freeLists[c].back();
            m_freeLists[c].pop_back();

            m_stats.freeListVertices -= classCapacity(c);
            --m_stats.freeBlocks;
            take(c, offset);
            return block;
        }

        ++m_stats.failedRequests;
        return block;
    }

    void MeshBlockAllocator::free(const MeshBlockAlloc& block) {
        if (!block.valid() || block.sizeClass >= kClassCount) return;

        m_freeLists[block.sizeClass].push_back(block.firstVertex);

        m_stats.freeListVertices += block.capacity;
        ++m_stats.freeBlocks;

        m_stats.liveVertices     -= block.vertexCount;
        m_stats.reservedVertices -= block.capacity;
        --m_stats.liveBlocks;
    }

} // namespace compute::memory
