#pragma once

#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/packetSpace.h"
#include "compute/streaming/voxelPacket.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace compute::streaming {
    enum class EvictionPolicy : uint8_t {
        FarthestFirst = 0,
        LeastRecentlyUsed,
    };

    struct RamCacheConfig {
        size_t budgetBytes = 384ull * 1024 * 1024;

        uint32_t maxPackets = 8192;

        uint32_t maxReadsInFlight = 24;

        uint32_t maxWritesInFlight = 8;

        EvictionPolicy policy = EvictionPolicy::FarthestFirst;
    };

    struct RamCacheStats {
        uint32_t residentPackets = 0;
        uint32_t readsInFlight   = 0;
        uint32_t writesInFlight  = 0;
        uint32_t pinnedPackets   = 0;
        uint32_t dirtyPackets    = 0;
        uint32_t failedPackets   = 0;

        size_t   bytesResident = 0;
        size_t   bytesBudget   = 0;

        size_t   bytesPendingWriteback = 0;

        uint64_t hits            = 0;
        uint64_t misses          = 0;
        uint64_t evictions       = 0;
        uint64_t dirtyEvictions  = 0;
        uint64_t writebacks      = 0;
        uint64_t readFailures    = 0;
        uint64_t writeFailures   = 0;
        uint64_t admissionsRefused = 0;

        float utilisation() const {
            return bytesBudget ? static_cast<float>(bytesResident) / static_cast<float>(bytesBudget) : 0.0f;
        }
    };

    enum class RamRequestResult : uint8_t {
        Resident = 0,
        Queued,
        AlreadyQueued,
        Refused,
        Failed,
    };

    const char* toString(RamRequestResult result);

    class RamStagingCache {
    public:
        static constexpr uint64_t kWriteRetryTicks = 60;

        bool initialize(PacketIoThreadPool* io, const RamCacheConfig& config = {});
        void shutdown();

        bool isReady() const { return m_io != nullptr; }

        void setConfig(const RamCacheConfig& config);
        RamCacheConfig config() const;

        RamRequestResult request(uint32_t packetIndex, const PacketCoord& coord,
                                 uint64_t tick, float distance);

        void touch(uint32_t packetIndex, uint64_t tick, float distance);

        const std::vector<uint8_t>* peek(uint32_t packetIndex) const;

        RamStage stageOf(uint32_t packetIndex) const;

        size_t payloadBytes(uint32_t packetIndex) const;

        uint64_t occupancyOf(uint32_t packetIndex) const;

        bool insert(uint32_t packetIndex, const PacketCoord& coord, uint64_t occupancy,
                    std::vector<uint8_t>&& payload, uint64_t generation,
                    uint64_t tick, float distance, bool dirty = true);

        bool release(uint32_t packetIndex);

        void pin(uint32_t packetIndex);
        void unpin(uint32_t packetIndex);
        bool isPinned(uint32_t packetIndex) const;

        void markDirty(uint32_t packetIndex, uint64_t generation);
        bool isDirty(uint32_t packetIndex) const;

        void update(uint64_t tick, std::vector<IoCompletion>* outCompletions = nullptr);

        uint32_t flushAllDirty();

        void clear();

        RamCacheStats stats() const;

        std::vector<uint32_t> residentIndices() const;

    private:
        struct Entry {
            PacketCoord coord{};
            uint64_t    occupancy = 0;

            std::vector<uint8_t> payload;

            RamStage stage = RamStage::Absent;

            uint64_t generation     = 0;
            uint64_t diskGeneration = 0;

            uint64_t lastTouchTick = 0;
            float    lastDistance  = 0.0f;
            uint32_t pins          = 0;

            uint64_t ticket = kNoTicket;

            bool evictAfterWrite = false;

            uint64_t retryAfterTick = 0;

            bool dirty() const { return generation != diskGeneration; }
        };

        void applyCompletion(const IoCompletion& completion);
        void enforceBudget(uint64_t tick);
        bool submitWriteback(uint32_t packetIndex, Entry& entry, bool evictAfterWrite);
        void dropEntry(uint32_t packetIndex, Entry& entry);

        size_t effectiveBytes() const {
            return m_bytesResident > m_bytesPendingWriteback
                 ? m_bytesResident - m_bytesPendingWriteback : 0;
        }

        PacketIoThreadPool* m_io = nullptr;

        mutable std::mutex m_mutex;
        RamCacheConfig     m_config;
        RamCacheStats      m_counters;

        std::unordered_map<uint32_t, Entry> m_entries;

        size_t   m_bytesResident = 0;

        size_t   m_bytesPendingWriteback = 0;

        uint32_t m_readsInFlight  = 0;
        uint32_t m_writesInFlight = 0;

        uint64_t m_currentTick = 0;

        std::vector<IoCompletion> m_drained;
        std::vector<uint32_t>     m_evictionOrder;
    };

}
