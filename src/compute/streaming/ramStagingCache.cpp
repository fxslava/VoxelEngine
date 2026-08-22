#include "compute/streaming/ramStagingCache.h"

#include "core/logger.h"

#include <algorithm>

namespace compute::streaming {
    const char* toString(RamRequestResult result) {
        switch (result) {
            case RamRequestResult::Resident:      return "Resident";
            case RamRequestResult::Queued:        return "Queued";
            case RamRequestResult::AlreadyQueued: return "AlreadyQueued";
            case RamRequestResult::Refused:       return "Refused";
            case RamRequestResult::Failed:        return "Failed";
            default:                              return "?";
        }
    }

    bool RamStagingCache::initialize(PacketIoThreadPool* io, const RamCacheConfig& config) {
        if (!io || !io->isRunning()) return false;

        std::lock_guard<std::mutex> lock(m_mutex);
        m_io      = io;
        m_config  = config;
        m_counters = RamCacheStats{};
        m_entries.clear();
        m_bytesResident  = 0;
        m_readsInFlight  = 0;
        m_writesInFlight = 0;
        return true;
    }

    void RamStagingCache::shutdown() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_entries.clear();
        m_bytesResident  = 0;
        m_readsInFlight  = 0;
        m_writesInFlight = 0;
        m_io = nullptr;
    }

    void RamStagingCache::setConfig(const RamCacheConfig& config) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_config = config;
    }

    RamCacheConfig RamStagingCache::config() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_config;
    }

    RamRequestResult RamStagingCache::request(uint32_t packetIndex, const PacketCoord& coord,
                                              uint64_t tick, float distance) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_io) return RamRequestResult::Failed;

        Entry& entry = m_entries[packetIndex];
        entry.coord         = coord;
        entry.lastTouchTick = tick;
        entry.lastDistance  = distance;

        switch (entry.stage) {
            case RamStage::Resident:
            case RamStage::Writing:
                m_counters.hits++;
                return RamRequestResult::Resident;

            case RamStage::Reading:
                return RamRequestResult::AlreadyQueued;

            case RamStage::Failed:
                return RamRequestResult::Failed;

            case RamStage::Absent:
                break;
        }

        if (m_readsInFlight >= m_config.maxReadsInFlight)
            return RamRequestResult::Refused;

        const uint64_t ticket = m_io->submitRead(packetIndex, entry.generation);
        if (ticket == kNoTicket) {
            return RamRequestResult::Refused;
        }

        entry.stage  = RamStage::Reading;
        entry.ticket = ticket;
        m_readsInFlight++;
        m_counters.misses++;
        return RamRequestResult::Queued;
    }

    void RamStagingCache::touch(uint32_t packetIndex, uint64_t tick, float distance) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        if (it == m_entries.end()) return;
        it->second.lastTouchTick = tick;
        it->second.lastDistance  = distance;
    }

    const std::vector<uint8_t>* RamStagingCache::peek(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        if (it == m_entries.end()) return nullptr;

        const Entry& entry = it->second;
        if (entry.stage != RamStage::Resident && entry.stage != RamStage::Writing) return nullptr;
        return &entry.payload;
    }

    RamStage RamStagingCache::stageOf(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        return it == m_entries.end() ? RamStage::Absent : it->second.stage;
    }

    size_t RamStagingCache::payloadBytes(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        return it == m_entries.end() ? 0 : it->second.payload.size();
    }

    uint64_t RamStagingCache::occupancyOf(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        return it == m_entries.end() ? 0 : it->second.occupancy;
    }

    bool RamStagingCache::insert(uint32_t packetIndex, const PacketCoord& coord, uint64_t occupancy,
                                 std::vector<uint8_t>&& payload, uint64_t generation,
                                 uint64_t tick, float distance, bool dirty) {
        std::lock_guard<std::mutex> lock(m_mutex);

        const size_t bytes = payload.size();
        if (bytes > m_config.budgetBytes) {
            LOG_ERROR("RamStagingCache: packet {} is {} bytes, larger than the whole {} byte budget",
                      packetIndex, bytes, m_config.budgetBytes);
            return false;
        }

        Entry& entry = m_entries[packetIndex];

        if (entry.stage == RamStage::Reading || entry.stage == RamStage::Writing) {
            LOG_ERROR("RamStagingCache: insert over packet {} while {} is in flight",
                      packetIndex, toString(entry.stage));
            return false;
        }

        m_bytesResident -= entry.payload.size();

        entry.coord          = coord;
        entry.occupancy      = occupancy;
        entry.payload        = std::move(payload);
        entry.stage          = RamStage::Resident;
        entry.generation     = generation;
        entry.diskGeneration = dirty ? generation - 1 : generation;
        entry.lastTouchTick  = tick;
        entry.lastDistance   = distance;

        m_bytesResident += entry.payload.size();
        return true;
    }

    bool RamStagingCache::release(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);

        auto it = m_entries.find(packetIndex);
        if (it == m_entries.end()) return true;

        Entry& entry = it->second;
        if (entry.pins != 0) return false;

        switch (entry.stage) {
            case RamStage::Reading:
                if (m_io && m_io->cancel(entry.ticket)) {
                    m_readsInFlight--;
                    m_entries.erase(it);
                    return true;
                }
                return false;

            case RamStage::Writing:
                if (!entry.evictAfterWrite) {
                    entry.evictAfterWrite = true;
                    m_bytesPendingWriteback += entry.payload.size();
                }
                return false;

            case RamStage::Resident:
                if (entry.dirty()) {
                    m_counters.dirtyEvictions++;
                    submitWriteback(packetIndex, entry,  true);
                    return false;
                }
                dropEntry(packetIndex, entry);
                m_entries.erase(it);
                m_counters.evictions++;
                return true;

            case RamStage::Failed:
            case RamStage::Absent:
                m_entries.erase(it);
                return true;
        }

        return false;
    }

    void RamStagingCache::pin(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        if (it != m_entries.end()) it->second.pins++;
    }

    void RamStagingCache::unpin(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        if (it != m_entries.end() && it->second.pins > 0) it->second.pins--;
    }

    bool RamStagingCache::isPinned(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        return it != m_entries.end() && it->second.pins != 0;
    }

    void RamStagingCache::markDirty(uint32_t packetIndex, uint64_t generation) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        if (it == m_entries.end()) return;

        Entry& entry = it->second;
        entry.generation = std::max(entry.generation, generation);
        if (entry.diskGeneration == entry.generation) {
            entry.diskGeneration = entry.generation - 1;
        }
    }

    bool RamStagingCache::isDirty(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        return it != m_entries.end() && it->second.dirty();
    }

    void RamStagingCache::update(uint64_t tick, std::vector<IoCompletion>* outCompletions) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_io) return;

        m_currentTick = tick;

        m_drained.clear();
        m_io->drainCompletions(m_drained);
        for (const IoCompletion& completion : m_drained)
            applyCompletion(completion);

        enforceBudget(tick);

        if (outCompletions) {
            outCompletions->reserve(outCompletions->size() + m_drained.size());
            for (auto& c : m_drained) outCompletions->push_back(std::move(c));
        }
        m_drained.clear();
    }

    void RamStagingCache::applyCompletion(const IoCompletion& completion) {
        auto it = m_entries.find(completion.packetIndex);

        if (completion.op == IoOp::Read) {
            if (m_readsInFlight > 0) m_readsInFlight--;

            if (it == m_entries.end() || it->second.stage != RamStage::Reading) return;

            Entry& entry = it->second;
            entry.ticket = kNoTicket;

            if (completion.cancelled) {
                m_entries.erase(it);
                return;
            }

            if (!completion.ok) {
                if (completion.missing) {
                    entry.occupancy      = 0;
                    entry.payload.clear();
                    entry.stage          = RamStage::Resident;
                    entry.diskGeneration = entry.generation;
                } else {
                    entry.stage = RamStage::Failed;
                    m_counters.readFailures++;
                }
                return;
            }

            m_bytesResident -= entry.payload.size();
            entry.coord          = completion.coord;
            entry.occupancy      = completion.occupancy;
            entry.payload        = completion.payload;
            entry.stage          = RamStage::Resident;
            entry.diskGeneration = entry.generation;
            m_bytesResident += entry.payload.size();
            return;
        }

        if (m_writesInFlight > 0) m_writesInFlight--;
        if (it == m_entries.end()) return;

        Entry& entry = it->second;
        entry.ticket = kNoTicket;

        const bool wasEvicting = entry.evictAfterWrite;
        entry.evictAfterWrite = false;
        if (wasEvicting) {
            m_bytesPendingWriteback -= std::min(m_bytesPendingWriteback, entry.payload.size());
        }

        if (!completion.ok) {
            entry.stage = RamStage::Resident;
            entry.retryAfterTick = m_currentTick + kWriteRetryTicks;
            m_counters.writeFailures++;
            LOG_WARN("RamStagingCache: write-back of packet {} failed; keeping it resident and dirty",
                     completion.packetIndex);
            return;
        }

        m_counters.writebacks++;

        entry.diskGeneration = completion.generation;

        if (!wasEvicting || entry.dirty() || entry.pins != 0) {
            entry.stage = RamStage::Resident;
            return;
        }

        dropEntry(completion.packetIndex, entry);
        m_entries.erase(it);
        m_counters.evictions++;
    }

    bool RamStagingCache::submitWriteback(uint32_t packetIndex, Entry& entry, bool evictAfterWrite) {
        if (!m_io) return false;
        if (m_writesInFlight >= m_config.maxWritesInFlight) return false;
        if (m_currentTick < entry.retryAfterTick) return false;

        std::vector<uint8_t> copy = entry.payload;

        const uint64_t ticket = m_io->submitWrite(packetIndex, entry.generation,
                                                  entry.coord, entry.occupancy, std::move(copy));
        if (ticket == kNoTicket) return false;

        entry.stage           = RamStage::Writing;
        entry.ticket          = ticket;
        entry.evictAfterWrite = evictAfterWrite;
        if (evictAfterWrite) m_bytesPendingWriteback += entry.payload.size();
        m_writesInFlight++;
        return true;
    }

    void RamStagingCache::dropEntry(uint32_t , Entry& entry) {
        m_bytesResident -= entry.payload.size();
        entry.payload.clear();
        entry.payload.shrink_to_fit();
        entry.stage = RamStage::Absent;
    }

    void RamStagingCache::enforceBudget(uint64_t tick) {
        const bool overBytes   = effectiveBytes() > m_config.budgetBytes;
        const bool overPackets = m_entries.size() > m_config.maxPackets;
        if (!overBytes && !overPackets) return;

        m_evictionOrder.clear();
        for (const auto& kv : m_entries) {
            const Entry& e = kv.second;
            if (e.stage == RamStage::Resident && e.pins == 0)
                m_evictionOrder.push_back(kv.first);
        }

        const EvictionPolicy policy = m_config.policy;
        std::sort(m_evictionOrder.begin(), m_evictionOrder.end(),
                  [this, policy](uint32_t a, uint32_t b) {
                      const Entry& ea = m_entries.at(a);
                      const Entry& eb = m_entries.at(b);

                      if (policy == EvictionPolicy::FarthestFirst) {
                          if (ea.lastDistance != eb.lastDistance)
                              return ea.lastDistance > eb.lastDistance;
                          if (ea.lastTouchTick != eb.lastTouchTick)
                              return ea.lastTouchTick < eb.lastTouchTick;
                      } else {
                          if (ea.lastTouchTick != eb.lastTouchTick)
                              return ea.lastTouchTick < eb.lastTouchTick;
                          if (ea.lastDistance != eb.lastDistance)
                              return ea.lastDistance > eb.lastDistance;
                      }

                      return a < b;
                  });

        for (uint32_t packetIndex : m_evictionOrder) {
            if (effectiveBytes() <= m_config.budgetBytes && m_entries.size() <= m_config.maxPackets)
                break;

            auto it = m_entries.find(packetIndex);
            if (it == m_entries.end()) continue;

            Entry& entry = it->second;
            if (entry.stage != RamStage::Resident || entry.pins != 0) continue;

            if (entry.dirty()) {
                if (submitWriteback(packetIndex, entry,  true))
                    m_counters.dirtyEvictions++;
                continue;
            }

            dropEntry(packetIndex, entry);
            m_entries.erase(it);
            m_counters.evictions++;
        }

        if (effectiveBytes() > m_config.budgetBytes) {
            m_counters.admissionsRefused++;
        }

        (void)tick;
    }

    uint32_t RamStagingCache::flushAllDirty() {
        std::vector<uint32_t> dirty;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (!m_io) return 0;
            for (const auto& kv : m_entries)
                if (kv.second.stage == RamStage::Resident && kv.second.dirty())
                    dirty.push_back(kv.first);
        }

        uint32_t written = 0;
        for (uint32_t packetIndex : dirty) {
            for (;;) {
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    auto it = m_entries.find(packetIndex);
                    if (it == m_entries.end()) break;

                    Entry& entry = it->second;
                    if (entry.stage != RamStage::Resident || !entry.dirty()) break;

                    std::vector<uint8_t> copy = entry.payload;
                    const uint64_t ticket = m_io->submitWrite(packetIndex, entry.generation,
                                                              entry.coord, entry.occupancy, std::move(copy));
                    if (ticket != kNoTicket) {
                        entry.stage           = RamStage::Writing;
                        entry.ticket          = ticket;
                        entry.evictAfterWrite = false;
                        m_writesInFlight++;
                        written++;
                        break;
                    }
                }

                m_io->waitIdle();
                std::lock_guard<std::mutex> lock(m_mutex);
                m_drained.clear();
                m_io->drainCompletions(m_drained);
                for (const IoCompletion& c : m_drained) applyCompletion(c);
                m_drained.clear();
            }
        }

        m_io->waitIdle();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_drained.clear();
            m_io->drainCompletions(m_drained);
            for (const IoCompletion& c : m_drained) applyCompletion(c);
            m_drained.clear();
        }

        return written;
    }

    void RamStagingCache::clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_entries.clear();
        m_bytesResident         = 0;
        m_bytesPendingWriteback = 0;
        m_readsInFlight  = 0;
        m_writesInFlight = 0;
    }

    RamCacheStats RamStagingCache::stats() const {
        std::lock_guard<std::mutex> lock(m_mutex);

        RamCacheStats s = m_counters;
        s.bytesResident = m_bytesResident;
        s.bytesBudget   = m_config.budgetBytes;
        s.readsInFlight  = m_readsInFlight;
        s.writesInFlight = m_writesInFlight;
        s.bytesPendingWriteback = m_bytesPendingWriteback;

        for (const auto& kv : m_entries) {
            const Entry& e = kv.second;
            switch (e.stage) {
                case RamStage::Resident:
                case RamStage::Writing:  s.residentPackets++; break;
                case RamStage::Failed:   s.failedPackets++; break;
                default: break;
            }
            if (e.pins != 0) s.pinnedPackets++;
            if (e.dirty())   s.dirtyPackets++;
        }
        return s;
    }

    std::vector<uint32_t> RamStagingCache::residentIndices() const {
        std::lock_guard<std::mutex> lock(m_mutex);

        std::vector<uint32_t> out;
        out.reserve(m_entries.size());
        for (const auto& kv : m_entries)
            if (kv.second.stage == RamStage::Resident || kv.second.stage == RamStage::Writing)
                out.push_back(kv.first);

        std::sort(out.begin(), out.end());
        return out;
    }

}
