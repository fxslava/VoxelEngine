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

    // ── Lifecycle ────────────────────────────────────────────────────────────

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

    // ── Requests ─────────────────────────────────────────────────────────────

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
                // Writing counts as resident to a reader: the payload is still
                // there and still correct -- it is being copied out, not
                // consumed. Refusing it here would make a packet unreadable for
                // the whole duration of its own write-back.
                m_counters.hits++;
                return RamRequestResult::Resident;

            case RamStage::Reading:
                return RamRequestResult::AlreadyQueued;

            case RamStage::Failed:
                // Only the coordinator may clear a failure, by releasing the
                // packet. Retrying here would spin on a missing file every tick.
                return RamRequestResult::Failed;

            case RamStage::Absent:
                break;
        }

        if (m_readsInFlight >= m_config.maxReadsInFlight)
            return RamRequestResult::Refused;

        const uint64_t ticket = m_io->submitRead(packetIndex, entry.generation);
        if (ticket == kNoTicket) {
            // The pool refused: something else already has this packet in
            // flight -- in practice a write-back that has not landed. Treat it
            // as queued; the completion will resolve the entry either way.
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

        // An insert over a packet that is mid-transfer would swap the buffer a
        // worker is reading. The caller must not do it; refusing is cheaper
        // than the corruption, and it is a programming error rather than a
        // runtime condition, so it is loud.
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
                // Cancel if it has not started. If it has, the completion is
                // still delivered and applyCompletion() drops it, because the
                // entry will be gone by then.
                if (m_io && m_io->cancel(entry.ticket)) {
                    m_readsInFlight--;
                    m_entries.erase(it);
                    return true;
                }
                return false;

            case RamStage::Writing:
                // The payload is the write's source. It goes when the write
                // lands, not before -- but it does go: promoting a save's write
                // to an eviction's here is what stops a packet that was being
                // saved at the moment it left the radius from staying resident
                // until something asks again.
                if (!entry.evictAfterWrite) {          // guarded: release() may be called every tick
                    entry.evictAfterWrite = true;
                    m_bytesPendingWriteback += entry.payload.size();
                }
                return false;

            case RamStage::Resident:
                if (entry.dirty()) {
                    m_counters.dirtyEvictions++;
                    submitWriteback(packetIndex, entry, /*evictAfterWrite*/ true);
                    return false;   // gone once the write completes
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

    // ── Pins and dirt ────────────────────────────────────────────────────────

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
            // Force the comparison to say dirty even when the caller passed the
            // generation the disk copy already carries -- an edit happened, and
            // the generation is the caller's bookkeeping, not ours.
            entry.diskGeneration = entry.generation - 1;
        }
    }

    bool RamStagingCache::isDirty(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_entries.find(packetIndex);
        return it != m_entries.end() && it->second.dirty();
    }

    // ── The tick ─────────────────────────────────────────────────────────────

    void RamStagingCache::update(uint64_t tick, std::vector<IoCompletion>* outCompletions) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_io) return;

        m_currentTick = tick;

        // 1. Harvest. First, so the budget pass below sees memory that was just
        //    reclaimed by a landing write-back rather than evicting something
        //    else to make room that already exists.
        m_drained.clear();
        m_io->drainCompletions(m_drained);
        for (const IoCompletion& completion : m_drained)
            applyCompletion(completion);

        // 2. Budget.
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

            // The entry can be gone: release() cancelled a read that had
            // already started. Nothing was published, so there is nothing to
            // undo -- the payload in the completion is simply dropped.
            if (it == m_entries.end() || it->second.stage != RamStage::Reading) return;

            Entry& entry = it->second;
            entry.ticket = kNoTicket;

            if (completion.cancelled) {
                m_entries.erase(it);
                return;
            }

            if (!completion.ok) {
                if (completion.missing) {
                    // Nothing on disk. This is the normal state of a fresh
                    // world, and it is NOT a failure: the packet is genuinely
                    // empty, so it becomes resident with a zero-length payload
                    // and a zero occupancy. The alternative -- leaving it
                    // Absent -- makes the coordinator re-read empty sky forever.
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
            entry.diskGeneration = entry.generation;   // it came FROM disk
            m_bytesResident += entry.payload.size();
            return;
        }

        // Write.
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
            // The payload is still the only copy of whatever was in it. Putting
            // the entry back to Resident rather than dropping it is what stops
            // a full disk from silently eating an edit; the packet stays dirty
            // and the next release() tries again.
            entry.stage = RamStage::Resident;
            entry.retryAfterTick = m_currentTick + kWriteRetryTicks;
            m_counters.writeFailures++;
            LOG_WARN("RamStagingCache: write-back of packet {} failed; keeping it resident and dirty",
                     completion.packetIndex);
            return;
        }

        m_counters.writebacks++;

        // The write carried entry.generation as its generation. An edit that
        // arrived while it was in flight bumped the entry past that, and the
        // packet is legitimately dirty again -- so the disk generation moves to
        // what was WRITTEN, not to what the entry now says.
        entry.diskGeneration = completion.generation;

        if (!wasEvicting || entry.dirty() || entry.pins != 0) {
            // A save's write, or the packet got dirty or pinned again while the
            // write was in flight. Keep it; the next release() will queue
            // another write if one is still owed.
            entry.stage = RamStage::Resident;
            return;
        }

        // The write existed to let the packet leave. Let it.
        dropEntry(completion.packetIndex, entry);
        m_entries.erase(it);
        m_counters.evictions++;
    }

    bool RamStagingCache::submitWriteback(uint32_t packetIndex, Entry& entry, bool evictAfterWrite) {
        if (!m_io) return false;
        if (m_writesInFlight >= m_config.maxWritesInFlight) return false;
        if (m_currentTick < entry.retryAfterTick) return false;   // backing off a failed write

        // The payload is COPIED into the request rather than moved, because the
        // entry has to keep serving reads while the write is in flight -- see
        // request(), where Writing counts as resident. The copy is the price of
        // that, and it is paid on a packet that is leaving anyway.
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

    void RamStagingCache::dropEntry(uint32_t /*packetIndex*/, Entry& entry) {
        m_bytesResident -= entry.payload.size();
        entry.payload.clear();
        entry.payload.shrink_to_fit();
        entry.stage = RamStage::Absent;
    }

    void RamStagingCache::enforceBudget(uint64_t tick) {
        const bool overBytes   = effectiveBytes() > m_config.budgetBytes;
        const bool overPackets = m_entries.size() > m_config.maxPackets;
        if (!overBytes && !overPackets) return;

        // Candidates: resident, unpinned, not in flight. Everything else is
        // either being read (nothing to reclaim), being written (its bytes are
        // a transfer source) or held by a consumer.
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
                          // Farthest goes first; among equals the oldest does.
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
                      // Index last, so the order is total and the pass is
                      // deterministic across runs of the same scene.
                      return a < b;
                  });

        for (uint32_t packetIndex : m_evictionOrder) {
            // effectiveBytes(), not bytesResident: a dirty eviction scheduled a
            // moment ago has not freed anything yet but WILL, and re-counting
            // it as still resident makes this loop schedule the whole cache out
            // one packet at a time.
            if (effectiveBytes() <= m_config.budgetBytes && m_entries.size() <= m_config.maxPackets)
                break;

            auto it = m_entries.find(packetIndex);
            if (it == m_entries.end()) continue;

            Entry& entry = it->second;
            if (entry.stage != RamStage::Resident || entry.pins != 0) continue;

            if (entry.dirty()) {
                // Its bytes stay counted until the write lands. If the write
                // queue is full this does nothing at all this tick, which is
                // back-pressure rather than a failure -- see the header.
                if (submitWriteback(packetIndex, entry, /*evictAfterWrite*/ true))
                    m_counters.dirtyEvictions++;
                continue;
            }

            dropEntry(packetIndex, entry);
            m_entries.erase(it);
            m_counters.evictions++;
        }

        if (effectiveBytes() > m_config.budgetBytes) {
            // Could not get under. Everything left is pinned, dirty-and-queued,
            // or in flight. Counted rather than logged per tick: at 60 Hz a log
            // line here is a hundred thousand lines a session.
            m_counters.admissionsRefused++;
        }

        (void)tick;
    }

    // ── Bulk operations ──────────────────────────────────────────────────────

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
            // One at a time, waiting between batches, because the pool refuses
            // a second request for a packet already in flight and because
            // maxWritesInFlight is deliberately ignored here -- a save that
            // obeyed the streaming budget would take minutes.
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
                        // evictAfterWrite stays false: this is a SAVE. The
                        // packet is still what the camera is looking at, and
                        // emptying the cache to persist it would stall the next
                        // frame reloading everything.
                        entry.stage           = RamStage::Writing;
                        entry.ticket          = ticket;
                        entry.evictAfterWrite = false;
                        m_writesInFlight++;
                        written++;
                        break;
                    }
                }
                // Refused: something is in flight for this packet. Let it land.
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

    // ── Reporting ────────────────────────────────────────────────────────────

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
                // Writing counts as resident: the payload is there and correct,
                // and request()/peek() both serve it. See request().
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

} // namespace compute::streaming
