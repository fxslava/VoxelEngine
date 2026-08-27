#include "compute/svo/sectorStreamQueue.h"

#include "compute/svo/coarsePager.h"
#include "compute/svo/voxelLayer.h"
#include "core/logger.h"

namespace compute::svo {

    bool SectorStreamQueue::requestDemand(uint64_t layerUuid, uint32_t lod,
                                          uint32_t sectorIndex) {
        return enqueue(layerUuid, lod, sectorIndex, StreamPriority::Demand);
    }

    bool SectorStreamQueue::requestPrefetch(uint64_t layerUuid, uint32_t lod,
                                            uint32_t sectorIndex) {
        return enqueue(layerUuid, lod, sectorIndex, StreamPriority::Prefetch);
    }

    bool SectorStreamQueue::enqueue(uint64_t layerUuid, uint32_t lod, uint32_t sectorIndex,
                                    StreamPriority priority) {
        if (!m_layers || lod >= SVO_MAX_LODS || sectorIndex == kInvalidSector) return false;

        VoxelLayer* layer = m_layers->find(layerUuid);
        if (!layer || !layer->isReady()) return false;

        if (priority == StreamPriority::Demand) {
            ++m_stats.demandRequested;
        } else {
            ++m_stats.prefetchRequested;
        }
        ++m_stats.requestedByLod[lod];

        // Already in L2: the caller can read it now and nothing goes on a queue. This is
        // the common answer once the camera settles, which is why it is checked first.
        if (layer->store().hasSector(lod, sectorIndex)) {
            ++m_stats.alreadyResident;
            return true;
        }

        // Nothing was ever written here. Queuing it would put a ticket that can only fail
        // in front of every ticket that can succeed, once per tick, forever.
        if (!layer->sectorAvailable(lod, sectorIndex)) {
            ++m_stats.absent;
            return false;
        }

        // A demand request is a fill about to stamp a page. It reads NOW while the tick's
        // allowance holds -- a queued read arrives a tick later, and the page it was for
        // has by then been filled without it, stamped as complete, and measured empty by
        // the mesher, which is a unit nothing asks about again.
        if (priority == StreamPriority::Demand && m_demandBudget > 0) {
            --m_demandBudget;

            if (layer->ensureSectorResident(lod, sectorIndex)) {
                ++m_stats.served;
                ++m_stats.servedByLod[lod];
                ++m_stats.demandServedInline;

                const Key served{ layerUuid, makeSectorKey(lod, sectorIndex) };
                const auto queued = m_queued.find(served);
                if (queued != m_queued.end()) m_queued.erase(queued);

                announceLanded(layerUuid, lod, sectorIndex);
                return true;
            }

            ++m_stats.failed;
            return false;
        }

        if (priority == StreamPriority::Demand) ++m_stats.demandDeferred;

        const Key key{ layerUuid, makeSectorKey(lod, sectorIndex) };

        const auto found = m_queued.find(key);
        if (found != m_queued.end()) {
            ++m_stats.coalesced;

            // Raise a prefetch the render path has caught up with. The prefetch entry is
            // left in place and marked retired when it is reached -- searching a deque for
            // it would cost more than skipping it.
            if (priority == StreamPriority::Demand && found->second == StreamPriority::Prefetch) {
                found->second = StreamPriority::Demand;
                m_demand.push_back({ layerUuid, lod, sectorIndex, StreamPriority::Demand, false });
                ++m_stats.promoted;
            }
            return false;
        }

        std::deque<Ticket>& queue = (priority == StreamPriority::Demand) ? m_demand : m_prefetch;
        const uint32_t ceiling = (priority == StreamPriority::Demand) ? m_maxDemand : m_maxPrefetch;

        // A full queue drops the OLDEST, not the newest. Both sets are rebuilt from what
        // the frame wants, so the newest ticket is the one that still describes the
        // camera; the oldest is a guess about where it used to be.
        if (queue.size() >= ceiling) {
            if (queue.empty()) return false;

            const Ticket& stale = queue.front();
            m_queued.erase(Key{ stale.layerUuid, makeSectorKey(stale.lod, stale.sector) });
            queue.pop_front();
        }

        queue.push_back({ layerUuid, lod, sectorIndex, priority, false });
        m_queued[key] = priority;
        return false;
    }

    bool SectorStreamQueue::serviceOne(Ticket& ticket) {
        VoxelLayer* layer = m_layers ? m_layers->find(ticket.layerUuid) : nullptr;
        if (!layer || !layer->isReady()) return false;

        if (layer->store().hasSector(ticket.lod, ticket.sector)) {
            // It arrived by some other route while this ticket waited -- another group's
            // demand, or the layer's own unpack cache faulting through. Still counts as
            // landed: whoever is waiting on it has to be told.
            announceLanded(ticket.layerUuid, ticket.lod, ticket.sector);
            return true;
        }

        if (!layer->sectorAvailable(ticket.lod, ticket.sector)) {
            ++m_stats.absent;
            return false;
        }

        if (!layer->ensureSectorResident(ticket.lod, ticket.sector)) {
            ++m_stats.failed;
            return false;
        }

        ++m_stats.served;
        ++m_stats.servedByLod[ticket.lod];
        announceLanded(ticket.layerUuid, ticket.lod, ticket.sector);
        return true;
    }

    void SectorStreamQueue::announceLanded(uint64_t layerUuid, uint32_t lod,
                                           uint32_t sectorIndex) {
        if (!m_coarse || lod == 0 || !m_layers) return;

        VoxelLayer* layer = m_layers->find(layerUuid);
        if (!layer) return;

        const SectorSpace* space = layer->cascades().cascade(lod);
        if (!space || !space->isValid()) return;

        // A page filled while its bytes were still on disk holds air, and its fill
        // generation says it is current -- so nothing would ever fill it again. Every
        // group this sector covers is marked stale; makeResident redoes the ones that are
        // still resident and the rest are correct when they next come back.
        for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
            const uint32_t group = space->pageAt(sectorIndex, slot);
            if (group == UINT32_MAX) continue;

            if (m_coarse->invalidateGroupFill(lod, group)) ++m_stats.refills;
        }
    }

    uint32_t SectorStreamQueue::service(uint32_t maxReads) {
        m_stats.servedThisTick   = 0;
        m_stats.deferredThisTick = 0;

        uint32_t reads = 0;

        // Demand first, all of it, before a single prefetch. A prefetch read is a guess and
        // a demand read is something on screen; spending the budget in the other order is
        // how the far field came to arrive several seconds after the camera stopped.
        std::deque<Ticket>* queues[2] = { &m_demand, &m_prefetch };

        // Bounded by ATTEMPTS, not by successes. A ticket that fails costs no read budget,
        // so counting only successes would let one tick walk a queue of thousands looking
        // for something that works.
        uint32_t attempts = 0;
        const uint32_t maxAttempts = maxReads * 8u;

        for (std::deque<Ticket>* queue : queues) {
            while (reads < maxReads && attempts < maxAttempts && !queue->empty()) {
                ++attempts;
                Ticket ticket = queue->front();
                queue->pop_front();

                const Key key{ ticket.layerUuid, makeSectorKey(ticket.lod, ticket.sector) };

                const auto found = m_queued.find(key);
                if (found == m_queued.end()) continue;

                // A prefetch entry left behind when the ticket was raised to demand. The
                // demand copy either already ran or is still ahead of us.
                if (found->second != ticket.priority) continue;

                m_queued.erase(found);

                if (serviceOne(ticket)) ++reads;
            }
        }

        m_stats.deferredThisTick = static_cast<uint32_t>(m_demand.size() + m_prefetch.size());
        m_stats.servedThisTick   = reads;
        m_stats.queuedDemand     = static_cast<uint32_t>(m_demand.size());
        m_stats.queuedPrefetch   = static_cast<uint32_t>(m_prefetch.size());

        return reads;
    }

    void SectorStreamQueue::clear() {
        m_demand.clear();
        m_prefetch.clear();
        m_queued.clear();
        m_stats.queuedDemand   = 0;
        m_stats.queuedPrefetch = 0;
    }

}
