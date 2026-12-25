#include "compute/streaming/sectorIndexPool.h"

#include "core/logger.h"

namespace compute::streaming {

    bool SectorIndexPool::initialize(uint32_t cascades, uint32_t sectorSlots) {
        destroy();

        if (cascades == 0 || cascades > compute::svo::SVO_MAX_LODS) return false;
        if (sectorSlots == 0) return false;

        // The flat page index is a uint32 everywhere below this class -- SectorDecodeRequest
        // carries it, and so does every table indexed like the pool. Refusing here is what
        // keeps that from wrapping silently into page 0 at the far end of a huge pool.
        const uint64_t pages = static_cast<uint64_t>(sectorSlots) * compute::svo::kPagesPerSector;
        if (pages > 0xFFFFFFFFull) {
            LOG_ERROR("[SectorIndexPool] {} sector slot(s) is {} pages, past what a uint32 page "
                      "index holds; nothing above this class could address the far end.",
                      sectorSlots, pages);
            return false;
        }

        m_cascades    = cascades;
        m_sectorSlots = sectorSlots;

        m_slot.assign(sectorSlots, Slot{});
        m_bySector.resize(cascades);

        // Handed out from the back, so the first slot taken is 0. A partially filled pool
        // then has its live pages at the low end, which costs nothing and makes a debug
        // view of it readable rather than speckled.
        m_free.resize(sectorSlots);
        for (uint32_t i = 0; i < sectorSlots; ++i) m_free[i] = sectorSlots - 1u - i;

        m_resident = 0;
        m_pending  = 0;
        m_stats    = SectorIndexPoolStats{};

        LOG_INFO("[SectorIndexPool] Ready: {} sector slot(s) over {} cascade(s), {} page(s), "
                 "{:.1f} MiB. A slot is one whole sector and a resident sector keeps its "
                 "index until it is evicted.",
                 sectorSlots, cascades, static_cast<uint32_t>(pages),
                 vramBytesFor(sectorSlots) / (1024.0 * 1024.0));
        return true;
    }

    void SectorIndexPool::destroy() {
        m_slot.clear();
        m_free.clear();
        m_bySector.clear();
        m_cascades    = 0;
        m_sectorSlots = 0;
        m_resident    = 0;
        m_pending     = 0;
    }

    uint32_t SectorIndexPool::lookup(uint32_t lod, uint64_t cellKey) const {
        if (lod >= m_cascades) return kNoSectorSlot;

        const std::unordered_map<uint64_t, uint32_t>& map = m_bySector[lod];
        const std::unordered_map<uint64_t, uint32_t>::const_iterator it = map.find(cellKey);
        return it == map.end() ? kNoSectorSlot : it->second;
    }

    uint32_t SectorIndexPool::find(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const {
        const uint32_t slot = lookup(lod, toroidalCellKey(sx, sy, sz));
        if (slot == kNoSectorSlot) return kNoSectorSlot;

        // PENDING ANSWERS AS ABSENT. The bytes are queued, not landed; reporting the slot
        // would hand the reader whatever the evicted sector left in those pages.
        return m_slot[slot].state == SectorSlotState::Resident ? slot : kNoSectorSlot;
    }

    bool SectorIndexPool::claimed(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const {
        return lookup(lod, toroidalCellKey(sx, sy, sz)) != kNoSectorSlot;
    }

    bool SectorIndexPool::cellOf(uint32_t slot, SectorCell& out) const {
        if (slot >= m_sectorSlots || m_slot[slot].state == SectorSlotState::Free) return false;
        out = m_slot[slot].cell;
        return true;
    }

    void SectorIndexPool::bindSlot(uint32_t slot, const SectorCell& cell,
                                   SectorSlotState state) {
        Slot& s = m_slot[slot];
        s.cell  = cell;
        s.state = state;

        m_bySector[cell.lod][toroidalCellKey(cell.sx, cell.sy, cell.sz)] = slot;

        if (state == SectorSlotState::Resident)     ++m_resident;
        else if (state == SectorSlotState::Pending) ++m_pending;
    }

    void SectorIndexPool::unbindSlot(uint32_t slot) {
        Slot& s = m_slot[slot];
        if (s.state == SectorSlotState::Free) return;

        if (s.cell.lod < m_cascades) {
            std::unordered_map<uint64_t, uint32_t>& map = m_bySector[s.cell.lod];
            const uint64_t key = toroidalCellKey(s.cell.sx, s.cell.sy, s.cell.sz);

            // Erased only if it still names THIS slot. It always does today; the guard is
            // what stops a future double-bind of one cell from erasing the live entry and
            // leaving the map short of a sector the pool is still holding.
            const std::unordered_map<uint64_t, uint32_t>::iterator it = map.find(key);
            if (it != map.end() && it->second == slot) map.erase(it);
        }

        if (s.state == SectorSlotState::Resident)     --m_resident;
        else if (s.state == SectorSlotState::Pending) --m_pending;

        s.state     = SectorSlotState::Free;
        s.cell      = SectorCell{};
        s.occupancy = 0;
    }

    uint32_t SectorIndexPool::planSwap(const SectorSwapPlan& plan,
                                       std::vector<SectorSwapJob>& outJobs) {
        outJobs.clear();

        if (!isValid() || plan.maxJobs == 0) return 0;
        if (!plan.additionKeys || plan.additionCount == 0) return 0;
        if (!plan.cells || plan.cellCount == 0) return 0;

        // Walks FORWARD through the eviction queue, which is sorted ascending -- so the
        // front is the furthest LOD0 sector and the back is the trunk. It is never rewound:
        // one pass, one slot per job.
        uint32_t evictCursor = 0;
        uint32_t jobs = 0;

        for (uint32_t i = 0; i < plan.additionCount && jobs < plan.maxJobs; ++i) {
            const uint32_t payload = streamKeyPayload(plan.additionKeys[i]);
            if (payload >= plan.cellCount) continue;

            const SectorCell& cell = plan.cells[payload];
            if (cell.lod >= m_cascades) continue;

            // ALREADY HELD -- resident, or pending from an earlier tick. Skipped WITHOUT
            // spending a slot: seating it again would evict a live sector in order to
            // decode a duplicate on top of one the pool already has.
            if (claimed(cell.lod, cell.sx, cell.sy, cell.sz)) {
                ++m_stats.additionsAlreadyHeld;
                continue;
            }

            uint32_t   slot     = kNoSectorSlot;
            SectorCell evicted{ UINT32_MAX, 0, 0, 0 };
            bool       fromFree = false;

            if (!m_free.empty()) {
                slot = m_free.back();
                m_free.pop_back();
                fromFree = true;
                ++m_stats.jobsFromFree;
            } else {
                while (evictCursor < plan.evictionCount) {
                    const uint32_t candidate = streamKeyPayload(plan.evictionKeys[evictCursor]);
                    ++evictCursor;

                    if (candidate >= m_sectorSlots) { ++m_stats.evictionsStale; continue; }

                    // Not resident any more: already evicted by an earlier job this pass,
                    // or released between the queue being built and consumed. Skipped
                    // rather than trusted -- a pending slot handed to a second decode races
                    // two kernels into the same 2 MiB.
                    if (m_slot[candidate].state != SectorSlotState::Resident) {
                        ++m_stats.evictionsStale;
                        continue;
                    }

                    slot = candidate;
                    break;
                }

                if (slot == kNoSectorSlot) {
                    // Both sources exhausted. Every addition after this one is starved too
                    // -- the queue is ordered, so stopping here is exactly right rather
                    // than merely cheaper. The count is the remainder of the queue,
                    // duplicates of held cells included.
                    m_stats.additionsStarved += (plan.additionCount - i);
                    break;
                }

                evicted = m_slot[slot].cell;
                unbindSlot(slot);
                ++m_stats.jobsFromEviction;
            }

            // PENDING, not resident. The decode has not run; until publish() the cell reads
            // as a hole and the sweep will not re-propose it.
            bindSlot(slot, cell, SectorSlotState::Pending);

            SectorSwapJob job;
            job.cell             = cell;
            job.slot             = slot;
            job.evicted          = evicted;
            job.tookFromFreeList = fromFree;
            outJobs.push_back(job);

            ++jobs;
            ++m_stats.jobs;
        }

        return jobs;
    }

    bool SectorIndexPool::publish(uint32_t slot, uint64_t occupancy) {
        if (slot >= m_sectorSlots) return false;

        Slot& s = m_slot[slot];
        if (s.state != SectorSlotState::Pending) return false;

        s.occupancy = occupancy;
        s.state     = SectorSlotState::Resident;
        --m_pending;
        ++m_resident;
        ++m_stats.published;
        return true;
    }

    SectorIndexPool::ChunkResidency SectorIndexPool::findChunk(uint32_t lod,
                                                               int32_t sx, int32_t sy,
                                                               int32_t sz, uint32_t slotBit,
                                                               uint32_t& outPage) const {
        outPage = UINT32_MAX;
        if (slotBit >= compute::svo::kPagesPerSector) return ChunkResidency::Hole;

        const uint32_t slot = find(lod, sx, sy, sz);
        if (slot == kNoSectorSlot) return ChunkResidency::Hole;

        // RESIDENT BUT UNWRITTEN IS AN ANSWER, not a miss. The sector's bytes are here and
        // the bake put nothing at this chunk, which is proved empty space -- the caller
        // must neither cover it with an ancestor nor ask for it again.
        if ((m_slot[slot].occupancy & (1ull << slotBit)) == 0ull) return ChunkResidency::Absent;

        outPage = basePageOf(slot) + slotBit;
        return ChunkResidency::Page;
    }

    bool SectorIndexPool::abandon(uint32_t slot) {
        if (slot >= m_sectorSlots) return false;
        if (m_slot[slot].state == SectorSlotState::Free) return false;

        unbindSlot(slot);
        m_free.push_back(slot);
        ++m_stats.abandoned;
        return true;
    }

    // ⚠️ SAFE ONLY BECAUSE EVERY DECODE IS QUEUED ON ONE STREAM.
    //
    // Releasing a PENDING cell frees the slot while a decode is still queued into its
    // pages, so a later job can take it and queue a second decode over the same 2 MiB. The
    // two are ordered by the stream, the later write wins, and the later write is the one
    // the map names -- so the outcome is correct. Split the decodes across two streams and
    // it stops being: the orphan would have to be held until its own event, which is the
    // machinery this deliberately does not have.
    bool SectorIndexPool::release(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) {
        const uint32_t slot = lookup(lod, toroidalCellKey(sx, sy, sz));
        if (slot == kNoSectorSlot) return false;

        unbindSlot(slot);
        m_free.push_back(slot);
        return true;
    }

    void SectorIndexPool::clear() {
        for (std::unordered_map<uint64_t, uint32_t>& map : m_bySector) map.clear();

        for (uint32_t i = 0; i < m_sectorSlots; ++i) m_slot[i] = Slot{};

        m_free.resize(m_sectorSlots);
        for (uint32_t i = 0; i < m_sectorSlots; ++i) m_free[i] = m_sectorSlots - 1u - i;

        m_resident = 0;
        m_pending  = 0;
    }

    void SectorIndexPool::snapshot(std::vector<SlotSnapshot>& out) const {
        out.clear();
        out.reserve(m_resident + m_pending);

        for (uint32_t slot = 0; slot < m_sectorSlots; ++slot) {
            const Slot& s = m_slot[slot];
            if (s.state == SectorSlotState::Free) continue;
            out.push_back({ slot, s.state, s.cell });
        }
    }

}
