#include "compute/svo/tieredBitstreamStore.h"

#include "core/logger.h"

namespace compute::svo {
bool TieredBitstreamStore::initialize(IBitstreamStore* durable, BitstreamArena* warm) {
    if (!durable && !warm) {
        LOG_ERROR("[TieredBitstreamStore] Refusing to initialise with no tiers: every put "
                  "would be dropped, and for a sculpted chunk that is lost work.");
        return false;
    }

    m_durable = durable;
    m_warm    = warm;
    m_warnedNoDurable = m_warnedNoWarm = false;
    m_counters = TieredStoreStats{};

    LOG_INFO("[TieredBitstreamStore] Ready: durable tier {}, warm tier {}.",
             durable ? "attached" : "ABSENT (durable bytes will fall back to the cache)",
             warm ? "attached" : "absent (banking off)");
    return true;
}

void TieredBitstreamStore::shutdown() {
    m_durable = nullptr;
    m_warm    = nullptr;
    m_counters = TieredStoreStats{};
}

void TieredBitstreamStore::put(uint32_t macroIdx, const uint8_t* data, size_t bytes) {
    put(macroIdx, data, bytes, BitstreamClass::Durable);
}

void TieredBitstreamStore::put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                               BitstreamClass cls) {
    if (!data || bytes == 0) return;

    if (cls == BitstreamClass::Durable) {
        if (m_warm && m_warm->has(macroIdx)) {
            m_warm->erase(macroIdx);
            ++m_counters.supersededWarm;
        }

        if (m_durable) {
            m_durable->put(macroIdx, data, bytes, BitstreamClass::Durable);
            ++m_counters.durablePuts;
            return;
        }

        if (m_warm) {
            if (!m_warnedNoDurable) {
                LOG_ERROR("[TieredBitstreamStore] No durable tier: irreproducible density is "
                          "being filed in the WARM CACHE, which is allowed to forget it. "
                          "Sculpted chunks can come back as procedural terrain.");
                m_warnedNoDurable = true;
            }
            m_warm->put(macroIdx, data, bytes, BitstreamClass::Durable);
            ++m_counters.durablePuts;
            return;
        }

        ++m_counters.dropped;
        return;
    }

    if (cls == BitstreamClass::Voxelized) {
        if (m_warm) {
            m_warm->put(macroIdx, data, bytes, BitstreamClass::Voxelized);
            ++m_counters.warmPuts;
            return;
        }
        if (m_durable) {
            m_durable->put(macroIdx, data, bytes, BitstreamClass::Durable);
            ++m_counters.warmPuts;
            return;
        }
        ++m_counters.dropped;
        return;
    }

    if (m_warm) {
        m_warm->put(macroIdx, data, bytes, BitstreamClass::Warm);
        ++m_counters.warmPuts;
        return;
    }

    if (m_durable) {
        if (!m_warnedNoWarm) {
            LOG_WARN("[TieredBitstreamStore] No warm tier, but reproducible density is being "
                     "banked: it is going to the DURABLE store, which writes it to disk. "
                     "Attach a BitstreamArena -- and note that as of shift 22 nothing should "
                     "be producing Warm bytes at all (see BitstreamClass::Warm).");
            m_warnedNoWarm = true;
        }
        m_durable->put(macroIdx, data, bytes, BitstreamClass::Durable);
        ++m_counters.warmPuts;
        return;
    }

    ++m_counters.dropped;
}

const std::vector<uint8_t>* TieredBitstreamStore::get(uint32_t macroIdx) const {
    if (m_durable) {
        if (const std::vector<uint8_t>* blob = m_durable->get(macroIdx)) {
            ++m_counters.durableHits;
            return blob;
        }
    }

    if (m_warm) {
        if (const std::vector<uint8_t>* blob = m_warm->get(macroIdx)) {
            ++m_counters.warmHits;
            return blob;
        }
    }

    ++m_counters.misses;
    return nullptr;
}

bool TieredBitstreamStore::has(uint32_t macroIdx) const {
    return (m_durable && m_durable->has(macroIdx))
        || (m_warm    && m_warm->has(macroIdx));
}

size_t TieredBitstreamStore::totalBytes() const {
    size_t total = 0;
    if (m_durable) total += m_durable->totalBytes();
    if (m_warm)    total += m_warm->totalBytes();
    return total;
}

void TieredBitstreamStore::clear() {
    if (m_durable) m_durable->clear();
    if (m_warm)    m_warm->clear();
}

}
