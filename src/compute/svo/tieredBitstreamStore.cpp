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
    // Pointers only -- neither tier is owned. See the header on why: the
    // waterfall store's teardown order is documented in EditorVoxelWorld and
    // reproducing it here would be a second place to get it wrong.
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
        // ══ THE SUPERSEDED WARM COPY GOES FIRST ═══════════════════════════════
        //
        // This chunk has just gained density that cannot be rebuilt, and if it was
        // banked before that happened, the cache is holding the version from
        // BEFORE the edit -- a valid container with the wrong answer in it. get()
        // reads durable first so it would not be handed back, but a read order is
        // a rule somebody can change and a stale entry also costs budget forever.
        // Dropped, so it does not exist to be found.
        if (m_warm && m_warm->has(macroIdx)) {
            m_warm->erase(macroIdx);
            ++m_counters.supersededWarm;
        }

        if (m_durable) {
            m_durable->put(macroIdx, data, bytes, BitstreamClass::Durable);
            ++m_counters.durablePuts;
            return;
        }

        // ⚠️ NO DURABLE TIER. The bytes go to the cache, which may forget them --
        // i.e. the save format becomes a cache, and a sculpted chunk can come back
        // as procedural terrain. Kept rather than dropped because holding them
        // badly still beats not holding them, and said out loud once because a
        // silent version of this is how a session loses work with every counter
        // reading normal.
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

    // ══ VOXELIZED: THE CACHE, BUT NOT AS A CACHE ══════════════════════════════
    //
    // Same destination as Warm and the opposite eligibility: the arena holds it
    // and may never drop it, because the CSG primitives that could have rebuilt
    // it have been destroyed. Routed here rather than to the durable tier
    // deliberately -- see bitstreamStore.h on why a voxelized layer in the
    // waterfall is §0.4.2's failure arriving by a new route.
    //
    // ⚠️ THE ORDINARY PATH FOR VOXELIZED BYTES DOES NOT COME THROUGH HERE AT
    // ALL. It goes through SectorBitstreamStore, which is keyed by SECTOR and
    // hands the arena a whole 4x4x4 container. This case exists so that a caller
    // filing a single voxelized chunk through the chunk-keyed seam is stored
    // rather than silently dropped by a switch that did not know about it.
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

    // Warm.
    if (m_warm) {
        m_warm->put(macroIdx, data, bytes, BitstreamClass::Warm);
        ++m_counters.warmPuts;
        return;
    }

    // No warm tier, which normally means nothing produces warm bytes at all
    // (banking is off). Reaching here means the pager is banking with no cache
    // configured, so the bytes would go to the SAVE -- growing the save file with
    // density the scene already describes exactly, which is precisely what §0.4.2
    // exists to prevent. Forwarded rather than dropped, because dropping would be
    // silent, and logged once so it is not.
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
    // DURABLE FIRST. See the header: a chunk in both tiers has a warm copy that
    // predates the edit which put it in the durable one.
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

    // Not an error by itself: for a procedural chunk this is the cache saying
    // "re-evaluate it", which is the answer that makes bounding the cache safe.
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
    // Each tier means something different by this and both are right: the
    // waterfall store writes dirty packets back before releasing them, because
    // those bytes are the save; the arena simply forgets, because its bytes are a
    // cache of something the scene still describes.
    if (m_durable) m_durable->clear();
    if (m_warm)    m_warm->clear();
}

} // namespace compute::svo
