#include "compute/svo/sectorBitstreamStore.h"

#include "compute/streaming/packetContainer.h"
#include "compute/streaming/voxelPacket.h"   // popcount64
#include "core/logger.h"

#include <algorithm>

namespace compute::svo {

    using compute::streaming::ContainerStatus;

    // A sector holds 64 pages and a packet holds 64 chunks, and the two 4x4x4
    // divisions have to be the same one or a container's occupancy word addresses
    // a different set of cells from the one the store thinks it does. Asserted
    // rather than assumed, because the two constants live in different namespaces
    // for good reasons and nothing else would notice them drifting.
    static_assert(kPagesPerSector == compute::streaming::kChunksPerPacket,
                  "the sector and the codec container must agree on 64");
    static_assert(kSectorEdge == compute::streaming::kChunksPerPacketEdge,
                  "the sector and the packet must agree on 4x4x4");

    bool SectorBitstreamStore::initialize(BitstreamArena* pool, const CascadeSectorSpace* space) {
        if (!pool || !space || !space->isValid()) {
            LOG_ERROR("[SectorBitstreamStore] Refusing to initialise without both a pool and a "
                      "valid sector space: every put would be voxelized density discarded.");
            return false;
        }

        m_pool = pool;
        m_space = space;
        m_sectors.clear();
        m_counters = SectorStoreStats{};

        LOG_INFO("[SectorBitstreamStore] Ready: {} sectors addressable across {} cascades.",
                 space->totalSectors(), SVO_MAX_LODS);
        return true;
    }

    void SectorBitstreamStore::shutdown() {
        // The POOL is not cleared here. It is the caller's, it may be shared, and
        // its own teardown is where the bytes go back -- the same
        // pointers-not-ownership discipline TieredBitstreamStore documents.
        m_sectors.clear();
        m_counters = SectorStoreStats{};
        m_pool = nullptr;
        m_space = nullptr;
    }

    // --- Writing ---

    bool SectorBitstreamStore::putSector(uint32_t lod, uint32_t sectorIndex,
                                         const uint8_t* container, size_t bytes,
                                         BitstreamClass cls) {
        if (!isReady() || !container || bytes == 0) { ++m_counters.rejects; return false; }

        const SectorSpace* space = m_space->cascade(lod);
        if (!space || sectorIndex >= space->sectorCount()) {
            LOG_ERROR("[SectorBitstreamStore] Sector {} of LOD{} is outside the grid; refusing "
                      "{} bytes of density nothing can rebuild.", sectorIndex, lod, bytes);
            ++m_counters.rejects;
            return false;
        }

        const uint32_t key = makeSectorKey(lod, sectorIndex);
        if (key == kInvalidSector) { ++m_counters.rejects; return false; }

        const uint64_t incoming = compute::streaming::containerOccupancy(container, bytes);

        // EVERY INCOMING SLOT MUST EXIST IN THIS CASCADE'S GRID. An edge sector
        // legitimately addresses cells past the maximum corner (sectorSpace.h's
        // ceil), and a container claiming one of those would be stored, found by
        // hasPage() for a page that does not exist, and handed to the decoder with
        // a destination page index of UINT32_MAX. Checked here because this is the
        // last point at which the grid is still in scope.
        const uint64_t valid = space->validSlotMask(sectorIndex);
        if ((incoming & ~valid) != 0) {
            LOG_ERROR("[SectorBitstreamStore] Sector {} of LOD{} was handed slots outside the "
                      "grid (occupancy {:#x}, valid {:#x}); refusing it.",
                      sectorIndex, lod, incoming, valid);
            ++m_counters.rejects;
            return false;
        }

        auto it = m_sectors.find(key);
        const bool exists = (it != m_sectors.end());

        const uint8_t* base = nullptr;
        size_t baseBytes = 0;
        if (exists) {
            // The existing bytes, out of the pool's scratch. Read fully into the
            // merge below BEFORE anything touches the pool again -- get()'s view is
            // only valid until the next call, and put() is the next call.
            if (const std::vector<uint8_t>* held = m_pool->get(key)) {
                base = held->data();
                baseBytes = held->size();
            }
        }

        const ContainerStatus status = base
            ? compute::streaming::mergeContainers(base, baseBytes, container, bytes, m_merged)
            : compute::streaming::mergeContainers(nullptr, 0, container, bytes, m_merged);

        if (status != ContainerStatus::Ok) {
            // FormatMismatch is the codec bypass meeting bytes written the other
            // way round. Named explicitly because the fix is procedural rather
            // than in the code: L2 must be re-baked under one format.
            LOG_ERROR("[SectorBitstreamStore] Sector {} of LOD{} failed to splice ({}); "
                      "{} bytes of voxelized density are being dropped.{}",
                      sectorIndex, lod, compute::streaming::toString(status), bytes,
                      status == ContainerStatus::FormatMismatch
                          ? " The sector already holds containers in the other codec format --"
                            " re-bake the layer with the bypass in one position."
                          : "");
            ++m_counters.mergeFailures;
            ++m_counters.rejects;
            return false;
        }
        if (base) ++m_counters.merges;

        m_pool->put(key, m_merged.data(), m_merged.size(), cls);

        const uint64_t merged = compute::streaming::containerOccupancy(m_merged.data(),
                                                                      m_merged.size());

        SectorEntry& entry = m_sectors[key];
        const uint32_t before = static_cast<uint32_t>(compute::streaming::popcount64(entry.occupancy));
        if (!exists) ++m_counters.sectors[lod];

        entry.occupancy = merged;
        entry.cls = cls;

        const uint32_t after = static_cast<uint32_t>(compute::streaming::popcount64(merged));
        m_counters.pages[lod] += (after - before);

        ++m_counters.sectorPuts;
        m_counters.chunksStored += static_cast<uint32_t>(compute::streaming::popcount64(incoming));
        return true;
    }

    // --- Reading ---

    const std::vector<uint8_t>* SectorBitstreamStore::getSector(uint32_t lod,
                                                               uint32_t sectorIndex) const {
        if (!isReady()) return nullptr;

        const uint32_t key = makeSectorKey(lod, sectorIndex);
        if (key == kInvalidSector || m_sectors.find(key) == m_sectors.end()) {
            ++m_counters.sectorMisses;
            return nullptr;
        }

        const std::vector<uint8_t>* held = m_pool->get(key);
        if (!held) {
            // The mirror says the sector is here and the pool disagrees. For a
            // Voxelized entry that cannot happen by eviction (the arena never drops
            // one), so it means the mirror has drifted -- which validate() exists
            // to catch and which is worth a line rather than a silent miss,
            // because the consequence is a voxelized chunk coming back as air.
            LOG_ERROR("[SectorBitstreamStore] Sector {} of LOD{} is in the mirror and not in "
                      "the pool. The mirror has drifted; run validate().", sectorIndex, lod);
            ++m_counters.sectorMisses;
            return nullptr;
        }

        ++m_counters.sectorHits;
        return held;
    }

    bool SectorBitstreamStore::hasSector(uint32_t lod, uint32_t sectorIndex) const {
        const uint32_t key = makeSectorKey(lod, sectorIndex);
        return key != kInvalidSector && m_sectors.find(key) != m_sectors.end();
    }

    void SectorBitstreamStore::collectSectors(std::vector<uint32_t>& outKeys) const {
        outKeys.clear();
        outKeys.reserve(m_sectors.size());
        for (const auto& [key, entry] : m_sectors) {
            (void)entry;
            outKeys.push_back(key);
        }
    }

    void SectorBitstreamStore::reclassify(BitstreamClass cls) {
        if (!isReady()) return;
        for (auto& [key, entry] : m_sectors) {
            entry.cls = cls;
            m_pool->setClass(key, cls);
        }
    }

    void SectorBitstreamStore::notePoolEvicted(uint32_t key) {
        // Not ours. The pool is shared with the chunk-keyed tier and an eviction
        // there names a macro index, which has no sector-key tag -- see
        // sectorSpace.h on why the two spaces are disjoint by construction.
        if (!isSectorKey(key)) return;

        const auto it = m_sectors.find(key);
        if (it == m_sectors.end()) return;

        const uint32_t lod = sectorKeyLod(key);
        if (lod < SVO_MAX_LODS) {
            const uint32_t pages =
                static_cast<uint32_t>(compute::streaming::popcount64(it->second.occupancy));
            m_counters.pages[lod] -= std::min(m_counters.pages[lod], pages);
            if (m_counters.sectors[lod] > 0) --m_counters.sectors[lod];
        }

        m_sectors.erase(it);
        ++m_counters.poolEvictions;
    }

    uint64_t SectorBitstreamStore::occupancyOf(uint32_t lod, uint32_t sectorIndex) const {
        const uint32_t key = makeSectorKey(lod, sectorIndex);
        if (key == kInvalidSector) return 0;

        const auto it = m_sectors.find(key);
        return it == m_sectors.end() ? 0 : it->second.occupancy;
    }

    bool SectorBitstreamStore::hasPage(uint32_t lod, uint32_t pageIndex) const {
        if (!isReady()) return false;

        // The cheap rejection first: in a world nothing has voxelized this is every
        // call, and it costs a load and a compare rather than a hash.
        if (!cascadeHasAny(lod)) return false;

        const SectorSpace* space = m_space->cascade(lod);
        if (!space) return false;

        const uint32_t sector = space->sectorOf(pageIndex);
        if (sector == kInvalidSector) return false;

        const uint32_t slot = space->slotOf(pageIndex);
        if (slot >= kPagesPerSector) return false;

        return (occupancyOf(lod, sector) & (1ull << slot)) != 0;
    }

    bool SectorBitstreamStore::extractPage(uint32_t lod, uint32_t pageIndex,
                                           std::vector<uint8_t>& out) const {
        out.clear();
        if (!hasPage(lod, pageIndex)) return false;

        const SectorSpace* space = m_space->cascade(lod);
        const uint32_t sector = space->sectorOf(pageIndex);
        const uint32_t slot   = space->slotOf(pageIndex);

        const std::vector<uint8_t>* held = getSector(lod, sector);
        if (!held) return false;

        const ContainerStatus status =
            compute::streaming::extractChunk(held->data(), held->size(), slot, out);
        if (status != ContainerStatus::Ok) {
            LOG_ERROR("[SectorBitstreamStore] Could not lift slot {} out of sector {} of LOD{} "
                      "({}).", slot, sector, lod, compute::streaming::toString(status));
            out.clear();
            return false;
        }

        ++m_counters.pageExtracts;
        return true;
    }

    // --- Invalidation ---

    bool SectorBitstreamStore::erasePage(uint32_t lod, uint32_t pageIndex) {
        if (!hasPage(lod, pageIndex)) return false;

        const SectorSpace* space = m_space->cascade(lod);
        const uint32_t sector = space->sectorOf(pageIndex);
        const uint32_t slot   = space->slotOf(pageIndex);
        const uint32_t key    = makeSectorKey(lod, sector);

        const std::vector<uint8_t>* held = m_pool->get(key);
        if (!held) return false;

        std::vector<uint8_t> without;
        const ContainerStatus status =
            compute::streaming::removeChunk(held->data(), held->size(), slot, without);
        if (status != ContainerStatus::Ok) return false;

        auto it = m_sectors.find(key);
        if (it == m_sectors.end()) return false;

        const uint64_t remaining =
            compute::streaming::containerOccupancy(without.data(), without.size());

        if (remaining == 0) {
            // The last slot went. Drop the entry rather than storing an empty
            // container: an empty one is bytes and a hash entry saying "nothing
            // here", which is what absence already says for free.
            m_pool->erase(key);
            m_sectors.erase(it);
            --m_counters.sectors[lod];
        } else {
            m_pool->put(key, without.data(), without.size(), it->second.cls);
            it->second.occupancy = remaining;
        }

        --m_counters.pages[lod];
        ++m_counters.pageErases;
        return true;
    }

    void SectorBitstreamStore::clear() {
        if (!isReady()) return;

        // Only OUR keys. The pool may be shared with the chunk-keyed tier, whose
        // entries are somebody's save file -- §0.12.11's bug is what happens when a
        // wipe reaches further than the indices it invalidated.
        for (const auto& [key, entry] : m_sectors) {
            (void)entry;
            m_pool->erase(key);
        }

        m_sectors.clear();
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_counters.sectors[lod] = 0;
            m_counters.pages[lod] = 0;
        }
    }

    bool SectorBitstreamStore::validate() const {
        if (!isReady()) return true;

        bool ok = true;
        uint32_t sectors[SVO_MAX_LODS] = {};
        uint32_t pages[SVO_MAX_LODS]   = {};

        for (const auto& [key, entry] : m_sectors) {
            const uint32_t lod = sectorKeyLod(key);
            const uint32_t sectorIndex = sectorKeyIndex(key);
            if (lod >= SVO_MAX_LODS) {
                LOG_ERROR("[SectorBitstreamStore] key {:#x} names cascade {}.", key, lod);
                ok = false;
                continue;
            }

            ++sectors[lod];
            pages[lod] += static_cast<uint32_t>(compute::streaming::popcount64(entry.occupancy));

            // The mirror against the bytes themselves. This is the check that
            // matters: a mirror agreeing with a counter it derived from proves
            // nothing.
            const std::vector<uint8_t>* held = m_pool->get(key);
            if (!held) {
                LOG_ERROR("[SectorBitstreamStore] sector {} of LOD{} is mirrored and absent "
                          "from the pool.", sectorIndex, lod);
                ok = false;
                continue;
            }

            const uint64_t real = compute::streaming::containerOccupancy(held->data(),
                                                                        held->size());
            if (real != entry.occupancy) {
                LOG_ERROR("[SectorBitstreamStore] sector {} of LOD{}: mirror says {:#x}, the "
                          "container says {:#x}.", sectorIndex, lod, entry.occupancy, real);
                ok = false;
            }

            const SectorSpace* space = m_space->cascade(lod);
            if (space && (real & ~space->validSlotMask(sectorIndex)) != 0) {
                LOG_ERROR("[SectorBitstreamStore] sector {} of LOD{} holds slots outside the "
                          "grid.", sectorIndex, lod);
                ok = false;
            }
        }

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (m_counters.sectors[lod] != sectors[lod]) {
                LOG_ERROR("[SectorBitstreamStore] LOD{} sector count is {} but should be {}.",
                          lod, m_counters.sectors[lod], sectors[lod]);
                ok = false;
            }
            if (m_counters.pages[lod] != pages[lod]) {
                LOG_ERROR("[SectorBitstreamStore] LOD{} page count is {} but should be {}.",
                          lod, m_counters.pages[lod], pages[lod]);
                ok = false;
            }
        }

        return ok;
    }

} // namespace compute::svo
