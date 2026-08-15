#include "compute/streaming/waterfallBitstreamStore.h"

#include "compute/streaming/packetContainer.h"
#include "core/logger.h"

#include <algorithm>

namespace compute::streaming {

    bool WaterfallBitstreamStore::initialize(RamStagingCache* ram, const PacketSpace& space) {
        shutdown();

        if (!ram || !ram->isReady()) {
            LOG_ERROR("[WaterfallStore] the RAM staging tier is not up; the store cannot be backed by it");
            return false;
        }
        if (!space.isValid()) {
            LOG_ERROR("[WaterfallStore] the packet space is not valid; every macro index would "
                      "resolve to the wrong packet");
            return false;
        }

        m_ram   = ram;
        m_space = space;
        return true;
    }

    void WaterfallBitstreamStore::shutdown() {
        clear();

        m_ram = nullptr;
        m_space = PacketSpace{};

        m_extracted.clear();
        m_retagged.clear();
        m_merged.clear();
    }

    bool WaterfallBitstreamStore::locate(uint32_t macroIdx, uint32_t& outPacketIndex,
                                         PacketCoord& outCoord, uint32_t& outSlot) const {
        if (!isReady()) return false;

        // The RANGE CHECK COMES FIRST, and it is not redundant with
        // containsChunk() below. chunkFromMacroIndex() is documented as
        // undefined for an out-of-range index and in practice it wraps -- so an
        // index past the end of the world decomposes into a perfectly valid
        // chunk somewhere else, and the store would file a chunk it does not own
        // over one it does.
        if (macroIdx >= m_space.chunkCount()) return false;

        const Int3 chunk = m_space.chunkFromMacroIndex(macroIdx);
        if (!m_space.containsChunk(chunk)) return false;

        outCoord       = PacketSpace::chunkToPacket(chunk);
        outPacketIndex = m_space.packetIndex(outCoord);
        if (outPacketIndex == kInvalidPacketIndex) return false;

        outSlot = PacketSpace::chunkSlotInPacket(outCoord, chunk);
        return outSlot < kChunksPerPacket;
    }

    // =======================================================================
    // THE SPLICE
    //
    // Four steps and none of them decodes. The one that is easy to leave out is
    // the retag: the encoder was handed one chunk and an occupancy of zero,
    // which means "dense", so the container it produced says slot 0 whatever
    // cell of the world the chunk came from. See retagSingleChunk().
    // =======================================================================
    void WaterfallBitstreamStore::put(uint32_t macroIdx, const uint8_t* data, size_t bytes) {
        uint32_t packetIndex = kInvalidPacketIndex;
        uint32_t slot = 0;
        PacketCoord coord{};

        if (!locate(macroIdx, packetIndex, coord, slot)) {
            LOG_ERROR("[WaterfallStore] chunk {} is outside the packet space; its density is dropped.",
                      macroIdx);
            ++m_counters.spliceFailures;
            return;
        }
        if (!data || bytes == 0) {
            // An empty encode is not a chunk of air -- an all-air chunk still
            // produces a container with a zero-length block. Nothing to splice
            // and nothing that could be meant by it.
            ++m_counters.spliceFailures;
            return;
        }

        // --- 1. this chunk's container, wearing its real slot ----------------
        ContainerStatus st = retagSingleChunk(data, bytes, slot, m_retagged);
        if (st != ContainerStatus::Ok) {
            LOG_ERROR("[WaterfallStore] chunk {} could not be retagged to slot {}: {}",
                      macroIdx, slot, toString(st));
            ++m_counters.spliceFailures;
            return;
        }

        // --- 2. the packet as it stands --------------------------------------
        //
        // Read under no lock and consumed immediately: the merge below copies
        // every byte out of it before returning, and the store's own pin is
        // what stops an update() on another thread from freeing it underneath.
        // A packet this store has never written to has no pin yet -- and also
        // no bytes of ours in it, so peek() returning null is the ordinary
        // first-edit-in-a-region path rather than a loss.
        const std::vector<uint8_t>* base = m_ram->peek(packetIndex);

        st = mergeContainers(base ? base->data() : nullptr,
                             base ? base->size() : 0,
                             m_retagged.data(), m_retagged.size(),
                             m_merged);
        if (st != ContainerStatus::Ok) {
            LOG_ERROR("[WaterfallStore] chunk {} could not be spliced into packet {}: {}",
                      macroIdx, packetIndex, toString(st));
            ++m_counters.spliceFailures;
            return;
        }

        // --- 3. back into the tier -------------------------------------------
        //
        // The occupancy handed over is the MERGED container's, not the store's
        // own slot set: a packet read off disk may carry chunks somebody else
        // produced, and the cache's occupancy has to describe the payload it is
        // holding rather than the subset this store is responsible for. `slots`
        // below is the other question -- which of them are ours to release.
        const uint64_t occupancy = containerOccupancy(m_merged.data(), m_merged.size());

        Held& held = m_held[packetIndex];
        const bool firstChunkHere = (held.slots == 0);
        const uint64_t generation = held.generation + 1;

        if (!m_ram->insert(packetIndex, coord, occupancy, std::move(m_merged),
                           generation, m_tick, /*distance*/ 0.0f, /*dirty*/ true)) {
            // The only refusal insert() has is a payload larger than the whole
            // budget, which for a 64-chunk container means the budget is
            // misconfigured rather than that this chunk is unusual. The index is
            // left describing what the tier actually holds -- so a packet whose
            // first chunk was refused is not left claimed with nothing in it.
            LOG_ERROR("[WaterfallStore] packet {} was refused by the RAM tier; chunk {}'s density "
                      "is not stored.", packetIndex, macroIdx);
            if (firstChunkHere) m_held.erase(packetIndex);
            ++m_counters.spliceFailures;
            return;
        }

        // --- 4. the pin, AFTER the insert ------------------------------------
        //
        // ⚠️ ORDER, AND IT IS NOT THE INTUITIVE ONE. RamStagingCache::pin() is a
        // no-op on a packet it has no entry for, so pinning ahead of the first
        // insert pins nothing at all -- and the store then believes it is
        // protected while the budget pass is free to take the packet. The pin
        // has to follow the call that creates the entry.
        //
        // Taken once, on the first chunk this store puts into the packet, and
        // held until clear(). See the header: get() has no way to say "on disk,
        // ask again", so an evictable packet makes a sculpted chunk read back as
        // never authored.
        if (firstChunkHere) {
            held.coord = coord;
            m_ram->pin(packetIndex);
        }
        held.slots |= (1ull << slot);
        held.generation = generation;

        // insert() moved from it; a moved-from vector is valid but unspecified,
        // and this one is reused on the next splice.
        m_merged.clear();
        ++m_counters.splices;
    }

    const std::vector<uint8_t>* WaterfallBitstreamStore::get(uint32_t macroIdx) const {
        uint32_t packetIndex = kInvalidPacketIndex;
        uint32_t slot = 0;
        PacketCoord coord{};

        if (!locate(macroIdx, packetIndex, coord, slot)) return nullptr;

        const auto it = m_held.find(packetIndex);
        if (it == m_held.end() || (it->second.slots & (1ull << slot)) == 0) {
            // Never encoded. The ordinary answer for the overwhelming majority
            // of the world, which is procedural and is rebuilt rather than
            // stored.
            return nullptr;
        }

        const std::vector<uint8_t>* payload = m_ram->peek(packetIndex);
        if (!payload) {
            // The store believes it owns a chunk in a packet that is not there.
            // With the pin discipline this cannot happen; it is counted rather
            // than asserted so a shipping build degrades, and it is loud because
            // the degradation is a user's sculpt turning back into terrain.
            LOG_ERROR("[WaterfallStore] packet {} holds chunk {} but is not resident -- the chunk "
                      "will be reported as never authored.", packetIndex, macroIdx);
            ++m_counters.lostPackets;
            return nullptr;
        }

        const ContainerStatus st = extractChunk(payload->data(), payload->size(), slot, m_extracted);
        if (st != ContainerStatus::Ok) {
            LOG_ERROR("[WaterfallStore] chunk {} could not be lifted out of packet {}: {}",
                      macroIdx, packetIndex, toString(st));
            ++m_counters.extractFailures;
            return nullptr;
        }
        return &m_extracted;
    }

    bool WaterfallBitstreamStore::has(uint32_t macroIdx) const {
        uint32_t packetIndex = kInvalidPacketIndex;
        uint32_t slot = 0;
        PacketCoord coord{};

        if (!locate(macroIdx, packetIndex, coord, slot)) return false;

        const auto it = m_held.find(packetIndex);
        return it != m_held.end() && (it->second.slots & (1ull << slot)) != 0;
    }

    size_t WaterfallBitstreamStore::totalBytes() const {
        size_t total = 0;
        for (const auto& [packetIndex, held] : m_held) {
            (void)held;
            total += m_ram ? m_ram->payloadBytes(packetIndex) : 0;
        }
        return total;
    }

    // =======================================================================
    // GIVING THE PACKETS BACK
    //
    // The pin goes first, then the release, and the release is a REQUEST: a
    // dirty packet does not vanish, it moves to Writing and its bytes stay
    // counted until the write-back lands. That is the tier's contract and it is
    // the right one here -- these payloads are the save format, and dropping
    // them because the store was torn down would lose whatever the user had
    // sculpted since the last flush.
    //
    // So this is "stop holding", not "throw away". A caller that genuinely
    // means throw away -- a world wipe, where the packets describe a grid that
    // no longer exists -- follows it with RamStagingCache::clear().
    // =======================================================================
    void WaterfallBitstreamStore::clear() {
        if (m_ram) {
            for (const auto& [packetIndex, held] : m_held) {
                (void)held;
                m_ram->unpin(packetIndex);
                m_ram->release(packetIndex);
            }
        }
        m_held.clear();
    }

    uint32_t WaterfallBitstreamStore::flush() {
        return m_ram ? m_ram->flushAllDirty() : 0u;
    }

    WaterfallStoreStats WaterfallBitstreamStore::stats() const {
        WaterfallStoreStats out = m_counters;

        out.packetsHeld = static_cast<uint32_t>(m_held.size());
        out.chunksHeld  = 0;
        out.bytes       = 0;

        for (const auto& [packetIndex, held] : m_held) {
            // popcount without an intrinsic host and device spell differently,
            // matching voxelOccupancyCount(). Runs per packet, never per voxel.
            uint64_t slots = held.slots;
            while (slots) {
                slots &= slots - 1;
                ++out.chunksHeld;
            }
            out.bytes += m_ram ? m_ram->payloadBytes(packetIndex) : 0;
        }
        return out;
    }

    std::vector<uint32_t> WaterfallBitstreamStore::heldPackets() const {
        std::vector<uint32_t> out;
        out.reserve(m_held.size());
        for (const auto& [packetIndex, held] : m_held) {
            (void)held;
            out.push_back(packetIndex);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

} // namespace compute::streaming
