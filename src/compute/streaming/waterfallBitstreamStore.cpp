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

        if (macroIdx >= m_space.chunkCount()) return false;

        const Int3 chunk = m_space.chunkFromMacroIndex(macroIdx);
        if (!m_space.containsChunk(chunk)) return false;

        outCoord       = PacketSpace::chunkToPacket(chunk);
        outPacketIndex = m_space.packetIndex(outCoord);
        if (outPacketIndex == kInvalidPacketIndex) return false;

        outSlot = PacketSpace::chunkSlotInPacket(outCoord, chunk);
        return outSlot < kChunksPerPacket;
    }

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
            ++m_counters.spliceFailures;
            return;
        }

        ContainerStatus st = retagSingleChunk(data, bytes, slot, m_retagged);
        if (st != ContainerStatus::Ok) {
            LOG_ERROR("[WaterfallStore] chunk {} could not be retagged to slot {}: {}",
                      macroIdx, slot, toString(st));
            ++m_counters.spliceFailures;
            return;
        }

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

        const uint64_t occupancy = containerOccupancy(m_merged.data(), m_merged.size());

        Held& held = m_held[packetIndex];
        const bool firstChunkHere = (held.slots == 0);
        const uint64_t generation = held.generation + 1;

        if (!m_ram->insert(packetIndex, coord, occupancy, std::move(m_merged),
                           generation, m_tick,  0.0f,  true)) {
            LOG_ERROR("[WaterfallStore] packet {} was refused by the RAM tier; chunk {}'s density "
                      "is not stored.", packetIndex, macroIdx);
            if (firstChunkHere) m_held.erase(packetIndex);
            ++m_counters.spliceFailures;
            return;
        }

        if (firstChunkHere) {
            held.coord = coord;
            m_ram->pin(packetIndex);
        }
        held.slots |= (1ull << slot);
        held.generation = generation;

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
            return nullptr;
        }

        const std::vector<uint8_t>* payload = m_ram->peek(packetIndex);
        if (!payload) {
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

}
