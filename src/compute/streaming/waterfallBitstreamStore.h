#pragma once

#include "compute/streaming/packetSpace.h"
#include "compute/streaming/ramStagingCache.h"
#include "compute/svo/bitstreamStore.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::streaming {
    struct WaterfallStoreStats {
        uint32_t packetsHeld = 0;

        uint32_t chunksHeld = 0;

        uint64_t splices = 0;
        uint64_t spliceFailures = 0;
        uint64_t extractFailures = 0;

        uint64_t lostPackets = 0;

        size_t bytes = 0;
    };

    class WaterfallBitstreamStore final : public svo::IBitstreamStore {
    public:
        bool initialize(RamStagingCache* ram, const PacketSpace& space);

        void shutdown();

        bool isReady() const { return m_ram != nullptr && m_space.isValid(); }

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;

        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;

        bool has(uint32_t macroIdx) const override;
        size_t totalBytes() const override;

        void clear() override;

        uint32_t flush();

        void setTick(uint64_t tick) { m_tick = tick; }

        WaterfallStoreStats stats() const;

        std::vector<uint32_t> heldPackets() const;

    private:
        struct Held {
            PacketCoord coord{};

            uint64_t slots = 0;

            uint64_t generation = 0;
        };

        bool locate(uint32_t macroIdx, uint32_t& outPacketIndex,
                    PacketCoord& outCoord, uint32_t& outSlot) const;

        RamStagingCache* m_ram = nullptr;
        PacketSpace      m_space;

        std::unordered_map<uint32_t, Held> m_held;

        uint64_t m_tick = 0;

        mutable std::vector<uint8_t> m_extracted;
        std::vector<uint8_t>         m_retagged;
        std::vector<uint8_t>         m_merged;

        mutable WaterfallStoreStats m_counters;
    };

}
