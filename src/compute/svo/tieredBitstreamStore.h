#pragma once

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/bitstreamStore.h"

#include <cstdint>
#include <vector>

namespace compute::svo {
    struct TieredStoreStats {
        uint64_t durablePuts = 0;
        uint64_t warmPuts = 0;

        uint64_t supersededWarm = 0;

        uint64_t durableHits = 0;
        uint64_t warmHits = 0;

        uint64_t misses = 0;

        uint64_t dropped = 0;
    };

    class TieredBitstreamStore final : public IBitstreamStore {
    public:
        bool initialize(IBitstreamStore* durable, BitstreamArena* warm);
        void shutdown();

        void setDurableTier(IBitstreamStore* durable) { m_durable = durable; }

        bool isReady() const { return m_durable != nullptr || m_warm != nullptr; }

        IBitstreamStore* durableTier() const { return m_durable; }
        BitstreamArena*  warmTier() const { return m_warm; }

        TieredStoreStats stats() const { return m_counters; }

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                 BitstreamClass cls) override;

        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;

        bool has(uint32_t macroIdx) const override;

        size_t totalBytes() const override;

        void clear() override;

    private:
        IBitstreamStore* m_durable = nullptr;
        BitstreamArena*  m_warm = nullptr;

        bool m_warnedNoDurable = false;
        bool m_warnedNoWarm = false;

        mutable TieredStoreStats m_counters;
    };

}
