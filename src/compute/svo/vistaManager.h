#pragma once

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    inline constexpr uint32_t kVistaRadiusUnits = 4;

    struct VistaConfig {
        uint32_t radiusUnits = kVistaRadiusUnits;

        uint32_t lodMask = (1u << SVO_MAX_LODS) - 1u;
    };

    struct VistaStats {
        uint64_t rebuilds  = 0;
        uint64_t heldStill = 0;
        uint64_t shellsRebuilt = 0;

        uint32_t requested   = 0;
        uint32_t culledEmpty = 0;
        uint32_t culledInner = 0;
        uint32_t culledGrid  = 0;

        uint32_t perLod[SVO_MAX_LODS]        = {};
        uint32_t innerRadius[SVO_MAX_LODS]   = {};
        uint32_t coveredChunks[SVO_MAX_LODS] = {};

        uint32_t reachChunks = 0;
    };

    class VistaManager {
    public:
        using OccupancyFn = std::function<bool(const WorldBounds&)>;

        bool initialize(const SvoWorldConfig& world, const VistaConfig& config = {});
        void destroy();

        bool isReady() const { return m_gridX != 0 && m_gridY != 0 && m_gridZ != 0; }

        void setConfig(const VistaConfig& config);
        const VistaConfig& config() const { return m_config; }

        void setLiveLodMask(uint32_t mask);

        void setOccupancy(OccupancyFn fn) { m_occupied = std::move(fn); invalidate(); }

        void invalidate() { m_dirty = true; }

        bool update(float ex, float ey, float ez);

        const std::vector<NeededChunk>& needed() const { return m_needed; }

        const VistaStats& stats() const { return m_stats; }
        void resetStats() { m_stats = VistaStats{}; }

        WorldBounds unitBounds(uint32_t lod, int32_t gx, int32_t gy, int32_t gz) const;

        bool live(uint32_t lod) const {
            return lod < SVO_MAX_LODS && (m_config.lodMask & (1u << lod)) != 0;
        }

    private:
        struct Shell {
            std::vector<uint32_t> anchors;
            uint32_t inner = 0;
            bool     built = false;
        };

        void rebuildShell(uint32_t lod, uint32_t inner);

        void publish();

        float distSqToChunk(uint32_t cx, uint32_t cy, uint32_t cz) const;

        bool unitOf(uint32_t lod, float wx, float wy, float wz,
                    int32_t& gx, int32_t& gy, int32_t& gz) const;

        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ
                                       + (size_t)cz * m_gridX + cx);
        }

        SvoWorldConfig m_world{};
        VistaConfig    m_config;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        float m_chunkX = 0.0f, m_chunkY = 0.0f, m_chunkZ = 0.0f;

        float m_eyeX = 0.0f, m_eyeY = 0.0f, m_eyeZ = 0.0f;
        bool  m_hasEye = false;

        bool m_dirty = true;

        Shell   m_shell[SVO_MAX_LODS];
        int32_t m_cameraUnit[SVO_MAX_LODS][3] = {};
        bool    m_unitKnown[SVO_MAX_LODS]     = {};

        OccupancyFn m_occupied;

        std::vector<NeededChunk> m_needed;

        VistaStats m_stats;
    };

}
