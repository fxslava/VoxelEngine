#pragma once

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/svoWorldConfig.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {
    class VoxelDataProvider;
    // Half-extent in UNITS of the cascade's own grid. A cascade covers a box of roughly
    // 2*this units per axis; the exact width depends on the alignment snap below, which is
    // what buys exactness at the seam.
    //
    // ⚠️ THE SAME NUMBER SIZES THE STREAMER'S WINDOW. The vista names what is drawn and the
    // toroidal window holds what is resident, so a half-extent the window is not sized for
    // is a cascade that asks for units nothing ever streams. It is declared once, in
    // coarsePageSpace.h beside cascadeWindowOrigin(), and aliased here.
    inline constexpr uint32_t kVistaHalfExtentUnits = kClipHalfExtentUnits;

    inline constexpr uint32_t kVistaMinHalfExtentUnits = kClipMinHalfExtentUnits;

    struct VistaConfig {
        uint32_t halfExtentUnits = kVistaHalfExtentUnits;

        uint32_t lodMask = (1u << SVO_MAX_LODS) - 1u;
    };

    // A cascade's coverage, in CHUNKS, half-open [lo, hi). Boundaries are multiples of the
    // next live cascade's unit size, which is the whole trick: the box is then an exact
    // whole number of that cascade's units, so the hole it cuts up there is exactly this
    // box and cannot be a chunk out either way.
    struct VistaBox {
        int32_t lo[3] = { 0, 0, 0 };
        int32_t hi[3] = { 0, 0, 0 };
        bool    valid = false;

        bool empty() const {
            return !valid || hi[0] <= lo[0] || hi[1] <= lo[1] || hi[2] <= lo[2];
        }

        bool contains(int32_t x, int32_t y, int32_t z) const {
            return valid && x >= lo[0] && x < hi[0]
                         && y >= lo[1] && y < hi[1]
                         && z >= lo[2] && z < hi[2];
        }

        // Whole-cell containment: every chunk of [x0,x1) x ... is inside.
        bool containsRange(int32_t x0, int32_t y0, int32_t z0,
                           int32_t x1, int32_t y1, int32_t z1) const {
            return valid && x0 >= lo[0] && x1 <= hi[0]
                         && y0 >= lo[1] && y1 <= hi[1]
                         && z0 >= lo[2] && z1 <= hi[2];
        }

        uint64_t chunks() const {
            if (empty()) return 0;
            return (uint64_t)(hi[0] - lo[0]) * (uint64_t)(hi[1] - lo[1])
                                             * (uint64_t)(hi[2] - lo[2]);
        }
    };

    struct VistaStats {
        uint64_t rebuilds  = 0;
        uint64_t heldStill = 0;
        uint64_t shellsRebuilt = 0;

        uint32_t requested   = 0;
        uint32_t culledEmpty = 0;
        uint32_t culledHole  = 0;
        uint32_t culledGrid  = 0;

        uint32_t perLod[SVO_MAX_LODS] = {};

        // Per cascade, in chunks: what its box covers and what its hole gives back.
        uint64_t boxChunks[SVO_MAX_LODS]  = {};
        uint64_t holeChunks[SVO_MAX_LODS] = {};

        // The outermost live cascade's box, in chunks per axis. This is the vista's reach.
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

        void setProvider(const VoxelDataProvider* provider);
        static bool storedOccupancy(const VoxelDataProvider*, uint32_t lod, int x, int y, int z);
        void invalidate() { m_dirty = true; }
        void resetCoverage() {
            setProvider(nullptr);
            m_needed.clear();
            m_camKnown = false;
            invalidate();
        }

        bool update(float ex, float ey, float ez);

        const std::vector<NeededChunk>& needed() const { return m_needed; }

        const VistaStats& stats() const { return m_stats; }
        void resetStats() { m_stats = VistaStats{}; }

        WorldBounds unitBounds(uint32_t lod, int32_t gx, int32_t gy, int32_t gz) const;

        bool live(uint32_t lod) const {
            return lod < SVO_MAX_LODS && (m_config.lodMask & (1u << lod)) != 0;
        }

        // The cascade's coverage and its cutout, in chunks. Exposed because they are the
        // subject of the seamlessness proof: the union of (box \ hole) over live cascades
        // must be the outermost box exactly, with no chunk in two of them.
        const VistaBox& boxOf(uint32_t lod) const { return m_box[lod]; }
        const VistaBox& holeOf(uint32_t lod) const { return m_hole[lod]; }

        // The chunk the eye stands in, in the LOD0 grid. Unclamped and possibly outside it.
        bool cameraChunk(int32_t& cx, int32_t& cy, int32_t& cz) const;

        // Is this (chunk, cascade) one the vista is currently asking for? The eviction
        // queue asks so it can refuse to name it -- a queue-construction filter, not a pin.
        bool holdsUnit(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const;

    private:
        const VoxelDataProvider* m_provider = nullptr;
        uint64_t m_providerGeneration = 0;

        struct Shell {
            std::vector<uint32_t> anchors;
            VistaBox box;
            VistaBox hole;
            bool     built = false;
        };

        void computeBoxes(int32_t camCx, int32_t camCy, int32_t camCz);

        void rebuildShell(uint32_t lod);

        void publish();

        float distSqToChunk(uint32_t cx, uint32_t cy, uint32_t cz) const;

        // The unit size, in chunks, that cascade `lod`'s box boundaries must be a multiple
        // of: the NEXT LIVE coarser cascade's. Snapping to the immediate neighbour would be
        // wrong whenever that neighbour is masked off -- its box would not be a whole
        // number of the cascade that actually has to cut the hole.
        uint32_t alignmentFor(uint32_t lod) const;

        uint32_t nextLiveAbove(uint32_t lod) const;
        uint32_t nextLiveBelow(uint32_t lod) const;

        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ
                                       + (size_t)cz * m_gridX + cx);
        }

        SvoWorldConfig m_world{};
        VistaConfig    m_config;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        // ONE pitch, on all three axes. The kernels place a chunk with the X-derived
        // voxel size on every axis, so getVoxelSizeY/Z name a volume nothing occupies --
        // and a unit box built from them is a box the AST is asked the wrong question
        // about. See [[world-grid-is-x-uniform]].
        float m_chunkSpan = 0.0f;

        float m_eyeX = 0.0f, m_eyeY = 0.0f, m_eyeZ = 0.0f;
        bool  m_hasEye = false;

        int32_t m_camChunk[3] = { 0, 0, 0 };
        bool    m_camKnown    = false;

        bool m_dirty = true;

        Shell    m_shell[SVO_MAX_LODS];
        VistaBox m_box[SVO_MAX_LODS];
        VistaBox m_hole[SVO_MAX_LODS];

        OccupancyFn m_occupied;

        std::vector<NeededChunk> m_needed;

        VistaStats m_stats;
    };

}
