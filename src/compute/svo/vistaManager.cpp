#include "compute/svo/vistaManager.h"

#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace compute::svo {
    namespace {
        uint32_t ceilDivU(uint32_t a, uint32_t b) {
            return b == 0 ? 0u : (a / b) + ((a % b) ? 1u : 0u);
        }
    }

    bool VistaManager::initialize(const SvoWorldConfig& world, const VistaConfig& config) {
        destroy();

        if (world.gridX == 0 || world.gridY == 0 || world.gridZ == 0) return false;

        m_world  = world;
        m_config = config;

        m_gridX = world.gridX;
        m_gridY = world.gridY;
        m_gridZ = world.gridZ;

        m_chunkX = world.getVoxelSizeX() * SVO_PAGE_DIM;
        m_chunkY = world.getVoxelSizeY() * SVO_PAGE_DIM;
        m_chunkZ = world.getVoxelSizeZ() * SVO_PAGE_DIM;

        m_dirty = true;

        LOG_INFO("[Vista] Ready: a {}-unit sphere at every live cascade. Nothing here reads "
                 "the frustum -- the shells surround the camera, so turning it costs nothing "
                 "and only moving rebuilds anything.",
                 m_config.radiusUnits);
        return true;
    }

    void VistaManager::destroy() {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_shell[lod] = Shell{};
            m_unitKnown[lod] = false;
        }
        m_needed.clear();
        m_gridX = m_gridY = m_gridZ = 0;
        m_hasEye = false;
        m_dirty  = true;
        m_stats  = VistaStats{};
    }

    void VistaManager::setConfig(const VistaConfig& config) {
        m_config = config;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) m_shell[lod].built = false;
        invalidate();
    }

    void VistaManager::setLiveLodMask(uint32_t mask) {
        if (mask == m_config.lodMask) return;
        m_config.lodMask = mask;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) m_shell[lod].built = false;
        invalidate();
    }

    WorldBounds VistaManager::unitBounds(uint32_t lod, int32_t gx, int32_t gy, int32_t gz) const {
        WorldBounds box;
        if (lod >= SVO_MAX_LODS) return box;

        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        const int32_t cx0 = gx * span, cy0 = gy * span, cz0 = gz * span;
        const int32_t cx1 = cx0 + span, cy1 = cy0 + span, cz1 = cz0 + span;

        box.min = { m_world.worldMin.x + cx0 * m_chunkX,
                    m_world.worldMin.y + cy0 * m_chunkY,
                    m_world.worldMin.z + cz0 * m_chunkZ };
        box.max = { m_world.worldMin.x + cx1 * m_chunkX,
                    m_world.worldMin.y + cy1 * m_chunkY,
                    m_world.worldMin.z + cz1 * m_chunkZ };
        return box;
    }

    float VistaManager::distSqToChunk(uint32_t cx, uint32_t cy, uint32_t cz) const {
        if (!m_hasEye) return 0.0f;

        const float dx = m_world.worldMin.x + (cx + 0.5f) * m_chunkX - m_eyeX;
        const float dy = m_world.worldMin.y + (cy + 0.5f) * m_chunkY - m_eyeY;
        const float dz = m_world.worldMin.z + (cz + 0.5f) * m_chunkZ - m_eyeZ;
        return dx * dx + dy * dy + dz * dz;
    }

    bool VistaManager::unitOf(uint32_t lod, float wx, float wy, float wz,
                              int32_t& gx, int32_t& gy, int32_t& gz) const {
        if (lod >= SVO_MAX_LODS) return false;

        const float fx = (wx - m_world.worldMin.x) / m_chunkX;
        const float fy = (wy - m_world.worldMin.y) / m_chunkY;
        const float fz = (wz - m_world.worldMin.z) / m_chunkZ;

        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        const auto floorDiv = [span](float f) {
            const int32_t c = static_cast<int32_t>(std::floor(f));
            return (c >= 0) ? (c / span) : -(((-c) + span - 1) / span);
        };

        gx = floorDiv(fx);
        gy = floorDiv(fy);
        gz = floorDiv(fz);
        return true;
    }

    void VistaManager::rebuildShell(uint32_t lod, uint32_t inner) {
        Shell& shell = m_shell[lod];
        shell.anchors.clear();
        shell.inner = inner;
        shell.built = true;

        ++m_stats.shellsRebuilt;

        const CoarseGrid grid = coarseGridFor(m_gridX, m_gridY, m_gridZ, lod);
        if (grid.cells() == 0) return;

        const int32_t  span  = static_cast<int32_t>(coarseGroupSpan(lod));
        const int32_t  R     = static_cast<int32_t>(m_config.radiusUnits);
        const int32_t  outer2 = R * R;
        const int32_t  inner2 = static_cast<int32_t>(inner) * static_cast<int32_t>(inner);

        const int32_t ox = m_cameraUnit[lod][0];
        const int32_t oy = m_cameraUnit[lod][1];
        const int32_t oz = m_cameraUnit[lod][2];

        for (int32_t dz = -R; dz <= R; ++dz) {
            for (int32_t dy = -R; dy <= R; ++dy) {
                for (int32_t dx = -R; dx <= R; ++dx) {
                    const int32_t r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 > outer2) continue;

                    // The hole is cut to what the finer cascades ACHIEVED, not to a nominal
                    // radius. A cascade that is masked off contributes nothing to `covered`,
                    // so its share of the hole never opens and no annulus goes uncovered.
                    if (r2 <= inner2) { ++m_stats.culledInner; continue; }

                    const int32_t gx = ox + dx, gy = oy + dy, gz = oz + dz;
                    if (gx < 0 || gy < 0 || gz < 0 ||
                        gx >= (int32_t)grid.x || gy >= (int32_t)grid.y || gz >= (int32_t)grid.z) {
                        ++m_stats.culledGrid;
                        continue;
                    }

                    if (m_occupied && !m_occupied(unitBounds(lod, gx, gy, gz))) {
                        ++m_stats.culledEmpty;
                        continue;
                    }

                    const int32_t cx = gx * span, cy = gy * span, cz = gz * span;
                    if (cx >= (int32_t)m_gridX || cy >= (int32_t)m_gridY ||
                        cz >= (int32_t)m_gridZ) {
                        ++m_stats.culledGrid;
                        continue;
                    }

                    shell.anchors.push_back(macroIndex(cx, cy, cz));
                }
            }
        }
    }

    void VistaManager::publish() {
        m_needed.clear();

        uint32_t total = 0;
        m_stats.reachChunks = 0;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_stats.perLod[lod] = static_cast<uint32_t>(m_shell[lod].anchors.size());
            total += m_stats.perLod[lod];

            // Reach is what a cascade that actually emitted something covers. A shell whose
            // every unit fell inside the hole or off the grid extends nothing.
            if (m_stats.perLod[lod] > 0) m_stats.reachChunks = m_stats.coveredChunks[lod];
        }
        m_needed.reserve(total);

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            for (const uint32_t macroIdx : m_shell[lod].anchors) {
                const uint32_t cy  = macroIdx / (m_gridX * m_gridZ);
                const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
                const uint32_t cz  = rem / m_gridX;
                const uint32_t cx  = rem % m_gridX;

                m_needed.push_back({ makePageKey((int32_t)cx, (int32_t)cy, (int32_t)cz, lod),
                                     distSqToChunk(cx, cy, cz) });
            }
        }

        m_stats.requested = static_cast<uint32_t>(m_needed.size());
    }

    bool VistaManager::update(float ex, float ey, float ez) {
        if (!isReady()) return false;

        m_eyeX = ex; m_eyeY = ey; m_eyeZ = ez;
        m_hasEye = true;

        bool moved[SVO_MAX_LODS] = {};
        bool anyMoved = false;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!live(lod)) continue;

            int32_t gx = 0, gy = 0, gz = 0;
            unitOf(lod, ex, ey, ez, gx, gy, gz);

            if (!m_unitKnown[lod] ||
                gx != m_cameraUnit[lod][0] || gy != m_cameraUnit[lod][1] ||
                gz != m_cameraUnit[lod][2]) {
                m_cameraUnit[lod][0] = gx;
                m_cameraUnit[lod][1] = gy;
                m_cameraUnit[lod][2] = gz;
                m_unitKnown[lod] = true;
                moved[lod] = true;
                anyMoved = true;
            }
        }

        if (!anyMoved && !m_dirty) {
            ++m_stats.heldStill;
            return false;
        }

        // Nested dolls: walk fine to coarse carrying how far the cascades below already
        // reach, in chunks. Each shell cuts a hole exactly that big and then extends the
        // reach itself. A dead cascade extends nothing, so the next live one inherits the
        // smaller hole rather than leaving a ring nothing draws.
        uint32_t covered = 0;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_stats.coveredChunks[lod] = 0;
            m_stats.innerRadius[lod]   = 0;

            if (!live(lod)) {
                m_shell[lod].anchors.clear();
                m_shell[lod].built = false;
                continue;
            }

            const uint32_t span  = coarseGroupSpan(lod);
            const uint32_t inner = std::min(ceilDivU(covered, span), m_config.radiusUnits);

            if (m_dirty || moved[lod] || !m_shell[lod].built || m_shell[lod].inner != inner) {
                rebuildShell(lod, inner);
            }

            covered = m_config.radiusUnits * span;

            m_stats.innerRadius[lod]   = inner;
            m_stats.coveredChunks[lod] = covered;
        }

        publish();

        m_dirty = false;
        ++m_stats.rebuilds;
        return true;
    }

}
