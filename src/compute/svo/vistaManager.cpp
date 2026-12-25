#include "compute/svo/vistaManager.h"

#include "compute/svo/voxelizeFootprint.h"
#include "compute/svo/terrainStore.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace compute::svo {
    namespace {
        // Round toward -inf / +inf to a multiple of m. Integer, signed, and correct for
        // negatives: a divide truncates toward zero, which folds chunk -1 and chunk 0 into
        // the same cell and puts a seam through the world axis.
        int32_t floorTo(int32_t v, int32_t m) {
            if (m <= 1) return v;
            const int32_t q = (v >= 0) ? (v / m) : -(((-v) + m - 1) / m);
            return q * m;
        }

        int32_t ceilTo(int32_t v, int32_t m) {
            if (m <= 1) return v;
            return floorTo(v + m - 1, m);
        }
    }

    bool VistaManager::initialize(const SvoWorldConfig& world, const VistaConfig& config) {
        destroy();

        if (world.gridX == 0 || world.gridY == 0 || world.gridZ == 0) return false;

        m_world  = world;
        m_config = config;
        m_config.halfExtentUnits = std::max(kVistaMinHalfExtentUnits, m_config.halfExtentUnits);

        m_gridX = world.gridX;
        m_gridY = world.gridY;
        m_gridZ = world.gridZ;

        m_chunkSpan = voxelizePageSpan(world, 0);
        if (!(m_chunkSpan > 0.0f)) return false;

        m_dirty = true;

        LOG_INFO("[Vista] Ready: nested clipping CUBES, half-extent {} units at every live "
                 "cascade. Every box and every hole is an exact whole number of the next live "
                 "cascade's units, so a cascade's cutout IS the box below it -- there is no "
                 "curved boundary for a chunk to fall through. Nothing here reads the frustum.",
                 m_config.halfExtentUnits);
        return true;
    }

    void VistaManager::destroy() {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_shell[lod] = Shell{};
            m_box[lod]   = VistaBox{};
            m_hole[lod]  = VistaBox{};
        }
        m_needed.clear();
        m_provider = nullptr;
        m_providerGeneration = 0;
        m_gridX = m_gridY = m_gridZ = 0;
        m_hasEye  = false;
        m_camKnown = false;
        m_dirty   = true;
        m_stats   = VistaStats{};
    }

    // Both the camera sweep and the render traversal ask about exactly
    // the same unit. The positive owner on a face, edge or corner can
    // create a crossing in the last cell of an otherwise empty brick.
    bool VistaManager::storedOccupancy(const VoxelDataProvider* provider, uint32_t lod, int x, int y, int z) {
        if (!provider) return false;
        if (provider->contains({lod,x,y,z})) return true;
        const auto& terrain = provider->terrain();
        if (!terrain.generation()) return false;
        for (int h = 0; h < 8; ++h)
            if (terrain.occupied({lod,x+(h&1),y+((h>>2)&1),z+((h>>1)&1)})) return true;
        return false;
    }

    void VistaManager::setProvider(const VoxelDataProvider* provider) {
        if (m_provider == provider) return;
        m_provider = provider;
        m_providerGeneration = 0;
        invalidate();
    }

    void VistaManager::setConfig(const VistaConfig& config) {
        m_config = config;
        m_config.halfExtentUnits = std::max(kVistaMinHalfExtentUnits, m_config.halfExtentUnits);
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) m_shell[lod].built = false;
        invalidate();
    }

    void VistaManager::setLiveLodMask(uint32_t mask) {
        if (mask == m_config.lodMask) return;
        m_config.lodMask = mask;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) m_shell[lod].built = false;
        invalidate();
    }

    uint32_t VistaManager::nextLiveAbove(uint32_t lod) const {
        for (uint32_t up = lod + 1u; up < SVO_MAX_LODS; ++up) {
            if (live(up)) return up;
        }
        return SVO_MAX_LODS;
    }

    uint32_t VistaManager::nextLiveBelow(uint32_t lod) const {
        for (uint32_t down = lod; down-- > 0; ) {
            if (live(down)) return down;
        }
        return SVO_MAX_LODS;
    }

    uint32_t VistaManager::alignmentFor(uint32_t lod) const {
        const uint32_t above = nextLiveAbove(lod);

        // The coarsest live cascade has nobody to cut a hole for it, so it need only be a
        // whole number of its own units.
        if (above >= SVO_MAX_LODS) return coarseGroupSpan(lod);

        return coarseGroupSpan(above);
    }

    WorldBounds VistaManager::unitBounds(uint32_t lod, int32_t gx, int32_t gy, int32_t gz) const {
        WorldBounds box;
        if (lod >= SVO_MAX_LODS) return box;

        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        const int32_t cx0 = gx * span, cy0 = gy * span, cz0 = gz * span;
        const int32_t cx1 = cx0 + span, cy1 = cy0 + span, cz1 = cz0 + span;

        box.min = { m_world.worldMin.x + cx0 * m_chunkSpan,
                    m_world.worldMin.y + cy0 * m_chunkSpan,
                    m_world.worldMin.z + cz0 * m_chunkSpan };
        box.max = { m_world.worldMin.x + cx1 * m_chunkSpan,
                    m_world.worldMin.y + cy1 * m_chunkSpan,
                    m_world.worldMin.z + cz1 * m_chunkSpan };
        return box;
    }

    float VistaManager::distSqToChunk(uint32_t cx, uint32_t cy, uint32_t cz) const {
        if (!m_hasEye) return 0.0f;

        const float dx = m_world.worldMin.x + (cx + 0.5f) * m_chunkSpan - m_eyeX;
        const float dy = m_world.worldMin.y + (cy + 0.5f) * m_chunkSpan - m_eyeY;
        const float dz = m_world.worldMin.z + (cz + 0.5f) * m_chunkSpan - m_eyeZ;
        return dx * dx + dy * dy + dz * dz;
    }

    bool VistaManager::cameraChunk(int32_t& cx, int32_t& cy, int32_t& cz) const {
        if (!m_camKnown) return false;
        cx = m_camChunk[0]; cy = m_camChunk[1]; cz = m_camChunk[2];
        return true;
    }

    bool VistaManager::holdsUnit(uint32_t lod, int32_t cx, int32_t cy, int32_t cz) const {
        if (lod >= SVO_MAX_LODS || !live(lod)) return false;

        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        // The key names the unit's ANCHOR chunk, so snap back to the unit before asking.
        const int32_t ax = floorTo(cx, span);
        const int32_t ay = floorTo(cy, span);
        const int32_t az = floorTo(cz, span);

        if (!m_box[lod].containsRange(ax, ay, az, ax + span, ay + span, az + span)) return false;

        // Inside the cutout is the finer cascade's job, not this one's.
        return !m_hole[lod].containsRange(ax, ay, az, ax + span, ay + span, az + span);
    }

    void VistaManager::computeBoxes(int32_t camCx, int32_t camCy, int32_t camCz) {
        const int32_t cam[3] = { camCx, camCy, camCz };

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_box[lod]  = VistaBox{};
            m_hole[lod] = VistaBox{};

            if (!live(lod)) continue;

            const int32_t span  = static_cast<int32_t>(coarseGroupSpan(lod));
            const int32_t half  = static_cast<int32_t>(m_config.halfExtentUnits) * span;
            const int32_t align = static_cast<int32_t>(alignmentFor(lod));

            VistaBox box;
            for (uint32_t axis = 0; axis < 3; ++axis) {
                box.lo[axis] = floorTo(cam[axis] - half, align);
                box.hi[axis] = ceilTo (cam[axis] + half, align);
            }
            box.valid = true;
            m_box[lod] = box;
        }

        // The cutout of a cascade is EXACTLY the box of the next live cascade below it --
        // not a rounded copy of it, the same integers. That is the whole of the
        // seamlessness argument: the two sets are complementary by construction rather
        // than by two calculations agreeing.
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!live(lod)) continue;

            const uint32_t below = nextLiveBelow(lod);
            if (below >= SVO_MAX_LODS) continue;

            m_hole[lod] = m_box[below];
        }
    }

    void VistaManager::rebuildShell(uint32_t lod) {
        Shell& shell = m_shell[lod];
        shell.anchors.clear();
        shell.box   = m_box[lod];
        shell.hole  = m_hole[lod];
        shell.built = true;

        ++m_stats.shellsRebuilt;

        if (m_box[lod].empty()) return;

        const CoarseGrid grid = coarseGridFor(m_gridX, m_gridY, m_gridZ, lod);
        if (grid.cells() == 0) return;

        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        const VistaBox& box  = m_box[lod];
        const VistaBox& hole = m_hole[lod];

        // The box is a whole number of this cascade's units by construction, so this walk
        // is over units and never over a partial one.
        for (int32_t cz = box.lo[2]; cz < box.hi[2]; cz += span) {
            for (int32_t cy = box.lo[1]; cy < box.hi[1]; cy += span) {
                for (int32_t cx = box.lo[0]; cx < box.hi[0]; cx += span) {
                    if (hole.containsRange(cx, cy, cz, cx + span, cy + span, cz + span)) {
                        ++m_stats.culledHole;
                        continue;
                    }

                    if (cx < 0 || cy < 0 || cz < 0 ||
                        cx >= (int32_t)m_gridX || cy >= (int32_t)m_gridY ||
                        cz >= (int32_t)m_gridZ) {
                        ++m_stats.culledGrid;
                        continue;
                    }

                    const int32_t gx = cx / span, gy = cy / span, gz = cz / span;
                    if (gx >= (int32_t)grid.x || gy >= (int32_t)grid.y ||
                        gz >= (int32_t)grid.z) {
                        ++m_stats.culledGrid;
                        continue;
                    }

                    // Test the edited layer only after camera coverage, cutouts and
                    // grid clipping have selected this exact unit.
                    if (m_occupied && !m_occupied(unitBounds(lod, gx, gy, gz))
                        && !storedOccupancy(m_provider, lod, gx, gy, gz)) {
                        ++m_stats.culledEmpty;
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
            m_stats.perLod[lod]     = static_cast<uint32_t>(m_shell[lod].anchors.size());
            m_stats.boxChunks[lod]  = m_box[lod].chunks();
            m_stats.holeChunks[lod] = m_hole[lod].chunks();
            total += m_stats.perLod[lod];

            // Reach is the outermost live box's extent along X, in chunks.
            if (live(lod) && !m_box[lod].empty()) {
                m_stats.reachChunks = static_cast<uint32_t>(m_box[lod].hi[0] - m_box[lod].lo[0]);
            }
        }
        m_needed.reserve(total);

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            for (const uint32_t macroIdx : m_shell[lod].anchors) {
                const uint32_t cy  = macroIdx / (m_gridX * m_gridZ);
                const uint32_t rem = macroIdx % (m_gridX * m_gridZ);
                const uint32_t cz  = rem / m_gridX;
                const uint32_t cx  = rem % m_gridX;

                // Guaranteed: the vista is the hole-free baseline, so its chunks outrank
                // feedback inside their cascade and the eviction queue may not name them
                // while they are still inside their box.
                m_needed.push_back({ makePageKey((int32_t)cx, (int32_t)cy, (int32_t)cz, lod),
                                     distSqToChunk(cx, cy, cz), true });
            }
        }

        m_stats.requested = static_cast<uint32_t>(m_needed.size());
    }

    bool VistaManager::update(float ex, float ey, float ez) {
        if (!isReady()) return false;

        m_eyeX = ex; m_eyeY = ey; m_eyeZ = ez;
        m_hasEye = true;

        const auto chunkOfAxis = [this](float w, float originMin) {
            return static_cast<int32_t>(std::floor((w - originMin) / m_chunkSpan));
        };

        const int32_t camCx = chunkOfAxis(ex, m_world.worldMin.x);
        const int32_t camCy = chunkOfAxis(ey, m_world.worldMin.y);
        const int32_t camCz = chunkOfAxis(ez, m_world.worldMin.z);

        const bool moved = !m_camKnown || camCx != m_camChunk[0]
                                       || camCy != m_camChunk[1]
                                       || camCz != m_camChunk[2];

        if (m_provider && m_occupied) {
            const auto generation = m_provider->contentGeneration();
            if (generation != m_providerGeneration) {
                m_providerGeneration = generation;
                invalidate();
            }
        }
        if (!moved && !m_dirty) {
            ++m_stats.heldStill;
            return false;
        }

        m_camChunk[0] = camCx;
        m_camChunk[1] = camCy;
        m_camChunk[2] = camCz;
        m_camKnown    = true;

        // Both boxes and cutouts are recomputed together, because a cascade's cutout is a
        // cascade below's box and the two must never be one frame apart.
        VistaBox previousBox[SVO_MAX_LODS];
        VistaBox previousHole[SVO_MAX_LODS];
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            previousBox[lod]  = m_box[lod];
            previousHole[lod] = m_hole[lod];
        }

        computeBoxes(camCx, camCy, camCz);

        bool anyRebuilt = false;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!live(lod)) {
                m_shell[lod].anchors.clear();
                m_shell[lod].built = false;
                continue;
            }

            // A cascade's box only moves when the camera crosses one of its ALIGNMENT
            // boundaries, which is the next live cascade's unit -- so a deep cascade is
            // rebuilt almost never, and a sub-unit step rebuilds nothing at all.
            const bool boxMoved = m_box[lod].lo[0] != previousBox[lod].lo[0]
                               || m_box[lod].lo[1] != previousBox[lod].lo[1]
                               || m_box[lod].lo[2] != previousBox[lod].lo[2]
                               || m_box[lod].hi[0] != previousBox[lod].hi[0]
                               || m_box[lod].hi[1] != previousBox[lod].hi[1]
                               || m_box[lod].hi[2] != previousBox[lod].hi[2];

            const bool holeMoved = m_hole[lod].valid != previousHole[lod].valid
                                || m_hole[lod].lo[0] != previousHole[lod].lo[0]
                                || m_hole[lod].lo[1] != previousHole[lod].lo[1]
                                || m_hole[lod].lo[2] != previousHole[lod].lo[2]
                                || m_hole[lod].hi[0] != previousHole[lod].hi[0]
                                || m_hole[lod].hi[1] != previousHole[lod].hi[1]
                                || m_hole[lod].hi[2] != previousHole[lod].hi[2];

            if (m_dirty || boxMoved || holeMoved || !m_shell[lod].built) {
                rebuildShell(lod);
                anyRebuilt = true;
            }
        }

        if (!anyRebuilt && !m_dirty) {
            ++m_stats.heldStill;
            return false;
        }

        publish();

        m_dirty = false;
        ++m_stats.rebuilds;
        return true;
    }

}
