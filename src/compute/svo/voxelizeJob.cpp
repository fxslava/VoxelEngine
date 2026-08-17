#include "compute/svo/voxelizeJob.h"

#include "core/logger.h"

#include <algorithm>
#include <set>

namespace compute::svo {

    namespace {
        /// §0.12.5's measured container size for a chunk of real terrain. Used for
        /// the ESTIMATE the dialog shows -- see estimatedBytes() on why this is a
        /// measured figure and not a bound.
        constexpr uint64_t kMeasuredBytesPerChunk = 1970;

        uint32_t clampToGrid(int32_t v, uint32_t grid) {
            if (v < 0) return 0;
            return std::min<uint32_t>(static_cast<uint32_t>(v), grid ? grid - 1 : 0);
        }
    }

    bool VoxelizeJob::begin(DensityPager* pager, CoarsePager* coarse, SvoManager* svo,
                            const CascadeSectorSpace* space, const WorldBounds& bounds,
                            const VoxelizeJobConfig& config) {
        *this = VoxelizeJob{};

        if (!pager || !svo || !space || !space->isValid() || bounds.isEmpty()) {
            LOG_WARN("[VoxelizeJob] Refusing: {}.",
                     bounds.isEmpty() ? "the layer's influence box is empty"
                                      : "the world is not paged");
            return false;
        }

        m_pager  = pager;
        m_coarse = coarse;
        m_svo    = svo;
        m_space  = space;
        m_config = config;
        if (m_config.chunksPerStep == 0) m_config.chunksPerStep = kPagesPerSector;

        const SvoWorldConfig& world = svo->getWorldConfig();
        const uint32_t gridX = svo->getGridX(), gridY = svo->getGridY(), gridZ = svo->getGridZ();

        // ── The footprint, in CHUNKS ─────────────────────────────────────────
        //
        // ⚠️ FLOOR THE MINIMUM AND CEIL THE MAXIMUM, which is what makes the box a
        // conservative over-estimate like the bounds it came from. Rounding the
        // maximum down drops the chunk the layer's far face sits in -- and a chunk
        // missed here is not a rendering artefact, it is a hole that appears the
        // instant the primitives are destroyed, in a place nothing will ever ask
        // to have filled again.
        const float vx = world.getVoxelSizeX() * SVO_PAGE_DIM;
        const float vy = world.getVoxelSizeY() * SVO_PAGE_DIM;
        const float vz = world.getVoxelSizeZ() * SVO_PAGE_DIM;
        if (vx <= 0.0f || vy <= 0.0f || vz <= 0.0f) return false;

        const int32_t minCx = static_cast<int32_t>(std::floor((bounds.min.x - world.worldMin.x) / vx));
        const int32_t minCy = static_cast<int32_t>(std::floor((bounds.min.y - world.worldMin.y) / vy));
        const int32_t minCz = static_cast<int32_t>(std::floor((bounds.min.z - world.worldMin.z) / vz));
        const int32_t maxCx = static_cast<int32_t>(std::ceil((bounds.max.x - world.worldMin.x) / vx));
        const int32_t maxCy = static_cast<int32_t>(std::ceil((bounds.max.y - world.worldMin.y) / vy));
        const int32_t maxCz = static_cast<int32_t>(std::ceil((bounds.max.z - world.worldMin.z) / vz));

        if (maxCx < 0 || maxCy < 0 || maxCz < 0) return false;   // entirely outside
        if (minCx >= (int32_t)gridX || minCy >= (int32_t)gridY || minCz >= (int32_t)gridZ) {
            return false;
        }

        PageBox& fine = m_box[0];
        fine.minX = clampToGrid(minCx, gridX); fine.maxX = clampToGrid(maxCx, gridX);
        fine.minY = clampToGrid(minCy, gridY); fine.maxY = clampToGrid(maxCy, gridY);
        fine.minZ = clampToGrid(minCz, gridZ); fine.maxZ = clampToGrid(maxCz, gridZ);
        fine.empty = false;

        // ── ...and in each COARSE cascade's group grid ───────────────────────
        //
        // Derived from the chunk box by coarseGroupOf() rather than by re-running
        // the world arithmetic at the cascade's step: two derivations of the same
        // footprint is the drift coarsePageSpace.h exists to prevent.
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (!m_coarse || !m_coarse->handles(lod)) continue;

            const GroupRef lo = coarseGroupOf((int32_t)fine.minX, (int32_t)fine.minY,
                                              (int32_t)fine.minZ, lod, gridX, gridY, gridZ);
            const GroupRef hi = coarseGroupOf((int32_t)fine.maxX, (int32_t)fine.maxY,
                                              (int32_t)fine.maxZ, lod, gridX, gridY, gridZ);
            if (!lo.valid || !hi.valid) continue;

            PageBox& box = m_box[lod];
            box.minX = lo.gx; box.maxX = hi.gx;
            box.minY = lo.gy; box.maxY = hi.gy;
            box.minZ = lo.gz; box.maxZ = hi.gz;
            box.empty = false;
        }

        // ── The sector lists ─────────────────────────────────────────────────
        //
        // Built once, so a step never searches, and SORTED so the cursor walks
        // sectors in a stable order -- which is what keeps the banking batch
        // finding 64 siblings instead of one (see the header).
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const PageBox& box = m_box[lod];
            if (box.empty) continue;

            const SectorSpace* cascade = m_space->cascade(lod);
            if (!cascade) continue;

            std::set<uint32_t> unique;
            for (uint32_t y = box.minY; y <= box.maxY; ++y) {
                for (uint32_t z = box.minZ; z <= box.maxZ; ++z) {
                    for (uint32_t x = box.minX; x <= box.maxX; ++x) {
                        const uint32_t page = y * cascade->pageGridX() * cascade->pageGridZ()
                                            + z * cascade->pageGridX() + x;
                        const uint32_t sector = cascade->sectorOf(page);
                        if (sector != kInvalidSector) unique.insert(sector);
                    }
                }
            }
            m_sectors[lod].assign(unique.begin(), unique.end());
            m_totalPages += box.count();
        }

        if (m_totalPages == 0) return false;

        m_lod = 0;
        m_sectorCursor = 0;
        m_slotCursor = 0;
        m_complete = false;

        LOG_INFO("[VoxelizeJob] Migrating a layer: {} pages across {} cascades "
                 "(LOD0 {}, LOD1 {}, LOD2 {}), ~{:.1f} MiB of L2. {} chunks a tick.",
                 m_totalPages, SVO_MAX_LODS,
                 m_box[0].count(), m_box[1].count(), m_box[2].count(),
                 estimatedBytes() / (1024.0 * 1024.0), m_config.chunksPerStep);
        return true;
    }

    float VoxelizeJob::progress() const {
        if (m_totalPages == 0) return 1.0f;
        return std::min(1.0f, static_cast<float>(m_donePages) / static_cast<float>(m_totalPages));
    }

    uint64_t VoxelizeJob::estimatedBytes() const {
        return m_totalPages * kMeasuredBytesPerChunk;
    }

    void VoxelizeJob::cancel() {
        // Unpin anything the coarse sector in progress was holding. A pinned
        // coarse slot is never evictable, so leaving one pinned takes a page out
        // of that cascade's pool for the session -- invisible until the far field
        // starts refusing.
        if (m_coarse) {
            for (const uint32_t group : m_pinned) m_coarse->unpin(m_lod, group);
        }
        m_pinned.clear();
        m_complete = true;
        m_pager = nullptr;
    }

    // ── One chunk ───────────────────────────────────────────────────────────

    bool VoxelizeJob::writeChunk(int32_t cx, int32_t cy, int32_t cz, CUstream stream) {
        uint32_t page = UINT32_MAX;

        // ⚠️ Forced, and that is what drives the whole compression pipeline. A
        // Forced acquire that cannot find a slot calls flushDirtyForSpace(), which
        // batch-encodes a SECTOR and banks it -- so the arena filling up is not an
        // obstacle to this pass, it is the mechanism of it. See the header.
        const ResidencyStatus status = m_pager->makeResident(
            cx, cy, cz, page, stream, DensityPager::ResidencyMode::Forced);

        if (status == ResidencyStatus::ArenaFull || status == ResidencyStatus::Invalid) {
            ++m_stats.deferred;
            return false;
        }

        // ══ THE ONE LINE THE WHOLE FEATURE IS ═════════════════════════════════
        //
        // The page now holds the CSG stack's evaluation -- either the regenerator
        // just produced it, or it was already resident and the bake did. Declaring
        // it Voxelized says: nothing will be able to rebuild this, so it may never
        // be discarded and its bytes belong in the sector tier.
        //
        // Note what is NOT done here: no encode, no eviction, no bookkeeping about
        // which chunks are pending. The arena's one rule and the sector batch take
        // it from here, and they were both already built.
        m_pager->markWritten(cx, cy, cz, WriteSource::Voxelized);
        return true;
    }

    // ── One coarse sector ───────────────────────────────────────────────────

    bool VoxelizeJob::runCoarseSector(uint32_t lod, uint32_t sectorIndex, CUstream stream) {
        const SectorSpace* cascade = m_space->cascade(lod);
        if (!cascade || !m_coarse || !m_coarse->handles(lod)) return false;

        const PageBox& box = m_box[lod];
        SectorEncodeRequest request;
        request.poolBase    = m_svo->getCoarsePool(lod);
        request.lod         = lod;
        request.sectorIndex = sectorIndex;
        request.cls         = BitstreamClass::Voxelized;

        m_pinned.clear();

        // ⚠️ ASCENDING SLOT ORDER, WHICH IS ALSO ASCENDING GROUP INDEX. The codec
        // pairs container index i with the i-th SET BIT of the occupancy, so the
        // page list and the mask have to be built in the same pass and in this
        // order -- see SectorEncodeRequest.
        for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
            const uint32_t group = cascade->pageAt(sectorIndex, slot);
            if (group == UINT32_MAX) continue;

            // Only the groups inside the layer's footprint. A sector straddling
            // the edge of it would otherwise voxelize world the layer never
            // touched -- correct, and it would cost bytes for density the
            // remaining CSG stack still describes perfectly well.
            const uint32_t gx = group % cascade->pageGridX();
            const uint32_t gz = (group / cascade->pageGridX()) % cascade->pageGridZ();
            const uint32_t gy = group / (cascade->pageGridX() * cascade->pageGridZ());
            if (gx < box.minX || gx > box.maxX) continue;
            if (gy < box.minY || gy > box.maxY) continue;
            if (gz < box.minZ || gz > box.maxZ) continue;

            uint32_t page = UINT32_MAX;
            const CoarseResidency status = m_coarse->makeResident(lod, group, page, stream);
            if (status == CoarseResidency::ArenaFull || status == CoarseResidency::Invalid) {
                continue;
            }

            // PINNED until the encode has read it. The coarse arena is free to
            // evict anything unpinned at any time, and the gather reads these
            // pages after every one of them has been made resident -- so without
            // the pin the first groups of a large sector would be gone by the time
            // the last were in.
            if (m_coarse->pin(lod, group)) m_pinned.push_back(group);

            request.pageIndices.push_back(page);
            request.occupancy |= (1ull << slot);
        }

        bool ok = false;
        if (!request.pageIndices.empty()) {
            ok = m_pager->encodeSectorNow(request, stream);
            if (ok) {
                ++m_stats.coarseSectors;
                m_stats.written[lod] += request.pageIndices.size();
            } else {
                ++m_stats.coarseFailures;
                LOG_ERROR("[VoxelizeJob] LOD{} sector {} would not encode; {} coarse pages of "
                          "this layer have no L2 copy and will render as air once the "
                          "primitives are destroyed.", lod, sectorIndex,
                          request.pageIndices.size());
            }
        }

        for (const uint32_t group : m_pinned) m_coarse->unpin(lod, group);
        m_pinned.clear();
        return ok;
    }

    // ── The step ────────────────────────────────────────────────────────────

    uint32_t VoxelizeJob::step(CUstream stream) {
        if (m_complete || !m_pager) return 0;

        uint32_t written = 0;

        while (written < m_config.chunksPerStep) {
            // Cascade exhausted? Move to the next one.
            if (m_sectorCursor >= m_sectors[m_lod].size()) {
                ++m_lod;
                m_sectorCursor = 0;
                m_slotCursor = 0;
                if (m_lod >= SVO_MAX_LODS) {
                    m_complete = true;
                    LOG_INFO("[VoxelizeJob] Complete: {} LOD0, {} LOD1, {} LOD2 pages written, "
                             "{} coarse sectors encoded, {} deferrals.",
                             m_stats.written[0], m_stats.written[1], m_stats.written[2],
                             m_stats.coarseSectors, m_stats.deferred);
                    break;
                }
                continue;
            }

            const uint32_t sector = m_sectors[m_lod][m_sectorCursor];

            // ── The coarse cascades: a whole sector at a time ─────────────────
            //
            // Never split across steps, because the encode needs every one of the
            // sector's pages resident TOGETHER -- see runCoarseSector().
            if (m_lod > 0) {
                runCoarseSector(m_lod, sector, stream);
                ++m_sectorCursor;
                written += kPagesPerSector;
                m_donePages += kPagesPerSector;
                continue;
            }

            // ── LOD0: chunk by chunk, in sector order ────────────────────────
            const SectorSpace* cascade = m_space->cascade(0);
            const uint32_t page = cascade->pageAt(sector, m_slotCursor);

            bool advance = true;
            if (page != UINT32_MAX) {
                const PageBox& box = m_box[0];
                const uint32_t cx = page % cascade->pageGridX();
                const uint32_t cz = (page / cascade->pageGridX()) % cascade->pageGridZ();
                const uint32_t cy = page / (cascade->pageGridX() * cascade->pageGridZ());

                const bool inside = cx >= box.minX && cx <= box.maxX
                                 && cy >= box.minY && cy <= box.maxY
                                 && cz >= box.minZ && cz <= box.maxZ;

                if (inside) {
                    if (writeChunk((int32_t)cx, (int32_t)cy, (int32_t)cz, stream)) {
                        ++m_stats.written[0];
                        ++m_donePages;
                        ++written;
                    } else {
                        // ⚠️ THE CURSOR DOES NOT ADVANCE. A chunk the arena refused
                        // is retried on the next step; skipping it would leave a
                        // hole nothing ever comes back for, and the refusal is
                        // transient by construction -- flushDirtyForSpace() has
                        // just been driven and a slot is about to free up.
                        advance = false;
                        return written;
                    }
                }
            }

            if (advance && ++m_slotCursor >= kPagesPerSector) {
                m_slotCursor = 0;
                ++m_sectorCursor;
            }
        }

        return written;
    }

} // namespace compute::svo
