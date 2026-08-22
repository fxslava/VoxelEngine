#include "compute/svo/meshResolution.h"

#include "compute/svo/voxelLayer.h"

#include <algorithm>
#include <cmath>

namespace compute::render {

    // --- The record table ---

    void MeshResolution::publish(const PendingResolution& pending,
                                 std::vector<ReleasedRun>& released) {
        ResolutionRecord& record = m_records[pending.macroIdx];

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if ((pending.lodMask & (1u << lod)) == 0) continue;

            if (record.lod[lod].valid()) {
                released.push_back({ pending.macroIdx, lod, false, record.lod[lod] });
            }
            if (record.shell[lod].valid()) {
                released.push_back({ pending.macroIdx, lod, true, record.shell[lod] });
            }

            record.lod[lod]   = pending.lod[lod];
            record.shell[lod] = pending.shell[lod];

            // Per cascade, and only for the ones this publication speaks for.
            // Assigning the whole mask would clear what the OTHER cascades were
            // meshed from, and a plug that stops reporting itself as one is a
            // debug view that quietly lies.
            const uint16_t bit = static_cast<uint16_t>(1u << lod);
            if (pending.fallbackMask & bit) record.fallbackMask |= bit;
            else                            record.fallbackMask &= static_cast<uint16_t>(~bit);
        }

        record.macroIdx   = pending.macroIdx;
        record.cx         = pending.cx;
        record.cy         = pending.cy;
        record.cz         = pending.cz;
        record.generation = pending.generation;
        record.state      = ChunkMeshState::Resident;

        // A chunk that baked to nothing at every cascade holds no runs and no
        // interest; keeping an empty record would grow the table by every chunk a
        // modifier has ever been dragged through. The FACT that it baked to
        // nothing is remembered instead -- see isKnownEmptyAt().
        if (!record.hasGeometry()) {
            m_records.erase(pending.macroIdx);
            m_emptyChunks[pending.macroIdx] = pending.generation;
        } else {
            m_emptyChunks.erase(pending.macroIdx);
        }
    }

    void MeshResolution::markStale(uint32_t macroIdx) {
        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;
        it->second.state = ChunkMeshState::Stale;
    }

    void MeshResolution::evict(uint32_t macroIdx, std::vector<ReleasedRun>& released) {
        // An "empty" answer left behind would outlive the eviction and stop the
        // chunk ever being primed again -- and eviction is precisely the path that
        // exists so a chunk CAN come back.
        m_emptyChunks.erase(macroIdx);

        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;

        // Mesh runs first, then shell runs. The order reaches the storage, and a
        // free list handed its blocks back in a different order hands different
        // offsets out afterwards.
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (it->second.lod[lod].valid()) {
                released.push_back({ macroIdx, lod, false, it->second.lod[lod] });
            }
        }
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (it->second.shell[lod].valid()) {
                released.push_back({ macroIdx, lod, true, it->second.shell[lod] });
            }
        }
        m_records.erase(it);
    }

    void MeshResolution::clear() {
        m_records.clear();
        // A wipe means the density is gone, so "this chunk bakes to nothing" is no
        // longer a claim about anything.
        m_emptyChunks.clear();
        m_visibleChunks.clear();
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
        for (auto& list : m_shellDrawLists) list.clear();
        for (auto& v : m_drawnInstances) v = 0;
    }

    void MeshResolution::setVisibleChunks(const uint32_t* macroIds, uint32_t count) {
        m_visibleChunks.clear();
        if (!macroIds) return;

        m_visibleChunks.reserve(count);
        for (uint32_t i = 0; i < count; ++i) m_visibleChunks.insert(macroIds[i]);
    }

    const ResolutionRecord* MeshResolution::find(uint32_t macroIdx) const {
        const auto it = m_records.find(macroIdx);
        return (it == m_records.end()) ? nullptr : &it->second;
    }

    ChunkMeshState MeshResolution::stateOf(uint32_t macroIdx) const {
        const ResolutionRecord* record = find(macroIdx);
        return record ? record->state : ChunkMeshState::Empty;
    }

    uint64_t MeshResolution::residentVertices() const {
        uint64_t total = 0;
        for (const auto& [macroIdx, record] : m_records) {
            for (const auto& run : record.lod) {
                if (run.valid()) total += run.vertexCount;
            }
        }
        return total;
    }

    // --- The VRAM governor ---
    //
    // Two responsibilities, and this function has exactly one of them: carrying
    // out a plan. Which runs to drop is planMeshBudget()'s decision, in
    // compute/memory/meshBudget.cpp, where it can be exercised without a device.

    uint16_t MeshResolution::drawableMaskFor(const ResolutionRecord& record,
                                             const CoarseDrawGrid& grid) const {
        uint16_t mask = 0;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (!grid.coarse[lod]) { mask |= static_cast<uint16_t>(1u << lod); continue; }

            const svo::GroupRef ref = svo::coarseGroupOf((int32_t)record.cx, (int32_t)record.cy,
                                                         (int32_t)record.cz, lod,
                                                         grid.gridX, grid.gridY, grid.gridZ);
            if (!ref.valid) continue;

            // Only the anchor issues the group's run; every other member is
            // covered by it and may not draw one of its own.
            if (findGroupAnchorRecord(ref.index, lod, grid) == &record) {
                mask |= static_cast<uint16_t>(1u << lod);
            }
        }
        return mask;
    }

    memory::MeshBudgetPlan MeshResolution::enforceBudget(float camVoxX, float camVoxY, float camVoxZ,
                                                         const memory::MeshBudgetRings& rings,
                                                         std::vector<ReleasedRun>& released,
                                                         const CoarseDrawGrid& coarseGrid) {
        std::vector<memory::MeshBudgetCandidate> candidates;
        candidates.reserve(m_records.size());

        for (const auto& [macroIdx, record] : m_records) {
            // A chunk with a bake in flight is not a candidate: its runs are not
            // published yet, and its record would otherwise be evicted out from
            // under the job that is about to publish into it.
            if (record.state == ChunkMeshState::Baking) continue;

            memory::MeshBudgetCandidate candidate;
            candidate.macroIdx = macroIdx;
            candidate.visible  = m_visibleChunks.count(macroIdx) != 0;

            // Chunk centre in LOD0 voxels, deliberately the same expression
            // buildDrawLists() uses: the governor and the draw path must agree on
            // which ring a chunk is in.
            const float dx = record.cx * 32.0f + 16.0f - camVoxX;
            const float dy = record.cy * 32.0f + 16.0f - camVoxY;
            const float dz = record.cz * 32.0f + 16.0f - camVoxZ;
            candidate.distance = std::sqrt(dx * dx + dy * dy + dz * dz);

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                candidate.lodVertices[lod] = record.lod[lod].valid()
                                           ? record.lod[lod].vertexCount : 0u;
            }

            candidate.drawableMask = drawableMaskFor(record, coarseGrid);

            candidates.push_back(candidate);
        }

        // The sweep needs no coverage hint: HARD LOD PRIORITY makes the cascade
        // the outer key, so LOD0 is exhausted before LOD1 is considered whether
        // or not LOD1 happens to cover a group. The grid is still needed for
        // drawableMask, which is the DEMOTION stage's guard.
        const memory::MeshBudgetPlan plan = memory::planMeshBudget(candidates, rings);

        for (const memory::MeshBudgetDrop& drop : plan.drops) {
            const auto it = m_records.find(drop.macroIdx);
            if (it == m_records.end()) continue;

            MeshRun& run = it->second.lod[drop.lod];
            if (run.valid()) {
                released.push_back({ drop.macroIdx, drop.lod, false, run });
                run = MeshRun{};
            }

            // The shell run for the same cascade goes with it. The planner budgets
            // in VERTICES and does not see shell instances; leaving them in the
            // store would strand geometry for a cascade nothing can draw any more.
            MeshRun& shellRun = it->second.shell[drop.lod];
            if (shellRun.valid()) {
                released.push_back({ drop.macroIdx, drop.lod, true, shellRun });
                shellRun = MeshRun{};
            }

            // The planner has already worked out which drop was the last one for
            // this chunk. Testing hasGeometry() here would be the same answer by
            // luck, and wrong the moment a stage drops two runs out of order.
            if (drop.evictsChunk) m_records.erase(it);
        }

        return plan;
    }

    // --- The label runs ---

    void MeshResolution::pushLabelled(uint32_t lod, const MeshRun& run, DrawLabel label) {
        if (lod >= svo::SVO_MAX_LODS || !run.valid()) return;

        switch (label) {
            case DrawLabel::Fallback: m_fallbackRun[lod].push_back({ run.vertexCount, run.firstVertex }); break;
            case DrawLabel::Layer:    m_layerRun[lod].push_back({ run.vertexCount, run.firstVertex });    break;
            case DrawLabel::Procedural:
            default:                  m_drawLists[lod].push_back({ run.vertexCount, run.firstVertex });   break;
        }

        m_drawnVertices[lod] += run.vertexCount;
    }

    // Counted and not acted on, which was measured rather than assumed. Turning
    // each hole into a bake request was built and reverted: the holes are the mesh
    // store refusing space, not density missing, so every request came back with
    // nothing reserved and the same chunk was asked for again the next frame --
    // 80,555 LOD0 bakes and the same 52 holes.
    void MeshResolution::noteHole(uint32_t macroIdx) {
        (void)macroIdx;
        ++m_drawResolution.holeUnits;
    }

    void MeshResolution::noteResolution(const ResolutionRecord& record, uint32_t chosen,
                                        uint32_t desired) {
        if (chosen >= svo::SVO_MAX_LODS) { noteHole(record.macroIdx); return; }

        if (chosen > desired) ++m_drawResolution.coarserUnits;
        else                  ++m_drawResolution.exactUnits;

        if (record.fallbackMask & (1u << chosen)) ++m_drawResolution.plugUnits;
    }

    void MeshResolution::sealSolidRuns() {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_drawProcedural[lod] = static_cast<uint32_t>(m_drawLists[lod].size());
            m_drawLayer[lod]      = static_cast<uint32_t>(m_layerRun[lod].size());
            m_drawFallback[lod]   = static_cast<uint32_t>(m_fallbackRun[lod].size());

            m_drawLists[lod].insert(m_drawLists[lod].end(),
                                    m_layerRun[lod].begin(), m_layerRun[lod].end());
            m_drawLists[lod].insert(m_drawLists[lod].end(),
                                    m_fallbackRun[lod].begin(), m_fallbackRun[lod].end());
        }
    }

    MeshResolution::DrawLabel MeshResolution::labelFor(const ResolutionRecord& record, uint32_t lod,
                                                       const CoarseDrawGrid& grid) const {
        // The plug outranks everything: a view that painted a plug blue because it
        // happened to be layer-backed would hide the one thing it exists to show.
        if (lod < svo::SVO_MAX_LODS && (record.fallbackMask & (1u << lod))) return DrawLabel::Fallback;

        if (!grid.layers) return DrawLabel::Procedural;
        return grid.layers->anyCovers((int32_t)record.cx, (int32_t)record.cy, (int32_t)record.cz)
             ? DrawLabel::Layer : DrawLabel::Procedural;
    }

    void MeshResolution::buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                        const float* lodMinDist, const float* lodMaxDist,
                                        float blendVoxels,
                                        const CoarseDrawGrid& coarseGrid) {
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
        for (auto& list : m_shellDrawLists) list.clear();
        for (auto& v : m_drawnInstances) v = 0;
        for (auto& list : m_fadeOut) list.clear();
        for (auto& list : m_fadeIn)  list.clear();
        for (auto& list : m_layerRun)    list.clear();
        for (auto& list : m_fallbackRun) list.clear();
        for (auto& n : m_drawProcedural) n = 0;
        for (auto& n : m_drawLayer)      n = 0;
        for (auto& n : m_drawFallback)   n = 0;
        m_drawResolution = DrawResolution{};

        if (coarseGrid.any()) {
            buildCoarseDrawLists(camVoxX, camVoxY, camVoxZ, lodMinDist, lodMaxDist, coarseGrid);

            sealSolidRuns();
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_drawSolid[lod]   = static_cast<uint32_t>(m_drawLists[lod].size());
                m_drawFadeOut[lod] = 0;
            }
            return;
        }

        for (const auto& [macroIdx, record] : m_records) {
            const float dx = record.cx * 32.0f + 16.0f - camVoxX;
            const float dy = record.cy * 32.0f + 16.0f - camVoxY;
            const float dz = record.cz * 32.0f + 16.0f - camVoxZ;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            // First band wins, so a chunk on a band seam is drawn once.
            uint32_t desired = svo::SVO_MAX_LODS;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (dist >= lodMinDist[lod] && dist <= lodMaxDist[lod]) { desired = lod; break; }
            }
            if (desired >= svo::SVO_MAX_LODS) continue; // past the coarsest band

            // Coarsen until something is cached, then take anything finer that is.
            // Drawing a near chunk at LOD0 when the bands wanted LOD1 costs
            // bandwidth; drawing nothing costs a hole in the world. Run once per
            // representation over that representation's own runs -- either can be
            // missing a cascade the other has.
            const auto select = [desired](const MeshRun* runs) -> uint32_t {
                for (uint32_t lod = desired; lod < svo::SVO_MAX_LODS; ++lod) {
                    if (runs[lod].valid()) return lod;
                }
                for (uint32_t lod = 0; lod < desired; ++lod) {
                    if (runs[lod].valid()) return lod;
                }
                return svo::SVO_MAX_LODS;
            };

            const uint32_t chosen = select(record.lod);
            const MeshRun   run    = (chosen < svo::SVO_MAX_LODS) ? resolveRun(record.lod[chosen])
                                                                  : MeshRun{};
            if (run.valid()) {
                // Within blendVoxels of the OUTER edge of the band the chunk was
                // ACTUALLY PLACED IN, it is listed one cascade coarser as well.
                // The cascade it was PLACED in, not the one its distance implies:
                // a chunk the fallback moved is faded against the band it is being
                // drawn in or not at all. The outer edge only -- the chunks on the
                // other side of the inner edge already emit their own partners
                // across it.
                const uint32_t partner = chosen + 1;
                const MeshRun  coarse  = (partner < svo::SVO_MAX_LODS)
                                       ? resolveRun(record.lod[partner]) : MeshRun{};
                const bool fading = blendVoxels > 0.0f
                                 && coarse.valid()
                                 && dist > lodMaxDist[chosen] - blendVoxels;

                if (fading) {
                    m_fadeOut[chosen].push_back({ run.vertexCount, run.firstVertex });
                    m_fadeIn[partner].push_back({ coarse.vertexCount, coarse.firstVertex });
                    m_drawnVertices[chosen]  += run.vertexCount;
                    m_drawnVertices[partner] += coarse.vertexCount;
                } else {
                    pushLabelled(chosen, run, labelFor(record, chosen, coarseGrid));
                }

                noteResolution(record, chosen, desired);
            } else {
                // Either nothing is cached at any cascade, or the store no longer
                // holds what the record names. Both are a hole.
                noteHole(record.macroIdx);
            }

            const uint32_t chosenShell = select(record.shell);
            if (chosenShell < svo::SVO_MAX_LODS) {
                const MeshRun shellRun = resolveRun(record.shell[chosenShell]);
                if (shellRun.valid()) {
                    m_shellDrawLists[chosenShell].push_back({ shellRun.vertexCount, shellRun.firstVertex });
                    m_drawnInstances[chosenShell] += shellRun.vertexCount;
                }
            }

            // No partner for the Cubes: the dither lives in PSMainMesh, which the
            // shell PSO does not use, so a second shell draw would be the same
            // chunk rendered twice at two scales.
        }

        sealSolidRuns();

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_drawSolid[lod]   = static_cast<uint32_t>(m_drawLists[lod].size());
            m_drawFadeOut[lod] = static_cast<uint32_t>(m_fadeOut[lod].size());

            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeOut[lod].begin(), m_fadeOut[lod].end());
            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeIn[lod].begin(),  m_fadeIn[lod].end());
        }
    }

    // --- The coarse descent ---
    //
    // Three passes, all O(cached records):
    //   1. resolve each record's band, its finest available run, and the group it
    //      belongs to at each coarse cascade;
    //   2. aggregate, per group, whether ANYTHING inside it both wants and can be
    //      drawn finer than that group's cascade;
    //   3. walk the records again, descending coarsest-first, and emit each
    //      covering run exactly once.

    void MeshResolution::buildCoarseDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                              const float* lodMinDist, const float* lodMaxDist,
                                              const CoarseDrawGrid& grid) {
        m_drawEntries.clear();
        m_drawEntries.reserve(m_records.size());
        for (auto& map : m_groupNeedsFiner) map.clear();
        for (auto& map : m_groupEmitted)    map.clear();

        // Pass 1: resolve each record.
        for (const auto& [macroIdx, record] : m_records) {
            DrawEntry entry;
            entry.macroIdx = macroIdx;
            entry.record   = &record;

            const float dx = record.cx * 32.0f + 16.0f - camVoxX;
            const float dy = record.cy * 32.0f + 16.0f - camVoxY;
            const float dz = record.cz * 32.0f + 16.0f - camVoxZ;
            entry.dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (entry.dist >= lodMinDist[lod] && entry.dist <= lodMaxDist[lod]) {
                    entry.desired = lod;
                    break;
                }
            }

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (record.lod[lod].valid()) { entry.finestMesh = lod; break; }
            }

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (!grid.coarse[lod]) { entry.group[lod] = macroIdx; continue; }

                const svo::GroupRef ref = svo::coarseGroupOf((int32_t)record.cx, (int32_t)record.cy,
                                                             (int32_t)record.cz, lod,
                                                             grid.gridX, grid.gridY, grid.gridZ);
                entry.group[lod] = ref.valid ? ref.index : UINT32_MAX;
            }

            m_drawEntries.push_back(entry);
        }

        // Pass 2: does anything inside each group want to be finer? "Wants AND
        // can" -- a record whose band asks for LOD0 but which holds no LOD0 run
        // cannot be drawn finer, and subdividing for it would leave it drawing
        // nothing while ALSO withdrawing the coarse run that was covering it.
        for (const DrawEntry& entry : m_drawEntries) {
            // Past the coarsest band: not drawn, and it constrains nothing.
            if (entry.desired >= svo::SVO_MAX_LODS) continue;
            if (entry.finestMesh >= svo::SVO_MAX_LODS) continue;   // no geometry

            for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
                if (!grid.coarse[lod]) continue;
                if (entry.group[lod] == UINT32_MAX) continue;

                const bool wantsFiner = entry.desired < lod;
                const bool canBeFiner = entry.finestMesh < lod;
                if (wantsFiner && canBeFiner) m_groupNeedsFiner[lod][entry.group[lod]] = 1u;
            }
        }

        // Pass 3: descend, coarsest first, and emit once.
        for (const DrawEntry& entry : m_drawEntries) {
            if (entry.desired >= svo::SVO_MAX_LODS) continue;

            bool covered = false;

            for (uint32_t lod = svo::SVO_MAX_LODS; lod-- > 1; ) {
                if (!grid.coarse[lod]) continue;
                if (entry.group[lod] == UINT32_MAX) continue;

                // There is deliberately no band test here. Coarse-first baking
                // means the coarse shell lands BEFORE anything else, so for the
                // first seconds of a scene every near chunk wants LOD0, has only
                // its group's coarse run, and refusing to draw it leaves a hole --
                // which draws no pixel, reports no PageID sample, and is ranked
                // coldest by the arena. The bands still govern through
                // m_groupNeedsFiner.
                const auto needs = m_groupNeedsFiner[lod].find(entry.group[lod]);
                if (needs != m_groupNeedsFiner[lod].end()) continue;   // subdivide

                const ResolutionRecord* anchor = findGroupAnchorRecord(entry.group[lod], lod, grid);
                if (!anchor || !anchor->lod[lod].valid()) continue;    // no run; subdivide

                const MeshRun groupRun = resolveRun(anchor->lod[lod]);
                if (!groupRun.valid()) continue;                       // gone; subdivide

                // One emission per group. Up to 64 records resolve to the same
                // run, and issuing it per member is the far field drawn 64 times.
                auto [it, fresh] = m_groupEmitted[lod].emplace(entry.group[lod], 1u);
                if (fresh) {
                    pushLabelled(lod, groupRun, labelFor(*anchor, lod, grid));
                    noteResolution(*anchor, lod, entry.desired);
                }
                covered = true;
                break;
            }

            if (covered) continue;

            // The region was subdivided all the way down: this chunk draws its own
            // run. Coarsen within the record's OWN per-chunk cascades only -- a
            // coarse cascade's run is not this record's to draw unless it is the
            // group anchor, and that case was handled above.
            uint32_t chosen = svo::SVO_MAX_LODS;
            for (uint32_t lod = entry.desired; lod < svo::SVO_MAX_LODS; ++lod) {
                if (grid.coarse[lod]) break;
                if (entry.record->lod[lod].valid()) { chosen = lod; break; }
            }
            if (chosen >= svo::SVO_MAX_LODS) {
                for (uint32_t lod = 0; lod < entry.desired && lod < svo::SVO_MAX_LODS; ++lod) {
                    if (grid.coarse[lod]) continue;
                    if (entry.record->lod[lod].valid()) { chosen = lod; break; }
                }
            }

            const MeshRun ownRun = (chosen < svo::SVO_MAX_LODS)
                                 ? resolveRun(entry.record->lod[chosen]) : MeshRun{};
            if (ownRun.valid()) {
                pushLabelled(chosen, ownRun, labelFor(*entry.record, chosen, grid));
                noteResolution(*entry.record, chosen, entry.desired);
            } else {
                noteHole(entry.record->macroIdx);
            }

            // The Cubes list, on the same decision: no cross-fade and no partner,
            // so simply the finest per-chunk shell run at or past the band.
            uint32_t shell = svo::SVO_MAX_LODS;
            for (uint32_t lod = entry.desired; lod < svo::SVO_MAX_LODS; ++lod) {
                if (grid.coarse[lod]) break;
                if (entry.record->shell[lod].valid()) { shell = lod; break; }
            }
            if (shell < svo::SVO_MAX_LODS) {
                const MeshRun shellRun = resolveRun(entry.record->shell[shell]);
                if (shellRun.valid()) {
                    m_shellDrawLists[shell].push_back({ shellRun.vertexCount, shellRun.firstVertex });
                    m_drawnInstances[shell] += shellRun.vertexCount;
                }
            }
        }

        // The coarse cascades' Cubes runs, emitted from the group's own emission
        // set rather than re-descended, so the two representations cannot disagree
        // about which regions are covered coarsely.
        for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
            if (!grid.coarse[lod]) continue;

            for (const auto& [groupIndex, emitted] : m_groupEmitted[lod]) {
                (void)emitted;
                const ResolutionRecord* anchor = findGroupAnchorRecord(groupIndex, lod, grid);
                if (!anchor || !anchor->shell[lod].valid()) continue;

                const MeshRun run = resolveRun(anchor->shell[lod]);
                if (!run.valid()) continue;
                m_shellDrawLists[lod].push_back({ run.vertexCount, run.firstVertex });
                m_drawnInstances[lod] += run.vertexCount;
            }
        }
    }

    const ResolutionRecord* MeshResolution::findGroupAnchorRecord(
            uint32_t groupIndex, uint32_t lod, const CoarseDrawGrid& grid) const {
        const svo::GroupAnchor anchor = svo::coarseGroupAnchor(groupIndex, lod,
                                                               grid.gridX, grid.gridY, grid.gridZ);
        if (!anchor.valid) return nullptr;

        const uint32_t anchorIdx = static_cast<uint32_t>(
            (size_t)anchor.cy * grid.gridX * grid.gridZ + (size_t)anchor.cz * grid.gridX + anchor.cx);
        return find(anchorIdx);
    }

} // namespace compute::render
