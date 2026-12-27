#include "compute/svo/meshResolution.h"
#include "core/profiler.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/cascadeBudgetCoordinator.h"

#include <algorithm>
#include <cmath>

namespace compute::render {
    void MeshResolution::publish(const PendingResolution& pending,
                                 std::vector<ReleasedRun>& released) {
        ResolutionRecord& record = m_records[pending.macroIdx];

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if ((pending.lodMask & (1u << lod)) == 0) continue;

            if (record.lod[lod].valid()) {
                released.push_back({ pending.macroIdx, lod, record.lod[lod] });
            }

            if (!record.lod[lod].valid() || !pending.lod[lod].valid()) record.selectedAt[lod] = 0;
            record.lod[lod] = pending.lod[lod];

            const uint16_t bit = static_cast<uint16_t>(1u << lod);
            if (pending.fallbackMask & bit) record.fallbackMask |= bit;
            else                            record.fallbackMask &= static_cast<uint16_t>(~bit);
        }

        record.macroIdx   = pending.macroIdx;
        record.cx         = pending.cx;
        record.cy         = pending.cy;
        record.cz         = pending.cz;
        record.generation = pending.generation;
        record.staleMask &= uint16_t(~pending.lodMask);
        record.state = record.staleMask ? ChunkMeshState::Stale : ChunkMeshState::Resident;

        // Publication preserves the last observed camera visibility epoch.

        if (!record.hasGeometry()) {
            m_records.erase(pending.macroIdx);
            m_emptyChunks[pending.macroIdx] = pending.generation;
        } else {
            m_emptyChunks.erase(pending.macroIdx);
        }
    }

    void MeshResolution::markStale(uint32_t macroIdx, uint16_t lodMask) {
        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;
        auto& record = it->second;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if ((lodMask & (1u << lod)) && record.lod[lod].valid())
                record.staleMask |= uint16_t(1u << lod);
        }
        if (record.staleMask) record.state = ChunkMeshState::Stale;
    }

    void MeshResolution::evict(uint32_t macroIdx, std::vector<ReleasedRun>& released) {
        m_emptyChunks.erase(macroIdx);

        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (it->second.lod[lod].valid()) {
                released.push_back({ macroIdx, lod, it->second.lod[lod] });
            }
        }
        m_records.erase(it);
    }

    void MeshResolution::clear() {
        m_records.clear();
        m_visibilityEpoch = 0;

        m_emptyChunks.clear();
        m_visibleChunks.clear();
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
    }

    void MeshResolution::selectRun(uint32_t macro, uint32_t lod) {
        auto it = m_records.find(macro);
        if (it == m_records.end() || lod >= svo::SVO_MAX_LODS || !it->second.lod[lod].valid()) return;
        it->second.selectedAt[lod] = it->second.lastUsedTick = m_visibilityEpoch;
        m_visibleChunks.insert(macro);
    }

    void MeshResolution::setVisibleChunks(const uint32_t* macroIds, uint32_t count) {
        ++m_visibilityEpoch;
        m_visibleChunks.clear();
        if (!macroIds) return;

        m_visibleChunks.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (!m_visibleChunks.insert(macroIds[i]).second) continue;
            const auto it = m_records.find(macroIds[i]);
            if (it != m_records.end())
                for (uint32_t l = 0; l < svo::SVO_MAX_LODS; ++l)
                    if (it->second.lod[l].valid()) selectRun(macroIds[i],l);
        }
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

    memory::MeshBudgetPlan MeshResolution::enforceBudget(float camVoxX, float camVoxY,
                                                         float camVoxZ,
                                                         const memory::MeshBudgetCeiling& ceiling,
                                                         std::vector<ReleasedRun>& released,
                                                         const std::unordered_set<uint64_t>* demand,
                                                         const std::unordered_set<uint64_t>* priority) {
        // Only pay for the spatial index during a capacity sweep. CUDA
        // stores runs on L0 anchors, including all higher cascades.
        std::unordered_set<svo::PageKey> available;
        std::unordered_set<svo::PageKey> backing;
        if (ceiling.adaptive && demand) {
            for (const auto& pair : m_records) {
                const auto& r = pair.second;
                if (r.state == ChunkMeshState::Baking) continue;
                for (uint32_t l=1; l<svo::SVO_MAX_LODS; ++l)
                    if (r.lod[l].valid() && !(r.staleMask & (1u<<l)) && resolveRun(r.lod[l]).valid())
                        available.insert(svo::makePageKey(r.cx,r.cy,r.cz,l));
            }
            // The chosen fallback is part of the same sweep. Do not lose
            // both the child and its last covering ancestor in one pass.
            for (auto k : *demand) {
                for (auto l=svo::pageKeyLod(k)+1; l<svo::SVO_MAX_LODS; ++l) {
                    const int mask=-int(1u<<l);
                    const auto parent=svo::makePageKey(svo::pageKeyX(k)&mask,svo::pageKeyY(k)&mask,
                                                       svo::pageKeyZ(k)&mask,l);
                    if (available.count(parent)) { backing.insert(parent); break; }
                }
            }
        }
        std::vector<memory::MeshBudgetCandidate> candidates;
        candidates.reserve(m_records.size());

        for (const auto& [macroIdx, record] : m_records) {
            if (record.state == ChunkMeshState::Baking) continue;

            memory::MeshBudgetCandidate candidate;
            candidate.macroIdx     = macroIdx;
            candidate.visible      = m_visibleChunks.count(macroIdx) != 0;
            candidate.lastUsedTick = record.lastUsedTick;
            candidate.perRun = true;

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                candidate.selectedAt[lod] = record.selectedAt[lod];
                if (m_visibilityEpoch && record.selectedAt[lod] == m_visibilityEpoch)
                    candidate.selectedMask |= uint16_t(1u << lod);
                candidate.lodVertices[lod] = record.lod[lod].valid()
                                           ? record.lod[lod].vertexCount : 0u;
                if (!ceiling.adaptive || !demand || !candidate.lodVertices[lod]) continue;
                const auto k=svo::makePageKey(record.cx,record.cy,record.cz,lod);
                // Treat the feasible explicit pyramid as required coverage
                // even if an older parent could have drawn in its place.
                if (priority && priority->count(k)) {
                    candidate.demanded |= uint16_t(1u<<lod);
                    continue;
                }
                if (!demand->count(k) && !backing.count(k)) continue;
                candidate.demanded |= uint16_t(1u<<lod);
                for (auto l=lod+1; l<svo::SVO_MAX_LODS; ++l) {
                    const unsigned mask=~((1u<<l)-1u);
                    const auto parent=svo::makePageKey(record.cx&mask,record.cy&mask,record.cz&mask,l);
                    if (backing.count(parent)) {
                        candidate.covered |= uint16_t(1u<<lod);
                        break;
                    }
                }
            }

            // ONE distance, to the anchor chunk's own centre, and it is a tiebreak inside
            // the same draw epoch -- nothing more. The eleven per-cascade distances that
            // used to be measured here existed only to answer "is this cascade past its
            // ring", and there are no rings any more.
            const float dx = record.cx * 32.0f + 16.0f - camVoxX;
            const float dy = record.cy * 32.0f + 16.0f - camVoxY;
            const float dz = record.cz * 32.0f + 16.0f - camVoxZ;
            candidate.distance = std::sqrt(dx * dx + dy * dy + dz * dz);

            candidates.push_back(candidate);
        }

        const memory::MeshBudgetPlan plan = memory::planMeshBudget(candidates, ceiling);

        for (const memory::MeshBudgetDrop& drop : plan.drops) {
            const auto it = m_records.find(drop.macroIdx);
            if (it == m_records.end()) continue;

            MeshRun& run = it->second.lod[drop.lod];
            if (run.valid()) {
                released.push_back({ drop.macroIdx, drop.lod, run });
                run = MeshRun{};
                it->second.selectedAt[drop.lod] = 0;
                it->second.staleMask &= uint16_t(~(1u << drop.lod));
                if (!it->second.staleMask) it->second.state = ChunkMeshState::Resident;
            }

            if (drop.evictsChunk) m_records.erase(it);
        }

        return plan;
    }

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

    MeshResolution::DrawHole* MeshResolution::noteHole(const ResolutionRecord& record,
                                                       uint32_t desired) {
        ++m_drawResolution.holeUnits;

        if (m_drawHoles.size() >= kMaxRecordedDrawHoles) return nullptr;

        DrawHole hole;
        hole.macroIdx     = record.macroIdx;
        hole.cx           = record.cx;
        hole.cy           = record.cy;
        hole.cz           = record.cz;
        hole.desired      = desired;
        hole.fallbackMask = record.fallbackMask;
        hole.state        = record.state;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (!record.lod[lod].valid()) continue;
            hole.storedMask |= static_cast<uint16_t>(1u << lod);
            if (resolveRun(record.lod[lod]).valid()) {
                hole.resolvedMask |= static_cast<uint16_t>(1u << lod);
            }
        }

        m_drawHoles.push_back(hole);
        return &m_drawHoles.back();
    }

    void MeshResolution::noteResolution(const ResolutionRecord& record, uint32_t chosen,
                                        uint32_t desired) {
        if (chosen >= svo::SVO_MAX_LODS) { (void)noteHole(record, desired); return; }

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
        if (lod < svo::SVO_MAX_LODS && (record.fallbackMask & (1u << lod))) return DrawLabel::Fallback;

        if (!grid.layers) return DrawLabel::Procedural;
        return grid.layers->anyCovers((int32_t)record.cx, (int32_t)record.cy, (int32_t)record.cz)
             ? DrawLabel::Layer : DrawLabel::Procedural;
    }

    void MeshResolution::buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                        const float* lodMinDist, const float* lodMaxDist,
                                        float blendVoxels,
                                        const CoarseDrawGrid& coarseGrid) {
        // A draw candidate may be occluded or outside the frustum. PageID feedback
        // is the sole source of visibility temperature.
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
        for (auto& list : m_fadeOut) list.clear();
        for (auto& list : m_fadeIn)  list.clear();
        for (auto& list : m_layerRun)    list.clear();
        for (auto& list : m_fallbackRun) list.clear();
        for (auto& n : m_drawProcedural) n = 0;
        for (auto& n : m_drawLayer)      n = 0;
        for (auto& n : m_drawFallback)   n = 0;
        m_drawResolution = DrawResolution{};

        // Reserved to capacity, not merely cleared: noteHole hands the caller a pointer
        // into this vector to fill in the group masks, and a growth reallocation would
        // dangle it.
        m_drawHoles.clear();
        m_drawHoles.reserve(kMaxRecordedDrawHoles);

        if (coarseGrid.any()) {
            buildCoarseDrawLists(camVoxX, camVoxY, camVoxZ, lodMinDist, lodMaxDist, coarseGrid);

            {
                PROFILE_CPU("sealSolidRuns");
                sealSolidRuns();
            }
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

            uint32_t desired = svo::SVO_MAX_LODS;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (dist >= lodMinDist[lod] && dist <= lodMaxDist[lod]) { desired = lod; break; }
            }
            if (desired >= svo::SVO_MAX_LODS) continue;

            // Resolved, not merely stored: picking a cascade whose block the pool has
            // recycled would skip past a coarser one that is still live and call the
            // chunk a hole.
            const auto select = [this, desired](const MeshRun* runs) -> uint32_t {
                for (uint32_t lod = desired; lod < svo::SVO_MAX_LODS; ++lod) {
                    if (resolveRun(runs[lod]).valid()) return lod;
                }
                for (uint32_t lod = 0; lod < desired; ++lod) {
                    if (resolveRun(runs[lod]).valid()) return lod;
                }
                return svo::SVO_MAX_LODS;
            };

            const uint32_t chosen = select(record.lod);
            const MeshRun   run    = (chosen < svo::SVO_MAX_LODS) ? resolveRun(record.lod[chosen])
                                                                  : MeshRun{};
            if (run.valid()) {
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
                (void)noteHole(record, desired);
            }

        }

        sealSolidRuns();

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_drawSolid[lod]   = static_cast<uint32_t>(m_drawLists[lod].size());
            m_drawFadeOut[lod] = static_cast<uint32_t>(m_fadeOut[lod].size());

            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeOut[lod].begin(), m_fadeOut[lod].end());
            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeIn[lod].begin(),  m_fadeIn[lod].end());
        }
    }

    void MeshResolution::buildCoarseDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                              const float* lodMinDist, const float* lodMaxDist,
                                              const CoarseDrawGrid& grid) {
        PROFILE_CPU("buildCoarseDrawLists");

        m_drawEntries.clear();
        m_drawEntries.reserve(m_records.size());
        for (auto& map : m_groupSplit)     map.clear();
        for (auto& map : m_groupEmitted)    map.clear();

        {
        PROFILE_CPU("coarse: entries");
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

            // resolveRun, not valid(): a record can name a run whose block the pool has
            // already recycled. Trusting the stored handle lets a dead record veto its
            // group's coarse draw and then fail to draw anything itself.
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (resolveRun(record.lod[lod]).valid()) { entry.finestMesh = lod; break; }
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
        }

        // A record with nothing drawable is still a MEMBER: it cannot be covered by
        // splitting, so it is exactly the case that must hold its group coarse.
        {
        PROFILE_CPU("coarse: split census");
        for (const DrawEntry& entry : m_drawEntries) {
            if (entry.desired >= svo::SVO_MAX_LODS) continue;

            for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
                if (!grid.coarse[lod]) continue;
                if (entry.group[lod] == UINT32_MAX) continue;

                GroupSplit& split = m_groupSplit[lod][entry.group[lod]];
                ++split.members;
                if (entry.finestMesh < lod)  ++split.canBeFiner;
                if (entry.desired    < lod)  split.wantsFiner = 1u;
            }
        }
        }

        PROFILE_CPU("coarse: emit");
        for (const DrawEntry& entry : m_drawEntries) {
            if (entry.desired >= svo::SVO_MAX_LODS) continue;

            bool covered = false;

            for (uint32_t lod = svo::SVO_MAX_LODS; lod-- > 1; ) {
                if (!grid.coarse[lod]) continue;
                if (entry.group[lod] == UINT32_MAX) continue;

                const auto split = m_groupSplit[lod].find(entry.group[lod]);
                if (split != m_groupSplit[lod].end() && split->second.splits()) continue;

                const ResolutionRecord* anchor = findGroupAnchorRecord(entry.group[lod], lod, grid);
                if (!anchor || !anchor->lod[lod].valid()) continue;

                const MeshRun groupRun = resolveRun(anchor->lod[lod]);
                if (!groupRun.valid()) continue;

                auto [it, fresh] = m_groupEmitted[lod].emplace(entry.group[lod], 1u);
                if (fresh) {
                    pushLabelled(lod, groupRun, labelFor(*anchor, lod, grid));
                    noteResolution(*anchor, lod, entry.desired);
                }

                covered = true;
                break;
            }

            if (covered) continue;

            uint32_t chosen = svo::SVO_MAX_LODS;
            for (uint32_t lod = entry.desired; lod < svo::SVO_MAX_LODS; ++lod) {
                if (grid.coarse[lod]) break;
                if (resolveRun(entry.record->lod[lod]).valid()) { chosen = lod; break; }
            }
            if (chosen >= svo::SVO_MAX_LODS) {
                for (uint32_t lod = 0; lod < entry.desired && lod < svo::SVO_MAX_LODS; ++lod) {
                    if (grid.coarse[lod]) continue;
                    if (resolveRun(entry.record->lod[lod]).valid()) { chosen = lod; break; }
                }
            }

            const MeshRun ownRun = (chosen < svo::SVO_MAX_LODS)
                                 ? resolveRun(entry.record->lod[chosen]) : MeshRun{};
            if (ownRun.valid()) {
                pushLabelled(chosen, ownRun, labelFor(*entry.record, chosen, grid));
                noteResolution(*entry.record, chosen, entry.desired);
            } else if (DrawHole* hole = noteHole(*entry.record, entry.desired)) {
                hole->finestMesh = entry.finestMesh;

                for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
                    const uint16_t bit = static_cast<uint16_t>(1u << lod);

                    if (grid.coarse[lod]) hole->coarseMask |= bit;
                    if (entry.group[lod] == UINT32_MAX) continue;
                    hole->groupValidMask |= bit;

                    const auto split = m_groupSplit[lod].find(entry.group[lod]);
                    if (split != m_groupSplit[lod].end() && split->second.splits()) {
                        hole->needsFinerMask |= bit;
                    }

                    const ResolutionRecord* anchor =
                        findGroupAnchorRecord(entry.group[lod], lod, grid);
                    if (anchor && anchor->lod[lod].valid()) hole->anchorRunMask |= bit;
                }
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

}
