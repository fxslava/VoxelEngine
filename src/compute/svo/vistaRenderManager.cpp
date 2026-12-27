#include "compute/svo/vistaRenderManager.h"
#include "compute/svo/adaptiveResidency.h"
#include <chrono>
#include "core/profiler.h"

#include <algorithm>
#include <cmath>

namespace compute::render {
    namespace {
        constexpr uint64_t unitKey(uint32_t lod, uint32_t unitIdx) {
            return (static_cast<uint64_t>(lod) << 32) | unitIdx;
        }

        // Voxels, not metres. Every distance band in the draw path is in the LOD0 voxel
        // grid -- `record.cx * 32 + 16` -- and mixing the two is how a cascade ends up
        // selected for a unit that is nowhere near it.
        constexpr float kVoxelsPerChunk = 32.0f;
    }

    void VistaRenderManager::configure(uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                       const VistaRenderConfig& config) {
        m_gridX  = gridX;
        m_gridY  = gridY;
        m_gridZ  = gridZ;
        m_config = config;
        clear();
    }

    void VistaRenderManager::clear() {
        m_list.clear();
        m_drawKeys.clear();
        m_plugs.clear();
        m_dependencies.clear();
        m_holes.clear();
        for (auto& list : m_draw) list.clear();
        m_resolvable.clear();
        m_stats = VistaRenderStats{};
        m_occupancyCalls = 0;
        m_occupancyNanos = 0;
    }

    uint32_t VistaRenderManager::anchorMacroOf(uint32_t lod, uint32_t unitIdx) const {
        if (lod == 0) return unitIdx;

        const svo::GroupAnchor anchor = svo::coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
        if (!anchor.valid) return UINT32_MAX;

        return static_cast<uint32_t>((size_t)anchor.cy * m_gridX * m_gridZ
                                   + (size_t)anchor.cz * m_gridX + anchor.cx);
    }

    bool VistaRenderManager::occupied(uint32_t lod, uint32_t unitIdx) const {
        // No oracle is the conservative answer, not the cheap one: without one, every unit
        // is assumed to hold something and the traversal never stops early.
        if (!m_occupied) return true;

        const auto began = std::chrono::steady_clock::now();
        const bool answer = m_occupied(lod, unitIdx);
        m_occupancyNanos += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - began).count());
        ++m_occupancyCalls;
        return answer;
    }

    bool VistaRenderManager::meshedEmpty(uint32_t lod, uint32_t unitIdx) const {
        return m_knownEmpty && m_knownEmpty(lod, unitIdx);
    }

    uint32_t VistaRenderManager::desiredLodFor(uint32_t lod, uint32_t unitIdx,
                                               const View& view) const {
        if (!view.lodMinDist || !view.lodMaxDist) return lod;

        const svo::GroupAnchor anchor = svo::coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
        if (!anchor.valid) return lod;

        const float span = static_cast<float>(svo::coarseGroupSpan(lod));
        const float half = span * kVoxelsPerChunk * 0.5f;

        const float dx = anchor.cx * kVoxelsPerChunk + half - view.camVoxX;
        const float dy = anchor.cy * kVoxelsPerChunk + half - view.camVoxY;
        const float dz = anchor.cz * kVoxelsPerChunk + half - view.camVoxZ;
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

        for (uint32_t band = 0; band < svo::SVO_MAX_LODS; ++band) {
            if (dist >= view.lodMinDist[band] && dist <= view.lodMaxDist[band]) return band;
        }
        return svo::SVO_MAX_LODS;
    }

    MeshRun VistaRenderManager::runFor(uint32_t lod, uint32_t unitIdx,
                                       const MeshResolution& cache) const {
        const uint32_t anchorIdx = anchorMacroOf(lod, unitIdx);
        if (anchorIdx == UINT32_MAX) return MeshRun{};

        const ResolutionRecord* record = cache.find(anchorIdx);
        if (!record) return MeshRun{};

        return cache.resolveRun(record->lod[lod]);
    }

    uint32_t VistaRenderManager::childrenOf(uint32_t lod, uint32_t unitIdx, Unit* out) const {
        if (lod == 0) return 0;

        const svo::CoarseGrid here  = svo::coarseGridFor(m_gridX, m_gridY, m_gridZ, lod);
        const svo::CoarseGrid below = svo::coarseGridFor(m_gridX, m_gridY, m_gridZ, lod - 1u);
        if (here.cells() == 0 || below.cells() == 0 || unitIdx >= here.cells()) return 0;

        const uint32_t gx = unitIdx % here.x;
        const uint32_t gz = (unitIdx / here.x) % here.z;
        const uint32_t gy = unitIdx / (here.x * here.z);

        uint32_t count = 0;
        for (uint32_t dy = 0; dy < 2; ++dy) {
            for (uint32_t dz = 0; dz < 2; ++dz) {
                for (uint32_t dx = 0; dx < 2; ++dx) {
                    const uint32_t cx = gx * 2u + dx;
                    const uint32_t cy = gy * 2u + dy;
                    const uint32_t cz = gz * 2u + dz;

                    // The world does not divide evenly, so the last group along an axis has
                    // fewer than eight children. A child off the grid is not a hole -- there
                    // is no volume there to leave uncovered.
                    if (cx >= below.x || cy >= below.y || cz >= below.z) continue;

                    out[count].lod     = lod - 1u;
                    out[count].unitIdx = cy * below.x * below.z + cz * below.x + cx;
                    ++count;
                }
            }
        }
        return count;
    }

    bool VistaRenderManager::subtreeResident(uint32_t lod, uint32_t unitIdx,
                                             const MeshResolution& cache, uint32_t depthLeft) {
        const uint64_t key = unitKey(lod, unitIdx);
        const auto cached = m_resolvable.find(key);
        if (cached != m_resolvable.end()) return cached->second != 0;

        bool ok = runFor(lod, unitIdx, cache).valid();

        // A unit that holds nothing covers its own volume by drawing nothing, which is a
        // seamless cover. Asking the cache for it would be asking for air.
        if (!ok && !occupied(lod, unitIdx)) ok = true;
        if (!ok && meshedEmpty(lod, unitIdx)) ok = true;

        if (!ok && lod > 0 && depthLeft > 0) {
            Unit children[8];
            const uint32_t count = childrenOf(lod, unitIdx, children);

            ok = count > 0;
            for (uint32_t i = 0; i < count && ok; ++i) {
                ok = subtreeResident(children[i].lod, children[i].unitIdx, cache, depthLeft - 1u);
            }
        }

        m_resolvable.emplace(key, ok ? 1u : 0u);
        return ok;
    }

    void VistaRenderManager::emit(uint32_t lod, const MeshRun& run) {
        if (!run.valid()) return;

        m_draw[lod].push_back({ run.vertexCount, run.firstVertex });
        m_stats.drawnVertices += run.vertexCount;
        ++m_stats.emitted;
        ++m_stats.emittedAtLod[lod];
    }

    void VistaRenderManager::miss(uint32_t lod, uint32_t unitIdx, const MeshResolution& cache) {
        ++m_stats.holes;

        const uint32_t macroIdx = anchorMacroOf(lod, unitIdx);

        const svo::GroupAnchor anchor = svo::coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
        const svo::PageKey key = anchor.valid
            ? svo::makePageKey(anchor.cx, anchor.cy, anchor.cz, lod)
            : svo::kInvalidPageKey;

        // Split the one failed runFor() into the three separate answers it collapses.
        // "No record", "a record with no run here" and "a run the pool no longer holds"
        // are three different defects and only the third is a resolveRun() failure.
        VistaHole hole;
        hole.key      = key;
        hole.macroIdx = macroIdx;
        hole.lod      = lod;
        hole.unitIdx  = unitIdx;

        if (macroIdx != UINT32_MAX) {
            if (const ResolutionRecord* record = cache.find(macroIdx)) {
                hole.recordFound    = true;
                hole.recordResident = record->state == ChunkMeshState::Resident;
                hole.storedRun      = record->lod[lod].valid();
                hole.resolved       = cache.resolveRun(record->lod[lod]).valid();
            }
        }

        uint32_t sourceLod = svo::SVO_MAX_LODS;
        for (uint32_t source = lod + 1u; source < svo::SVO_MAX_LODS; ++source) {
            const svo::GroupRef up = anchor.valid
                ? svo::coarseGroupOf(anchor.cx, anchor.cy, anchor.cz, source,
                                     m_gridX, m_gridY, m_gridZ)
                : svo::GroupRef{};
            if (!up.valid) continue;

            if (runFor(source, up.index, cache).valid()) { sourceLod = source; break; }
        }
        hole.sourceLod = sourceLod;

        if (m_holes.size() < kMaxRecordedHoles) m_holes.push_back(hole);

        // ASK FOR IT IN EVERY MODE. This used to return here unless the mode was
        // MaxDetailWithFallback, which tied the request to the way the gap is DRAWN: in
        // seamless mode a missing unit was counted as a hole and never asked for, so a run
        // the budget sweep took could never come back on its own. Measured on
        // geometry_20260825_235813.trace: 2 HOLE(s) and 0 plug(s), frame after frame, with
        // L1 (32,2,28) holding 8079 vertices' worth of geometry that nothing requested.
        requestPlug(lod, unitIdx, sourceLod);
    }

    void VistaRenderManager::requestPlug(uint32_t lod, uint32_t unitIdx, uint32_t sourceLod) {
        const uint32_t macroIdx = anchorMacroOf(lod, unitIdx);
        if (macroIdx == UINT32_MAX) return;

        const svo::GroupAnchor anchor = svo::coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
        if (!anchor.valid) return;

        if (m_plugs.size() >= kMaxPlugRequests) return;

        // The plug is meshed at the MISSING unit's own extent from whatever coarse data is
        // resident above it -- it is not the ancestor's block drawn in its place. Drawing
        // the ancestor would overlap the siblings that did arrive, which is the draw-side
        // fallback this engine already tried and reverted; see test_mesher_plug.cpp.
        VistaPlugRequest request;
        request.lod       = lod;
        request.unitIdx   = unitIdx;
        request.macroIdx  = macroIdx;
        request.key       = svo::makePageKey(anchor.cx, anchor.cy, anchor.cz, lod);
        request.sourceLod = sourceLod;

        m_plugs.push_back(request);
        ++m_stats.plugs;
    }

    void VistaRenderManager::requestMissingChildren(uint32_t lod, uint32_t unitIdx,
                                                    const MeshResolution& cache) {
        if (lod == 0) return;

        Unit children[8];
        const uint32_t count = childrenOf(lod, unitIdx, children);

        for (uint32_t i = 0; i < count; ++i) {
            const Unit& child = children[i];

            // Air and measured-empty units cover themselves by drawing nothing; asking for
            // either is asking for a bake that has already been done or is not needed.
            if (!occupied(child.lod, child.unitIdx)) continue;
            if (meshedEmpty(child.lod, child.unitIdx)) continue;
            if (runFor(child.lod, child.unitIdx, cache).valid()) continue;

            // ONE LEVEL PER FRAME, deliberately. When these land the split succeeds and the
            // traversal descends, which asks for the next level -- convergence a step at a
            // time rather than a whole subtree demanded from a cold cache at once.
            requestPlug(child.lod, child.unitIdx, lod);
        }
    }

    void VistaRenderManager::visit(uint32_t lod, uint32_t unitIdx, uint32_t depthLeft,
                                   const MeshResolution& cache, const View& view) {
        ++m_stats.visited;

        if (!occupied(lod, unitIdx)) { ++m_stats.culledEmpty; return; }

        const uint32_t desired = std::max(view.minimumLod, desiredLodFor(lod, unitIdx, view));

        bool wantsFiner = lod > 0 && desired < lod;
        if (view.feedbackSplits && lod > 0) {
            const auto a = svo::coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
            wantsFiner = a.valid && view.feedbackSplits->count(svo::makePageKey(a.cx,a.cy,a.cz,lod));
        }

        if (wantsFiner && depthLeft == 0) ++m_stats.depthCapped;

        if (wantsFiner && depthLeft > 0) {
            Unit children[8];
            const uint32_t count = childrenOf(lod, unitIdx, children);

            // Capture the complete frontier, including ready siblings.
            // A missing-only plug list forgets successful bakes immediately,
            // so the next phase can trade one sibling for another forever.
            for (uint32_t i = 0; i < count; ++i) {
                const auto& c = children[i];
                // A measured-empty child is camera coverage too. Its revision
                // can change while a split remains stationary.
                if (!runFor(c.lod, c.unitIdx, cache).valid() && !meshedEmpty(c.lod,c.unitIdx)) continue;
                const auto a = svo::coarseGroupAnchor(c.unitIdx, c.lod, m_gridX, m_gridY, m_gridZ);
                if (a.valid) m_dependencies.push_back(svo::makePageKey(a.cx,a.cy,a.cz,c.lod));
            }

            bool split = count > 0;

            if (split && m_mode == VistaRenderMode::SeamlessResidency) {
                for (uint32_t i = 0; i < count && split; ++i) {
                    // A descendant cannot stand in for a missing child if
                    // the bounded feedback path stops at that child.
                    split = subtreeResident(children[i].lod, children[i].unitIdx, cache,
                                            view.feedbackSplits ? 0u : depthLeft - 1u);
                }
                if (!split) {
                    ++m_stats.heldCoarse;

                    // Holding coarse is a DISPLAY decision -- the screen shows the parent
                    // rather than a gap. It must not also be a decision to stop wanting the
                    // detail, or the cache can never reach the state that lets the split
                    // happen and the volume stays coarse for good.
                    requestMissingChildren(lod, unitIdx, cache);
                }
            }

            if (split) {
                ++m_stats.descents;
                for (uint32_t i = 0; i < count; ++i) {
                    visit(children[i].lod, children[i].unitIdx, depthLeft - 1u, cache, view);
                }
                return;
            }
        }

        const MeshRun run = runFor(lod, unitIdx, cache);
        if (run.valid()) {
            const auto a = svo::coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
            if (a.valid) m_drawKeys.push_back(svo::makePageKey(a.cx,a.cy,a.cz,lod));
            emit(lod, run);
        }
        else if (meshedEmpty(lod, unitIdx)) ++m_stats.meshedEmpty;
        else                                miss(lod, unitIdx, cache);
    }

    void VistaRenderManager::buildCover(const std::vector<svo::NeededChunk>& leaves,
                                         const MeshResolution& cache,
                                         std::unordered_set<svo::PageKey>& selected,
                                         const std::function<bool(svo::PageKey,svo::PageKey)>& canReplace) {
        using namespace svo;
        clear();
        const auto unit=[&](PageKey k) {
            const auto g=coarseGridFor(m_gridX,m_gridY,m_gridZ,pageKeyLod(k));
            return uint32_t((pageKeyY(k)*g.z+pageKeyZ(k))*g.x+pageKeyX(k));
        };
        const auto cover=[&](PageKey k){ return runFor(pageKeyLod(k),unit(k),cache).valid(); };
        const auto ready=[&](PageKey k){ return cover(k) || meshedEmpty(pageKeyLod(k),unit(k)); };
        m_stats.roots=m_stats.visited=uint32_t(leaves.size());
        std::unordered_set<PageKey> proposal;
        m_stats.holes=AdaptiveResidency::selectCover(leaves,ready,cover,proposal,m_stats.heldCoarse);
        if (canReplace && !selected.empty()) {
            // Previous and proposed selections are disjoint cuts. Their
            // differences are whole parent-to-children handoffs, or the
            // reverse when a new sibling is still being admitted.
            const auto regroup = [&](const auto& fine, const auto& coarse, bool splitting) {
                std::unordered_map<PageKey,std::vector<PageKey>> families;
                for (auto k : fine) {
                    if (coarse.count(k)) continue;
                    auto p=k;
                    while (pageKeyLod(p)+1<SVO_MAX_LODS) {
                        p=parentKeyOf(p);
                        if (!coarse.count(p)) continue;
                        families[p].push_back(k);
                        break;
                    }
                }
                for (const auto& [parent, children] : families) {
                    const bool safe=std::all_of(children.begin(),children.end(),[&](PageKey child) {
                        return splitting ? canReplace(parent,child) : canReplace(child,parent);
                    });
                    if (safe) continue;
                    // Never suppress the only valid coverage. In particular
                    // a capacity sweep may already have removed the old run.
                    if (splitting && ready(parent)) {
                        for (auto child : children) proposal.erase(child);
                        proposal.insert(parent);
                        ++m_stats.heldCoarse;
                    } else if (!splitting && std::all_of(children.begin(),children.end(),ready)) {
                        proposal.erase(parent);
                        proposal.insert(children.begin(),children.end());
                    }
                }
            };
            regroup(proposal,selected,true);
            regroup(selected,proposal,false);
        }
        selected.swap(proposal);
        for (auto k : selected) {
            const auto l=pageKeyLod(k);
            auto run=runFor(l,unit(k),cache);
            if (!run.valid()) { ++m_stats.meshedEmpty; continue; }
            m_drawKeys.push_back(makePageKey(pageKeyX(k)<<l,pageKeyY(k)<<l,pageKeyZ(k)<<l,l));
            emit(l,run);
        }
    }

    void VistaRenderManager::build(const std::vector<svo::NeededChunk>& vistaNeeded,
                                   const MeshResolution& cache, const View& view) {
        PROFILE_CPU("VistaRender::build");

        clear();
        if (!isReady()) return;

        m_list.reserve(vistaNeeded.size());

        for (const svo::NeededChunk& needed : vistaNeeded) {
            const uint32_t lod = svo::pageKeyLod(needed.key);
            if (lod >= svo::SVO_MAX_LODS) continue;

            const int32_t cx = svo::pageKeyX(needed.key);
            const int32_t cy = svo::pageKeyY(needed.key);
            const int32_t cz = svo::pageKeyZ(needed.key);

            const svo::GroupRef unit = svo::coarseGroupOf(cx, cy, cz, lod, m_gridX, m_gridY, m_gridZ);
            if (!unit.valid) continue;

            VistaNode node;
            node.key      = needed.key;
            node.lod      = lod;
            node.unitIdx  = unit.index;
            node.macroIdx = anchorMacroOf(lod, unit.index);
            node.distSq   = needed.distSq;
            m_list.push_back(node);
        }

        m_stats.roots = static_cast<uint32_t>(m_list.size());

        // Crossing a Vista shell can change the root itself. A fine root
        // with no run yet may have a ready ancestor from the previous
        // partition. Substitute that ancestor for its entire subtree,
        // never overdraw a ready sibling. Keep asking for all Vista roots.
        std::unordered_set<svo::PageKey> covers, drawn;
        const auto ancestor = [](svo::PageKey k, unsigned lod) {
            const int mask = -int(svo::coarseGroupSpan(lod));
            return svo::makePageKey(svo::pageKeyX(k)&mask,svo::pageKeyY(k)&mask,
                                    svo::pageKeyZ(k)&mask,lod);
        };
        const auto indexOf = [&](svo::PageKey k) {
            return svo::coarseGroupOf(svo::pageKeyX(k),svo::pageKeyY(k),svo::pageKeyZ(k),
                                      svo::pageKeyLod(k),m_gridX,m_gridY,m_gridZ).index;
        };
        if (view.retainCover && m_mode == VistaRenderMode::SeamlessResidency) {
            for (const auto& root : m_list) {
                if (runFor(root.lod,root.unitIdx,cache).valid() ||
                    meshedEmpty(root.lod,root.unitIdx) || !occupied(root.lod,root.unitIdx)) continue;
                for (auto l=root.lod+1; l<svo::SVO_MAX_LODS; ++l) {
                    const auto k = ancestor(root.key,l);
                    if (runFor(l,indexOf(k),cache).valid()) { covers.insert(k); break; }
                }
            }
        }
        for (const VistaNode& root : m_list) {
            auto k = root.key;
            if (!covers.empty()) {
                for (auto l=root.lod+1; l<svo::SVO_MAX_LODS; ++l) {
                    const auto a = ancestor(root.key,l);
                    if (covers.count(a)) k = a;
                }
            }
            if (k == root.key) visit(root.lod, root.unitIdx, m_config.maxDescentDepth, cache, view);
            else if (drawn.insert(k).second) {
                ++m_stats.heldCoarse;
                m_dependencies.push_back(k);
                m_drawKeys.push_back(k);
                emit(svo::pageKeyLod(k),runFor(svo::pageKeyLod(k),indexOf(k),cache));
            }
        }

        m_stats.occupancyCalls  = m_occupancyCalls;
        m_stats.occupancyMicros = m_occupancyNanos / 1000u;
    }

}
