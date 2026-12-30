#include "compute/svo/virtualGeometryFrame.h"

#include <algorithm>
#include <array>
#include <map>
#include <unordered_map>

namespace compute::svo {

    const char* toString(MatchBound bound) {
        switch (bound) {
            case MatchBound::Additions: return "Additions";
            case MatchBound::Supply:    return "Supply";
            case MatchBound::Budget:    return "Budget";
        }
        return "?";
    }

    void expandNeededAncestors(std::vector<NeededChunk>& needed, uint32_t maxLod) {
        if (maxLod == 0) return;

        struct Entry { float distSq; bool guaranteed; VistaDemand demand; };
        std::unordered_map<PageKey, Entry> nearest;
        nearest.reserve(needed.size() * 2);

        // A guarantee propagates UP. An ancestor of a guaranteed chunk is what the puller
        // reads while the chunk itself is still baking, so demoting it would make the
        // guarantee depend on the very arrival it is supposed to cover for.
        const auto note = [&nearest](PageKey key, float distSq, bool guaranteed, VistaDemand demand) {
            auto it = nearest.find(key);
            if (it == nearest.end()) { nearest.emplace(key, Entry{ distSq, guaranteed, demand }); return; }
            it->second.demand = stronger(it->second.demand, demand);
            core::virtualPages::merge(it->second, distSq, guaranteed);
        };

        for (const NeededChunk& chunk : needed) {
            if (chunk.key == kInvalidPageKey) continue;
            note(chunk.key, chunk.distSq, chunk.guaranteed, chunk.demand);
        }

        for (const NeededChunk& chunk : needed) {
            if (chunk.key == kInvalidPageKey) continue;

            core::virtualPages::ancestors(chunk.key,
                [maxLod](PageKey key){return pageKeyLod(key) + 1u < maxLod;}, parentKeyOf,
                [&](PageKey key){
                    note(key, chunk.distSq, chunk.guaranteed, chunk.demand);
                    return true;
                });
        }

        needed.clear();
        needed.reserve(nearest.size());
        for (const auto& entry : nearest) {
            needed.push_back({ entry.first, entry.second.distSq, entry.second.guaranteed, entry.second.demand });
        }
    }

    void sortAdditionQueue(std::vector<AdditionCandidate>& queue) {
        std::sort(queue.begin(), queue.end(),
                  [](const AdditionCandidate& a, const AdditionCandidate& b) {
                      if (a.demand.priority != b.demand.priority)
                          return a.demand.priority < b.demand.priority;
                      return core::virtualPages::before(
                          pageKeyLod(a.key),a.guaranteed,a.distSq,a.key,
                          pageKeyLod(b.key),b.guaranteed,b.distSq,b.key);
                  });
    }

    void sortEvictionQueue(std::vector<EvictionCandidate>& queue) {
        std::sort(queue.begin(), queue.end(),
                  [](const EvictionCandidate& a, const EvictionCandidate& b) {
                      // Only independent leaves reach this comparator.
                      return core::virtualPages::evictFirst(
                          a.retention,a.lastVisibleFrame,a.key,
                          b.retention,b.lastVisibleFrame,b.key);
                  });
    }

    void buildAdditionQueue(const std::vector<NeededChunk>& needed, const IGeometryLedger& ledger,
                            std::vector<AdditionCandidate>& out) {
        out.clear();
        out.reserve(needed.size());

        for (const NeededChunk& chunk : needed) {
            if (chunk.key == kInvalidPageKey) continue;
            if (ledger.isResident(chunk.key)) continue;
            out.push_back({chunk.key, chunk.distSq, chunk.guaranteed, false, chunk.demand});
        }

        sortAdditionQueue(out);
    }

    void buildEvictionQueue(const std::vector<ResidentPageView>& resident,
                            const std::unordered_set<PageKey>& needed,
                            std::vector<EvictionCandidate>& out) {
        out.clear();
        out.reserve(resident.size());

        for (const ResidentPageView& page : resident) {
            if (page.key == kInvalidPageKey) continue;
            if (page.residentChildren != 0) continue;
            if (needed.count(page.key) != 0) continue;
            out.push_back({page.key, page.slot, page.lastVisibleFrame, page.retention});
        }

        sortEvictionQueue(out);
    }

    size_t zipDensity(const std::vector<AdditionCandidate>& additions,
                      const std::vector<EvictionCandidate>& evictions,
                      uint32_t freePages, uint32_t budget,
                      std::vector<PageOperation>& out) {
        out.clear();

        const size_t supply = (size_t)freePages + evictions.size();
        size_t count = std::min(additions.size(), supply);
        count = std::min<size_t>(count, budget);
        if (count == 0) return 0;

        out.reserve(count);

        const size_t fromFree = std::min<size_t>(count, freePages);
        for (size_t i = 0; i < fromFree; ++i) {
            PageOperation op;
            op.addKey = additions[i].key;
            out.push_back(op);
        }

        for (size_t i = fromFree; i < count; ++i) {
            PageOperation op;
            op.addKey   = additions[i].key;
            op.evictKey = evictions[i - fromFree].key;
            out.push_back(op);
        }

        return out.size();
    }

    size_t matchQueues(const std::vector<AdditionCandidate>& additions,
                       const std::vector<EvictionCandidate>& evictions,
                       const std::vector<uint32_t>& freeSlots, uint32_t meshBudget,
                       std::vector<GeometryOperation>& out) {
        out.clear();

        const auto grants = core::virtualPages::grants(additions.size(),meshBudget,freeSlots.size(),evictions.size());
        out.reserve(grants);
        size_t free = 0, victim = 0;
        for (const AdditionCandidate& addition : additions) {
            if (out.size() == grants) break;
            GeometryOperation op;
            op.addKey = addition.key;
            op.demand = addition.demand;
            if (free < freeSlots.size()) {
                op.slot = freeSlots[free++];
            } else if (victim < evictions.size()) {
                op.slot = evictions[victim].slot;
                op.evictKey = evictions[victim++].key;
            } else {
                break;
            }
            out.push_back(op);
        }

        return out.size();
    }

    void VirtualGeometryFrame::reset() {
        m_epoch = m_refreshGranted = 0;
        m_regional = false;
        m_progress = kInvalidPageKey;
        m_nextFocusLod = 0;
        m_additions.clear();
        m_refreshes.clear();
        m_waiting.clear();
        m_evictions.clear();
        m_batch.clear();
        m_needed.clear();
        m_resident.clear();
        m_stats = {};
    }

    void VirtualGeometryFrame::phase1(const std::vector<NeededChunk>& needed,
                                      const IGeometryLedger& ledger) {
        m_batch.clear();

        m_needed.clear();
        m_needed.reserve(needed.size());
        m_additions.clear();
        m_refreshes.clear();
        m_regional = false;
        for (const NeededChunk& chunk : needed) {
            if (chunk.key == kInvalidPageKey) continue;
            m_regional |= chunk.demand.priority < 255;
            if (!m_needed.insert(chunk.key).second) {
                // Both adapters normally submit an expanded, unique frontier.
                // Also resolve overlapping raw callers independent of input order.
                auto& queue=ledger.needsRefresh(chunk.key) ? m_refreshes : m_additions;
                auto it=std::find_if(queue.begin(),queue.end(),[&](const auto& c){ return c.key==chunk.key; });
                if (it!=queue.end()) {
                    it->demand=stronger(it->demand,chunk.demand);
                    it->guaranteed|=chunk.guaranteed;
                    it->distSq=std::min(it->distSq,chunk.distSq);
                }
                continue;
            }
            if (ledger.needsRefresh(chunk.key))
                m_refreshes.push_back({chunk.key, chunk.distSq, chunk.guaranteed, true, chunk.demand});
            else if (!ledger.isResident(chunk.key))
                m_additions.push_back({chunk.key, chunk.distSq, chunk.guaranteed, false, chunk.demand});
        }
        sortAdditionQueue(m_additions);
        ++m_epoch;
        m_refreshGranted = 0;
        m_progress = kInvalidPageKey;
        // A dirty key keeps its first nomination while waiting. Newer edits
        // change its sampled revision but cannot restart the closed region.
        for (auto& c : m_refreshes) {
            const auto prior = m_waiting.find(c.key);
            c.batch = prior == m_waiting.end() ? m_epoch : prior->second;
        }
        m_waiting.clear();
        m_stats.refreshes = static_cast<uint32_t>(m_refreshes.size());

        ledger.collectResidentPages(m_resident);
        buildEvictionQueue(m_resident, m_needed, m_evictions);

        m_stats.neededChunks = static_cast<uint32_t>(m_needed.size());
        m_stats.additions    = static_cast<uint32_t>(m_additions.size());
        m_stats.evictions    = static_cast<uint32_t>(m_evictions.size());
        m_stats.matched      = 0;
    }

    size_t VirtualGeometryFrame::takeRefresh(size_t limit, PageKey focus, uint32_t macroAnchorMask,
                                             const std::unordered_set<PageKey>* selected,
                                             const std::unordered_set<PageKey>* handoff, bool groupFocus,
                                             const std::unordered_set<PageKey>* coverage) {
        auto count = std::min(limit, m_refreshes.size());
        constexpr size_t octet = 2 * 2 * 2;
        // With no active interest or tip (e.g. undo), keep previously drawn
        // L0 siblings together within the same closed batch. The first
        // family always fits. No explicit Vista work uses this tie-break.
        const bool siblings = groupFocus && !m_regional && focus == kInvalidPageKey && limit >= octet;
        const auto drawnKey = [&](PageKey k) {
            const auto l = pageKeyLod(k);
            const auto shift = macroAnchorMask != UINT32_MAX && (macroAnchorMask & (1u<<l)) ? l : 0u;
            return makePageKey(pageKeyX(k)>>shift,pageKeyY(k)>>shift,pageKeyZ(k)>>shift,l);
        };
        // Bounded buckets for the eleven cascades, scoped to priority
        // and epoch. Preserve FIFO outside the explicit exceptions below.
        const auto visible = [&](PageKey k) { return selected && selected->count(drawnKey(k)); };
        const auto pending = [&](PageKey k) { return handoff && handoff->count(k); };
        for (auto& c : m_refreshes) {
            c.drawn=visible(c.key);
            c.handoff=pending(c.key);
            c.siblings=siblings && c.drawn && !pageKeyLod(c.key);
        }
        const auto before = [&](const auto& a, const auto& b) {
            if (a.drawn != b.drawn) return a.drawn;
            if (a.handoff != b.handoff) return a.handoff;
            if (a.siblings && b.siblings && parentKeyOf(a.key) != parentKeyOf(b.key))
                return parentKeyOf(a.key) < parentKeyOf(b.key);
            if (a.distSq != b.distSq) return a.distSq < b.distSq;
            return a.key < b.key;
        };
        if (m_refreshes.size()>1) {
            using Levels = std::array<std::vector<AdditionCandidate>,16>;
            std::map<std::pair<unsigned,uint64_t>,Levels> closed;
            for (const auto& c : m_refreshes)
                closed[{c.demand.priority,c.batch}][pageKeyLod(c.key)].push_back(c);
            m_refreshes.clear();
            for (auto& region : closed) for (auto& level : region.second) {
                std::sort(level.begin(),level.end(),before);
                m_refreshes.insert(m_refreshes.end(),level.begin(),level.end());
            }
        }
        // The native ledger nominates only existing parents of dirty
        // visible draws. Mix these into the same dispatch, never charge
        // them to admissions or bypass an explicit higher priority.
        // Leave alternate focus-family ticks and FIFO progress intact.
        size_t reservedCover=0;
        if (coverage && !coverage->empty() && count>=3 && count<m_refreshes.size() &&
            !(groupFocus && focus!=kInvalidPageKey && (m_epoch&1))) {
            const unsigned priority=m_refreshes.front().demand.priority;
            for (auto i=m_refreshes.begin();i!=m_refreshes.end() && reservedCover<count/3;++i) {
                if (i->demand.priority!=priority) break;
                if (!coverage->count(i->key)) continue;
                i->fallback=true;
                std::rotate(m_refreshes.begin()+reservedCover,i,i+1);
                ++reservedCover;
            }
        }
        if (siblings && count < m_refreshes.size()) {
            const auto& next = m_refreshes[count];
            while (count && next.siblings) {
                const auto& last = m_refreshes[count-1];
                if (!last.siblings || last.batch != next.batch || last.handoff != next.handoff ||
                    parentKeyOf(last.key) != parentKeyOf(next.key)) break;
                --count;
            }
        }
        // If a full sibling octet did not fit alongside the reserved
        // coverage, alternate complete octets with their covering parents.
        if (reservedCover && count==reservedCover && !(m_epoch&1u)) {
            auto first=m_refreshes.begin()+reservedCover;
            auto last=std::find_if(first+1,m_refreshes.end(),[&](const auto& c) {
                return !c.siblings || c.batch!=first->batch || parentKeyOf(c.key)!=parentKeyOf(first->key);
            });
            count=static_cast<size_t>(last-first);
            std::rotate(m_refreshes.begin(),first,last);
        }
        m_refreshGranted = count;
        const bool explicitWork = count && m_refreshes.front().demand.priority < 255;
        // The DX12 mesher reads the positive corner halo. A single edited
        // sample owner can therefore affect up to eight already selected
        // L0 pages. Keep these P0 consumers together on alternate ticks.
        // Leave every even epoch to FIFO, including the progress grant.
        if (groupFocus && explicitWork && (m_epoch & 1) && limit >= octet &&
            focus != kInvalidPageKey && visible(focus) && !pageKeyLod(focus)) {
            const auto touches = [](int owner, int page) {
                return page == owner || page == owner - 1;
            };
            const auto eligible = [](const auto& c) {
                return c.drawn && !c.demand.priority && !pageKeyLod(c.key);
            };
            // A brush crossing toward a positive face can modify the next
            // owner before the center moves. Use spare lanes for the three
            // complementary face consumers in visitDensityHalo(reverse).
            // Preserve the complete corner set and never split the extras.
            const auto positiveFace = [&](PageKey k) {
                const int dx = pageKeyX(k) - pageKeyX(focus);
                const int dy = pageKeyY(k) - pageKeyY(focus);
                const int dz = pageKeyZ(k) - pageKeyZ(focus);
                return dx >= 0 && dy >= 0 && dz >= 0 && dx + dy + dz == 1;
            };
            size_t corners = 0, faces = 0;
            for (auto& c : m_refreshes) {
                c.focusFamily = eligible(c) &&
                    touches(pageKeyX(focus), pageKeyX(c.key)) &&
                    touches(pageKeyY(focus), pageKeyY(c.key)) &&
                    touches(pageKeyZ(focus), pageKeyZ(c.key));
                corners += c.focusFamily;
                faces += eligible(c) && positiveFace(c.key);
            }
            if (corners && faces && corners + faces <= count)
                for (auto& c : m_refreshes)
                    if (eligible(c) && positiveFace(c.key)) c.focusFamily = true;
            std::stable_partition(m_refreshes.begin(), m_refreshes.end(),
                                  [](const auto& c) { return c.focusFamily; });
        }
        // A visible coarse tip may be the only available surface under a
        // physical cut. Give it one lane if its finer levels are unavailable.
        if (explicitWork && focus!=kInvalidPageKey && selected && count>1) {
            auto cover=std::find_if(m_refreshes.begin(),m_refreshes.end(),[&](const auto& c) {
                const auto l=pageKeyLod(c.key);
                const auto k=drawnKey(c.key);
                return l && c.drawn && c.demand.priority==m_refreshes.front().demand.priority &&
                    l==c.demand.effective && makePageKey(pageKeyX(focus)>>l,pageKeyY(focus)>>l,
                                                         pageKeyZ(focus)>>l,l)==k;
            });
            if (cover>=m_refreshes.begin()+count && cover!=m_refreshes.end()) {
                cover->fallback=true;
                std::rotate(m_refreshes.begin(),cover,cover+1);
            }
        }
        if (explicitWork && count < m_refreshes.size() && m_epoch % 8 == 0) {
            // At most one grant every eight ticks goes to an older class
            // that would otherwise starve throughout a continuous hold.
            auto last = m_refreshes.begin()+count-1;
            auto oldest = m_refreshes.end();
            for (auto it=last+1; it!=m_refreshes.end(); ++it)
                if (it->demand.priority > last->demand.priority && m_epoch-it->batch >= 8 &&
                    (oldest==m_refreshes.end() || it->batch < oldest->batch)) oldest=it;
            if (oldest != m_refreshes.end()) {
                m_progress = oldest->key;
                std::rotate(last,oldest,oldest+1);
            }
        }
        // Compatibility path for callers without registered interests.
        // The finest retained page may be hidden by an incomplete family.
        // Prefer dirty draws, then the finest retained focus candidate,
        // then rotate through its ancestors. Always leave a FIFO lane. These
        // are permutations of the already-dirty camera set, never requests.
        if (!m_regional && focus != kInvalidPageKey && limit > 1 && count < m_refreshes.size()) {
            constexpr unsigned levels = 16; // PageKey has a four-bit LOD field.
            std::array<PageKey, levels> lineage;
            lineage.fill(kInvalidPageKey);
            PageKey drawn = kInvalidPageKey, finest = kInvalidPageKey;
            for (const auto& candidate : m_refreshes) {
                const auto l = pageKeyLod(candidate.key);
                const auto coord = [&](int32_t v) {
                    if (macroAnchorMask == UINT32_MAX) return v >> l;
                    return (macroAnchorMask & (1u << l)) ? v & -int32_t(1u << l) : v;
                };
                const auto x=pageKeyX(focus), y=pageKeyY(focus), z=pageKeyZ(focus);
                if (makePageKey(coord(x),coord(y),coord(z),l) != candidate.key) continue;
                lineage[l] = candidate.key;
                if (finest == kInvalidPageKey || l < pageKeyLod(finest)) finest = candidate.key;
                if (selected && selected->count(makePageKey(x>>l,y>>l,z>>l,l))) drawn = candidate.key;
            }
            size_t reserved = 0;
            const auto prefer = [&](PageKey k) {
                if (k == kInvalidPageKey || reserved+1 >= count) return;
                const auto first = m_refreshes.begin()+reserved;
                auto it = std::find_if(first,m_refreshes.end(),[k](const auto& c){ return c.key==k; });
                if (it==m_refreshes.end()) return;
                std::rotate(first,it,it+1);
                ++reserved;
            };
            prefer(drawn);
            // A cold DX fill may already own its slot but still need its
            // first usable payload. Share at most a quarter of the slice
            // with such families, preserving both the current tip and FIFO.
            if (handoff && !handoff->empty()) {
                const size_t end = reserved + count/4;
                for (size_t i=reserved; i<m_refreshes.size() && reserved<end; ++i) {
                    const auto k=m_refreshes[i].key;
                    if (handoff->count(k)) prefer(k);
                }
            }
            // A corner belongs to several visible meshes, possibly at
            // different cascades. Serve the other dirty draws before
            // hidden ancestors. Preserve waiting order among those draws
            // and keep one ordinary lane even under continuous editing.
            if (selected) {
                for (size_t i=reserved; i<m_refreshes.size() && reserved+1<count; ++i) {
                    const auto k=m_refreshes[i].key;
                    const auto l=pageKeyLod(k);
                    const auto shift=macroAnchorMask==UINT32_MAX ? 0u : l;
                    const auto unit=makePageKey(pageKeyX(k)>>shift,pageKeyY(k)>>shift,pageKeyZ(k)>>shift,l);
                    if (selected->count(unit)) {
                        const auto it=m_refreshes.begin()+i;
                        std::rotate(m_refreshes.begin()+reserved,it,it+1);
                        ++reserved;
                    }
                }
            }
            if (finest != drawn) prefer(finest);
            for (unsigned i=0; i<levels && reserved+1<count; ++i) {
                const auto l=(m_nextFocusLod+i)%levels;
                const auto k=lineage[l];
                if (k==kInvalidPageKey || k==drawn || k==finest) continue;
                prefer(k);
                m_nextFocusLod=(l+1)%levels;
                break;
            }
            // Keep the relative order and precedence of ordinary work.
            std::rotate(m_refreshes.begin(),m_refreshes.begin()+reserved,m_refreshes.begin()+count);
        }
        m_waiting.clear();
        for (size_t i = count; i < m_refreshes.size(); ++i)
            m_waiting.emplace(m_refreshes[i].key, m_refreshes[i].batch);
        return count;
    }

    size_t VirtualGeometryFrame::phase2(const std::vector<uint32_t>& freeSlots,
                                        uint32_t meshBudget, uint32_t dispatchCapacity, PageKey focus,
                                        uint32_t macroAnchorMask, size_t refreshLimit,
                                        const std::unordered_set<PageKey>* selected) {
        const size_t matched = matchQueues(m_additions, m_evictions, freeSlots, meshBudget, m_batch);

        m_stats.matched = static_cast<uint32_t>(matched);
        if (matched == m_additions.size())    m_stats.bound = MatchBound::Additions;
        else if (matched == meshBudget)       m_stats.bound = MatchBound::Budget;
        else                                  m_stats.bound = MatchBound::Supply;

        if (dispatchCapacity == UINT32_MAX) dispatchCapacity = meshBudget;
        if (dispatchCapacity) {
            const auto remaining=dispatchCapacity > matched ? dispatchCapacity-matched : 0;
            const auto count = takeRefresh(std::min<size_t>(remaining,refreshLimit), focus, macroAnchorMask, selected);
            for (size_t i = 0; i < count; ++i) {
                GeometryOperation op;
                op.refresh = true;
                op.addKey = m_refreshes[i].key;
                op.demand = m_refreshes[i].demand;
                m_batch.push_back(op);
            }
        }
        // Independent limits still apply. Physical submission must not
        // put lower priority admissions ahead of granted P0 refreshes.
        std::stable_sort(m_batch.begin(),m_batch.end(),[](const auto& a,const auto& b) {
            return a.demand.priority < b.demand.priority;
        });
        m_stats.matched = static_cast<uint32_t>(m_batch.size());
        return m_batch.size();
    }

    void VirtualGeometryFrame::phase3(IGeometryPhaseSink& sink) {
        sink.applyOperations(m_batch);
        sink.flipTables();
    }

    void VirtualGeometryFrame::phase4(IGeometryPhaseSink& sink) { sink.meshOperations(m_batch); }

}
