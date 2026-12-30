#pragma once

#include "compute/svo/csgCompiler.h"
#include "compute/svo/wave41Trace.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace dxcompute {

// The native ledger couples each density slot and mesh handle. The shared
// VirtualGeometryFrame owns ranking and matching. Neither the editor nor a
// density upload allocates a page.
class Residency final : public compute::svo::IGeometryLedger {
    using Key = compute::svo::PageKey;

public:
    static constexpr unsigned Slots = 1536;
    explicit Residency(unsigned slots = Slots) : limit_(slots) {
        if (!slots || slots > Slots) throw std::invalid_argument("Invalid density slot limit");
    }
    struct Entry {
        unsigned slot;
        uint64_t lastVisible = 0;
        uint64_t revision = 0;
        bool dirty = false;
        bool ready = true;
        bool refreshedWhileHidden = false;
        uint64_t required = 0; // latest local sample dependency, including the positive halo
        unsigned deferred = 0;
        // A procedural transform has no TerrainStore revision. Track the
        // geometry submissions at the local edit and the latest rebuild.
        uint64_t changedAt = 0, bakedAt = 0;
    };
    using Table = std::unordered_map<Key, Entry>;
    struct Counters {
        uint64_t fills = 0, evictions = 0, requests = 0, temperatureUpdates = 0, refreshes = 0;
    };

    unsigned capacity() const { return limit_; }
    const Table& pages() const { return current_; }
    const Counters& counters(unsigned lod) const { return counters_[lod]; }
    const auto& refreshes() const { return refresh_; }

    static void trace(const char* event, Key key, const Entry& entry) {
        using namespace compute::svo;
        tracePage(event, {pageKeyLod(key),pageKeyX(key),pageKeyY(key),pageKeyZ(key)},
                  entry.slot, entry.revision);
    }

    // A provider, coordinate system or mesh pool replacement invalidates every
    // handle, even if the new world uses identical keys. Retire CPU ownership
    // immediately. GPU slot reuse stays ordered on the geometry queue.
    void invalidate(const compute::svo::SvoWorldConfig& world,
                    const compute::svo::WorldBounds& dirty, bool resetGrid,
                    const std::vector<compute::svo::WorldBounds>& regions={}) {
        using namespace compute::svo;
        if (resetGrid) {
            for (const auto& [key, entry] : current_) {
                trace("evict", key, entry);
                ++counters_[pageKeyLod(key)].evictions;
            }
            current_.clear();
            handoff_.clear();
            next_.clear();
            retire_.clear();
            refresh_.clear();
            return;
        }
        if (dirty.isEmpty()) return;
        newInvalidation_ = true;
        core::virtualPages::refresh(current_,[&](Key key) {
            const auto query=csgCoarseQueryBounds(
                    world, pageKeyX(key), pageKeyY(key), pageKeyZ(key), pageKeyLod(key));
            return boundsOverlap(dirty,query) && (regions.empty() ||
                    std::any_of(regions.begin(),regions.end(),
                                [&](const auto& box){ return boundsOverlap(box,query); }));
        }, [&](Key, Entry& entry){
            entry.dirty = true;
            entry.changedAt = lastSubmission_+1;
        });
    }

    // Only the just-completed GPU readback establishes which levels of
    // detail were deferred. Retire by level, not by stale slot number:
    // meanwhile the next frame may have recycled a slot for another key.
    void retireBelow(unsigned minimumLod) {
        for (auto it = current_.begin(); it != current_.end();) {
            const unsigned lod = compute::svo::pageKeyLod(it->first);
            if (lod < minimumLod) {
                if (compute::svo::traceDecisions()) trace("evictMeshCut", it->first, it->second);
                trace("evict", it->first, it->second);
                ++counters_[lod].evictions;
                it = current_.erase(it);
            } else ++it;
        }
    }

    bool newInvalidation() const { return newInvalidation_; }
    bool isResident(Key key) const override { return current_.count(key) != 0; }
    bool needsRefresh(Key key) const override {
        const auto it = current_.find(key);
        return it != current_.end() && it->second.dirty;
    }
    bool drawable(Key key) const {
        auto it = current_.find(key);
        return it != current_.end() && it->second.ready;
    }

    // Compare only overlapping runs. A revision elsewhere in a coarser
    // brick cannot make an already current finer page stale.
    bool wouldRegress(Key candidate, uint64_t previous, uint64_t previousBake=0) const {
        const auto& e = current_.at(candidate);
        return e.dirty && (e.revision < std::min(e.required, previous) ||
                           e.bakedAt < std::min(e.changedAt, previousBake));
    }
    bool regressesFrom(Key candidate,Key previous) const {
        const auto& e=current_.at(previous);
        return wouldRegress(candidate,e.revision,e.bakedAt);
    }

    bool readyForHandoff(Key key) const {
        if (!drawable(key)) return false;
        const auto it = handoff_.find(key);
        if (it == handoff_.end() || !needsRefresh(key) || !drawable(it->second)) return true;
        return current_.at(key).refreshedWhileHidden &&
               !regressesFrom(key,it->second);
    }

    // Only request a temporary coarser cover when it is already clean.
    // selectCover then replaces the entire sibling family in one step.
    // Never climb to arbitrarily distant LODs solely for an edit.
    bool readyForEditCover(Key key) const {
        using namespace compute::svo;
        if (!readyForHandoff(key)) return false;
        if (!needsRefresh(key) || pageKeyLod(key)+1>=SVO_MAX_LODS) return true;
        const auto parent=parentKeyOf(key);
        return !drawable(parent) || needsRefresh(parent) ||
               current_.at(parent).bakedAt<current_.at(key).changedAt;
    }

    // If camera refinement contracts while a coarser run is dirty,
    // keep the prior partition eligible for one more coherent handoff.
    // These are already allocated pages, never a new family request.
    void retainForHandoff(const std::unordered_set<Key>& previous,
                          std::vector<compute::svo::NeededChunk>& needed,
                          unsigned floor) const {
        using namespace compute::svo;
        std::unordered_set<Key> frontier;
        for (const auto& c : needed) frontier.insert(c.key);
        std::unordered_set<Key> stillNeeded;
        for (auto k : previous) {
            if (!drawable(k) || pageKeyLod(k)<floor || frontier.count(k)) continue;
            auto a=k;
            while (pageKeyLod(a)+1<SVO_MAX_LODS && !frontier.count(a)) a=parentKeyOf(a);
            if (!frontier.count(a) || !needsRefresh(a)) continue;
            for (auto old=k; old!=a && drawable(old); old=parentKeyOf(old))
                if (stillNeeded.insert(old).second) needed.push_back({old,0,true});
        }
    }

    // A cold sibling may force the camera to request a coarser cover.
    // If that cover predates an already presented child, leave the prior
    // partition on screen until the parent refresh or sibling arrives.
    // Never mix a parent with a subset of its descendants.
    void preserveCover(const std::unordered_set<Key>& previous,
                       std::unordered_set<Key>& selected) const {
        using namespace compute::svo;
        std::unordered_set<Key> hold, incomplete;
        for (auto k : previous) {
            if (selected.count(k)) continue;
            for (auto a=k; pageKeyLod(a)+1<SVO_MAX_LODS;) {
                a=parentKeyOf(a);
                if (!selected.count(a)) continue;
                if (!drawable(k)) incomplete.insert(a);
                else if (regressesFrom(a,k)) hold.insert(a);
                break;
            }
        }
        for (auto a : incomplete) hold.erase(a);
        if (hold.empty()) return;
        for (auto a : hold) {
            if (compute::svo::traceDecisions()) trace("holdCover", a, current_.at(a));
            selected.erase(a);
        }
        for (auto k : previous)
            for (auto a=k; pageKeyLod(a)+1<SVO_MAX_LODS;) {
                a=parentKeyOf(a);
                if (hold.count(a)) { selected.insert(k); break; }
            }
    }

    void collectResidentPages(std::vector<compute::svo::ResidentPageView>& out) const override {
        using namespace compute::svo;
        out.clear();
        out.reserve(current_.size());
        std::unordered_map<Key, unsigned> children;
        for (const auto& [key, entry] : current_) ++children[parentKeyOf(key)];
        for (const auto& [key, entry] : current_)
            out.push_back({key, entry.slot, entry.lastVisible, children[key]});
    }

    // The default preserves independent lanes. A shared frame cap may reserve
    // slots for dirty pages, leaving at least one grant for camera progress.
    void plan(compute::svo::VirtualGeometryFrame& frame,
              const std::vector<compute::svo::NeededChunk>& needed, unsigned budget,
              unsigned refreshBudget = 8, uint64_t retainSince = UINT64_MAX,
              Key focus = compute::svo::kInvalidPageKey,
              const std::unordered_set<Key>* selected = nullptr, bool groupFocus = false,
              unsigned frameLimit = UINT_MAX, bool editCoverage=false) {
        using namespace compute::svo;
        frame.phase1(needed, *this);
        if (frameLimit != UINT_MAX) {
            if (frameLimit < 9) throw std::invalid_argument("Insufficient geometry grants");
            refreshBudget = (std::min)(refreshBudget, frameLimit - 1);
            const auto reserved = (std::min)(refreshBudget, unsigned(frame.refreshes().size()));
            budget = (std::min)(budget, frameLimit - reserved);
        }
        std::array<bool, Slots> used{};
        for (const auto& [key, entry] : current_) {
            if (entry.slot >= limit_ || used[entry.slot])
                throw std::logic_error("Invalid density slot ownership");
            used[entry.slot] = true;
        }
        std::vector<unsigned> free;
        for (unsigned i = 0; i < limit_; ++i) if (!used[i]) free.push_back(i);
        frame.phase2(free, budget, 0);
        for (auto& c : frame.additions()) ++counters_[pageKeyLod(c.key)].requests;

        retire_.clear();
        size_t replaced = 0;
        for (const auto& op : frame.batch()) if (op.evicts()) ++replaced;
        // A recently drawn eligible leaf can use *idle* capacity. The
        // normal coldest-leaf match above can always take it immediately.
        // Holding never renews its visibility epoch, nor requests a fill.
        for (size_t i = replaced; i < frame.evictions().size(); ++i) {
            const auto& e = frame.evictions()[i];
            if (retireCold(e.lastVisibleFrame, retainSince))
                retire_.push_back(e.key);
        }

        refresh_.clear();
        handoff_.clear();
        std::unordered_set<Key> nearTip;
        if (selected) for (const auto& c : frame.refreshes()) {
            const auto lod=pageKeyLod(c.key);
            if (selected->count(c.key)) continue;
            auto parent=c.key;
            while (pageKeyLod(parent)+1<SVO_MAX_LODS) {
                parent=parentKeyOf(parent);
                if (selected->count(parent)) break;
            }
            if (!selected->count(parent)) continue;
            handoff_.emplace(c.key,parent);
            if (current_.at(c.key).refreshedWhileHidden || pageKeyLod(parent)!=lod+1) continue;
            if (focus==kInvalidPageKey) continue;
            const auto nearParentAxis=[&](int a,int b) { return std::abs((a>>(lod+1))-b)<=1; };
            if (nearParentAxis(pageKeyX(focus),pageKeyX(parent)) && nearParentAxis(pageKeyY(focus),pageKeyY(parent)) &&
                nearParentAxis(pageKeyZ(focus),pageKeyZ(parent))) nearTip.insert(c.key);
        }
        std::unordered_set<Key> coverage;
        if (editCoverage && selected && frame.refreshes().size()>refreshBudget) {
            for (const auto& c:frame.refreshes()) {
                if (!selected->count(c.key) || pageKeyLod(c.key)+1>=SVO_MAX_LODS) continue;
                // The selected level might itself cover an incomplete
                // family. Service it directly before asking for ancestors.
                if (pageKeyLod(c.key)) coverage.insert(c.key);
                const auto parent=parentKeyOf(c.key);
                if (needsRefresh(parent)) coverage.insert(parent);
            }
        }
        const size_t count = frame.takeRefresh(refreshBudget, focus, UINT32_MAX, selected, &nearTip, groupFocus,
                                               editCoverage?&coverage:nullptr);
        for (size_t i = 0; i < count; ++i)
            refresh_.push_back(frame.refreshes()[i].key);
    }

    void apply(const std::vector<compute::svo::GeometryOperation>& ops, uint64_t tick) {
        using namespace compute::svo;
        newInvalidation_ = false;
        lastSubmission_ = tick;
        next_ = current_;
        const auto release = [&](Key key, const char* reason) {
            if (auto it = next_.find(key); it != next_.end()) {
                if (compute::svo::traceDecisions()) trace(reason, key, it->second);
                trace("evict", key, it->second);
                next_.erase(it);
                ++counters_[pageKeyLod(key)].evictions;
            }
        };
        for (auto key : retire_) release(key, "evictCold");
        for (const auto& op : ops) {
            if (op.evicts()) release(op.evictKey, "evictExchange");
            if (op.slot >= limit_ || !next_.emplace(op.addKey, Entry{op.slot}).second)
                throw std::logic_error("Invalid density page admission");
            ++counters_[pageKeyLod(op.addKey)].fills;
            trace("add", op.addKey, next_.at(op.addKey));
        }
        for (auto key : refresh_) {
            auto& e = next_.at(key);
            if (e.slot != current_.at(key).slot)
                throw std::logic_error("Refresh changed density ownership");
            e.dirty = false;
            ++counters_[pageKeyLod(key)].refreshes;
        }
    }

    void dirtyIfChanged(Key key, uint64_t revision) {
        auto it = current_.find(key);
        if (it == current_.end()) return;
        if (it->second.required!=revision) it->second.changedAt=lastSubmission_+1;
        it->second.required = revision;
        if (it->second.revision != revision) it->second.dirty = true;
    }

    void stage(Key key, uint64_t revision, bool ready, bool addition,
               compute::svo::VirtualGeometryFrame* frame = nullptr) {
        auto& e = next_.at(key);
        if (ready) {
            e.required = e.revision = revision;
            e.bakedAt = lastSubmission_;
            e.changedAt = 0;
        } else {
            e.dirty = true;
            if (addition) e.ready = false;
            else {
                --counters_[compute::svo::pageKeyLod(key)].refreshes;
                // A cold legacy layer needs a second visit while its 8 halo
                // owners still fit the bounded CPU cache. Sending each miss
                // to the tail can thrash forever on a large camera sweep.
                // Yield after four misses so a slow reader cannot monopolize
                // the refresh slice. No new demand or slot is introduced.
                if (frame && ++e.deferred < 4) frame->deferRefresh(key);
                else e.deferred = 0;
            }
        }
        if (ready) {
            e.ready = true;
            e.deferred = 0;
            if (!addition && handoff_.count(key)) e.refreshedWhileHidden = true;
        }
    }

    // Visibility is the actual draw selection, including a covering parent
    // when it is on screen. Merely protecting an ancestor never heats it.
    void markVisible(Key key, uint64_t tick) {
        auto& e = current_.at(key);
        e.refreshedWhileHidden = false;
        if (e.lastVisible == tick) return;
        e.lastVisible = tick;
        ++counters_[compute::svo::pageKeyLod(key)].temperatureUpdates;
    }

    void flip() {
        current_.swap(next_);
    }

private:
    Table current_, next_;
    uint64_t lastSubmission_ = 0;
    bool newInvalidation_ = false;
    unsigned limit_;
    std::unordered_map<Key,Key> handoff_;
    std::vector<Key> retire_, refresh_;
    std::array<Counters, compute::svo::SVO_MAX_LODS> counters_{};
};

} // namespace dxcompute
