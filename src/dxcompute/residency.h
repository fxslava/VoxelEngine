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
    struct Entry {
        unsigned slot;
        uint64_t lastVisible = 0;
        uint64_t revision = 0;
        bool dirty = false;
        bool ready = true;
        bool refreshedWhileHidden = false;
    };
    using Table = std::unordered_map<Key, Entry>;
    struct Counters {
        uint64_t fills = 0, evictions = 0, requests = 0, temperatureUpdates = 0, refreshes = 0;
    };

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
                    const compute::svo::WorldBounds& dirty, bool resetGrid) {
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
        for (auto& [key, entry] : current_) {
            if (boundsOverlap(dirty, csgCoarseQueryBounds(
                    world, pageKeyX(key), pageKeyY(key), pageKeyZ(key), pageKeyLod(key))))
                entry.dirty = true;
        }
    }

    // Only the just-completed GPU readback establishes which levels of
    // detail were deferred. Retire by level, not by stale slot number:
    // meanwhile the next frame may have recycled a slot for another key.
    void retireBelow(unsigned minimumLod) {
        for (auto it = current_.begin(); it != current_.end();) {
            const unsigned lod = compute::svo::pageKeyLod(it->first);
            if (lod < minimumLod) {
                trace("evict", it->first, it->second);
                ++counters_[lod].evictions;
                it = current_.erase(it);
            } else ++it;
        }
    }

    bool isResident(Key key) const override { return current_.count(key) != 0; }
    bool needsRefresh(Key key) const override {
        const auto it = current_.find(key);
        return it != current_.end() && it->second.dirty;
    }
    bool drawable(Key key) const {
        auto it = current_.find(key);
        return it != current_.end() && it->second.ready;
    }

    // Keep an already-selected parent until each dirty hidden child has
    // had a first refresh. Do not chase every successive preview, or
    // suppress an old run if its parent is no longer available.
    bool readyForHandoff(Key key) const {
        return drawable(key) && !(handoff_.count(key) && needsRefresh(key) &&
                                 drawable(compute::svo::parentKeyOf(key)));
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

    // The admission budget never depends on dirty work. A separate bounded
    // slice of the same mesh dispatch regenerates already-owned slots.
    void plan(compute::svo::VirtualGeometryFrame& frame,
              const std::vector<compute::svo::NeededChunk>& needed, unsigned budget,
              unsigned refreshBudget = 8, uint64_t retainSince = UINT64_MAX,
              Key focus = compute::svo::kInvalidPageKey,
              const std::unordered_set<Key>* selected = nullptr) {
        using namespace compute::svo;
        frame.phase1(needed, *this);
        std::array<bool, Slots> used{};
        for (const auto& [key, entry] : current_) {
            if (entry.slot >= Slots || used[entry.slot])
                throw std::logic_error("Invalid density slot ownership");
            used[entry.slot] = true;
        }
        std::vector<unsigned> free;
        for (unsigned i = 0; i < Slots; ++i) if (!used[i]) free.push_back(i);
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
            if (lod+1>=SVO_MAX_LODS || current_.at(c.key).refreshedWhileHidden) continue;
            const auto parent=parentKeyOf(c.key);
            if (!selected->count(parent)) continue;
            handoff_.insert(c.key);
            if (focus==kInvalidPageKey) continue;
            const auto nearParentAxis=[&](int a,int b) { return std::abs((a>>(lod+1))-b)<=1; };
            if (nearParentAxis(pageKeyX(focus),pageKeyX(parent)) && nearParentAxis(pageKeyY(focus),pageKeyY(parent)) &&
                nearParentAxis(pageKeyZ(focus),pageKeyZ(parent))) nearTip.insert(c.key);
        }
        const size_t count = frame.takeRefresh(refreshBudget, focus, UINT32_MAX, selected, &nearTip);
        for (size_t i = 0; i < count; ++i)
            refresh_.push_back(frame.refreshes()[i].key);
    }

    void apply(const std::vector<compute::svo::GeometryOperation>& ops, uint64_t) {
        using namespace compute::svo;
        next_ = current_;
        const auto release = [&](Key key) {
            if (auto it = next_.find(key); it != next_.end()) {
                trace("evict", key, it->second);
                next_.erase(it);
                ++counters_[pageKeyLod(key)].evictions;
            }
        };
        for (auto key : retire_) release(key);
        for (const auto& op : ops) {
            if (op.evicts()) release(op.evictKey);
            if (op.slot >= Slots || !next_.emplace(op.addKey, Entry{op.slot}).second)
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
        if (it != current_.end() && it->second.revision != revision) it->second.dirty = true;
    }

    void stage(Key key, uint64_t revision, bool ready, bool addition) {
        auto& e = next_.at(key);
        if (ready) e.revision = revision;
        else {
            e.dirty = true;
            if (addition) e.ready = false;
            else --counters_[compute::svo::pageKeyLod(key)].refreshes;
        }
        if (ready) {
            e.ready = true;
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
    std::unordered_set<Key> handoff_;
    std::vector<Key> retire_, refresh_;
    std::array<Counters, compute::svo::SVO_MAX_LODS> counters_{};
};

} // namespace dxcompute
