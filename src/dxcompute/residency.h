#pragma once

#include "compute/svo/csgCompiler.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <array>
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
    struct Entry { unsigned slot; uint64_t lastVisible; };
    using Table = std::unordered_map<Key, Entry>;
    struct Counters { uint64_t fills = 0, evictions = 0; };

    const Table& pages() const { return current_; }
    const Counters& counters(unsigned lod) const { return counters_[lod]; }

    // Only invalidate derived output. The current frame's table and GPU data
    // stay intact until the next phase 3 and the ordered phase 4 submission.
    // The same query as compilation covers the halo on either side of a seam.
    void invalidate(const compute::svo::SvoWorldConfig& world,
                    const compute::svo::WorldBounds& dirty, bool resetGrid) {
        using namespace compute::svo;
        if (!resetGrid && dirty.isEmpty()) return;
        for (const auto& [key, entry] : current_) {
            if (resetGrid || boundsOverlap(dirty, csgCoarseQueryBounds(
                    world, pageKeyX(key), pageKeyY(key), pageKeyZ(key), pageKeyLod(key))))
                stale_.insert(key);
        }
    }

    bool isResident(Key key) const override {
        return current_.count(key) && !stale_.count(key);
    }

    void collectResidentPages(std::vector<compute::svo::ResidentPageView>& out) const override {
        using namespace compute::svo;
        // The frame reuses this vector. An old candidate could name a slot
        // now owned by a different page and be matched a second time.
        out.clear();
        out.reserve(current_.size());
        std::unordered_map<Key, unsigned> children;
        for (const auto& [key, entry] : current_) ++children[parentKeyOf(key)];
        for (const auto& [key, entry] : current_) {
            if (!stale_.count(key))
                out.push_back({key, entry.slot, entry.lastVisible, children[key]});
        }
    }

    void plan(compute::svo::VirtualGeometryFrame& frame,
              const std::vector<compute::svo::NeededChunk>& needed, unsigned budget) {
        using namespace compute::svo;
        required_.clear();
        for (const auto& c : needed) required_.insert(c.key);
        frame.phase1(needed, *this);

        // A stale slot is free for this plan, never an eviction candidate.
        std::array<bool, Slots> used{};
        for (const auto& [key, entry] : current_) {
            if (!stale_.count(key)) used[entry.slot] = true;
        }
        std::vector<unsigned> free;
        for (unsigned i = 0; i < Slots; ++i) if (!used[i]) free.push_back(i);
        frame.phase2(free, budget);

        // Wave 1 retires the other cold, childless leaves as well, so they
        // cost no survivor vertices. Replacements take priority in the zip.
        retire_.clear();
        size_t replaced = 0;
        for (const auto& op : frame.batch()) if (op.evicts()) ++replaced;
        for (size_t i = replaced; i < frame.evictions().size(); ++i)
            retire_.push_back(frame.evictions()[i].key);

        // An edited parent can cover unchanged siblings. Keep their slots
        // when this batch regenerates that parent. If the budget stops short,
        // drop its dependent subtree with it to preserve the strict pyramid.
        // A finer addition below that cut cannot have been funded first.
        if (stale_.empty()) return;
        auto unfunded = stale_;
        for (const auto& op : frame.batch()) unfunded.erase(op.addKey);
        if (unfunded.empty()) return;
        for (const auto& [key, entry] : current_) {
            if (stale_.count(key)) continue;
            Key ancestor = key;
            while (pageKeyLod(ancestor) + 1 < SVO_MAX_LODS) {
                ancestor = parentKeyOf(ancestor);
                if (unfunded.count(ancestor)) {
                    retire_.push_back(key);
                    break;
                }
            }
        }
    }

    void apply(const std::vector<compute::svo::GeometryOperation>& ops, uint64_t tick) {
        using namespace compute::svo;
        next_ = current_;
        const auto release = [&](Key key) {
            if (next_.erase(key)) ++counters_[pageKeyLod(key)].evictions;
        };
        for (auto key : stale_) release(key);
        for (auto key : retire_) release(key);
        for (const auto& op : ops) {
            if (op.evicts()) release(op.evictKey);
            next_.emplace(op.addKey, Entry{op.slot, tick});
            ++counters_[pageKeyLod(op.addKey)].fills;
        }
        for (auto& [key, entry] : next_) if (required_.count(key)) entry.lastVisible = tick;
    }

    void flip() {
        current_.swap(next_);
        stale_.clear();
    }

private:
    Table current_, next_;
    std::unordered_set<Key> stale_, required_;
    std::vector<Key> retire_;
    std::array<Counters, compute::svo::SVO_MAX_LODS> counters_{};
};

} // namespace dxcompute
