#pragma once
#include "compute/svo/virtualGeometryFrame.h"
#include "compute/svo/spatialInterest.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <queue>
#include <unordered_map>

namespace compute::svo {

// Per camera, with no reference to a ledger, brush, edit generation or storage.
// Keys here always name cascade coordinates, including when CUDA uses anchors.
class AdaptiveResidency {
public:
    struct View {
        float x, y, z;  // camera in fine voxels
        float focalPixels;
    };
    struct Load {
        unsigned density, slots, vertices, vertexLimit;
        // A full cache with no replacement traffic is not oversubscribed.
        bool densityBlocked = false, meshBlocked = false;
    };
    struct Decision {
        unsigned split = 0, retained = 0, limited = 0;
        float maxRejectedPixels = 0;
    };
    static bool enabled() {
        static const bool active = [] {
#ifdef _MSC_VER
            char value[2]{};
            size_t length = 0;
            return getenv_s(&length,value,sizeof(value),"ISOLITH_ADAPTIVE") != 0 || value[0] != '0';
#else
            const auto* env = std::getenv("ISOLITH_ADAPTIVE");
            return !env || env[0] != '0';
#endif
        }();
        return active;
    }

    static bool cameraCut(float dx, float dy, float dz, float pitch, unsigned halfExtent) {
        const float reach=pitch*SVO_PAGE_DIM*halfExtent;
        return std::abs(dx)>reach || std::abs(dy)>reach || std::abs(dz)>reach;
    }

    void reset() { *this = {}; }

    void update(Load load) {
        const float density = float(load.density) / std::max(1u, load.slots);
        const float mesh = float(load.vertices) / std::max(1u, load.vertexLimit);
        // Keep the response proportional. A level at a time under pressure
        // changes projected error by 2x and tends to create a limit cycle.
        const bool blocked = load.densityBlocked || load.meshBlocked;
        const float use = std::max(mesh, density);
        const float desired = blocked ? 1.5f : std::clamp((use - .80f) * 5.f, 0.f, 1.f);
        if (desired > bias_) {
            bias_ = std::min(desired, bias_ + (blocked ? .25f : .0625f));
            slack_ = 0;
        } else if (use < .77f && !blocked) {
            if (++slack_ >= 30) bias_ = std::max(0.f, bias_ - .015625f);
        } else {
            slack_ = 0;
        }
        // Floor recovery is deliberately slower than the optional split
        // controller. A full but idle CUDA density pool is unrelated here.
        if (load.meshBlocked || mesh > .55f) floorSlack_ = 0;
        else ++floorSlack_;
    }
    bool recoverFloor() {
        if (floorSlack_ < 90) return false;
        floorSlack_ = 0;
        return true;
    }
    float target() const { return 2.5f * std::exp2(bias_); }
    float bias() const { return bias_; }
    const Decision& decision() const { return decision_; }
    const std::unordered_set<PageKey>& splits() const { return selected_; }

    // Both sinks reserve a complete bootstrap and its dependencies first.
    // active counts logical pages represented in the measured vertex load.
    static unsigned headroom(const std::vector<NeededChunk>& roots, Load load,
                             unsigned active, unsigned& floor) {
        auto funded = roots;
        expandNeededAncestors(funded, SVO_MAX_LODS);
        unsigned byLod[SVO_MAX_LODS]{}, used=0;
        for (auto c : funded) {
            const auto l=pageKeyLod(c.key);
            if (l >= floor) { ++byLod[l]; ++used; }
        }
        while (used > load.slots && floor+1 < SVO_MAX_LODS) used -= byLod[floor++];
        unsigned limit = load.slots;
        if (load.vertices && active && load.vertices > load.vertexLimit*.80f) {
            const auto estimate = uint64_t(load.vertexLimit)*active*90 / (100ull*load.vertices);
            limit = unsigned(std::min<uint64_t>(limit,estimate));
        }
        return limit > used ? limit-used : 0;
    }

    static uint64_t retainSince(uint64_t tick, bool slack) {
        return enabled() && slack ? tick - std::min<uint64_t>(24,tick) : UINT64_MAX;
    }

    // One disjoint camera cover. A page may be a measured empty answer.
    // An empty answer can resolve itself but must never hide missing children.
    template<class Ready, class Cover>
    static unsigned selectCover(const std::vector<NeededChunk>& leaves, Ready ready, Cover cover,
                                std::unordered_set<PageKey>& visible, unsigned& held) {
        visible.clear();
        std::unordered_set<PageKey> fallback;
        unsigned missing=0;
        for (auto c : leaves) {
            auto k=c.key;
            if (ready(k)) continue;
            while (pageKeyLod(k)+1<SVO_MAX_LODS) {
                k=parentKeyOf(k);
                if (cover(k)) break;
            }
            if (cover(k)) fallback.insert(k);
            else ++missing;
        }
        for (auto c : leaves) {
            auto k=c.key, chosen=k;
            while (!fallback.empty() && pageKeyLod(k)+1<SVO_MAX_LODS) {
                k=parentKeyOf(k);
                if (fallback.count(k)) chosen=k;
            }
            if (ready(chosen)) visible.insert(chosen);
        }
        held=unsigned(fallback.size());
        return missing;
    }

    // Retain a selected split while its camera packet is incomplete.
    // Once it resolves, allow normal delayed feedback to arrive. No
    // pending key survives loss of its camera root or a budget veto.
    const auto& pendingInterests() const { return pending_; }
    template<class Current>
    void retireInterests(const std::vector<NeededChunk>& leaves, Current current) {
        if (pending_.empty()) return;
        std::unordered_set<PageKey> waiting;
        for (auto leaf : leaves) {
            auto k=leaf.key;
            bool deferred=false;
            while (pageKeyLod(k)+1<SVO_MAX_LODS) {
                k=parentKeyOf(k);
                if (!selected_.count(k)) break;
                if (!pending_.count(k)) continue;
                if (!deferred && current(leaf.key)) break;
                deferred=true;
                waiting.insert(k);
            }
        }
        for (auto k : pending_)
            if (!waiting.count(k)) history_.at(k).grace=frame_+4;
        pending_.swap(waiting);
    }

    // A conservative proxy for the projected size of one voxel at the
    // centre of this parent's block. Cap the near-field singularity.
    static float errorPixels(PageKey k, View v) {
        const float pitch = float(1u << pageKeyLod(k));
        const float edge = SVO_PAGE_DIM * pitch;
        const float dx = (pageKeyX(k)+.5f)*edge-v.x;
        const float dy = (pageKeyY(k)+.5f)*edge-v.y;
        const float dz = (pageKeyZ(k)+.5f)*edge-v.z;
        return v.focalPixels * pitch / std::max(.5f*edge, std::sqrt(dx*dx+dy*dy+dz*dz));
    }

    // Apply after expansion so a coarse-only interest can mark a
    // dependency without changing the priority of its finer descendants.
    void applyPriorities(std::vector<NeededChunk>& frontier) const {
        if (interests_.empty()) return;
        std::unordered_map<PageKey,VistaDemand> inherited;
        for (auto& c : frontier) {
            c.demand = stronger(c.demand,resolve(c.key,true));
            if (c.demand.priority==255) continue;
            auto k=c.key;
            while (pageKeyLod(k)+1<SVO_MAX_LODS) {
                k=parentKeyOf(k);
                auto& d=inherited[k];
                d=stronger(d,c.demand);
            }
        }
        for (auto& c : frontier)
            if (auto i=inherited.find(c.key); i!=inherited.end())
                c.demand=stronger(c.demand,i->second);
    }

    // The caller has reserved all mandatory roots and dependencies already.
    // A family consumes exactly its occupied child count. The parent stays
    // funded while pending, so no reclaimed parent is counted as headroom.
    template<class Occupied>
    void refine(const std::vector<NeededChunk>& roots, const std::vector<PageKey>& hits,
                unsigned gx, unsigned gy, unsigned gz, unsigned optionalPages,
                View view, Occupied occupied, std::vector<NeededChunk>& leaves,
                unsigned minLod = 0, SpatialInterest interest = {},
                const std::vector<SpatialInterest>& interests = {}) {
        interests_=interests;
        floors_.fill(minLod);
        ++frame_;
        decision_ = {};
        std::unordered_set<PageKey> rootKeys;
        for (auto c : roots) rootKeys.insert(c.key);
        std::unordered_set<PageKey> paths;
        for (auto key : hits) {
            if (rootKeys.count(key)) continue;
            while (pageKeyLod(key) + 1 < SVO_MAX_LODS) {
                key = parentKeyOf(key);
                if (!paths.insert(key).second || rootKeys.count(key)) break;
            }
        }

        // History holds only candidates reachable from the current Vista.
        // One transient PageID cannot force a new split. A missing tile in
        // the Halton sequence cannot evict an otherwise stable family.
        std::unordered_map<PageKey, History> next;
        std::priority_queue<Family> ready;
        std::unordered_set<PageKey> accepted, pending;
        leaves.clear();
        const auto visit = [&](NeededChunk c) {
            // Complete sibling groups inherit the split cost, never the
            // authority to request another split at that priority.
            c.demand=stronger(c.demand,resolve(c.key,false));
            const auto refineDemand=resolve(c.key,false,true);
            const bool explicitSplit=refineDemand.priority<255;
            const auto key = c.key;
            const auto lod = pageKeyLod(key);
            const auto old = history_.find(key);
            const bool seen = paths.count(key) != 0;
            const bool held = selected_.count(key) != 0;
            History h = old == history_.end() ? History{} : old->second;
            // Sparse Halton edge hits can be 30 ticks apart in a static view.
            // Extend only an already selected family with observed sparse feedback.
            // Losing selection, a camera cut or pressure still cancels the bonus.
            h.sparse = held && (h.sparse || (seen && frame_ - h.last > 4));
            if (seen) {
                h.observations = frame_ - h.last <= 4 ? std::min(h.observations+1, 2u) : 1;
                h.last = frame_;
            }
            // A new surface can vanish under coarse filtering. Such a
            // parent produces no pixels to seed its own feedback path.
            // Explicit demand bypasses the screen-error threshold. Occupancy,
            // family cost and the physical floor remain authoritative.
            const bool spatial=explicitSplit || pending_.count(key) ||
                interest.overlaps(pageKeyX(key),pageKeyY(key),pageKeyZ(key),lod);
            const bool expired=!h.last || frame_-h.last > (h.sparse ? 32u : held ? 24u : 4u);
            if (lod <= minLod || (!spatial && frame_>h.grace && !seen && expired)) {
                leaves.push_back(c);
                return;
            }
            next.emplace(key,h);
            const float pixels = errorPixels(key,view);
            if ((!spatial && !held && (!seen || h.observations < 2)) ||
                (!explicitSplit && pixels < target() * (held ? .80f : 1.15f))) {
                leaves.push_back(c);
                return;
            }
            Family f{};
            f.parent = c;
            f.split=refineDemand;
            f.spatial = spatial;
            f.error = pixels;
            const auto grid = coarseGridFor(gx,gy,gz,lod-1);
            for (unsigned i=0; i<8; ++i) {
                const unsigned x=pageKeyX(key)*2+(i&1);
                const unsigned y=pageKeyY(key)*2+((i>>2)&1);
                const unsigned z=pageKeyZ(key)*2+((i>>1)&1);
                if (x>=grid.x || y>=grid.y || z>=grid.z) continue;
                const auto child=makePageKey(x,y,z,lod-1);
                if (occupied(child)) f.children[f.count++] = child;
            }
            if (!f.count) { leaves.push_back(c); return; }
            // Refining halves world pitch. Maximise error reduction per
            // additional fixed-size density slot (estimated mesh runs on
            // CUDA). History bonuses break small view-dependent ties.
            f.score = .5f*pixels*(held ? 1.25f : 1.f)/f.count;
            ready.push(f);
        };
        for (auto c : roots) visit(c);
        std::vector<Family> group;
        while (!ready.empty()) {
            // Close each explicit level before spending any of it. If the
            // entire region cannot fit, keep its complete parent partition.
            const auto priority=ready.top().split.priority;
            const auto level=pageKeyLod(ready.top().parent.key);
            group.clear();
            size_t cost=0;
            do {
                group.push_back(ready.top());
                cost+=ready.top().count;
                ready.pop();
            } while (priority<255 && !ready.empty() && ready.top().split.priority==priority &&
                     pageKeyLod(ready.top().parent.key)==level);
            if (cost>optionalPages || level<=floors_[priority]) {
                if (priority<255) floors_[priority]=std::max(floors_[priority],level);
                for (auto& f : group) {
                    leaves.push_back(f.parent);
                    ++decision_.limited;
                    decision_.maxRejectedPixels=std::max(decision_.maxRejectedPixels,f.error);
                }
                continue;
            }
            optionalPages-=unsigned(cost);
            for (const auto& f : group) {
                accepted.insert(f.parent.key);
                if (f.spatial) pending.insert(f.parent.key);
                ++decision_.split;
                if (selected_.count(f.parent.key)) ++decision_.retained;
                for (unsigned j=0; j<f.count; ++j)
                    visit({f.children[j], f.parent.distSq, f.parent.guaranteed, f.split});
            }
        }
        for (auto& leaf : leaves) if (leaf.demand.priority<255)
            leaf.demand.effective=std::max(leaf.demand.target,floors_[leaf.demand.priority]);
        history_.swap(next);
        selected_.swap(accepted);
        pending_.swap(pending);
    }

private:
    std::array<unsigned,256> floors_{};
    std::vector<SpatialInterest> interests_;

    VistaDemand resolve(PageKey k, bool halo, bool split=false) const {
        VistaDemand best;
        const unsigned l=pageKeyLod(k);
        const int x=pageKeyX(k),y=pageKeyY(k),z=pageKeyZ(k);
        for (const auto& region : interests_) {
            if (region.priority>=255) continue;
            const auto target=std::max(region.target,floors_[region.priority]);
            if (l<target || (split && l==target)) continue;
            // Match the two-sample transition margin in Index::invalidate
            // and the exact eleven owner reads of this consumer.
            auto support=region;
            for (int i=0;i<3;++i) {
                support.low[i]-=2.*(1u<<l);
                support.high[i]+=2.*(1u<<l);
            }
            bool hit=support.overlaps(x,y,z,l);
            if (!hit && halo) visitDensityHalo(x,y,z,false,[&](int a,int b,int c) {
                hit=hit || support.overlaps(a,b,c,l);
            });
            if (hit) best=stronger(best,{region.priority,region.target,target,region.owner,region.revision});
        }
        return best;
    }

    struct Family {
        VistaDemand split{};
        NeededChunk parent;
        PageKey children[8];
        unsigned count;
        float score, error;
        bool spatial;
        bool operator<(const Family& rhs) const {
            if (split.priority!=rhs.split.priority) return split.priority>rhs.split.priority;
            if (split.priority<255 && pageKeyLod(parent.key)!=pageKeyLod(rhs.parent.key))
                return pageKeyLod(parent.key)<pageKeyLod(rhs.parent.key);
            return score != rhs.score ? score < rhs.score : parent.key > rhs.parent.key;
        }
    };
    struct History { uint64_t last = 0, grace = 0; unsigned observations = 0; bool sparse = false; };
    std::unordered_map<PageKey, History> history_;
    std::unordered_set<PageKey> selected_, pending_;
    uint64_t frame_ = 0;
    unsigned slack_ = 0, floorSlack_ = 0;
    float bias_ = 0;
    Decision decision_;
};
}
