#pragma once

#include "compute/svo/csgTree.h"
#include "compute/svo/terrainStore.h"
#include "material/contract.h"
#include "scene/sceneSerializer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

namespace renderer {
// GPU ABI. Table index is the wrapped virtual address, never the atlas slot.
// Signed xyz MUST match before accessing the slot. The two words of the
// publication mask are indexed by local x + 4*y + 16*z (low word first).
struct ProbePage {
    int32_t x, y, z;
    uint32_t slotPlusOne;
    uint32_t initializedMask[2], generation, reserved;
};
struct ProbeUpdate {
    float x, y, z, spacing;
    uint32_t probeIndex, reset, generation, lod;
};
static_assert(sizeof(ProbePage) == 32 && sizeof(ProbeUpdate) == 32);

class ProbeScheduler {
    using U = uint32_t;
    using Point = std::array<float, 3>;
    using Bounds = compute::svo::WorldBounds;
    using Provider = compute::svo::VoxelDataProvider;
    using Clock = std::chrono::steady_clock;
    static constexpr U levels = 4;
    struct State {
        uint64_t stamp = 0;
        U next = 0, pending = 0, initialized = 0, emitted = 0;
        U inspectedAt = 0;
        bool surface = false, edited = false;
    };
    struct Candidate {
        U index;
        float distance, depth;
        bool visible, editing;
    };
    struct Observation {
        uint64_t stamp = 0;
        bool surface = false, changed = false;
    };
public:
    static constexpr U capacity = levels * 512;
    std::array<ProbePage, capacity> table{};
    std::vector<ProbeUpdate> updates;
    U residentPages = 0, activeProbes = 0, invalidProbes = 0;
    float convergenceMs = -1;

    static constexpr U address(int x, int y, int z, U lod) {
        return (U(x)&7) + ((U(y)&7)<<3) + ((U(z)&7)<<6) + (lod<<9);
    }

    void clear() {
        table.fill({});
        std::fill(state.begin(), state.end(), State{});
        updates.clear();
        residentPages = activeProbes = invalidProbes = 0;
        measuring = false;
        convergenceMs = -1;
        spacing = 0;
    }

    // Only call for a frame that dispatches the whole returned list on the same
    // ordered queue before sampling this snapshot. No cross-frame CPU readback.
    void schedule(Point eye, Point forward, float step, U maxPages, U budget,
                  uint64_t radiometry, const entt::registry* registry = nullptr) {
        const auto start = Clock::now();
        updates.clear();
        demand.clear();
        dirty.clear();
        maxPages = (std::min)(maxPages, capacity);
        if (!(step > 0) || !std::isfinite(step) || !maxPages) { clear(); return; }
        for (auto v : eye) {
            if (!(std::abs(v / step) < 1.e9f)) { clear(); return; }
        }

        // The scene owner only lends metadata. A change to this identity is a
        // new coordinate domain even if all revision numbers happen to agree.
        const auto* handle = registry ? registry->ctx().find<std::shared_ptr<Provider>>() : nullptr;
        const auto* provider = handle ? handle->get() : nullptr;
        const auto& material = wave6::settings;
        const auto domain = std::make_tuple(material.ox,material.oy,material.oz,material.step);
        if (spacing != step || limit != maxPages || scene != registry || gridDomain != domain ||
            sceneId != material.scene || hadProvider != (provider != nullptr) ||
            previousProvider.lock().get() != provider) clear();
        gridDomain = domain;
        hadProvider = provider != nullptr;
        spacing = step;
        limit = maxPages;
        scene = registry;
        sceneId = material.scene;
        previousProvider = handle ? *handle : std::shared_ptr<Provider>{};
        const MaterialKey key{material.enabled, material.source, material.seed,
                              material.components, material.lod, material.gain};
        const bool relight = lightKey != radiometry || materialKey != key;
        lightKey = radiometry;
        materialKey = key;

        const auto view = provider ? provider->contentGeneration() : 0;
        const auto grid = provider ? provider->terrain().grid() : compute::svo::VoxelEditGrid{};
        const auto preview = provider ? provider->terrain().previewInterest() : compute::svo::SpatialInterest{};
        bool unknown = !provider || !(grid.pitch > 0.f), maskChanged = false;
        if (scene) {
            const auto settings = core::SceneSerializer::voxelSettingsOf(*scene);
            const auto previousMask = tree.stackMaskSignature();
            tree.rebuild(*scene, compute::svo::csgContextFromSettings(settings));
            maskChanged = tree.stackMaskSignature() != previousMask;
            // Legacy file layers have no sparse terrain metadata. Leave
            // classification to the GPU instead of assuming missing means air.
            unknown |= !scene->view<const core::VoxelLayerComponent>().empty()
                    || !scene->view<const core::VoxelHeightmapComponent>().empty()
                    || !settings.heightmapUri.empty();
        }

        ++tick;
        for (U lod = 0; lod < levels; ++lod) {
            const float s = step * (1u << lod);
            const int cx = int(std::floor(eye[0]/(4*s)));
            const int cy = int(std::floor(eye[1]/(4*s)));
            const int cz = int(std::floor(eye[2]/(4*s)));
            for (int z = cz-3; z <= cz+3; ++z)
            for (int y = cy-3; y <= cy+3; ++y)
            for (int x = cx-3; x <= cx+3; ++x) {
                const float dx = (4*x+1.5f)*s - eye[0];
                const float dy = (4*y+1.5f)*s - eye[1];
                const float dz = (4*z+1.5f)*s - eye[2];
                const float distance = std::sqrt(dx*dx+dy*dy+dz*dz);
                // Overlap parents all the way to the eye for fallback. Even
                // the outermost brick's last tap fits inside the capture cube.
                if (distance > (std::min)(9.f*s, 48.f*step)) continue;
                const auto i = address(x,y,z,lod);
                auto& page = table[i];
                auto& h = state[i];
                h.emitted = 0;
                if (page.x != x || page.y != y || page.z != z) {
                    page = {x,y,z,0,{},0,0};
                    h = {};
                }
                if (!h.inspectedAt || h.inspectedAt+1 != tick || view != terrainView || maskChanged ||
                    (scene && !tree.dirtyRects().empty())) {
                    auto o = inspect(page, s, provider, grid, unknown);
                    if (page.slotPlusOne && (o.stamp != h.stamp || o.changed || maskChanged))
                        dirty.push_back(i);
                    h.stamp = o.stamp;
                    h.surface = o.surface;
                }
                h.inspectedAt = tick;
                if (!h.surface) continue;
                const float depth = dx*forward[0]+dy*forward[1]+dz*forward[2];
                bool editing = false;
                if (preview.revision && grid.pitch > 0) {
                    const double centre[] = {dx+eye[0]-grid.originX,dy+eye[1]-grid.originY,dz+eye[2]-grid.originZ};
                    editing = true;
                    for (int axis=0; axis<3; ++axis)
                        editing &= centre[axis]+2.5*s >= preview.low[axis]*grid.pitch
                                && centre[axis]-2.5*s <= preview.high[axis]*grid.pitch;
                }
                demand.push_back({i,distance/s,depth/s,depth+2.6f*s >= .55f*distance,editing});
            }
        }
        terrainView = view;

        // A changed brick affects its neighbours even when their sample
        // owners did not change. Coalesce before touching any history.
        std::array<bool,capacity> invalidate{}, propagate{};
        for (auto i : dirty) {
            invalidate[i] = true;
            const auto& p = table[i];
            for (int z=p.z-1; z<=p.z+1; ++z)
            for (int y=p.y-1; y<=p.y+1; ++y)
            for (int x=p.x-1; x<=p.x+1; ++x) {
                if (std::abs(x-p.x)+std::abs(y-p.y)+std::abs(z-p.z) != 1) continue;
                const auto j = address(x,y,z,i>>9);
                const auto& q = table[j];
                if (q.x == x && q.y == y && q.z == z) propagate[j] = true;
            }
        }

        // Admission favours the near field at each level, with a small
        // retention bias to suppress churn when riding a budget boundary.
        auto score = [&](const Candidate& c) {
            return c.distance - .25f*c.depth - (table[c.index].slotPlusOne ? .5f : 0.f)
                 - (c.editing ? 2.f : 0.f);
        };
        if (demand.size() > maxPages) {
            std::nth_element(demand.begin(),demand.begin()+maxPages,demand.end(),
                [&](const Candidate& a, const Candidate& b){ return score(a)<score(b); });
            demand.resize(maxPages);
        }
        std::array<bool,capacity> keep{}, used{};
        for (const auto& c : demand) {
            keep[c.index] = true;
            const auto slot = table[c.index].slotPlusOne;
            if (slot) used[slot-1] = true;
        }
        for (U i=0; i<capacity; ++i) if (!keep[i]) {
            table[i].slotPlusOne = 0;
        }
        U slot = 0;
        for (auto& c : demand) {
            auto& p = table[c.index];
            auto& h = state[c.index];
            if (!p.slotPlusOne || invalidate[c.index]) {
                h.edited = p.slotPlusOne != 0;
                if (!p.slotPlusOne) {
                    while (used[slot]) ++slot;
                    p.slotPlusOne = ++slot;
                    h.next = 0;
                }
                p.generation = ++generation;
                p.initializedMask[0] = p.initializedMask[1] = 0;
                h.initialized = 0;
                h.pending = 64;
            } else if (relight || propagate[c.index]) {
                // Geometric validity survives a radiometric edit. Retain the
                // previous display until each replacement has been dispatched.
                h.pending = 64;
            }
            if (h.pending && !measuring) { measuring = true; since = start; }
        }
        prioritize();
        dispatch(budget);
        residentPages = U(demand.size());
        activeProbes = invalidProbes = 0;
        for (auto c : demand) {
            activeProbes += state[c.index].initialized;
            invalidProbes += state[c.index].pending;
        }
        if (measuring && invalidProbes == 0) {
            convergenceMs = std::chrono::duration<float,std::milli>(Clock::now()-since).count();
            measuring = false;
        }
    }

private:
    // Read only owner metadata, just like Vista's coarse occupancy oracle.
    // Choose the finest terrain level whose page spans a lighting brick.
    // Include a sampling halo on both sides and the positive vertex owner.
    Observation inspect(const ProbePage& p, float s, const Provider* provider,
                        const compute::svo::VoxelEditGrid& grid, bool unknown) const {
        Observation out{0,unknown,false};
        Bounds b{{(4*p.x-1)*s,(4*p.y-1)*s,(4*p.z-1)*s},
                 {(4*p.x+4)*s,(4*p.y+4)*s,(4*p.z+4)*s}};
        if (scene) {
            out.surface |= tree.mayAffect(b);
            for (const auto& edit : tree.dirtyRects())
                if (compute::svo::boundsOverlap(b,edit)) { out.changed = true; break; }
        }
        if (!provider || !(grid.pitch>0.f)) return out;
        U lod = 0;
        double edge = 32.*grid.pitch;
        while (edge < 4.*s && lod < 10) { ++lod; edge *= 2; }
        if (edge < 4.*s) { out.surface = true; return out; }
        auto coord = [&](float a, float origin) {
            return int(std::clamp(std::floor((double(a)-origin)/edge), -2., 1.e8));
        };
        // An entire extra owner would expand invalidation by up to 32
        // samples on each axis. Query the actual two-sample gradient halo.
        const float halo = float(edge / 16.);
        const int hiX = coord(b.max.x+halo,grid.originX);
        const int hiY = coord(b.max.y+halo,grid.originY);
        const int hiZ = coord(b.max.z+halo,grid.originZ);
        const auto& store = provider->terrain();
        uint64_t legacy = 0, terrain = 0;
        for (int z=coord(b.min.z-halo,grid.originZ); z<=hiZ; ++z)
        for (int y=coord(b.min.y-halo,grid.originY); y<=hiY; ++y)
        for (int x=coord(b.min.x-halo,grid.originX); x<=hiX; ++x) {
            const compute::svo::VoxelChunkKey k{lod,x,y,z};
            const auto version = provider->revision(k);
            legacy = (std::max)(legacy,version);
            terrain = (std::max)(terrain,store.revision(k));
            if (!out.surface && (version || store.mayCross(k)))
                out.surface = true;
        }
        out.stamp = terrain + legacy;
        return out;
    }

    void prioritize() {
        auto rank = [&](Candidate c) {
            const auto& h = state[c.index];
            const U lod = c.index>>9;
            const bool nearEye = c.distance < 4.f;
            const U tier = !h.pending ? 5 : (h.edited || c.editing) && c.visible ? 0 :
                c.editing ? 1 : nearEye && c.visible ? 2 : lod && c.visible ? 3 : 4;
            return std::make_tuple(tier, c.distance-.35f*c.depth-.15f*lod,c.index);
        };
        std::sort(demand.begin(),demand.end(),[&](Candidate a,Candidate b){ return rank(a)<rank(b); });
    }

    void emit(U i) {
        auto& h = state[i];
        auto& p = table[i];
        // Spread early updates across octants, then fill the intervening taps.
        const U n = h.next;
        h.next = (n+1)&63;
        const U k = ((n&1)<<1) | ((n&2)<<2) | ((n&4)<<3)
                  | ((n&8)>>3) | ((n&16)>>2) | ((n&32)>>1);
        const U lod = i>>9;
        const float s = spacing * (1u<<lod);
        auto& word = p.initializedMask[k>>5];
        const U bit = 1u<<(k&31);
        const U reset = h.pending ? 1u : 0u;
        updates.push_back({(4*p.x+int(k&3))*s,(4*p.y+int((k>>2)&3))*s,
            (4*p.z+int(k>>4))*s,s,64*(p.slotPlusOne-1)+k,reset,p.generation,lod});
        if (!(word&bit)) { word |= bit; ++h.initialized; }
        if (h.pending && !--h.pending) h.edited = false;
        ++h.emitted;
    }

    void dispatch(U budget) {
        if (!budget || demand.empty()) return;
        // Reserve one in eight jobs for a stable, address-ordered sweep,
        // even at budget=1. A moving sun cannot strand off-axis pages.
        const U share = (budget+credit)/8;
        credit = (budget+credit)%8;
        for (U scanned=0; scanned<capacity && updates.size()<share; ++scanned) {
            const U i = cursor;
            cursor = (cursor+1)%capacity;
            if (!table[i].slotPlusOne) continue;
            for (U j=0; j<8 && updates.size()<share; ++j) emit(i);
        }
        // Geometry is streamed independently. During the first coverage sweep
        // a probe may have run before its mesh arrived. Revisit a small rotating
        // band of near-eye taps instead of waiting for a full atlas refresh.
        const U revisit = U(updates.size()) + budget / 8;
        for (U j=0; j<demand.size() && updates.size()<revisit; ++j) {
            const auto c = demand[refine++ % demand.size()];
            auto& h = state[c.index];
            if (h.pending || c.distance > 4.f || !c.visible) continue;
            for (U k=0; k<8 && h.emitted<64 && updates.size()<revisit; ++k) emit(c.index);
        }
        for (auto c : demand) {
            auto& h = state[c.index];
            while (h.pending && h.emitted<64 && updates.size()<budget) emit(c.index);
            if (updates.size()>=budget) return;
        }
        // Spend unused work on temporal refinement. No two writes in this
        // dispatch may alias, even with a budget larger than the atlas.
        for (U j=0; j<demand.size() && updates.size()<budget; ++j) {
            const auto c = demand[refresh++ % demand.size()];
            auto& h = state[c.index];
            while (h.emitted<64 && updates.size()<budget) emit(c.index);
        }
    }

    using MaterialKey = std::tuple<bool,U,int,int,int,float>;
    MaterialKey materialKey{};
    std::tuple<float,float,float,float> gridDomain{};
    bool hadProvider = false;
    std::vector<State> state = std::vector<State>(capacity);
    std::vector<Candidate> demand;
    std::vector<U> dirty;
    compute::svo::CsgTree tree;
    const entt::registry* scene = nullptr;
    std::weak_ptr<Provider> previousProvider;
    uint64_t terrainView = 0, lightKey = 0;
    U tick = 0, sceneId = 0, limit = 0, generation = 0, cursor = 0, credit = 0, refine = 0, refresh = 0;
    float spacing = 0;
    bool measuring = false;
    Clock::time_point since{};
};
} // namespace renderer
