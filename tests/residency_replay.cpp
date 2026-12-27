// Host-only queue replay. The captured snapshot, never this test, drives the next tick.
#include "compute/svo/adaptiveResidency.h"
#include "compute/svo/cudaCacheCapacity.h"
#include "dxcompute/residency.h"
#include <nlohmann/json.hpp>
#include <iostream>
#include <set>

using namespace compute::svo;
using Json = nlohmann::json;

namespace {
// No append cursor enters this calculation. A compactable 90k cursor
// and a contiguous 84k cursor expose the same live cost and one grant.
static_assert(meshAdmissionCount(100000,84000,84,24)==1);
static_assert(meshAdmissionCount(3355443,2848098,388,24)==1);
static_assert(meshAdmissionCount(3355443,2848098,388,0)==0);
static_assert(meshAdmissionCount(100000,85000,85,24)==0);
static_assert(meshAdmissionCount(100000,0,0,3)==3);
static_assert(meshAdmissionCount(UINT32_MAX,0,0,24)==24);
static_assert(!requiresMeshVictim(100000,85000,false));
static_assert(!requiresMeshVictim(100000,85001,true));
static_assert(requiresMeshVictim(100000,85001,false));

PageKey anchor(PageKey k) {
    auto l = pageKeyLod(k);
    if (l >= SVO_MAX_LODS) throw std::invalid_argument("out-of-range LOD");
    auto scale = [l](int v) {
        const int a = v * (1 << l);
        if (!pageKeyCoordInRange(a)) throw std::invalid_argument("anchor overflow");
        return a;
    };
    return makePageKey(scale(pageKeyX(k)), scale(pageKeyY(k)), scale(pageKeyZ(k)), l);
}

PageKey unit(PageKey k) {
    auto l = pageKeyLod(k);
    return makePageKey(pageKeyX(k) >> l, pageKeyY(k) >> l, pageKeyZ(k) >> l, l);
}

struct Ledger final : IGeometryLedger {
    std::unordered_set<PageKey> dirty, live;
    std::vector<ResidentPageView> rows;
    bool isResident(PageKey k) const override { return live.contains(k); }
    bool needsRefresh(PageKey k) const override { return dirty.contains(k); }
    void collectResidentPages(std::vector<ResidentPageView>& out) const override { out = rows; }
};

// CUDA density has its own supply. Use the same host queue functions as
// GlobalPageManager with an explicitly captured ancestor-closed request set.
Json densityQueue(const Json& p) {
    Ledger ledger;
    std::unordered_set<PageKey> protect = p.at("protected").get<std::unordered_set<PageKey>>();
    std::vector<NeededChunk> need;
    for (PageKey k : p.at("need")) {
        need.push_back({k});
        protect.insert(k);
    }
    std::unordered_map<PageKey, unsigned> children;
    for (const auto& row : p.at("live")) {
        PageKey k = row.at(0);
        ++children[parentKeyOf(k)];
        ledger.live.insert(k);
        ledger.rows.push_back({k, unsigned(ledger.rows.size()), row.at(1)});
    }
    for (auto& row : ledger.rows) row.residentChildren = children[row.key];
    std::vector<AdditionCandidate> add;
    std::vector<EvictionCandidate> evict;
    std::vector<PageOperation> batch;
    buildAdditionQueue(need, ledger, add);
    buildEvictionQueue(ledger.rows, protect, evict);
    zipDensity(add, evict, p.at("free"), p.at("budget"), batch);
    std::vector<PageKey> admitted, exchanged;
    for (auto op : batch) {
        admitted.push_back(op.addKey);
        if (op.evicts()) exchanged.push_back(op.evictKey);
    }
    return {{"admit", admitted}, {"exchange", exchanged}};
}

Json replay(const Json& packet, VirtualGeometryFrame& frame, bool cuda, bool keepIdle = false) {
    const auto slots = packet.at("free").get<unsigned>();
    const auto admission = packet.at("admit").get<unsigned>();
    const auto dispatch = packet.at("dispatch").get<unsigned>();
    const auto refresh = packet.at("refresh").get<unsigned>();
    const auto tick = packet.at("tick").get<uint64_t>();
    const auto since = AdaptiveResidency::retainSince(tick, packet.at("slack"));
    const auto focus = packet.value("focus", kInvalidPageKey);
    const auto selected = packet.at("selected").get<std::unordered_set<PageKey>>();
    const auto pending = packet.at("pending").get<std::unordered_set<PageKey>>();
    const auto grouped = packet.value("grouped", (1u << SVO_MAX_LODS)-1);
    const auto key = [=](PageKey k) {
        return cuda && (grouped & (1u << pageKeyLod(k))) ? anchor(k) : k;
    };
    const auto logical = [=](PageKey k) {
        return cuda && (grouped & (1u << pageKeyLod(k))) ? unit(k) : k;
    };

    std::vector<NeededChunk> needed;
    for (const auto& r : packet.at("need"))
        needed.push_back({key(r.at(0)), r.at(1).get<float>(), r.at(2).get<bool>()});
    Ledger ledger;
    std::unordered_map<PageKey, unsigned> children;
    std::set<PageKey> retained;
    for (const auto& r : packet.at("live")) {
        const PageKey k = r.at(0);
        if (!retained.insert(k).second) throw std::invalid_argument("duplicate live key");
        auto a = key(k);
        const auto level = pageKeyLod(a) + 1;
        if (!cuda) ++children[parentKeyOf(k)];
        else if (level < SVO_MAX_LODS) {
            // Grouped parents snap to an aligned fine-grid anchor. Legacy
            // mips share the same chunk even when their LOD differs.
            const int mask = (grouped & (1u << level)) ? -(1 << level) : -1;
            ++children[makePageKey(pageKeyX(a)&mask, pageKeyY(a)&mask, pageKeyZ(a)&mask, level)];
        }
        ledger.live.insert(a);
        ledger.rows.push_back({a, unsigned(ledger.rows.size()), r.at(1)});
    }
    for (auto& row : ledger.rows) row.residentChildren = children[row.key];
    for (const auto& d : packet.at("dirty")) ledger.dirty.insert(key(d.at(0)));

    // A changed CUDA empty memo is refreshable but has no vertex run to exchange.
    // DX needs a corresponding logical slot only if that memo is requested.
    std::vector<PageKey> memos;
    for (auto c : needed)
        if (!ledger.live.contains(c.key) && ledger.dirty.contains(c.key))
            memos.push_back(c.key);

    using Dx = dxcompute::Residency;
    Dx dx;
    std::vector<PageKey> refreshes;
    const auto owners = ledger.rows.size() + memos.size();
    const bool native = !cuda && owners + slots <= Dx::Slots;
    std::vector<uint32_t> free;
    if (native) {
        // Reserve unused capacity with unrelated, protected L0 pages outside the scene.
        // This exercises the real fixed-size planner without changing production limits.
        std::vector<GeometryOperation> seed;
        std::unordered_set<PageKey> requests;
        for (const auto& c : needed) requests.insert(c.key);
        for (auto r : ledger.rows) seed.push_back({r.slot, kInvalidPageKey, r.key});
        for (auto k : memos) seed.push_back({unsigned(seed.size()), kInvalidPageKey, k});
        while (seed.size() < Dx::Slots - slots) {
            unsigned i = unsigned(seed.size());
            auto sentinel = makePageKey(-1, -1, -int(i)-1, 0);
            if (ledger.live.contains(sentinel) || requests.contains(sentinel) || ledger.dirty.contains(sentinel))
                throw std::invalid_argument("reserved test key");
            seed.push_back({i,kInvalidPageKey,sentinel});
            needed.push_back({sentinel});
        }
        dx.apply(seed, tick);
        dx.flip();
        for (auto r : ledger.rows) dx.markVisible(r.key, r.lastVisibleFrame);
        for (auto k : ledger.dirty) dx.dirtyIfChanged(k, 1);
        dx.plan(frame, needed, admission, refresh, since, focus, &selected);
        refreshes = dx.refreshes();
        dx.apply(frame.batch(), tick);
        for (auto& op : frame.batch()) dx.stage(op.addKey, tick, !pending.contains(op.addKey), true);
        for (auto k : refreshes) dx.stage(k, tick, !pending.contains(k), false);
        dx.flip();
    } else {
        for (unsigned i = 0; i < slots; ++i) free.push_back(unsigned(owners)+slots-1-i);
        frame.phase1(needed, ledger);
        if (cuda) {
            frame.phase2(free, admission, dispatch, focus, grouped, refresh, &selected);
            for (auto& op : frame.batch()) if (op.refresh) refreshes.push_back(logical(op.addKey));
        } else {
            // Capacity outside DX's representable domain. Compare queue policy only.
            frame.phase2(free, admission, 0);
            auto count = frame.takeRefresh(refresh, focus, UINT32_MAX, &selected);
            for (size_t i=0; i<count; ++i) refreshes.push_back(frame.refreshes()[i].key);
        }
    }

    std::vector<PageKey> requests, victims, admits, evicted, retired, deferred;
    std::vector<unsigned> assignments;
    for (auto& a : frame.additions()) requests.push_back(logical(a.key));
    for (auto& e : frame.evictions()) victims.push_back(logical(e.key));
    for (auto& op : frame.batch()) {
        if (op.refresh) continue;
        auto k = logical(op.addKey);
        admits.push_back(k);
        assignments.push_back(op.slot);
        if (op.evicts()) {
            evicted.push_back(logical(op.evictKey));
            retained.erase(evicted.back());
        }
        if (pending.contains(k)) deferred.push_back(k);
    }
    for (auto k : refreshes) if (pending.contains(k)) deferred.push_back(k);
    // Paired victims are only proposals until the device estimate completes.
    // The repaired CUDA sink leaves unpaired runs allocated. DX and the
    // historical CUDA sink release eligible cold runs at this boundary.
    for (size_t i=evicted.size(); !keepIdle && i<frame.evictions().size(); ++i) {
        auto& e = frame.evictions()[i];
        auto k = logical(e.key);
        if (native ? !dx.isResident(k) : retireCold(e.lastVisibleFrame, since)) {
            retired.push_back(k);
            retained.erase(k);
        }
    }
    if (native) {
        for (auto k : retained) if (!dx.isResident(k)) throw std::logic_error("lost DX page");
        for (auto k : admits)
            if (!dx.isResident(k) || dx.drawable(k)==pending.contains(k))
                throw std::logic_error("DX stage mismatch");
    }
    return {{"requests", requests}, {"victims", victims}, {"admit", admits}, {"exchange", evicted},
            {"retire", retired}, {"retain", retained}, {"refresh", refreshes}, {"defer", deferred},
            {"slots", assignments}, {"adapter", cuda ? "CUDA grouped" : native ? "DX12 ledger" : "DX12 queue only"}};
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2 || (std::string(argv[1]) != "keep" && std::string(argv[1]) != "cold"))
        throw std::invalid_argument("specify CUDA idle retirement mode (keep or cold)");
    const bool keepIdle = std::string(argv[1]) == "keep";
    VirtualGeometryFrame cuda, dx;
    std::string line;
    while (std::getline(std::cin, line)) {
        auto input = Json::parse(line);
        if (input.value("reset", false)) { cuda.reset(); dx.reset(); }
        Json result = {{"cuda", replay(input,cuda,true,keepIdle)}, {"dx12", replay(input,dx,false)}};
        if (input.contains("density")) result["density"] = densityQueue(input.at("density"));
        std::cout << result.dump() << std::endl;
    }
} catch (const std::exception& e) {
    std::cerr << "invalid replay: " << e.what() << '\n';
    return 2;
}
