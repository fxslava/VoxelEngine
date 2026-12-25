#include "dxcompute/virtualGeometry.h"
#include "renderer/vertex.h"
#include <algorithm>
#include <array>
#include <numeric>

namespace dxcompute {
using namespace compute::svo;
namespace {
    Page page(PageKey k, unsigned slot = 0, bool visible = false) {
        return {pageKeyX(k), pageKeyY(k), pageKeyZ(k), pageKeyLod(k), slot, unsigned(visible)};
    }
    void allocate(rhi::graphicsDevice& dev, rhi::gpuBuffer& b, size_t bytes, const char* name) {
        if (!b.create(dev.getAllocator(), bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            throw std::runtime_error(std::string("Cannot allocate ") + name);
        b.setName(name);
    }
}

void VirtualGeometryManager::initialize(rhi::graphicsDevice& dev, const std::filesystem::path& scene) {
    auto* gpu = dev.getNativeDevice();
    device_ = &dev;
    source_.initialize(gpu, scene);
    packet.world = source_.config();
    if (!vista_.initialize(packet.world)) throw std::runtime_error("Invalid vista");
    static_assert(sizeof(renderer::vertex) == 60);
    capacity_ = unsigned((uint64_t(source_.settings().meshCacheBudgetMB) << 20) /
                         (Frames * sizeof(renderer::vertex)));
    if (!capacity_ || capacity_ > UINT_MAX / sizeof(renderer::vertex))
        throw std::runtime_error("Mesh pool outside DX12 vertex view limits");
    if (!queue_.initialize(gpu, D3D12_COMMAND_LIST_TYPE_COMPUTE) ||
        !list_.initialize(gpu, D3D12_COMMAND_LIST_TYPE_COMPUTE, Frames))
        throw std::runtime_error("Cannot initialize geometry queue");
    DX_CHECK(gpu->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&ready_)));
    allocate(dev, pool_, Slots * 33ull * 33 * 33 * 4, "Density with positive halo");
    for (auto& f : frames_) {
        allocate(dev, f.vertices, capacity_ * sizeof(renderer::vertex), "Compacted MC vertices");
        allocate(dev, f.commands, Slots * sizeof(D3D12_DRAW_ARGUMENTS), "Indirect MC draws");
    }
    mesh_.initialize(gpu, Slots, Batch, capacity_);
    LOG_INFO("Scene {} | {} density slots | {} vertices per mesh buffer", scene.string(), Slots, capacity_);
}

bool VirtualGeometryManager::isResident(Key k) const {
    return frames_[front_].pages.count(k) != 0;
}

void VirtualGeometryManager::collectResidentPages(std::vector<ResidentPageView>& out) const {
    const auto& pages = frames_[front_].pages;
    std::unordered_map<Key, unsigned> children;
    for (auto& [k, entry] : pages) ++children[parentKeyOf(k)];
    for (auto& [k, entry] : pages) out.push_back({k, entry.slot, entry.lastVisible, children[k]});
}

uint64_t VirtualGeometryManager::tick(DirectX::XMFLOAT3 eye) {
    ++tick_;
    unsigned write = 1 - front_;
    auto& next = frames_[write];
    if (next.fence) {
        queue_.waitForFence(next.fence);
        inspect(write, tick_ - Frames);
    }
    if (vista_.update(eye.x, eye.y, eye.z)) {
        wanted_.clear();
        // Vista keys are anchors in LOD0. The ledger and parentKeyOf work
        // in cascade coordinates. A positive halo comes from the same
        // immutable sources, never an unprotected adjacent resident slot.
        for (auto c : vista_.needed()) {
            auto k = c.key;
            unsigned l = pageKeyLod(k);
            c.key = makePageKey(pageKeyX(k)>>l, pageKeyY(k)>>l, pageKeyZ(k)>>l, l);
            if (source_.occupied(page(c.key))) wanted_.push_back(c);
        }
    }
    auto needed = wanted_;
    expandNeededAncestors(needed, SVO_MAX_LODS);
    required_.clear();
    for (auto& c : needed) required_.insert(c.key);
    plan_.phase1(needed, *this);
    std::array<bool, Slots> used{};
    for (auto& [k, e] : frames_[front_].pages) used[e.slot] = true;
    std::vector<unsigned> free;
    for (unsigned i=0; i<Slots; ++i) if (!used[i]) free.push_back(i);
    plan_.phase2(free, Batch);
    // Retire cold leaves outside the current vista to keep the vertex
    // budget bounded. Reserve replacements first, never retire a parent
    // whose last child belongs to this frame's eviction set.
    retire_.clear();
    const auto replaced = std::count_if(plan_.batch().begin(), plan_.batch().end(),
                                        [](auto& op) { return op.evicts(); });
    for (size_t i = replaced; i < plan_.evictions().size(); ++i)
        retire_.push_back(plan_.evictions()[i].key);
    plan_.phase3(*this);
    plan_.phase4(*this);
    return tick_;
}

void VirtualGeometryManager::applyOperations(const Ops& ops) {
    auto& table = frames_[1-front_].pages;
    table = frames_[front_].pages;
    // Do not carry obsolete leaves through a full vertex copy every frame.
    // These are strictly the cold, childless candidates chosen in phase 1.
    for (auto k : retire_) table.erase(k);
    for (auto& op : ops) {
        if (op.evicts()) table.erase(op.evictKey);
        table.emplace(op.addKey, Entry{op.slot,tick_});
    }
    for (auto& [key, e] : table) if (required_.count(key)) e.lastVisible = tick_;
}

void VirtualGeometryManager::flipTables() {
    // Private phase-4 read set. Only publication of the packet makes this
    // table's results available to graphics, at the compute fence.
    front_ = 1-front_;
    visible_.clear();
    std::unordered_set<Key> fallback;
    unsigned missing = 0;
    for (auto& c : wanted_) {
        auto k = c.key;
        if (isResident(k)) continue;
        while (pageKeyLod(k)+1 < SVO_MAX_LODS && !isResident(k)) k = parentKeyOf(k);
        if (isResident(k)) fallback.insert(k);
        else ++missing;
    }
    // A parent covers its entire subtree until the last missing sibling
    // arrives. Never draw both that parent and a resident descendant.
    for (auto& c : wanted_) {
        auto k = c.key, chosen = k;
        while (pageKeyLod(k)+1 < SVO_MAX_LODS) {
            k = parentKeyOf(k);
            if (fallback.count(k)) chosen = k;
        }
        if (isResident(chosen)) visible_.insert(chosen);
    }
    if (tick_ == 1 || tick_ % 30 == 0) {
        std::array<unsigned, SVO_MAX_LODS> counts{};
        for (auto k : visible_) ++counts[pageKeyLod(k)];
        LOG_INFO("Frame {} | requested {} resident {} new {} fallback {} uncovered {} | L0..6 {} {} {} {} {} {} {}",
                 tick_,wanted_.size(),frames_[front_].pages.size(),plan_.batch().size(),fallback.size(),missing,
                 counts[0],counts[1],counts[2],counts[3],counts[4],counts[5],counts[6]);
    }
    if (missing && plan_.batch().empty()) throw std::runtime_error("Unfunded vista coverage");
}

void VirtualGeometryManager::meshOperations(const Ops& ops) {
    auto& f = frames_[front_];
    batch_.clear();
    survivors_.clear();
    std::array<bool, Slots> added{};
    for (auto& op : ops) {
        added[op.slot] = true;
        batch_.push_back(page(op.addKey, op.slot, visible_.count(op.addKey) != 0));
    }
    for (auto& [k,e] : f.pages)
        if (!added[e.slot]) survivors_.push_back(page(k,e.slot,visible_.count(k) != 0));
    // A cross-cascade interface has two different MC contours. Close
    // their exposed difference, in both directions. Each finer unit finds
    // the coarser one on the far side using the same parent arithmetic.
    std::array<unsigned, Slots> masks{};
    for (auto k : visible_) {
        for (unsigned face=0; face<6; ++face) {
            const int d = (face & 1) ? 1 : -1;
            const auto axis = face >> 1;
            auto n = makePageKey(pageKeyX(k) + (axis==0 ? d : 0),
                                 pageKeyY(k) + (axis==1 ? d : 0),
                                 pageKeyZ(k) + (axis==2 ? d : 0),pageKeyLod(k));
            if (visible_.count(n)) continue;
            while (pageKeyLod(n)+1 < SVO_MAX_LODS) {
                n = parentKeyOf(n);
                if (!visible_.count(n)) continue;
                masks[f.pages.at(k).slot] |= 2u << face;
                masks[f.pages.at(n).slot] |= 2u << (face ^ 1);
                break;
            }
        }
    }
    for (auto* pages : {&batch_, &survivors_})
        for (auto& p : *pages) p.visible |= masks[p.slot];
    std::sort(survivors_.begin(), survivors_.end(), [](auto& a, auto& b) {
        return a.lod != b.lod ? a.lod > b.lod : a.slot < b.slot;
    });

    list_.reset(front_);
    auto* cmd = list_.getGraphicsCommandList();
    // Buffers decay to COMMON between submissions. The previous vertex
    // buffer is promoted for concurrent SRV and IA reads on the two queues.
    f.commands.setState(D3D12_RESOURCE_STATE_COMMON);
    list_.transitionBarrier(&f.commands,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list_.transitionBarrier(&f.vertices,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    source_.record(cmd, batch_, front_, pool_.getNative());
    mesh_.record(cmd,batch_,survivors_,front_,pool_.getNative(),f.vertices.getNative(),
                 f.commands.getNative(),frames_[1-front_].vertices.getNative());
    list_.transitionBarrier(&f.vertices,D3D12_RESOURCE_STATE_COMMON);
    list_.transitionBarrier(&f.commands,D3D12_RESOURCE_STATE_COMMON);
    DX_CHECK(cmd->Close());

    auto* compute = queue_.getNativeQueue();
    if (tick_ > Frames) DX_CHECK(compute->Wait(device_->getSimFence(), tick_-Frames));
    queue_.executeCommandList(&list_);
    f.fence = queue_.signal();
    DX_CHECK(compute->Signal(ready_.Get(), tick_));
    DX_CHECK(device_->getMainQueue()->getNativeQueue()->Wait(ready_.Get(), tick_));

    packet.commands = &f.commands;
    packet.view = {f.vertices.getGpuAddress(), UINT(f.vertices.getSize()), sizeof(renderer::vertex)};
    packet.ranges.clear();
    unsigned i = 0;
    for (auto* pages : {&batch_, &survivors_}) {
        for (auto& p : *pages) {
            if (packet.ranges.empty() || packet.ranges.back().lod != p.lod)
                packet.ranges.push_back({p.lod,i,0});
            ++packet.ranges.back().count;
            ++i;
        }
    }
}

void VirtualGeometryManager::inspect(unsigned index, uint64_t frame) {
    auto s = mesh_.stats(index);
    if (frame == 1 || frame % 30 == 0 || s.overflowPages || frame == tick_)
        LOG_INFO("GPU {} | pages {} vertices {} drawn {} in {} draws overflow {} density[0] {} hash {:08x}",
                 frame,s.activePages,s.emittedVertices,s.visibleVertices,s.visiblePages,s.overflowPages,
                 s.slot0Center,s.densityHash);
    if (s.overflowPages) throw std::runtime_error("Mesh capacity exceeded");
}

void VirtualGeometryManager::finish() {
    device_->flush();
    if (tick_ >= Frames) inspect(1-front_, tick_-1);
    if (tick_) inspect(front_,tick_);
}

VirtualGeometryManager::~VirtualGeometryManager() {
    if (device_) device_->flush();
}
}
