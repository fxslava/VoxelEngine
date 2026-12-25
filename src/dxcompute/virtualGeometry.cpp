#include "dxcompute/virtualGeometry.h"
#include "renderer/vertex.h"
#include "core/engineContext.h"
#include <algorithm>
#include <array>
#include <chrono>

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
    source_.initialize(dev.getNativeDevice(), scene);
    initializeResources(dev);
    LOG_INFO("Scene {}", scene.string());
}

void VirtualGeometryManager::initialize(rhi::graphicsDevice& dev, const entt::registry& registry) {
    source_.initialize(dev.getNativeDevice(), registry);
    initializeResources(dev);
}

void VirtualGeometryManager::initializeResources(rhi::graphicsDevice& dev) {
    auto* gpu = dev.getNativeDevice();
    device_ = &dev;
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
    mesh_.initialize(gpu, Slots, Batch + Refresh, capacity_);
    LOG_INFO("DX12 geometry | {} density slots ({} bytes) | {} vertices per mesh buffer ({} bytes total)",
             Slots, pool_.getSize(), capacity_, Frames * frames_[0].vertices.getSize());
}

void VirtualGeometryManager::refresh(const entt::registry& registry) {
    const auto dirty = source_.refresh(registry);
    const auto& a = packet.world;
    const auto& b = source_.config();
    const auto equal = [](DirectX::XMFLOAT3 u, DirectX::XMFLOAT3 v) {
        return u.x == v.x && u.y == v.y && u.z == v.z;
    };
    const bool reset = a.gridX != b.gridX || a.gridY != b.gridY || a.gridZ != b.gridZ ||
                       !equal(a.worldMin, b.worldMin) || !equal(a.worldMax, b.worldMax);
    if (!reset && dirty.isEmpty()) return;
    if (reset) {
        // Keep the boot-time buffer budget and monotonically increasing
        // fences. No GPU teardown or pool reallocation when opening a world.
        if (!vista_.initialize(b)) throw std::runtime_error("Invalid editor vista");
        packet.world = b;
    }
    residency_.invalidate(b, dirty, reset);
    vista_.invalidate(); // also re-test occupied pages while the camera is still
}

core::DensityArenaMetrics VirtualGeometryManager::densityMetrics() const {
    core::DensityArenaMetrics m;
    if (!device_) return m;
    static_assert(core::DensityArenaMetrics::kCascades == SVO_MAX_LODS);
    m.available = true;
    m.slotCount = Slots;
    m.slotBytes = static_cast<unsigned>(pool_.getSize() / Slots);
    m.slotsInUse = static_cast<unsigned>(residency_.pages().size());
    m.freeSlots = Slots - m.slotsInUse;
    m.liveCascades = SVO_MAX_LODS;
    const auto& w = packet.world;
    for (unsigned lod = 0; lod < SVO_MAX_LODS; ++lod) {
        auto& c = m.cascade[lod];
        c.live = true;
        c.groups = coarseGridFor(w.gridX, w.gridY, w.gridZ, lod).cells();
        c.chunksPerGroup = coarseGroupChunks(lod);
        c.fills = residency_.counters(lod).fills;
        c.evictions = residency_.counters(lod).evictions;
        m.acquires += c.fills;
        m.evictions += c.evictions;
    }
    m.mipChainsChecked = true;
    for (const auto& [key, entry] : residency_.pages()) {
        const auto lod = pageKeyLod(key);
        ++m.cascade[lod].inUse;
        if (lod + 1 < SVO_MAX_LODS && !residency_.pages().count(parentKeyOf(key))) ++m.brokenMipChains;
    }
    return m;
}

void VirtualGeometryManager::densitySlots(std::vector<core::DensityArenaSlot>& out) const {
    out.assign(Slots, core::DensityArenaSlot{});
    const auto& w = packet.world;
    for (const auto& [key, entry] : residency_.pages()) {
        auto& slot = out[entry.slot];
        slot.kind = core::DensitySlotKind::Resident;
        slot.lod = static_cast<uint8_t>(pageKeyLod(key));
        slot.cx = pageKeyX(key);
        slot.cy = pageKeyY(key);
        slot.cz = pageKeyZ(key);
        const auto grid = coarseGridFor(w.gridX, w.gridY, w.gridZ, slot.lod);
        slot.macroIdx = (slot.cy * grid.z + slot.cz) * grid.x + slot.cx;
        slot.age = tick_ - entry.lastVisible;
    }
}

uint64_t VirtualGeometryManager::tick(DirectX::XMFLOAT3 eye) {
    ++tick_;
    unsigned write = 1 - front_;
    auto& next = frames_[write];
    if (next.fence) {
        queue_.waitForFence(next.fence);
        inspect(write, tick_ - Frames);
    }
    const auto start = std::chrono::steady_clock::now();
    if (edits_ && generation_ != edits_->generation()) {
        generation_ = edits_->generation();
        // Re-run the camera sweep against the current source, never append
        // edited keys to wanted_. A halo can change without its owner changing.
        vista_.invalidate();
        for (auto& [k,e] : residency_.pages())
            residency_.dirtyIfChanged(k, source_.revision(page(k)));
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
    residency_.plan(plan_, needed, Batch, Refresh);
    plan_.phase3(*this);
    stats_.planningMicros = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
    plan_.phase4(*this);
    return tick_;
}

void VirtualGeometryManager::applyOperations(const Ops& ops) {
    residency_.apply(ops, tick_);
    refreshed_.clear();
    const auto prepare = [&](Key k, unsigned slot, bool addition) {
        uint64_t revision;
        const bool ok = source_.stage(page(k, slot), revision);
        residency_.stage(k, revision, ok, addition);
        if (ok && revision) ++stats_.transfers;
        return ok;
    };
    for (auto& op : ops) prepare(op.addKey, op.slot, true);
    for (auto k : residency_.refreshes())
        if (prepare(k, residency_.pages().at(k).slot, false)) refreshed_.push_back(k);
}

void VirtualGeometryManager::flipTables() {
    // Private phase-4 read set. Only publication of the packet makes this
    // table's results available to graphics, at the compute fence.
    front_ = 1-front_;
    residency_.flip();
    visible_.clear();
    std::unordered_set<Key> fallback;
    unsigned missing = 0;
    for (auto& c : wanted_) {
        auto k = c.key;
        if (residency_.drawable(k)) continue;
        while (pageKeyLod(k)+1 < SVO_MAX_LODS && !residency_.drawable(k)) k = parentKeyOf(k);
        if (residency_.drawable(k)) fallback.insert(k);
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
        if (residency_.drawable(chosen)) visible_.insert(chosen);
    }
    for (auto k : visible_) residency_.markVisible(k, tick_);
    stats_.dirty = 0;
    for (auto& [k,e] : residency_.pages()) stats_.dirty += e.dirty;
    stats_.densityBytes = pool_.getSize();
    stats_.refreshed += refreshed_.size();
    stats_.temperatures += visible_.size();
    stats_.requests += plan_.additions().size();
    stats_.frame = tick_;
    stats_.requested = static_cast<unsigned>(wanted_.size());
    stats_.resident = static_cast<unsigned>(residency_.pages().size());
    stats_.admitted = static_cast<unsigned>(plan_.batch().size());
    stats_.fallback = static_cast<unsigned>(fallback.size());
    stats_.uncovered = missing;
    stats_.visible.fill(0);
    for (auto k : visible_) ++stats_.visible[pageKeyLod(k)];
    if (tick_ == 1 || tick_ % 30 == 0) {
        const auto& counts = stats_.visible;
        LOG_INFO("Frame {} | requested {} resident {} new {} fallback {} uncovered {} | L0..6 {} {} {} {} {} {} {}",
                 tick_,wanted_.size(),stats_.resident,plan_.batch().size(),fallback.size(),missing,
                 counts[0],counts[1],counts[2],counts[3],counts[4],counts[5],counts[6]);
    }
    if (missing && plan_.batch().empty() && !stats_.dirty) throw std::runtime_error("Unfunded vista coverage");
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
    for (auto k : refreshed_) {
        auto slot = residency_.pages().at(k).slot;
        added[slot] = true;
        batch_.push_back(page(k, slot, visible_.count(k) != 0));
    }
    for (auto& [k,e] : residency_.pages())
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
                masks[residency_.pages().at(k).slot] |= 2u << face;
                masks[residency_.pages().at(n).slot] |= 2u << (face ^ 1);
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
    stats_.gpuFrame = frame;
    stats_.gpu = s;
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
