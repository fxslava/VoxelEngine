#include "dxcompute/virtualGeometry.h"
#include "dxcompute/feedbackCoverage.h"
#include "compute/svo/terrainStore.h"
#include "renderer/vertex.h"
#include "core/engineContext.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>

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
    uint64_t completed(ID3D12Fence* fence, ID3D12Device* device) {
        const auto value = fence->GetCompletedValue();
        if (value == UINT64_MAX) {
            // Device removal marks all fences complete, including values
            // never signalled. Never map a readback as valid on that path.
            DX_CHECK(device->GetDeviceRemovedReason());
            throw std::runtime_error("DX12 fence reported device removal");
        }
        return value;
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
    if (!queue_.initialize(gpu, D3D12_COMMAND_LIST_TYPE_COMPUTE) ||
        !list_.initialize(gpu, D3D12_COMMAND_LIST_TYPE_COMPUTE, Frames))
        throw std::runtime_error("Cannot initialize geometry queue");
    DX_CHECK(gpu->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&ready_)));
    allocate(dev, pool_, Slots * 33ull * 33 * 33 * 4, "Density with positive halo");
    for (auto& f : frames_)
        allocate(dev, f.commands, Slots * sizeof(D3D12_DRAW_ARGUMENTS), "Indirect MC draws");
    configureMesh();
    mesh_.initialize(gpu, Slots, Batch + Refresh, capacity_);
    LOG_INFO("DX12 geometry | {} density slots ({} bytes) | {} vertices per mesh buffer ({} bytes total)",
             Slots, pool_.getSize(), capacity_, Frames * vertices_[0].getSize());
}

void VirtualGeometryManager::collectRetired() {
    // Both queues publish the same monotonic tick, respectively after the
    // last survivor copy and after the last indirect draw using this pair.
    while (!retired_.empty()) {
        const auto last = retired_.front().lastUse;
        auto* gpu = device_->getNativeDevice();
        if (completed(ready_.Get(), gpu) < last || completed(device_->getSimFence(), gpu) < last)
            break;
        retired_.pop_front();
    }
}

HRESULT VirtualGeometryManager::tryAllocateMesh(unsigned budgetMB) {
    static_assert(sizeof(renderer::vertex) == 60);
    const uint64_t count = (uint64_t(budgetMB) << 20) / (Frames * sizeof(renderer::vertex));
    if (!count || count > UINT_MAX / sizeof(renderer::vertex))
        throw std::runtime_error("Mesh pool outside DX12 vertex view limits");
    if (budgetMB == allocatedBudgetMB_) return S_OK;

    // The full replacement must fit alongside the in-flight pair. Refresh
    // D3D12MA's DXGI snapshot here, never in the steady-state frame loop.
    collectRetired();
    auto* allocator = device_->getAllocator();
    allocator->SetCurrentFrameIndex(static_cast<UINT>(tick_));
    D3D12MA::Budget local{};
    allocator->GetBudget(&local, nullptr);
    const uint64_t bytes = count * sizeof(renderer::vertex);
    constexpr uint64_t alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    const auto needed = Frames * ((bytes + alignment - 1) & ~(alignment - 1));
    const auto freeBytes = local.BudgetBytes - std::min(local.UsageBytes, local.BudgetBytes);
    if (local.BudgetBytes && needed > freeBytes) {
        LOG_WARN("DX12 mesh allocation needs {} bytes, {} bytes available", needed, freeBytes);
        return E_OUTOFMEMORY;
    }
    auto candidate = std::make_unique<rhi::gpuBuffer[]>(Frames);
    for (unsigned i = 0; i < Frames; ++i) {
        HRESULT result = S_OK;
        if (!candidate[i].create(allocator, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                                 D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, false, &result))
            return result;
        candidate[i].setName("Compacted MC vertices");
    }
    if (vertices_) {
        auto& old = retired_.emplace_back();
        old.lastUse = tick_;
        old.vertices = std::move(vertices_);
    }
    vertices_ = std::move(candidate);
    allocatedBudgetMB_ = budgetMB;
    return S_OK;
}

void VirtualGeometryManager::configureMesh() {
    const auto requested = source_.settings().meshCacheBudgetMB;
    auto attempt = requested;
    stats_.allocationResult = S_OK;
    for (;;) {
        const HRESULT result = tryAllocateMesh(attempt);
        if (SUCCEEDED(result)) break;
        DX_CHECK(device_->getNativeDevice()->GetDeviceRemovedReason());
        if (result != E_OUTOFMEMORY) DX_CHECK(result);
        LOG_WARN("DX12 mesh allocation failed for {} MiB (HRESULT {:#010x})", attempt, uint32_t(result));
        stats_.allocationResult = result;
        if (vertices_) break; // The original pair is still intact.
        if (attempt <= core::kMeshCacheBudgetMinMB)
            throw std::runtime_error("Out of GPU memory for minimum DX12 mesh pool");
        attempt = std::max(core::kMeshCacheBudgetMinMB, attempt / 2);
    }
    // If even shrinking failed, enforce the smaller requested limit in both
    // the shader and the vertex view until the next successful allocation.
    stats_.requestedBudgetMB = requested;
    stats_.effectiveBudgetMB = std::min(requested, allocatedBudgetMB_);
    capacity_ = unsigned((uint64_t(stats_.effectiveBudgetMB) << 20) / (Frames * sizeof(renderer::vertex)));
    stats_.capacity = capacity_;
    mesh_.setCapacity(capacity_);
    LOG_INFO("DX12 mesh | tick {} requested {} MiB effective {} MiB allocated {} MiB | {} vertices per buffer",
             tick_ + 1, requested, stats_.effectiveBudgetMB, allocatedBudgetMB_, capacity_);
}

void VirtualGeometryManager::invalidateMesh() {
    adaptive_.reset();
    firstFrame_ = tick_ + 1;
    stableFrames_ = 0;
    minimumLod_ = stats_.minimumLod = 0;
    stats_.gpuFrame = 0;
    stats_.gpu = {};
    packet.resetFeedback();
    packet.commands = nullptr;
    packet.view = {};
    packet.ranges.clear();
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
    const bool retry = FAILED(stats_.allocationResult) && (reset || (tick_ && firstFrame_ > tick_));
    const bool reconfigure = retry || stats_.requestedBudgetMB != source_.settings().meshCacheBudgetMB;
    if (!reset && !reconfigure && dirty.isEmpty()) return;
    if (reset) {
        if (!vista_.initialize(b)) throw std::runtime_error("Invalid editor vista");
        packet.world = b;
    }
    if (reconfigure) configureMesh();
    // Start the new mesh generation with an empty ledger. No survivor can
    // reference a slice of the old pair. Queue and frame fences keep running.
    if (reset || reconfigure) invalidateMesh();
    residency_.invalidate(b, dirty, reset || reconfigure);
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

void VirtualGeometryManager::refineCoverage(DirectX::XMFLOAT3 eye) {
    const auto& w = packet.world;
    const auto old = packet.pageFeedbackBands().cameraPos;
    const float cut = w.getVoxelSizeX() * SVO_PAGE_DIM * kVistaHalfExtentUnits;
    if (std::abs(old.x-eye.x) > cut || std::abs(old.y-eye.y) > cut || std::abs(old.z-eye.z) > cut) {
        packet.resetFeedback();
        adaptive_.reset();
        minimumLod_ = 0;
    }
    packet.setFeedbackEye(eye);
    stats_.vistaRoots = unsigned(roots_.size());
    stats_.feedbackIds = unsigned(packet.observations().size());
    const auto occupied = [&](Key k){ return source_.occupied(page(k)); };
    if (AdaptiveResidency::enabled()) {
        const auto& gpu = stats_.gpu;
        adaptive_.update({unsigned(residency_.pages().size()),Slots,gpu.requiredVertices,capacity_,
                          plan_.stats().bound == MatchBound::Supply, gpu.minimumLod != 0});
        if (minimumLod_ && adaptive_.recoverFloor()) --minimumLod_;
        auto expanded = roots_;
        expandNeededAncestors(expanded, SVO_MAX_LODS);
        unsigned byLod[SVO_MAX_LODS]{};
        for (const auto& c : expanded) ++byLod[pageKeyLod(c.key)];
        size_t used = expanded.size();
        for (unsigned l=0; l<minimumLod_; ++l) used -= byLod[l];
        // If even the Vista exceeds physical density, use its existing
        // disjoint ancestor cover. Preserve the original coverage checks.
        while (used > Slots && minimumLod_+1 < SVO_MAX_LODS)
            used -= byLod[minimumLod_++];
        unsigned limit = Slots;
        if (gpu.requiredVertices && gpu.activePages && gpu.requiredVertices > capacity_ * .80f) {
            const auto estimate = uint64_t(capacity_)*gpu.activePages*90 / (100ull*gpu.requiredVertices);
            limit = unsigned(std::min<uint64_t>(limit,estimate));
        }
        std::vector<Key> hits;
        for (auto id : packet.observations()) {
            const auto l = core::pageIdLod(id), i = core::pageIdChunk(id);
            if (l >= SVO_MAX_LODS) continue;
            const auto g = coarseGridFor(w.gridX,w.gridY,w.gridZ,l);
            if (i < g.cells()) hits.push_back(makePageKey(i%g.x,i/g.x/g.z,(i/g.x)%g.z,l));
        }
        const float pitch = w.getVoxelSizeX();
        // An empty frontier drops all temporal split history immediately
        // without resetting the pressure controller on each Vista-only tick.
        if (!packet.wantsPageVisibility()) {
            adaptive_.refine({}, {},w.gridX,w.gridY,w.gridZ,0,{},occupied,wanted_);
            wanted_ = roots_;
        } else {
            adaptive_.refine(roots_,hits,w.gridX,w.gridY,w.gridZ,
                limit > used ? limit - unsigned(used) : 0u,
                {(eye.x-w.worldMin.x)/pitch,(eye.y-w.worldMin.y)/pitch,
                 (eye.z-w.worldMin.z)/pitch,packet.focalPixels},occupied,wanted_,minimumLod_);
        }
        stats_.splits = adaptive_.decision().split;
    } else {
        stats_.splits = refineVista(roots_, packet.observations(), w.gridX,w.gridY,w.gridZ,
                                    Slots, occupied, wanted_);
    }
    stats_.demands.fill(0);
    for (const auto& c : wanted_) ++stats_.demands[pageKeyLod(c.key)];
}

uint64_t VirtualGeometryManager::tick(DirectX::XMFLOAT3 eye, const std::string& scene) {
    collectRetired();
    ++tick_;
    unsigned write = 1 - front_;
    auto& next = frames_[write];
    if (next.fence) {
        // The compute-to-graphics fence also protects this upload/diagnostic
        // slot. A null event blocks only until the previously submitted tick.
        auto* gpu = device_->getNativeDevice();
        if (completed(ready_.Get(), gpu) < next.fence) {
            const auto startWait=wave41Tracing() ? wave41Micros() : 0;
            DX_CHECK(ready_->SetEventOnCompletion(next.fence, nullptr));
            if(startWait) tracePage("meshWait",{},0,wave41Micros()-startWait);
            if (completed(ready_.Get(), gpu) < next.fence)
                throw std::runtime_error("DX12 mesh frame wait returned early");
        }
        inspect(write, tick_ - Frames);
    }
    next.eye = eye;
    next.scene = scene;
    next.requestedMB = stats_.requestedBudgetMB;
    next.effectiveMB = stats_.effectiveBudgetMB;
    next.capacity = capacity_;
    next.allocationResult = stats_.allocationResult;
    const auto start = std::chrono::steady_clock::now();
    const auto now = edits_ ? edits_->contentGeneration() : 0;
    const bool published = generation_ != now;
    if (published) {
        generation_ = now;
        // Re-run the camera sweep against the current source, never append
        // edited keys to wanted_. A halo can change without its owner changing.
        for (auto& [k,e] : residency_.pages())
            residency_.dirtyIfChanged(k, source_.revision(page(k)));
    }
    const bool moved = vista_.update(eye.x, eye.y, eye.z);
    if (moved || published) {
        // An unrelated publication must not reset the mesh-pressure
        // floor. Only the camera or a change to its coverage may do so.
        std::vector<NeededChunk> covered;
        covered.reserve(vista_.needed().size());
        // Vista keys are anchors in LOD0. The ledger and parentKeyOf work
        // in cascade coordinates. A positive halo comes from the same
        // immutable sources, never an unprotected adjacent resident slot.
        for (auto c : vista_.needed()) {
            auto k = c.key;
            unsigned l = pageKeyLod(k);
            c.key = makePageKey(pageKeyX(k)>>l, pageKeyY(k)>>l, pageKeyZ(k)>>l, l);
            if (source_.occupied(page(c.key))) covered.push_back(c);
        }
        if (!AdaptiveResidency::enabled() && (moved || !std::equal(
            covered.begin(), covered.end(), roots_.begin(), roots_.end(),
            [](auto& a, auto& b){ return a.key == b.key; })))
            minimumLod_ = 0;
        roots_.swap(covered);
    }
    refineCoverage(eye);
    auto needed = wanted_;
    expandNeededAncestors(needed, SVO_MAX_LODS);
    stats_.dependencies = unsigned(needed.size() - wanted_.size());
    stats_.minimumLod = minimumLod_;
    if (minimumLod_) {
        // Keep wanted_ intact for coverage checks. Its ancestor expansion
        // already includes every request at the selected minimum LOD.
        needed.erase(std::remove_if(needed.begin(), needed.end(),
            [&](const auto& c) { return pageKeyLod(c.key) < minimumLod_; }), needed.end());
    }
    const bool retain = AdaptiveResidency::enabled() && !needed.empty() &&
        !minimumLod_ && stats_.gpu.requiredVertices < .80f*capacity_;
    VoxelChunkKey tip;
    const auto focus = edits_ && edits_->terrain().previewFocus(tip)
        ? makePageKey(tip.x, tip.y, tip.z, 0) : kInvalidPageKey;
    residency_.plan(plan_, needed, Batch, Refresh,
                    retain ? tick_-std::min(tick_,uint64_t(24)) : UINT64_MAX, focus);
    if (traceDecisions()) {
        for (const auto& c : roots_) Residency::trace("root", c.key, {});
        for (auto id : packet.observations()) {
            const auto l = core::pageIdLod(id), i = core::pageIdChunk(id);
            if (!core::pageIdIsValid(id) || l >= SVO_MAX_LODS) continue;
            const auto& w = packet.world;
            const auto g = coarseGridFor(w.gridX,w.gridY,w.gridZ,l);
            if (i < g.cells())
                Residency::trace("feedback", makePageKey(i%g.x,i/g.x/g.z,(i/g.x)%g.z,l), {});
        }
        for (auto k : adaptive_.splits()) Residency::trace("split", k, {});
        for (const auto& c : needed) Residency::trace("need", c.key, {});
        for (const auto& c : plan_.additions()) Residency::trace("request", c.key, {});
    }
    const auto previousChecks = stats_.refreshSlotChecks;
    const auto previousDeferred = stats_.refreshDeferred;
    // The upload ring has already retired. Order staging and submission
    // against index swaps without holding the gate over a CPU fence wait.
    std::unique_lock<std::mutex> gate;
    if (edits_ && (!plan_.batch().empty() || !residency_.refreshes().empty())) {
        const auto startGate = wave41Tracing() ? wave41Micros() : 0;
        gate = edits_->terrain().holdPublication();
        if (startGate) tracePage("publicationWait", {}, 0, wave41Micros()-startGate);
    }
    plan_.phase3(*this);
    stats_.planningMicros = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
    plan_.phase4(*this);
    if (previousChecks != stats_.refreshSlotChecks || previousDeferred != stats_.refreshDeferred)
        tracePage("refreshStats", {}, static_cast<uint32_t>(stats_.refreshSlotChecks - previousChecks),
                  stats_.refreshDeferred - previousDeferred);
    return tick_;
}

void VirtualGeometryManager::applyOperations(const Ops& ops) {
    residency_.apply(ops, tick_);
    refreshed_.clear();
    struct Job { Key key; uint64_t revision; bool ready, addition; };
    std::array<Job, Batch + Refresh> jobs{};
    size_t count = 0;
    const auto prepare = [&](Key k, unsigned slot, bool addition) {
        auto& job = jobs.at(count++);
        job.key = k;
        job.addition = addition;
        job.ready = source_.stage(page(k, slot), job.revision);
    };
    for (auto& op : ops) prepare(op.addKey, op.slot, true);
    for (auto k : residency_.refreshes()) prepare(k, residency_.pages().at(k).slot, false);
    // Recheck the whole submitted set. A brush can publish between two
    // individually valid stage() calls. Only changed dependencies defer.
    const bool raced = edits_ && edits_->contentGeneration() != generation_;
    for (size_t i = 0; i < count; ++i) {
        auto& job = jobs[i];
        if (job.ready && raced && job.revision != source_.revision(page(job.key))) job.ready = false;
        residency_.stage(job.key, job.revision, job.ready, job.addition);
        if (!job.ready) {
            if (!job.addition) ++stats_.refreshDeferred;
            continue;
        }
        if (job.revision) ++stats_.transfers;
        if (!job.addition) {
            auto submitted = residency_.pages().at(job.key);
            refreshed_.emplace_back(job.key, submitted.slot);
            submitted.revision = job.revision;
            Residency::trace("refresh", job.key, submitted);
        }
    }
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
    tracePage("coverage",{},stats_.requested,missing);
    if (traceDecisions()) {
        tracePage("decision", {}, Slots, tick_);
        // The vertex count belongs to a completed submission. Tag it with
        // the producing tick so it is never charged to the current draw.
        tracePage("vertices", {}, capacity_, stats_.gpu.emittedVertices);
        tracePage("vertexTick", {}, 0, stats_.gpuFrame);
        for (const auto& [k,e] : residency_.pages())
            tracePage("resident", {pageKeyLod(k), pageKeyX(k), pageKeyY(k), pageKeyZ(k)},
                      e.slot, e.lastVisible);
    }
    stats_.visible.fill(0);
    for (auto k : visible_) ++stats_.visible[pageKeyLod(k)];
    if (tick_ == 1 || tick_ % 30 == 0) {
        const auto& d = adaptive_.decision();
        const auto t = edits_ ? edits_->terrain().stats() : TerrainStats{};
        LOG_INFO("[Adaptive] DX12 {} enabled {} density {}/{} mesh {}/{} terrainRAM {} pending {} "
                 "staged {}/{} floor {} bias {:.3f} target {:.3f} splits {} held {} limited {} rejectedPx {:.3f}",
                 tick_,AdaptiveResidency::enabled(),stats_.resident,Slots,stats_.gpu.requiredVertices,
                 capacity_,t.ramBytes,t.queueDepth,source_.terrainStagedBytes(),Density::TerrainStageLimit,
                 minimumLod_,adaptive_.bias(),adaptive_.target(),stats_.splits,d.retained,d.limited,d.maxRejectedPixels);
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
        if (!residency_.drawable(op.addKey)) continue;
        added[op.slot] = true;
        batch_.push_back(page(op.addKey, op.slot, visible_.count(op.addKey) != 0));
    }
    for (auto [k, oldSlot] : refreshed_) {
        auto slot = residency_.pages().at(k).slot;
        ++stats_.refreshSlotChecks;
        if (slot != oldSlot) {
            ++stats_.refreshSlotChanges;
            Residency::trace("slotChange", k, residency_.pages().at(k));
            throw std::logic_error("DX12 refresh lost its density slot");
        }
        added[slot] = true;
        batch_.push_back(page(k, slot, visible_.count(k) != 0));
    }
    for (auto& [k,e] : residency_.pages())
        if (e.ready && !added[e.slot]) survivors_.push_back(page(k,e.slot,visible_.count(k) != 0));
    // A cross-cascade interface has two different MC contours. Close
    // their exposed difference, in both directions. Each finer unit finds
    // the coarser one on the far side using the same parent arithmetic.
    std::array<unsigned, Slots> masks{};
    static_assert(SVO_MAX_LODS == 11); // computeMesh.hlsl::LodCount
    for (auto k : visible_) {
        // The shader may choose any complete level of this same cover.
        // A pending upload cannot stand in for a ready descendant.
        const auto slot = residency_.pages().at(k).slot;
        for (auto a = k; pageKeyLod(a) + 1 < SVO_MAX_LODS;) {
            a = parentKeyOf(a);
            auto it = residency_.pages().find(a);
            if (it == residency_.pages().end() || !it->second.ready) continue;
            masks[it->second.slot] |= Page::Cover;
            masks[slot] |= Page::Available << pageKeyLod(a);
        }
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

    // Only skip vertex writes once BOTH ping-pong buffers have the exact
    // same ordered, survivor-only layout. Any bake (including a refresh),
    // pool change or visibility/cap change restarts the two-frame warmup.
    // Page is the packed six-word shader record. Compare all of it.
    static_assert(sizeof(Page) == 6 * sizeof(unsigned));
    const bool unchanged = batch_.empty() && !survivors_.empty() && stableFrames_ &&
        stableLayout_.size() == survivors_.size() &&
        std::memcmp(stableLayout_.data(), survivors_.data(), survivors_.size() * sizeof(Page)) == 0;
    const bool reuse = unchanged && stableFrames_ == Frames &&
        stats_.gpuFrame == f.fence && !stats_.gpu.minimumLod;
    if (!batch_.empty() || survivors_.empty()) stableFrames_ = 0;
    else if (!unchanged) {
        stableLayout_ = survivors_;
        stableFrames_ = 1;
    } else if (stableFrames_ < Frames) ++stableFrames_;

    list_.reset(front_);
    auto* cmd = list_.getGraphicsCommandList();
    // Buffers decay to COMMON between submissions. The previous vertex
    // buffer is promoted for concurrent SRV and IA reads on the two queues.
    f.commands.setState(D3D12_RESOURCE_STATE_COMMON);
    list_.transitionBarrier(&f.commands,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto& vertices = vertices_[front_];
    list_.transitionBarrier(&vertices,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    source_.record(cmd, batch_, front_, pool_.getNative());
    mesh_.record(cmd,batch_,survivors_,front_,pool_.getNative(),vertices.getNative(),
                 f.commands.getNative(),vertices_[1-front_].getNative(),reuse);
    list_.transitionBarrier(&vertices,D3D12_RESOURCE_STATE_COMMON);
    list_.transitionBarrier(&f.commands,D3D12_RESOURCE_STATE_COMMON);
    DX_CHECK(cmd->Close());

    auto* compute = queue_.getNativeQueue();
    if (tick_ > Frames) DX_CHECK(compute->Wait(device_->getSimFence(), tick_-Frames));
    queue_.executeCommandList(&list_);
    DX_CHECK(compute->Signal(ready_.Get(), tick_));
    f.fence = tick_;
    DX_CHECK(device_->getMainQueue()->getNativeQueue()->Wait(ready_.Get(), tick_));

    if (wave41Tracing()) {
        for (const auto& r : refreshed_) Residency::trace("publish", r.first, residency_.pages().at(r.first));
        for (auto k : visible_) Residency::trace("draw", k, residency_.pages().at(k));
    }
    packet.commands = &f.commands;
    packet.view = {vertices.getGpuAddress(), UINT(capacity_ * sizeof(renderer::vertex)), sizeof(renderer::vertex)};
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
    const auto& f = frames_[index];
    const bool invalid = s.overflowPages || s.visibleVertices > s.emittedVertices ||
        s.emittedVertices > f.capacity || s.visiblePages > s.activePages || s.deferredPages > s.activePages ||
        (!s.minimumLod && (s.requiredVertices != s.emittedVertices || s.deferredPages));
    if (invalid || s.minimumLod || (FAILED(f.allocationResult) && frame == firstFrame_)) {
        LOG_WARN("DX12 mesh pressure | scene '{}' GPU {} eye ({}, {}, {}) | requested {} MiB effective {} MiB "
                 "allocation {:#010x} capacity {} required {} emitted {} visible {} | deferred {} "
                 "replaced visible {} rejected visible {} overflow {} minimum LOD {}",
                 f.scene, frame, f.eye.x, f.eye.y, f.eye.z, f.requestedMB, f.effectiveMB,
                 uint32_t(f.allocationResult), f.capacity, s.requiredVertices, s.emittedVertices,
                 s.visibleVertices, s.deferredPages, s.deferredVisiblePages, s.uncoveredPages,
                 s.overflowPages, s.minimumLod);
    }
    if (invalid)
        throw std::runtime_error("Mesh compaction range invariant failed");
    if (frame < firstFrame_) return;
    stats_.gpuFrame = frame;
    stats_.gpu = s;
    if (frame == firstFrame_ || frame % 30 == 0 || frame == tick_)
        LOG_INFO("GPU {} | pages {} vertices {} drawn {} in {} draws overflow {} density[0] {} hash {:08x}",
                 frame,s.activePages,s.emittedVertices,s.visibleVertices,s.visiblePages,s.overflowPages,
                 s.slot0Center,s.densityHash);
    if (s.minimumLod) {
        // The GPU deferred whole levels, including the intervening frame
        // while this readback was in flight. Remove them before admission.
        residency_.retireBelow(s.minimumLod);
        minimumLod_ = std::max(minimumLod_, std::min(s.minimumLod, SVO_MAX_LODS - 1));
    }
}

void VirtualGeometryManager::finish() {
    device_->flush();
    if (completed(ready_.Get(), device_->getNativeDevice()) < tick_)
        throw std::runtime_error("DX12 mesh frame incomplete at shutdown");
    collectRetired();
    if (tick_ >= Frames) inspect(1-front_, tick_-1);
    if (tick_) inspect(front_,tick_);
}

VirtualGeometryManager::~VirtualGeometryManager() {
    if (device_) device_->flush();
}
}
