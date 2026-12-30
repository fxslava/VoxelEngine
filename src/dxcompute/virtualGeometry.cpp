#include "dxcompute/virtualGeometry.h"
#include "dxcompute/sectionClip.h"
#include "dxcompute/feedbackCoverage.h"
#include "compute/svo/terrainStore.h"
#include "compute/svo/vistaTrace.h"
#include "renderer/vertex.h"
#include "core/terrainVertex.h"
#include "core/engineContext.h"
#include <algorithm>
#include <array>
#include "core/graphicsOptions.h"
#include "core/vgTrace.h"
#include <chrono>

#include <cstring>
#include <cstdlib>

namespace dxcompute {
using namespace compute::svo;
namespace {
    constexpr unsigned minMeshMB = 128;

    // At 512 MiB Canyon reached the physical cut during a stroke. A dirty
    // ancestor can't safely replace a newer visible child at that point.
    // Leave room for seam growth and both sides of the revision handoff.
    // The measured 6.5-8k vertices per resident page is only a planning
    // estimate. GPU preflight remains authoritative for every submission.
    unsigned planningSlots(unsigned capacity, unsigned slots) {
        return std::min(slots, capacity / (10u * 1024));
    }

    void budgetRoots(std::vector<NeededChunk>& roots, unsigned limit) {
        auto funded = roots;
        expandNeededAncestors(funded, SVO_MAX_LODS);
        if (funded.size() <= limit) return;
        // Fund a complete Vista partition first. The remaining third is
        // available to the existing spatial-interest and feedback queues.
        std::array<unsigned, SVO_MAX_LODS> count{};
        for (const auto& c : funded) ++count[pageKeyLod(c.key)];
        size_t used = funded.size();
        unsigned level = 0;
        while (used > limit * 2 / 3 && level + 1 < SVO_MAX_LODS)
            used -= count[level++];
        roots.erase(std::remove_if(roots.begin(), roots.end(), [level](const auto& c) { return pageKeyLod(c.key) <= level; }), roots.end());
        for (const auto& c : funded)
            if (pageKeyLod(c.key) == level) roots.push_back(c);
    }
    // A/B diagnosis only. Keep intersection density, actual clipping and
    // both feedback producers live even when bypassing Vista rejection.
    bool cullSectionBounds() {
        static const bool enabled = core::renderingOption("ISOLITH_SECTION_VISTA", true) != 0;
        return enabled;
    }
    SectionPartition::Location locate(const SectionPartition& cut, PageKey k) {
        const auto side = cut.classify(pageKeyX(k), pageKeyY(k), pageKeyZ(k), pageKeyLod(k));
        if (side == SectionPartition::Rejected && !cullSectionBounds()) return SectionPartition::Retained;
        return side;
    }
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
    hadMeshSolid_ = !registry.view<const core::VoxelMeshComponent>().empty();
    initializeResources(dev);
}

void VirtualGeometryManager::initializeResources(rhi::graphicsDevice& dev) {
    auto* gpu = dev.getNativeDevice();
    device_ = &dev;
    if (const auto* path = std::getenv("ISOLITH_SECTION_TRACE"); path && *path) {
        sectionTrace_.open(path);
        if (!sectionTrace_) throw std::runtime_error("Cannot open section trace");
        sectionTrace_ << "tick,axis,plane,positive,vista_us,roots,rejected_roots,rejected_children,"
                         "feedback_ids,clipped_ids,invalid_ids,requested,parents,missing_requests,"
                         "resident,visible,fallback,uncovered,fills_total,evictions_total,refreshes_total,vista_cull,box_sign,lo_x,lo_y,lo_z,hi_x,hi_y,hi_z,dirty_draws,dirty_wanted,refresh_lods,coverage_grants\n";
    }
    packet.world = source_.config();
    if (!vista_.initialize(packet.world)) throw std::runtime_error("Invalid vista");
    if (!queue_.initialize(gpu, D3D12_COMMAND_LIST_TYPE_COMPUTE) ||
        !list_.initialize(gpu, D3D12_COMMAND_LIST_TYPE_COMPUTE, Frames))
        throw std::runtime_error("Cannot initialize geometry queue");
    queue_.getNativeQueue()->SetName(L"Vista streaming");
    list_.getGraphicsCommandList()->SetName(L"Density and meshing");
    DX_CHECK(gpu->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&ready_)));
    // Snapshot once. Resizing the ledger in response to every budget change
    // would evict live pages and temporarily require two complete mesh pairs.
    unsigned slots = Slots, meshMB = core::kMeshCacheBudgetMaxMB;
    if (dev.integratedProfile()) {
        auto* allocator = dev.getAllocator();
        allocator->SetCurrentFrameIndex(0);
        D3D12MA::Budget local{};
        allocator->GetBudget(&local, nullptr);
        auto available = local.BudgetBytes - std::min(local.BudgetBytes, local.UsageBytes);
        MEMORYSTATUSEX host{};
        host.dwLength = sizeof(host);
        // UMA has one physical pool. Use the tighter constraint, never add
        // either budget to the other or charge the working set twice.
        if (GlobalMemoryStatusEx(&host)) available = std::min(available, host.ullAvailPhys);
        const auto freeMB = available >> 20;
        // Reserve headroom for render targets, the editor and other processes.
        meshMB = freeMB >= 2048 ? 512 : freeMB >= 1024 ? 256 : minMeshMB;
        if (freeMB < 2048) slots = freeMB >= 1024 ? 1024 : 768;
        LOG_INFO("DX12 integrated geometry | local usage {} MiB budget {} MiB | available {} MiB",
                 local.UsageBytes >> 20, local.BudgetBytes >> 20, freeMB);
    }
    meshLimitMB_ = core::graphicsOption("ISOLITH_MESH_MIB", meshMB, minMeshMB, core::kMeshCacheBudgetMaxMB);
    slots = core::graphicsOption("ISOLITH_DENSITY_SLOTS", slots, 512, Slots);
    residency_ = Residency(slots);
    grants_ = GeometryBudget::options(Batch, Refresh);
    LOG_INFO("DX12 grants | scratch {} frame {} camera {} refresh {} sculpt {} target {} us",
             grants_.scratch, grants_.frame, grants_.camera, grants_.refresh, grants_.sculpt, grants_.targetUs);
    if (grants_.targetUs) {
        D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Frames * 2, 0};
        DX_CHECK(gpu->CreateQueryHeap(&desc,IID_PPV_ARGS(&elapsed_)));
        DX_CHECK(queue_.getNativeQueue()->GetTimestampFrequency(&frequency_));
        if (!frequency_) throw std::runtime_error("Missing compute timestamp frequency");
        for (auto& f : frames_)
            if (!f.elapsed.create(dev.getAllocator(), 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST))
                throw std::runtime_error("Cannot allocate grant feedback");
            else f.elapsed.setName("Grant feedback");
    }
    LOG_INFO("DX12 geometry limits | mesh ceiling {} MiB | density {} slots", meshLimitMB_, slots);
    allocate(dev, pool_, slots * 33ull * 33 * 33 * 4, "Density with positive halo");
    vertexBytes_ = core::terrainVertexBytes(dev.integratedProfile());
    configureMesh();
    mesh_.initialize(gpu, slots, grants_.scratch, capacity_, dev.integratedProfile(), vertexBytes_,
                     dev.integratedProfile() ? 2u : 0u);
    LOG_INFO("DX12 terrain stride {} bytes | equal detail {} | allocator {} | headroom {}/8",
             vertexBytes_, core::terrainEqualDetail(), mesh_.allocator(),
             core::graphicsOption("ISOLITH_VG_HEADROOM", 0, 0, 4));
    // The mirror layout needs twice as many slice records in every readback.
    if (const char* path = std::getenv("ISOLITH_VG_TRACE"); path && *path)
        trace_ = std::make_unique<GeometryTrace>(path, gpu, queue_.getNativeQueue(), Frames, slots,
                                                mesh_.allocator() != 0);
    for (auto& f : frames_) {
        if (trace_) trace_->allocate(f.trace, dev.getAllocator());
        allocate(dev, f.commands, slots * sizeof(D3D12_DRAW_ARGUMENTS), "Indirect MC draws");
        if ((trace_ || traceDecisions()) && !f.indirectProof.create(dev.getAllocator(), f.commands.getSize(),
                D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST))
            throw std::runtime_error("Cannot allocate indirect draw trace");
        if (f.indirectProof.isValid()) f.indirectProof.setName("Indirect proof");
    }
    LOG_INFO("DX12 geometry | {} density slots ({} bytes) | {} vertices per mesh buffer ({} bytes total)",
             slots, pool_.getSize(), capacity_, Frames * vertices_[0].getSize());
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
    const uint64_t count = core::terrainVertexCapacity(budgetMB, Frames, vertexBytes_);
    if (!count || count > UINT_MAX / vertexBytes_)
        throw std::runtime_error("Mesh pool outside DX12 vertex view limits");
    if (budgetMB == allocatedBudgetMB_) return S_OK;

    // The full replacement must fit alongside the in-flight pair. Refresh
    // D3D12MA's DXGI snapshot here, never in the steady-state frame loop.
    collectRetired();
    auto* allocator = device_->getAllocator();
    allocator->SetCurrentFrameIndex(static_cast<UINT>(tick_));
    D3D12MA::Budget local{};
    allocator->GetBudget(&local, nullptr);
    const uint64_t bytes = count * vertexBytes_;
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

unsigned VirtualGeometryManager::requestedMeshMB() const {
    // The local cap must never be serialized back into the authored scene.
    return std::min(source_.settings().meshCacheBudgetMB, meshLimitMB_);
}

void VirtualGeometryManager::configureMesh() {
    const auto requested = requestedMeshMB();
    const auto minimum = device_->integratedProfile() ? minMeshMB : core::kMeshCacheBudgetMinMB;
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
        if (attempt <= minimum)
            throw std::runtime_error("Out of GPU memory for minimum DX12 mesh pool");
        attempt = std::max(minimum, attempt / 2);
    }
    // If even shrinking failed, enforce the smaller requested limit in both
    // the shader and the vertex view until the next successful allocation.
    stats_.requestedBudgetMB = requested;
    stats_.effectiveBudgetMB = std::min(requested, allocatedBudgetMB_);
    capacity_ = core::terrainVertexCapacity(stats_.effectiveBudgetMB, Frames, vertexBytes_);
    stats_.capacity = capacity_;
    mesh_.setCapacity(capacity_);
    LOG_INFO("DX12 mesh | tick {} requested {} MiB effective {} MiB allocated {} MiB | {} vertices per buffer",
             tick_ + 1, requested, stats_.effectiveBudgetMB, allocatedBudgetMB_, capacity_);
}

void VirtualGeometryManager::invalidateMesh() {
    mesh_.setCapacity(capacity_); // Forget mirror history across scene or provider changes.
    adaptive_.reset();
    plan_.reset();
    visible_.clear();
    previous_.clear();
    pendingRevision_ = 0;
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

std::vector<WorldBounds> VirtualGeometryManager::refresh(const entt::registry& registry) {
    std::vector<compute::svo::WorldBounds> regions;
    const auto dirty = source_.refresh(registry,&regions);
    const auto& a = packet.world;
    const auto& b = source_.config();
    const auto equal = [](DirectX::XMFLOAT3 u, DirectX::XMFLOAT3 v) {
        return u.x == v.x && u.y == v.y && u.z == v.z;
    };
    const bool reset = a.gridX != b.gridX || a.gridY != b.gridY || a.gridZ != b.gridZ ||
                       !equal(a.worldMin, b.worldMin) || !equal(a.worldMax, b.worldMax);
    const bool retry = FAILED(stats_.allocationResult) && (reset || (tick_ && firstFrame_ > tick_));
    const bool reconfigure = retry || stats_.requestedBudgetMB != requestedMeshMB();
    if (!reset && !reconfigure && dirty.isEmpty()) return {};
    if (reset) {
        if (!vista_.initialize(b)) throw std::runtime_error("Invalid editor vista");
        packet.world = b;
    }
    if (reconfigure) configureMesh();
    // Start the new mesh generation with an empty ledger. No survivor can
    // reference a slice of the old pair. Queue and frame fences keep running.
    if (reset || reconfigure) invalidateMesh();
    residency_.invalidate(b, dirty, reset || reconfigure, regions);
    vista_.invalidate(); // also re-test occupied pages while the camera is still
    if (dirty.isEmpty()) return {};
    const bool present = !registry.view<const core::VoxelMeshComponent>().empty();
    const bool publish = hadMeshSolid_ || present;
    hadMeshSolid_ = present;
    if (!publish) return {};
    if (regions.empty()) regions.push_back(dirty);
    return regions;
}

core::DensityArenaMetrics VirtualGeometryManager::densityMetrics() const {
    core::DensityArenaMetrics m;
    if (!device_) return m;
    static_assert(core::DensityArenaMetrics::kCascades == SVO_MAX_LODS);
    m.available = true;
    m.slotCount = densityCapacity();
    m.slotBytes = static_cast<unsigned>(pool_.getSize() / m.slotCount);
    m.slotsInUse = static_cast<unsigned>(residency_.pages().size());
    m.freeSlots = m.slotCount - m.slotsInUse;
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
    out.assign(densityCapacity(), core::DensityArenaSlot{});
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
    if (AdaptiveResidency::cameraCut(old.x-eye.x,old.y-eye.y,old.z-eye.z,
                                     w.getVoxelSizeX(),kVistaHalfExtentUnits)) {
        packet.resetFeedback();
        adaptive_.reset();
        minimumLod_ = 0;
    }
    packet.setFeedbackEye(eye);
    const auto interests = edits_ ? edits_->terrain().vistaInterests() : std::vector<SpatialInterest>{};
    pendingRevision_ = 0;
    for (const auto& interest : interests)
        if (interest.pending) pendingRevision_ = std::max(pendingRevision_, interest.revision);
    stats_.vistaRoots = unsigned(roots_.size());
    stats_.feedbackIds = unsigned(packet.observations().size());
    rejectedChildren_ = invalidIds_ = clippedIds_ = 0;
    const auto occupied = [&](Key k) {
        const auto side = locate(section_, k);
        if (side == SectionPartition::Rejected) { ++rejectedChildren_; return false; }
        return source_.occupied(page(k), side == SectionPartition::Crossing);
    };
    // GPU feedback is delayed by the normal fence ring. Test it against
    // today's plane before deriving an ancestor path or charging a split.
    const auto decode = [&](uint32_t id) {
        const auto k = feedbackKey(id,w.gridX,w.gridY,w.gridZ);
        if (k == kInvalidPageKey) ++invalidIds_;
        else if (locate(section_, k) == SectionPartition::Rejected) ++clippedIds_;
        else return k;
        return kInvalidPageKey;
    };
    if (AdaptiveResidency::enabled()) {
        const auto& gpu = stats_.gpu;
        const AdaptiveResidency::Load load{unsigned(residency_.pages().size()),densityCapacity(),
            gpu.requiredVertices,capacity_,plan_.stats().bound == MatchBound::Supply, gpu.minimumLod != 0};
        adaptive_.update(load);
        if (minimumLod_ && adaptive_.recoverFloor()) --minimumLod_;
        auto admission = load;
        if (device_->integratedProfile())
            admission.slots = planningSlots(capacity_, densityCapacity());
        auto optional = AdaptiveResidency::headroom(roots_,admission,gpu.activePages,minimumLod_);
        // The 128 and 256 MiB routes oscillated while stationary. At
        // 384 MiB and above ordinary headroom already converged.
        if (device_->integratedProfile() && stats_.effectiveBudgetMB < 384) {
            // Delayed feedback can re-admit a family just evicted by the
            // previous estimate. Keep the tighter optional-page allowance
            // within a Vista partition. Never carry it across a brush
            // publication or apply a measurement from a prior partition.
            if (pendingRevision_ || !packet.wantsPageVisibility()) {
                splitPageLimit_ = UINT_MAX;
                partitionStart_ = tick_;
            } else if (stats_.gpuFrame >= partitionStart_) {
                if (gpu.requiredVertices > capacity_ * .80f)
                    splitPageLimit_ = std::min(splitPageLimit_, optional);
                optional = std::min(optional, splitPageLimit_);
            }
        }
        std::vector<Key> hits;
        for (auto id : packet.observations()) {
            const auto k = decode(id);
            if (k != kInvalidPageKey) hits.push_back(k);
        }
        const float pitch = w.getVoxelSizeX();
        // An empty frontier drops all temporal split history immediately
        // without resetting the pressure controller on each Vista-only tick.
        if (!packet.wantsPageVisibility() && interests.empty()) {
            adaptive_.refine({}, {},w.gridX,w.gridY,w.gridZ,0,{},occupied,wanted_);
            wanted_ = roots_;
        } else {
            const auto interest=edits_ ? edits_->terrain().previewInterest() : SpatialInterest{};
            replayVistaLoss(hits,tick_);
            adaptive_.refine(roots_,hits,w.gridX,w.gridY,w.gridZ,
                optional,
                {(eye.x-w.worldMin.x)/pitch,(eye.y-w.worldMin.y)/pitch,
                 (eye.z-w.worldMin.z)/pitch,packet.focalPixels},occupied,wanted_,minimumLod_,interest,interests);
            if (traceDecisions())
                for (auto k : adaptive_.pendingInterests())
                    tracePage("interest",{pageKeyLod(k),pageKeyX(k),pageKeyY(k),pageKeyZ(k)},0,interest.revision);
        }
        stats_.splits = adaptive_.decision().split;
    } else {
        std::vector<uint32_t> ids;
        for (auto id : packet.observations()) if (decode(id) != kInvalidPageKey) ids.push_back(id);
        stats_.splits = refineVista(roots_, ids, w.gridX,w.gridY,w.gridZ,
                                    densityCapacity(), occupied, wanted_);
    }
    stats_.demands.fill(0);
    for (const auto& c : wanted_) ++stats_.demands[pageKeyLod(c.key)];
}

uint64_t VirtualGeometryManager::tick(DirectX::XMFLOAT3 eye, const std::string& scene) {
    collectRetired();
    ++tick_;
    vgtrace::mark("Geometry tick",tick_);
    unsigned write = 1 - front_;
    auto& next = frames_[write];
    if (next.fence) {
        // The compute-to-graphics fence also protects this upload/diagnostic
        // slot. A null event blocks only until the previously submitted tick.
        auto* gpu = device_->getNativeDevice();
        if (completed(ready_.Get(), gpu) < next.fence) {
            const auto startWait=wave41Tracing() ? wave41Micros() : 0;
            vgtrace::Scope scope("Compute ring wait",next.fence);
            DX_CHECK(ready_->SetEventOnCompletion(next.fence, nullptr));
            if(startWait) tracePage("meshWait",{},0,wave41Micros()-startWait);
            if (completed(ready_.Get(), gpu) < next.fence)
                throw std::runtime_error("DX12 mesh frame wait returned early");
        }
        vgtrace::Scope scope("Retire mesh readback",tick_ - Frames);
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
    vgtrace::mark("Invalidate",now);
    const bool published = generation_ != now;
    if (published) {
        generation_ = now;
        // Re-run the camera sweep against the current source, never append
        // edited keys to wanted_. A halo can change without its owner changing.
        for (auto& [k,e] : residency_.pages())
            residency_.dirtyIfChanged(k, source_.revision(page(k)));
    }
    vgtrace::mark("Vista demand");
    const auto vistaStart = sectionTrace_.is_open() ? vgtrace::now() : 0;
    const auto& view = core::fields::overlay();
    const auto cut = SectionPartition::from(view, packet.world);
    const bool cutMoved = !(cut == section_);
    // Reorienting or disabling a cut changes which surfaces are useful.
    // Numeric offsets and live drags keep normal delayed feedback flowing.
    if (!cut.sameOrientation(section_))
        packet.resetFeedback();
    section_ = cut;
    const bool moved = vista_.update(eye.x, eye.y, eye.z);
    if (moved || published || cutMoved || tick_ == firstFrame_) {
        rejectedRoots_ = 0;
        splitPageLimit_ = UINT_MAX;
        partitionStart_ = tick_;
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
            const auto side = locate(section_, c.key);
            if (side == SectionPartition::Rejected) { ++rejectedRoots_; continue; }
            if (source_.occupied(page(c.key), side == SectionPartition::Crossing)) covered.push_back(c);
        }
        if (!AdaptiveResidency::enabled() && (moved || !std::equal(
            covered.begin(), covered.end(), roots_.begin(), roots_.end(),
            [](auto& a, auto& b){ return a.key == b.key; })))
            minimumLod_ = 0;
        if (device_->integratedProfile() && AdaptiveResidency::enabled())
            budgetRoots(covered, planningSlots(capacity_, densityCapacity()));
        roots_.swap(covered);
        // Share occupied world bounds, never geometry keys, slots or budgets.
        // Material bootstrap samples a bounded subset before feedback arrives.
        packet.materialVista.clear();
        for (const auto& root : roots_) {
            const auto key = root.key;
            const auto box = vista_.unitBounds(pageKeyLod(key),pageKeyX(key),pageKeyY(key),pageKeyZ(key));
            packet.materialVista.push_back({box.min.x,box.min.y,box.min.z,box.max.x,box.max.y,box.max.z});
        }
    }
    vgtrace::mark("Consume feedback",packet.observations().size());
    refineCoverage(eye);
    const auto vistaMicros = vistaStart ? vgtrace::now() - vistaStart : 0;
    vgtrace::mark("Dependencies");
    auto needed = wanted_;
    expandNeededAncestors(needed, SVO_MAX_LODS);
    if (AdaptiveResidency::enabled()) adaptive_.applyPriorities(needed);
    stats_.dependencies = unsigned(needed.size() - wanted_.size());
    stats_.minimumLod = minimumLod_;
    if (minimumLod_) {
        // Keep wanted_ intact for coverage checks. Its ancestor expansion
        // already includes every request at the selected minimum LOD.
        needed.erase(std::remove_if(needed.begin(), needed.end(),
            [&](const auto& c) { return pageKeyLod(c.key) < minimumLod_; }), needed.end());
    }
    protected_.clear();
    for (const auto& c : needed)
        if (c.demand.priority < 255) {
            protected_.push_back(c.key);
            if (traceDecisions())
                Residency::trace("vistaProtected",c.key,{c.demand.effective,0,c.demand.priority});
        }
    if (pendingRevision_ || (editCoverage_ && (published || stats_.dirty || residency_.newInvalidation())))
        residency_.retainForHandoff(visible_,needed,minimumLod_);
    // A cut just beyond the world can briefly leave no draw demands.
    // Keep the normal 24-tick idle grace period for a reverse drag too.
    const bool retain = AdaptiveResidency::enabled() && (!needed.empty() || section_.axis >= 0 || section_.boxSign) &&
        !minimumLod_ && stats_.gpu.requiredVertices < (device_->integratedProfile() ? .65f : .80f)*capacity_;
    VoxelChunkKey tip;
    const auto focus = edits_ && edits_->terrain().previewFocus(tip)
        ? makePageKey(tip.x, tip.y, tip.z, 0) : kInvalidPageKey;
    vgtrace::mark("Residency plan",needed.size());
    const auto dirtyLimit = focus == kInvalidPageKey ? grants_.refresh : grants_.sculpt;
    residency_.plan(plan_, needed, grants_.camera, dirtyLimit,
                    AdaptiveResidency::retainSince(tick_,retain), focus, &visible_, device_->integratedProfile(), grants_.current, editCoverage_);
    if (traceDecisions()) {
        traceVistaPlan(plan_);
        tracePage("vistaPending", {}, unsigned(protected_.size()), pendingRevision_);
        for (const auto& [k,e] : residency_.pages()) if (e.dirty) {
            auto pending=e;
            pending.revision=source_.revision(page(k));
            Residency::trace("dirty", k, pending);
        }
        for (const auto& c : plan_.refreshes()) {
            auto pending=residency_.pages().at(c.key);
            pending.revision=source_.revision(page(c.key));
            Residency::trace("dirtyNeed", c.key, pending);
        }
        for (const auto& c : roots_) Residency::trace("root", c.key, {});
        for (auto id : packet.observations()) {
            const auto& w = packet.world;
            const auto k = feedbackKey(id,w.gridX,w.gridY,w.gridZ);
            if (k != kInvalidPageKey && locate(section_, k) != SectionPartition::Rejected)
                Residency::trace("feedback", k, {});
        }
        for (auto k : adaptive_.splits()) Residency::trace("split", k, {});
        for (const auto& c : needed) Residency::trace("need", c.key, {});
        for (const auto& c : plan_.additions()) Residency::trace("request", c.key, {});
    }
    packet.consumeObservations();
    vgtrace::mark("Publication gate");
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
    vgtrace::mark("Apply admissions");
    plan_.phase3(*this);
    stats_.planningMicros = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
    vgtrace::mark("LOD handoff");
    plan_.phase4(*this);
    if (previousChecks != stats_.refreshSlotChecks || previousDeferred != stats_.refreshDeferred)
        tracePage("refreshStats", {}, static_cast<uint32_t>(stats_.refreshSlotChecks - previousChecks),
                  stats_.refreshDeferred - previousDeferred);
    if (sectionTrace_.is_open()) {
        uint64_t fills=0, evictions=0, refreshes=0;
        for (unsigned l=0; l<SVO_MAX_LODS; ++l) {
            const auto& counters = residency_.counters(l);
            fills += counters.fills;
            evictions += counters.evictions;
            refreshes += counters.refreshes;
        }
        sectionTrace_ << tick_ << ',' << section_.axis << ',' << view.plane << ',' << section_.positive
                      << ',' << vistaMicros << ',' << stats_.vistaRoots << ',' << rejectedRoots_
                      << ',' << rejectedChildren_ << ',' << stats_.feedbackIds << ',' << clippedIds_
                      << ',' << invalidIds_ << ',' << stats_.requested << ',' << stats_.dependencies
                      << ',' << plan_.additions().size() << ',' << stats_.resident << ',' << visible_.size()
                      << ',' << stats_.fallback << ',' << stats_.uncovered << ',' << fills << ','
                      << evictions << ',' << refreshes << ',' << cullSectionBounds() << ',' << section_.boxSign;
        for (float v : view.box.bounds.lo) sectionTrace_ << ',' << v;
        for (float v : view.box.bounds.hi) sectionTrace_ << ',' << v;
        unsigned dirtyDraws=0,dirtyWanted=0,refreshLods=0,coverageGrants=0;
        for(auto k:visible_) dirtyDraws+=residency_.needsRefresh(k);
        for(const auto& leaf:wanted_) dirtyWanted+=residency_.needsRefresh(leaf.key);
        for(const auto& job:submitted_) if(job.refresh) refreshLods|=1u<<pageKeyLod(job.key);
        for(size_t i=0;i<plan_.refreshGranted();++i) coverageGrants+=plan_.refreshes()[i].fallback;
        sectionTrace_ << ',' << dirtyDraws << ',' << dirtyWanted << ',' << refreshLods << ','
                      << coverageGrants << '\n';
    }
    vgtrace::mark("Geometry return",tick_);
    return tick_;
}

void VirtualGeometryManager::applyOperations(const Ops& ops) {
    residency_.apply(ops, tick_);
    submitted_.clear();
    struct Job { Key key; unsigned slot, priority; uint64_t revision; bool ready, addition, focusFamily = false; };
    std::array<Job, GeometryBudget::Max> jobs{};
    size_t count = 0;
    for (const auto& op : ops)
        jobs.at(count++) = {op.addKey, op.slot, op.demand.priority, 0, false, true};
    for (size_t i=0; i<residency_.refreshes().size(); ++i) {
        const auto k=residency_.refreshes()[i];
        const auto& candidate = plan_.refreshes().at(i);
        jobs.at(count++) = {k, residency_.pages().at(k).slot, candidate.demand.priority,
                            0, false, false, candidate.focusFamily};
    }
    // Merge the two bounded service lanes before staging. The same order
    // controls upload bytes, density job indices and MC group indices.
    std::stable_sort(jobs.begin(), jobs.begin()+count, [](const auto& a, const auto& b) {
        return a.priority < b.priority;
    });
    for (size_t i=0; i<count; ++i) {
        auto& job=jobs[i];
        vgtrace::Scope stage(job.addition ? "Stage admission" : "Stage refresh",job.slot);
        job.ready = source_.stage(page(job.key, job.slot), job.revision);
    }
    // Recheck the whole submitted set. A brush can publish between two
    // individually valid stage() calls. Only changed dependencies defer.
    const bool raced = edits_ && edits_->contentGeneration() != generation_;
    bool familyMiss = false, retry = false;
    for (size_t i = 0; i < count; ++i) {
        auto& job = jobs[i];
        if (job.ready && raced && job.revision != source_.revision(page(job.key))) job.ready = false;
        if (job.focusFamily) {
            familyMiss |= !job.ready;
            retry |= residency_.pages().at(job.key).deferred != 0;
        }
    }
    // A cold owner can arrive one tick later. Retain the old complete
    // family for one attempt, never block or retry the group indefinitely
    // (all eight jobs together could exceed the upload byte limit).
    for (size_t i = 0; i < count; ++i) {
        auto& job = jobs[i];
        if (job.focusFamily && familyMiss && !retry) job.ready = false;
        residency_.stage(job.key, job.revision, job.ready, job.addition, &plan_);
        if (!job.ready) {
            if (traceDecisions())
                Residency::trace(job.addition ? "deferAdd" : "deferRefresh", job.key, {job.slot,0,job.revision});
            if (!job.addition) ++stats_.refreshDeferred;
            continue;
        }
        submitted_.push_back({job.key,job.slot,!job.addition});
        if (job.revision) ++stats_.transfers;
        if (!job.addition) {
            auto submitted = residency_.pages().at(job.key);
            ++stats_.refreshed;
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
    const auto ready = [&](Key k){
        return editCoverage_?residency_.readyForEditCover(k):residency_.readyForHandoff(k);
    };
    unsigned held=0;
    previous_.swap(visible_);
    const unsigned missing=AdaptiveResidency::selectCover(wanted_,ready,ready,visible_,held);
    residency_.preserveCover(previous_,visible_);
    adaptive_.retireInterests(wanted_,[&](Key k) {
        return visible_.count(k) && !residency_.needsRefresh(k);
    });
    for (auto k : visible_) residency_.markVisible(k, tick_);
    stats_.dirty = 0;
    for (auto& [k,e] : residency_.pages()) stats_.dirty += e.dirty;
    stats_.densityBytes = pool_.getSize();
    stats_.temperatures += visible_.size();
    stats_.requests += plan_.additions().size();
    stats_.frame = tick_;
    stats_.requested = static_cast<unsigned>(wanted_.size());
    stats_.resident = static_cast<unsigned>(residency_.pages().size());
    stats_.admitted = static_cast<unsigned>(plan_.batch().size());
    stats_.fallback = held;
    stats_.uncovered = missing;
    tracePage("coverage",{},stats_.requested,missing);
    if (traceDecisions()) {
        tracePage("decision", {}, densityCapacity(), tick_);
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
                 tick_,AdaptiveResidency::enabled(),stats_.resident,densityCapacity(),stats_.gpu.requiredVertices,
                 capacity_,t.ramBytes,t.queueDepth,source_.terrainStagedBytes(),Density::TerrainStageLimit,
                 minimumLod_,adaptive_.bias(),adaptive_.target(),stats_.splits,d.retained,d.limited,d.maxRejectedPixels);
        const auto& counts = stats_.visible;
        LOG_INFO("Frame {} | requested {} resident {} new {} fallback {} uncovered {} | L0..6 {} {} {} {} {} {} {}",
                 tick_,wanted_.size(),stats_.resident,plan_.batch().size(),held,missing,
                 counts[0],counts[1],counts[2],counts[3],counts[4],counts[5],counts[6]);
    }
    if (missing && plan_.batch().empty() && !stats_.dirty) throw std::runtime_error("Unfunded vista coverage");
}

// Keep the full post-fallback draw cover available, including owners with
// zero triangles. Pack only possible intersections. A small six-sided box
// generally fits into the same allocation as a single infinite section.
void VirtualGeometryManager::captureSections(Frame& f, ID3D12GraphicsCommandList* cmd) {
    packet.sections.clear();
    if ((section_.axis<0 && !section_.boxSign) || (batch_.empty() && survivors_.empty())) return;
    const auto& view = core::fields::overlay();
    const auto& bounds = view.box.bounds;
    const auto& world = packet.world;
    const float origin[]{world.worldMin.x,world.worldMin.y,world.worldMin.z};
    const auto capacity = densityCapacity();
    const auto span = world.getVoxelSizeX();
    if (!f.sectionJobs.isValid() &&
        !f.sectionJobs.create(device_->getAllocator(), 7ull*capacity*sizeof(Page),
                              D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,D3D12_RESOURCE_FLAG_NONE))
        throw std::runtime_error("Cannot allocate section candidates");
    auto* jobs = static_cast<Page*>(f.sectionJobs.map());
    if (!jobs) throw std::runtime_error("Cannot map section candidates");

    unsigned total=0;
    for (unsigned face=0; face<=6; ++face) {
        if (face ? !section_.boxSign : section_.axis<0) continue;
        const int axis = face ? int((face-1)/2) : section_.axis;
        const bool upper = face && !(face&1);
        const bool negative = face ? upper!=view.box.inverted : !section_.positive;
        const float coord = face ? (upper ? bounds.hi[axis] : bounds.lo[axis]) : view.plane;
        const float offset = (coord-origin[axis])/span;
        unsigned first=total, index=0;
        for (auto* pages : {&batch_,&survivors_}) for (auto page : *pages) {
            // Remember the original page index for the GPU's final draw mask.
            page.visible = index++;
            const int pos[]{page.x,page.y,page.z};
            const float stride = float(1u<<page.lod);
            const float slice = offset/stride - pos[axis]*32;
            if (negative ? (slice<=0 || slice>32) : (slice<0 || slice>=32)) continue;
            if (section_.classify(page.x,page.y,page.z,page.lod)!=SectionPartition::Crossing) continue;
            jobs[total++] = page;
        }

        // Each candidate belongs to exactly one block. The independent
        // dispatches write disjoint byte ranges, including the MC table.
        while (first<total) {
            auto& block = f.sections[first/capacity];
            const unsigned base = first%capacity;
            const unsigned count = std::min(total-first,capacity-base);
            auto& snapshot = block.density;
            if (!snapshot.isValid()) {
                allocate(*device_,snapshot,Mesh::SectionTableBytes+Mesh::SectionBytes*capacity,"Section density");
                auto* registry = device_->getRegistry();
                block.srv = registry->allocate();
                D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
                srv.Format = DXGI_FORMAT_R32_TYPELESS;
                srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                srv.Buffer.NumElements = unsigned(snapshot.getSize()/4);
                srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
                device_->getNativeDevice()->CreateShaderResourceView(snapshot.getNative(), &srv,
                    registry->getCpuHandle(block.srv));
            }
            if (!base) {
                snapshot.setState(D3D12_RESOURCE_STATE_COMMON);
                list_.transitionBarrier(&snapshot,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            mesh_.captureSection(cmd,f.sectionJobs.getGpuAddress()+sizeof(Page)*first,
                                 base,count,axis,negative,offset,snapshot.getNative());
            packet.sections.push_back({block.srv.index,base,count,face});
            first+=count;
        }
    }
    f.sectionJobs.unmap();
    // Never expose pool_ to graphics. Reuse these blocks only behind the
    // compute queue's existing wait on the graphics submission fence.
    for (unsigned i=0; i*capacity<total; ++i)
        list_.transitionBarrier(&f.sections[i].density,D3D12_RESOURCE_STATE_COMMON);
    if (trace_) f.trace.times.mark(cmd,"capture_section");
}

void VirtualGeometryManager::meshOperations(const Ops&) {
    auto& f = frames_[front_];
    batch_.clear();
    survivors_.clear();
    std::array<bool, Slots> added{};
    for (const auto& job : submitted_) {
        const auto& entry=residency_.pages().at(job.key);
        if (job.refresh) ++stats_.refreshSlotChecks;
        if (entry.slot != job.slot || added[entry.slot]) {
            ++stats_.refreshSlotChanges;
            Residency::trace("slotChange",job.key,entry);
            throw std::logic_error("DX12 submission lost exclusive density slot ownership");
        }
        added[entry.slot] = true;
        batch_.push_back(page(job.key, entry.slot, visible_.count(job.key) != 0));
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
            if (it == residency_.pages().end() || !it->second.ready ||
                residency_.regressesFrom(a,k)) continue;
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

    vgtrace::mark("Record compute",front_);
    vgtrace::CommandScope recorded;
    list_.reset(front_);
    auto* cmd = list_.getGraphicsCommandList();
    // Buffers decay to COMMON between submissions. The previous vertex
    // buffer is promoted for concurrent SRV and IA reads on the two queues.
    f.commands.setState(D3D12_RESOURCE_STATE_COMMON);
    list_.transitionBarrier(&f.commands,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    auto& vertices = vertices_[front_];
    list_.transitionBarrier(&vertices,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (trace_) trace_->begin(f.trace, front_, queue_.getNativeQueue(), cmd, reuse);
    if (elapsed_) cmd->EndQuery(elapsed_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * front_);
    source_.record(cmd, batch_, front_, pool_.getNative());
    if (trace_) f.trace.times.mark(cmd, "density");
    mesh_.record(cmd,batch_,survivors_,front_,pool_.getNative(),vertices.getNative(),
                 f.commands.getNative(),vertices_[1-front_].getNative(),reuse,trace_ ? &f.trace.times : nullptr);
    captureSections(f,cmd);
    if (elapsed_) {
        cmd->EndQuery(elapsed_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * front_ + 1);
        cmd->ResolveQueryData(elapsed_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * front_, 2, f.elapsed.getNative(), 0);
    }
    f.incoming = batch_.size();
    list_.transitionBarrier(&vertices,D3D12_RESOURCE_STATE_COMMON);
    if (trace_) {
        trace_->resolve(f.trace, cmd, mesh_.currentSlices());
        f.waiting.clear();
        for (const auto& [key, e] : residency_.pages())
            if (!e.ready) f.waiting.push_back({key,e.slot,e.revision,false});
    }
    if (trace_ || traceDecisions()) {
        f.bindings.clear();
        for (const auto& job : submitted_) {
            const auto& e=residency_.pages().at(job.key);
            f.bindings.push_back({job.key,job.slot,e.revision,job.refresh});
        }
        for (const auto& p : survivors_) {
            const auto k=makePageKey(p.x,p.y,p.z,p.lod);
            f.bindings.push_back({k,p.slot,residency_.pages().at(k).revision,false});
        }
        // Capture the post-compaction indirect arguments, including any
        // pressure substitutions. Consume only on normal ring retirement.
        if (!f.bindings.empty()) {
            list_.transitionBarrier(&f.commands,D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmd->CopyBufferRegion(f.indirectProof.getNative(),0,f.commands.getNative(),0,
                                  f.bindings.size()*sizeof(D3D12_DRAW_ARGUMENTS));
        }
    }
    list_.transitionBarrier(&f.commands,D3D12_RESOURCE_STATE_COMMON);
    DX_CHECK(cmd->Close());
    recorded.finish();

    auto* compute = queue_.getNativeQueue();
    if (tick_ > Frames) DX_CHECK(compute->Wait(device_->getSimFence(), tick_-Frames));
    vgtrace::mark("Compute submit",tick_ > Frames ? tick_-Frames : 0);
    queue_.executeCommandList(&list_);
    DX_CHECK(compute->Signal(ready_.Get(), tick_));
    f.fence = tick_;
    DX_CHECK(device_->getMainQueue()->getNativeQueue()->Wait(ready_.Get(), tick_));
    vgtrace::mark("Compute ready queued",tick_);
    if (vgtrace::stream()) {
        // Pair these live resource sizes with submission, never with delayed retirement.
        uint64_t retired = 0;
        for (const auto& pair : retired_)
            for (unsigned i=0; i<Frames; ++i) retired += pair.vertices[i].getSize();
        vgtrace::mark("Retired vertex bytes",retired);
        vgtrace::mark("Mesh pair bytes",Frames*vertices_[0].getSize());
        vgtrace::mark("Density bytes",pool_.getSize());
        vgtrace::mark("Density upload bytes",source_.uploadBytes());
        vgtrace::mark("Frame grants",grants_.current);
        D3D12MA::Budget local{};
        device_->getAllocator()->GetBudget(&local,nullptr);
        vgtrace::mark("Local usage bytes",local.UsageBytes);
        vgtrace::mark("Local budget bytes",local.BudgetBytes);
    }

    if (wave41Tracing()) {
        if (traceDecisions()) {
            tracePage("dispatchTick",{},unsigned(submitted_.size()),tick_);
            for (const auto& job : submitted_)
                Residency::trace(job.refresh ? "dispatchRefresh" : "dispatchAdd",job.key,residency_.pages().at(job.key));
        }
        for (const auto& job : submitted_) if (job.refresh)
            Residency::trace("publish", job.key, residency_.pages().at(job.key));
        for (auto k : visible_) Residency::trace("draw", k, residency_.pages().at(k));
    }
    // Keep the published snapshot protected through the normal GPU
    // retirement point. A newer preview cannot be retired by this frame.
    f.acknowledge = 0;
    if (pendingRevision_ && edits_ && !stats_.uncovered &&
        edits_->contentGeneration()==generation_ &&
        std::all_of(protected_.begin(),protected_.end(),[&](Key k) {
            return residency_.drawable(k) && !residency_.needsRefresh(k);
        })) f.acknowledge=pendingRevision_;
    packet.stableCover = reuse && !stats_.gpu.overflowPages && !stats_.gpu.deferredPages;
    packet.commands = &f.commands;
    packet.view = {vertices.getGpuAddress(), capacity_ * vertexBytes_, vertexBytes_};
    packet.ranges.clear();
    packet.gridCenters.clear();
    static const bool clip = [] {
        const char* setting = std::getenv("ISOLITH_PAGE_CLIP");
        return !setting || *setting != '0';
    }();
    static const bool traceMasks = vgtrace::stream() && core::graphicsOption("ISOLITH_PIPELINE_STATS",0,0,1);
    packet.clipCamera = clip && device_->integratedProfile();
    packet.traceMasks = traceMasks;
    packet.traceTick = tick_;
    packet.traceResident = stats_.resident;
    packet.traceSelected = static_cast<unsigned>(visible_.size());
    static const bool filter = core::renderingOption("ISOLITH_CULL", device_->integratedProfile(), 7) != 0;
    const bool collect = packet.clipCamera || traceMasks || filter;
    // Trace the actual source partition. A root can already be LOD0, so a
    // fixed LOD threshold would incorrectly label many Vista draws as detail.
    static const bool traceOwners=core::graphicsOption("ISOLITH_GEO_OWNERS",0,0,1)!=0;
    std::unordered_set<Key> vista,native;
    if(traceOwners) for(const auto& root:roots_) {
        native.insert(root.key);
        for(Key k=root.key;vista.insert(k).second && pageKeyLod(k)+1<SVO_MAX_LODS;)
            k=parentKeyOf(k);
    }
    unsigned i = 0;
    for (auto* pages : {&batch_, &survivors_}) {
        for (auto& p : *pages) {
            unsigned owner=0;
            if(traceOwners) {
                const auto k=makePageKey(p.x,p.y,p.z,p.lod);
                owner=native.count(k)?1u:vista.count(k)?9u:2u;
            }
            if (packet.ranges.empty() || packet.ranges.back().lod != p.lod ||
                packet.ranges.back().traceOwner != owner)
                packet.ranges.push_back({p.lod,i,0,owner});
            ++packet.ranges.back().count;
            if (collect) packet.gridCenters.emplace_back(
                p.x*32.f+16.f,p.y*32.f+16.f,p.z*32.f+16.f);
            ++i;
        }
    }
}

void VirtualGeometryManager::inspect(unsigned index, uint64_t frame) {
    auto s = mesh_.stats(index);
    auto& f = frames_[index];
    if (elapsed_) {
        const auto* t = static_cast<const uint64_t*>(f.elapsed.mapForRead(16));
        if (!t) throw std::runtime_error("Grant feedback map failed");
        if (t[1] >= t[0])
            grants_.observe((t[1]-t[0])*1.e6/frequency_, unsigned(f.incoming),
                            s.minimumLod || s.requiredVertices > f.capacity);
        f.elapsed.unmapAfterRead();
    }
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
    // Emit the completed frame, including the last two shutdown readbacks,
    // without enabling the much larger per-page indirect argument trace.
    tracePage("meshUsage", {s.minimumLod, int(s.emittedVertices), int(s.requiredVertices),
                           int(s.uncoveredPages)}, f.capacity, frame);
    if (trace_) trace_->retire(frames_[index], frame, index, s, mesh_.scratchBytes());
    if (traceDecisions() && !f.bindings.empty()) {
        tracePage("gpuTick",{},unsigned(f.bindings.size()),frame);
        auto* readback=frames_[index].indirectProof.getNative();
        D3D12_RANGE reads{0,f.bindings.size()*sizeof(D3D12_DRAW_ARGUMENTS)}, noWrites{};
        void* mapped=nullptr;
        DX_CHECK(readback->Map(0,&reads,&mapped));
        const auto* args=static_cast<const D3D12_DRAW_ARGUMENTS*>(mapped);
        for (size_t i=0; i<f.bindings.size(); ++i) {
            const auto& b=f.bindings[i];
            const Residency::Entry entry{b.slot,0,b.revision};
            if (i<f.incoming) {
                Residency::trace(b.refresh ? "completeRefresh" : "completeAdd",b.key,entry);
                if (pageKeyLod(b.key)>=s.minimumLod)
                    Residency::trace(b.refresh ? "installRefresh" : "installAdd",b.key,entry);
            }
            if (args[i].VertexCountPerInstance && args[i].InstanceCount)
                Residency::trace("gpuDraw",b.key,entry);
        }
        readback->Unmap(0,&noWrites);
        frames_[index].bindings.clear();
    }
    if (frame < firstFrame_) return;
    if (edits_ && f.acknowledge && !s.uncoveredPages && !s.minimumLod) {
        edits_->terrain().acknowledgeVista(f.acknowledge);
        frames_[index].acknowledge=0;
    }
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
    if (device_) {
        device_->flush();
        for (auto& f : frames_)
            for (auto& block : f.sections)
                if (block.srv.isValid()) device_->getRegistry()->free(block.srv);
    }
}
}
