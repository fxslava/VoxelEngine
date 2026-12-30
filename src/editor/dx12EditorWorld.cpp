#include "editor/dx12EditorWorld.h"
#include "compute/svo/meshEdit.h"
#include "material/contract.h"
#include "editor/commands/editorUndo.h"
#include "core/logger.h"
#include "rhi/dxHelper.h"
#include "scene/sceneSerializer.h"

#include <algorithm>
#include <psapi.h>
#include <stdexcept>

namespace editor {
    bool Dx12EditorWorld::initialize(rhi::graphicsDevice& device, const entt::registry& scene) {
        sampling = dxcompute::makeSamplerQueue();
        try {
            // Create this world's queue outside interactive graphics submission.
            // Each captured revision still has its own allocator and scratch.
            dxcompute::submissionQueue(*sampling,device.getNativeDevice());
            Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
            DX_CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
            DX_CHECK(factory->EnumAdapterByLuid(device.getNativeDevice()->GetAdapterLuid(),
                                                IID_PPV_ARGS(&adapter)));
            DXGI_ADAPTER_DESC1 desc{};
            DX_CHECK(adapter->GetDesc1(&desc));
            LOG_INFO("[Editor] DX12 Compute | {} | procedural CSG", core::wstringToString(desc.Description));
            geometry = std::make_unique<dxcompute::VirtualGeometryManager>();
            geometry->initialize(device, scene);
            native = device.getNativeDevice();
            bindEdits(scene);
            return true;
        } catch (const std::exception& e) {
            LOG_ERROR("[Editor] DX12 initialization failed: {}", e.what());
            return false;
        }
    }

    bool Dx12EditorWorld::sculpt(DirectX::XMFLOAT3 center, float radius, float strength,
                                 const entt::registry& scene, int operation) {
        if (!authoring || editsOf(scene) != edits ||
            !bindEditGrid(edits,core::SceneSerializer::voxelSettingsOf(scene))) return false;
        if (authoring->idle()) authoring->refresh(scene);
        dxcompute::DensityDab dab{center,radius,strength};
        dab.flatten = operation == 3;
        dab.smooth = operation == 2;
        return authoring->enqueue(dab);
    }

    void Dx12EditorWorld::bindEdits(const entt::registry& scene) {
        auto current = editsOf(scene);
        if (current == edits) return;
        if (voxelizeRunning()) cancelVoxelize();
        if (authoring) authoring->cancel();
        authoring.reset();
        edits = std::move(current);
        geometry->setProvider(edits.get());
        if (edits) {
            authoring = std::make_unique<dxcompute::Authoring>();
            authoring->initialize(native, *edits, scene);
        }
    }

    bool Dx12EditorWorld::estimateVoxelize(const entt::registry& scene, uint64_t source,
                                            uint64_t& pages, uint64_t& bytes) {
        dxcompute::BakeInput estimate;
        if (voxelizeRunning() || dxcompute::Density::sources(scene).size() >= 16 ||
            !estimate.capture(scene,source)) return false;
        pages = estimate.footprint.totalPages();
        bytes = pages * compute::svo::SVO_PAGE_BYTES;
        return true;
    }

    bool Dx12EditorWorld::beginVoxelize(entt::registry& scene, uint64_t source, uint64_t target,
                                         Completion done) {
        if (!native || voxelizeRunning() || !target || !input.capture(scene,source)) return false;
        input.target = target;
        input.storage = storage.enableCompression ? compute::svo::VoxelStorageMode::Compressed
                                                  : compute::svo::VoxelStorageMode::Raw;
        completed = std::move(done);
        cancel.store(false);
        progress.begin("Generating density");
        LOG_INFO("[DX12] Starting private {} voxelization of {} pages",
                 storage.enableCompression ? "compressed" : "RAW", input.footprint.totalPages());
        baking = std::async(std::launch::async, dxcompute::bakeLayer, native, input,
                            std::cref(cancel), std::ref(progress));
        return true;
    }

    void Dx12EditorWorld::pollBake(entt::registry& scene) {
        if (!baking.valid() || baking.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return;
        try {
            auto asset = baking.get();
            if (!asset || cancel.load() || !input.matches(scene)) {
                progress.finish(false,"Cancelled or changed source");
                LOG_WARN("[DX12] Cancelled or superseded voxelization discarded");
                return;
            }
            auto layers = dxcompute::Density::sources(scene);
            layers.push_back(std::move(asset));
            scene.ctx().insert_or_assign(std::move(layers));
            completed({input.source,input.target});
            progress.finish(true,"Published");
            LOG_INFO("[DX12] Published layer {:016x} from {:016x}, {} pages",
                     input.target,input.source,input.footprint.totalPages());
        } catch (const std::exception& e) {
            progress.finish(false,e.what());
            LOG_ERROR("[DX12] Voxelization failed: {}",e.what());
        }
    }

    void Dx12EditorWorld::destroy() {
        cancelVoxelize();
        if (baking.valid()) {
            try { baking.get(); }
            catch (const std::exception& e) { LOG_ERROR("Bake shutdown: {}", e.what()); }
        }
        try {
            if (authoring && !authoring->flush()) LOG_ERROR("Failed to finish pending voxel edits");
        } catch (const std::exception& e) {
            LOG_ERROR("Authoring shutdown: {}", e.what());
        }
        authoring.reset();
        geometry.reset();
        sampling.reset();
        edits.reset();
    }

    void Dx12EditorWorld::attach(core::EngineContext& ctx, const entt::registry& scene) {
        ctx.queryVoxelStorage = [this]{ return storage; };
        ctx.cmdApplyVoxelStorage = [this](const auto& next){ storage = next; };
        ctx.voxelRenderer = &geometry->packet;
        ctx.cmdSetPageIdFeedback = [this](bool on){ setFeedbackEnabled(on); };
        ctx.queryPageFeedbackMetrics = [this] {
            core::PageFeedbackMetrics m;
            const auto& s = geometry->stats();
            m.available = true;
            m.feedbackDrivesCache = geometry->packet.wantsPageVisibility();
            m.chunksFromFeedback = s.feedbackIds;
            m.chunksFromVista = m.renderRoots = s.vistaRoots;
            m.totalRequests = s.requested;
            m.renderHoles = s.uncovered;
            m.renderHeldCoarse = s.fallback;
            m.liveCascades = compute::svo::SVO_MAX_LODS;
            std::copy(s.demands.begin(), s.demands.end(), m.requestsByLod);
            for (auto count : s.visible) m.renderEmitted += count;
            return m;
        };
        ctx.queryVoxelSettings = [&scene] { return core::SceneSerializer::voxelSettingsOf(scene); };
        ctx.queryDensityArenaMetrics = [this] { return geometry->densityMetrics(); };
        ctx.queryDensityArenaSlots = [this](auto& slots) { geometry->densitySlots(slots); };
        ctx.queryVoxelDrawLodMask = [this] { return geometry->packet.drawLodMask(); };
        ctx.cmdSetVoxelDrawLodMask = [this](unsigned mask) { geometry->packet.setDrawLodMask(mask); };
        ctx.queryVoxelMeshDebugMode = [this] { return geometry->packet.meshDebugMode(); };
        ctx.cmdSetVoxelMeshDebugMode = [this](unsigned mode) { geometry->packet.setMeshDebugMode(mode); };
        ctx.queryStreamingStats = [this] {
            const auto& s = geometry->stats();
            core::VoxelStreamingStatus result;
            result.residentChunks = result.pagesInUse = s.resident;
            result.maxPages = geometry->densityCapacity();
            result.desiredChunks = s.requested;
            result.pendingLoads = s.uncovered + s.fallback;
            return result;
        };
        ctx.queryGeometryCacheMetrics = [this] {
            const auto& s = geometry->stats();
            core::GeometryCacheMetrics m;
            m.available = s.gpuFrame != 0;
            const auto& view = geometry->packet.view;
            m.vertexBytes = view.SizeInBytes;
            m.poolVertices = view.StrideInBytes ? view.SizeInBytes / view.StrideInBytes : 0;
            m.liveVertices = m.reservedVertices = s.gpu.emittedVertices;
            m.liveBlocks = s.gpu.activePages - s.gpu.deferredPages;
            m.cachedChunks = s.resident;
            m.compactions = s.frame;
            m.requestedChunks = s.requested;
            m.matchedBatch = s.admitted;
            m.chunksBaked = admitted;
            m.drawingCachedMesh = true;
            std::copy(s.visible.begin(), s.visible.end(), m.meshCommands);
            return m;
        };
    }

    uint64_t Dx12EditorWorld::tick(entt::registry& scene, DirectX::XMFLOAT3 eye,
                                   const std::string& scenePath) {
        if (!geometry->stats().frame) lastFrame = std::chrono::steady_clock::now();
        bindEdits(scene);
        pollBake(scene);
        if (authoring && !authoring->idle()) authoring->update();
        // CSG edits leave the TerrainStore journal untouched. Forward the
        // accepted old/new footprint, including global intersection changes.
        auto regions = geometry->refresh(scene);
        if (!regions.empty()) {
            auto* edit = scene.ctx().find<compute::svo::MeshEdit>();
            if (!edit) edit = &scene.ctx().emplace<compute::svo::MeshEdit>();
            edit->regions = std::move(regions);
            ++edit->serial;
            auto& material = wave6::settings;
            ++material.geometry;
            if (material.enabled) {
                // The CPU and GPU planners share this list. Reserve at least
                // half the 64-region upload for simultaneous field edits.
                for (const auto& box : edit->regions) {
                    wave6::EditRegion area{box.min.x,box.min.y,box.min.z,
                                           box.max.x,box.max.y,box.max.z,0,0};
                    auto& queued = material.dirty;
                    if (std::any_of(queued.begin(),queued.end(),[&](const auto& prior) {
                        for (int k=0;k<3;++k)
                            if (prior[k]>area[k] || prior[k+3]<area[k+3]) return false;
                        return true;
                    })) continue;
                    if (queued.size()<32) queued.push_back(area);
                    else for (int k=0;k<3;++k) {
                        queued.back()[k]=std::min(queued.back()[k],area[k]);
                        queued.back()[k+3]=std::max(queued.back()[k+3],area[k+3]);
                    }
                }
            }
        }
        const auto signal = geometry->tick(eye, scenePath);
        const auto& metrics = geometry->stats();
        if (metrics.frame == 1 || metrics.frame % 30 == 0) {
            LOG_INFO("[Demand] Vista {} PageID {} splits {} dependencies {} requests {} temperatures {}",
                     metrics.vistaRoots, metrics.feedbackIds, metrics.splits, metrics.dependencies,
                     metrics.requests, metrics.temperatures);
            LOG_INFO("[DX12] Mesh budget '{}' requested {} MiB effective {} MiB capacity {} vertices",
                     scenePath, metrics.requestedBudgetMB, metrics.effectiveBudgetMB, metrics.capacity);
            if (edits && edits->terrain().generation()) {
                const auto t = edits->terrain().stats();
                LOG_INFO("[Terrain] generation {} logical {} RAM {} B peak {} B metadata {} B disk {} B "
                         "reads {} writes {} evictions {} queue {} peak {} errors {}",
                         edits->terrain().generation(), t.pages, t.ramBytes, t.peakBytes, t.metadataBytes,
                         t.diskBytes, t.reads, t.writes, t.evictions, t.queueDepth, t.peakQueue, t.errors);
            }
        }
        admitted += metrics.admitted;
        return signal;
    }

    void Dx12EditorWorld::endFrame() {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - lastFrame).count();
        lastFrame = now;
        peakMs = std::max(ms, peakMs);
        wallMs += ms;
        const auto& s = geometry->stats();
        if (s.admitted || s.uncovered)
            LOG_INFO("[Vista] {} | requested {} resident {} new {} fallback {} uncovered {}",
                     s.frame, s.requested, s.resident, s.admitted, s.fallback, s.uncovered);
        if (s.frame != 1 && s.frame % 30 != 0) return;

        PROCESS_MEMORY_COUNTERS_EX memory{};
        GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),
                             sizeof(memory));
        DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonlocal{};
        adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
        adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal);
        if (authoring) {
            const auto gpu = authoring->stats();
            const auto ram = edits->stats();
            LOG_INFO("[Authoring] GPU {} B + staging {} B, {} resident {} dirty {} evictions {} queued {} B transferred, "
                     "RAM {} B {} resident {} dirty {} evictions {} queued, disk {} B in {} us, "
                     "render {} B {} dirty {} refreshes {} transfers {} us planning",
                     gpu.gpuBytes, gpu.stagingBytes, gpu.resident, gpu.dirty, gpu.evictions, gpu.queued, gpu.transfers,
                     ram.allocatedBytes, ram.residentChunks, ram.dirtyChunks, ram.evictions, ram.queueDepth,
                     ram.writtenBytes, ram.writeMicros, s.densityBytes, s.dirty, s.refreshed, s.transfers, s.planningMicros);
        }
        const auto metrics = geometry->densityMetrics();
        LOG_INFO("[DX12] {} | mean {:.2f} ms peak {:.2f} ms | working set {} MiB private {} MiB "
                 "DXGI local {} MiB nonlocal {} MiB | fills {} evictions {} broken chains {} "
                 "| local budget {} MiB nonlocal budget {} MiB",
                 s.frame, wallMs / s.frame, peakMs, memory.WorkingSetSize >> 20, memory.PrivateUsage >> 20,
                 local.CurrentUsage >> 20, nonlocal.CurrentUsage >> 20, metrics.acquires,
                 metrics.evictions, metrics.brokenMipChains, local.Budget >> 20, nonlocal.Budget >> 20);
    }

    void Dx12EditorWorld::finish() {
        if (authoring && !authoring->flush()) throw std::runtime_error("Could not flush voxel edits");
        geometry->finish();
        const auto& s = geometry->stats();
        if (s.frame)
            LOG_INFO("[DX12] {} frames | mean {:.2f} ms peak {:.2f} ms | {} pages generated",
                     s.frame, wallMs / s.frame, peakMs, admitted);
    }

    void exerciseFoundryEdits(EditorScene& scene, EditorUndo& undo, uint64_t frame) {
        if (frame == 45) {
            const auto entity = scene.findByUUID(0x101);
            if (entity == entt::null || !scene.registry().all_of<core::VoxelSphereComponent>(entity))
                throw std::runtime_error("--exercise-edits requires the Foundry scene");
            scene.select(entity);
            auto& transform = scene.registry().get<core::transform>(entity);
            const auto before = transform;
            transform.position.y += 30.f;
            undo.recordChange(entity, before, transform, "Raise Crucible");
            scene.markDirty();
            LOG_INFO("[Editor] Moved Crucible +30 m at frame 46");
        } else if (frame == 85) {
            if (!undo.undo()) throw std::runtime_error("Foundry edit undo failed");
            scene.clearSelection();
            LOG_INFO("[Editor] Undid Crucible edit at frame 86");
        }
    }
}
