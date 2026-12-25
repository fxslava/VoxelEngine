#include "editor/editorVoxelWorld.h"

#include "editor/voxelLayerReconcile.h"

#include "assets/assetManager.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/coarsePager.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/svoLayerTopology.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/terrainCanvas.h"
#include "compute/svo/terrainFootprint.h"
#include "compute/svo/voxelRenderManager.h"
#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/streamingManager.h"
#include "editor/panels/toroidalCachePanel.h"
#include "compute/streaming/voxelPacket.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/voxelStreamer.h"
#include "compute/svo/voxelizer.h"
#include "scene/camera.h"
#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/engineContext.h"
#include "core/logger.h"
#include "core/profiler.h"
#include "scene/sceneSerializer.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "core/pageIdFeedback.h"
#include "core/renderContracts.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <unordered_set>
#include <vector>

using namespace DirectX;

namespace {
    bool settingsAreSane(const core::GlobalVoxelSettings& s) {
        const bool gridOk = s.gridX >= core::kVoxelGridMin && s.gridX <= core::kVoxelGridMax
                         && s.gridY >= core::kVoxelGridMin && s.gridY <= core::kVoxelGridMax
                         && s.gridZ >= core::kVoxelGridMin && s.gridZ <= core::kVoxelGridMax;

        const bool spanOk = (s.worldMax.x - s.worldMin.x) >= core::kVoxelWorldSpanMin
                         && (s.worldMax.y - s.worldMin.y) >= core::kVoxelWorldSpanMin
                         && (s.worldMax.z - s.worldMin.z) >= core::kVoxelWorldSpanMin;

        return gridOk && spanOk;
    }

    bool sameGrid(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.gridX == b.gridX && a.gridY == b.gridY && a.gridZ == b.gridZ
            && a.worldMin.x == b.worldMin.x && a.worldMin.y == b.worldMin.y && a.worldMin.z == b.worldMin.z
            && a.worldMax.x == b.worldMax.x && a.worldMax.y == b.worldMax.y && a.worldMax.z == b.worldMax.z;
    }

    bool sameStreaming(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.streamingRadius      == b.streamingRadius
            && a.streamingEvictMargin == b.streamingEvictMargin
            && a.streamingEnabled     == b.streamingEnabled;
    }

    bool sameTerrain(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.heightmapUri        == b.heightmapUri
            && a.heightmapWidth      == b.heightmapWidth
            && a.heightmapHeight     == b.heightmapHeight
            && a.terrainHeightMetres == b.terrainHeightMetres;
    }

    bool sameFloat3(const XMFLOAT3& a, const XMFLOAT3& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    bool sameRock(const core::VoxelRockComponent& a, const core::VoxelRockComponent& b) {
        return a.radius         == b.radius
            && a.ridgeAmplitude == b.ridgeAmplitude
            && a.noiseFrequency == b.noiseFrequency
            && a.warpStrength   == b.warpStrength
            && a.octaves        == b.octaves
            && a.seed           == b.seed
            && a.blendRadius    == b.blendRadius
            && a.blendMode      == b.blendMode
            && a.layerOrder     == b.layerOrder;
    }

    bool sameSphere(const core::VoxelSphereComponent& a, const core::VoxelSphereComponent& b) {
        return a.radius      == b.radius
            && a.blendRadius == b.blendRadius
            && a.blendMode   == b.blendMode
            && a.layerOrder  == b.layerOrder
            && sameFloat3(a.centreOffset, b.centreOffset);
    }

    bool sameCave(const core::VoxelCaveComponent& a, const core::VoxelCaveComponent& b) {
        return a.radius      == b.radius
            && a.blendRadius == b.blendRadius
            && a.blendMode   == b.blendMode
            && a.layerOrder  == b.layerOrder
            && sameFloat3(a.centreOffset, b.centreOffset);
    }

    bool sameHeightmapLayer(const core::VoxelHeightmapComponent& a,
                            const core::VoxelHeightmapComponent& b) {
        return a.heightmapUri    == b.heightmapUri
            && a.heightmapWidth  == b.heightmapWidth
            && a.heightmapHeight == b.heightmapHeight
            && a.amplitude       == b.amplitude
            && a.baseHeight      == b.baseHeight
            && a.blendRadius     == b.blendRadius
            && a.layerOrder      == b.layerOrder
            && a.blendOp         == b.blendOp
            && a.materialId      == b.materialId
            && sameFloat3(a.footprintMin, b.footprintMin)
            && sameFloat3(a.footprintMax, b.footprintMax);
    }
}

namespace editor {
    compute::svo::SvoWorldConfig EditorVoxelWorld::makeWorldConfig() const {
        compute::svo::SvoWorldConfig config;
        config.gridX    = settings.gridX;
        config.gridY    = settings.gridY;
        config.gridZ    = settings.gridZ;
        config.worldMin = settings.worldMin;
        config.worldMax = settings.worldMax;
        return config;
    }

    bool EditorVoxelWorld::initializeCompute(core::EngineContext* context, core::AssetManager* assetManager) {
        ctx    = context;
        assets = assetManager;

        if (engineConfig.load(core::EngineConfig::defaultPath())) {
            LOG_INFO("[Editor] Engine config loaded: cache {} MB mesh / {} MB cubes, smooth pool {} MB.",
                     engineConfig.voxelMemory.meshPoolMB, engineConfig.voxelMemory.cubesPoolMB,
                     engineConfig.voxelMemory.smoothPoolMB);
        } else {
            LOG_INFO("[Editor] No engine config at '{}'; using defaults (cache {} MB mesh / {} MB cubes, "
                     "smooth pool {} MB). One is written the first time the budget is applied.",
                     core::EngineConfig::defaultPath(),
                     engineConfig.voxelMemory.meshPoolMB, engineConfig.voxelMemory.cubesPoolMB,
                     engineConfig.voxelMemory.smoothPoolMB);
        }

        if (!cuda.initialize()) {
            LOG_WARN("[Editor] CUDA is unavailable - the editor runs without the voxel world. "
                     "Meshes, materials and physics are unaffected.");
            return false;
        }

        if (!simEngine.initialize(&cuda)) {
            LOG_ERROR("[Editor] SimulationEngine failed to start; voxel editing is disabled.");
            cuda.destroy();
            return false;
        }

        const uint32_t arenaSlots = engineConfig.voxelMemory.densityPagingEnabled
                                  ? engineConfig.voxelMemory.densityArenaSlots
                                  : 0u;

        const uint32_t cascades = engineConfig.voxelMemory.densityPagingEnabled
                                ? engineConfig.voxelMemory.coarseCascades : 0u;

        if (!simEngine.initializeSvo(makeWorldConfig(),  32768,
                                      256 * 256 * 128, arenaSlots,
                                     cascades)) {
            LOG_ERROR("[Editor] SVO storage failed to initialise; voxel editing is disabled.");
            simEngine.destroy();
            cuda.destroy();
            return false;
        }

        available = true;

        // THE STREAMER. It has to come up AFTER the SVO because it hands its window to
        // pagers that do not exist until then. Not fatal, but not a degradation either:
        // without it the coarse cascades have no source at all.
        if (!simEngine.bringUpStreaming(engineConfig.voxelStreaming)) {
            LOG_WARN("[Editor] The toroidal streamer did not come up. Baked layers cannot "
                     "be read this session; only live CSG and edits will draw.");
        }

        if (ctx) {
            ctx->cuda       = &cuda;
            ctx->sim        = &simEngine;
            ctx->svoManager = simEngine.getSvoManager();
            ctx->voxelizer  = simEngine.getVoxelizer();

            ctx->cmdApplyRock = [this](uint64_t key, const core::VoxelRockComponent& rock,
                                       const core::transform& xf) {
                simEngine.applyRockModifier(key, rock, xf);
            };
            ctx->cmdRemoveRock = [this](uint64_t key) {
                simEngine.removeRockModifier(key);
            };
            ctx->cmdClearAllRocks = [this]() {
                simEngine.clearAllRockModifiers();
            };
            ctx->queryWaterfallMetrics = [this]() { return waterfallMetrics(); };

            ctx->queryGeometryCacheMetrics = [this]() -> core::GeometryCacheMetrics {
                compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer();
                return renderer ? renderer->geometryCacheMetrics() : core::GeometryCacheMetrics{};
            };
            ctx->queryPageFeedbackMetrics = [this]() -> core::PageFeedbackMetrics {
                core::PageFeedbackMetrics metrics;
                const compute::svo::DensityPager* pager = simEngine.getDensityPager();
                if (!pager) return metrics;

                metrics.available = true;
                const uint32_t* byLod = pager->visibleByLod();

                constexpr uint32_t kBuckets =
                    static_cast<uint32_t>(std::size(metrics.requestsByLod));

                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    if (lod < kBuckets) metrics.requestsByLod[lod] = byLod[lod];
                    metrics.totalRequests += byLod[lod];
                }
                metrics.liveCascades = compute::svo::SVO_MAX_LODS < kBuckets
                                     ? compute::svo::SVO_MAX_LODS : kBuckets;
                metrics.visibleHits   = pager->arena().stats().visibleHits;
                metrics.visibleMisses = pager->arena().stats().visibleMisses;

                if (compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer()) {
                    if (compute::svo::VirtualGeometryManager* geometry = rm->geometry()) {
                        metrics.feedbackDrivesCache = geometry->feedbackEnabled();
                        metrics.chunksFromFeedback  = geometry->stats().feedbackChunks;
                        metrics.chunksFromVista     = geometry->stats().vistaChunks;
                        metrics.chunksFromPlugs     = geometry->stats().plugChunks;

                        const compute::render::VistaRenderStats& vr =
                            geometry->vistaRenderView().stats();
                        metrics.renderListMode  = static_cast<uint32_t>(rm->vistaRenderMode());
                        metrics.renderRoots      = vr.roots;
                        metrics.renderEmitted    = vr.emitted;
                        metrics.renderHeldCoarse = vr.heldCoarse;
                        metrics.renderPlugs      = vr.plugs;
                        metrics.renderHoles      = vr.holes;
                    }
                }
                return metrics;
            };
            ctx->queryDensityArenaMetrics = [this]() -> core::DensityArenaMetrics {
                core::DensityArenaMetrics m;
                const compute::svo::DensityPager* pager = simEngine.getDensityPager();
                if (!pager) return m;

                const compute::svo::DensityArenaStats& a = pager->arena().stats();
                const compute::svo::DensityPagerStats& p = pager->stats();

                m.available     = true;
                m.slotCount     = pager->arena().config().slotCount;
                m.slotsInUse    = a.slotsInUse;
                m.freeSlots     = a.freeSlots;
                m.pinnedSlots   = a.pinnedSlots;
                m.slotBytes     = compute::svo::kArenaSlotBytes;

                for (uint32_t s = 0; s < m.slotCount; ++s) {
                    if (pager->slotIsGhostNeighbour(s)) ++m.ghostSlots;
                }

                m.acquires           = a.acquires;
                m.evictions          = a.evictions;
                m.acquireFailures    = a.acquireFailures;

                m.boundarySampleFaults  = p.boundarySampleFaults;
                m.deferredAnnouncements = p.deferredAnnouncements;

                if (compute::svo::GlobalPageManager* pages = simEngine.getPageManager()) {
                    m.brokenMipChains  = pages->coordinatorView().brokenMipChains();
                    m.mipChainsChecked = true;
                }

                core::DensityCascadeResidency& fine = m.cascade[0];
                fine.live           = true;
                fine.inUse          = m.slotsInUse;
                fine.pinned         = m.pinnedSlots;
                fine.chunksPerGroup = 1;
                fine.evictions      = a.evictions;
                fine.arenaFull      = a.acquireFailures;

                if (compute::svo::SvoManager* svo = simEngine.getSvoManager()) {
                    fine.groups = (uint64_t)svo->getGridX() * svo->getGridY() * svo->getGridZ();

                    if (compute::svo::CoarsePager* cp = simEngine.getCoarsePager()) {
                        const compute::svo::CoarsePagerStats& cs = cp->stats();

                        for (uint32_t lod = 1; lod < core::DensityArenaMetrics::kCascades; ++lod) {
                            if (!cp->handles(lod)) continue;

                            core::DensityCascadeResidency& c = m.cascade[lod];

                            c.live           = true;
                            c.inUse          = cp->residentPages(lod);
                            c.pinned         = cp->pinnedPages(lod);
                            c.groups         = (uint64_t)svo->getCoarseGridX(lod)
                                             * svo->getCoarseGridY(lod)
                                             * svo->getCoarseGridZ(lod);
                            c.chunksPerGroup = compute::svo::coarseGroupChunks(lod);
                            c.fills          = cs.fills[lod];
                            c.decodes        = cs.decodes[lod];
                            c.layerBlends    = cs.layerBlends[lod];
                            c.evictions      = cs.evictions[lod];
                            c.arenaFull      = cs.arenaFull[lod];
                        }
                    }
                }
                for (uint32_t lod = 0; lod < core::DensityArenaMetrics::kCascades; ++lod) {
                    if (m.cascade[lod].live) m.liveCascades = lod + 1u;
                }
                return m;
            };
            ctx->queryDensityArenaSlots = [this](std::vector<core::DensityArenaSlot>& out) {
                out.clear();
                const compute::svo::DensityPager* pager = simEngine.getDensityPager();
                compute::svo::SvoManager* svo = simEngine.getSvoManager();
                if (!pager || !svo) return;

                compute::svo::CoarsePager* coarsePager = simEngine.getCoarsePager();

                for (uint32_t lod = 0; lod < core::DensityArenaMetrics::kCascades; ++lod) {
                    const bool coarse = lod > 0;
                    if (coarse && (!coarsePager || !coarsePager->handles(lod))) continue;

                    const uint32_t gridX = coarse ? svo->getCoarseGridX(lod) : svo->getGridX();
                    const uint32_t gridZ = coarse ? svo->getCoarseGridZ(lod) : svo->getGridZ();

                    uint64_t now = 0;
                    if (coarse) {
                        coarsePager->collectSlots(lod, arenaSlotScratch);
                        if (compute::svo::GlobalPageManager* pages = coarsePager->pageManager()) {
                            now = pages->coordinatorView().frame();
                        }
                    } else {
                        now = pager->arena().currentTick();
                        pager->arena().collectSlots(arenaSlotScratch);
                    }
                    out.reserve(out.size() + arenaSlotScratch.size());

                    for (uint32_t s = 0; s < arenaSlotScratch.size(); ++s) {
                        const compute::svo::DensityArena::SlotView& v = arenaSlotScratch[s];
                        core::DensityArenaSlot cell;
                        cell.lod = static_cast<uint8_t>(lod);

                        if (v.state == compute::svo::SlotState::Free) {
                            out.push_back(cell);
                            continue;
                        }

                        cell.macroIdx = v.macroIdx;
                        if (gridX && gridZ) {
                            cell.cy = v.macroIdx / (gridX * gridZ);
                            const uint32_t rem = v.macroIdx % (gridX * gridZ);
                            cell.cz = rem / gridX;
                            cell.cx = rem % gridX;
                        }
                        cell.pins   = v.pins;
                        cell.locked = false;
                        cell.age    = now > v.lastSeenTick ? now - v.lastSeenTick : 0;

                        cell.kind = (!coarse && pager->slotIsGhostNeighbour(s))
                                        ? core::DensitySlotKind::GhostNeighbour
                                        : core::DensitySlotKind::Resident;
                        out.push_back(cell);
                    }
                }
            };

            ctx->cmdDumpDebugDiagnostics = [this]() { return dumpDebugDiagnostics(); };
            ctx->queryBitstreamCache = [this](core::BitstreamCacheView& out) {
                out.layers.clear();
                out.cascades.clear();
                out.chunks.clear();
                out.available      = false;
                out.totalBytes     = 0;
                out.totalChunks    = 0;
                out.totalResident  = 0;

                compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
                compute::svo::SvoManager* svo = simEngine.getSvoManager();
                if (!layers || !svo || layers->empty()) return;

                out.available = true;

                // "Resident" means unpacked into the density cache, which is a different
                // question at LOD0 (a chunk of the global page table) from the cascades
                // above (a coarse group). Both are answered from the page tables rather
                // than from L2 itself -- the whole point of the colour is that the two
                // tiers can disagree.
                const uint32_t* fineTable = svo->getHostPageTable();
                const size_t fineCells = (size_t)svo->getGridX() * svo->getGridY()
                                                                * svo->getGridZ();

                const auto isUnpacked = [&](uint32_t lod, uint32_t unitIdx) {
                    if (lod == 0) {
                        if (!fineTable || unitIdx >= fineCells) return false;
                        return compute::svo::svoPageIsResident(fineTable[unitIdx]);
                    }
                    if (!svo->coarseCascadeReady(lod)) return false;
                    return compute::svo::svoPageIsResident(svo->coarsePageState(lod, unitIdx));
                };

                uint32_t layerIndex = 0;
                std::vector<core::BitstreamCacheChunk> scratch;

                for (const auto& owned : layers->layers()) {
                    compute::svo::VoxelLayer* layer = owned.get();
                    if (!layer || !layer->isReady()) continue;

                    const compute::svo::VoxelLayerStats ls = layer->stats();
                    const compute::svo::BitstreamArenaStats as = layer->pool().stats();
                    const compute::svo::SectorStoreStats ss = layer->store().stats();
                    const compute::svo::VoxelLayerCacheStats cs = layer->cache().stats();

                    core::BitstreamCacheLayer row;
                    row.uuid            = layer->uuid();
                    row.name            = layer->desc().name;
                    row.fileBacked      = layer->isFileBacked();
                    row.residentSectors = as.entries;
                    row.residentChunks  = ls.storedChunks;
                    row.fileSectors     = ls.fileSectors;
                    row.fileBytes       = ls.fileBytes;
                    row.storedBytes     = as.storedBytes;
                    row.heldBytes       = as.heldBytes;
                    row.pooledBytes     = as.pooledBytes;
                    row.budgetBytes     = layer->pool().config().budgetBytes;
                    row.sectorFaults    = ls.sectorFaults;
                    row.sectorMisses    = ls.sectorMisses;
                    row.poolEvictions   = ss.poolEvictions;
                    row.unpackHits      = cs.hits;
                    row.unpackDecodes   = cs.decodes;
                    row.bitstreamHits          = cs.bitstreamHits;
                    row.bitstreamUploads       = cs.bitstreamUploads;
                    row.bitstreamUploadedBytes = cs.bitstreamUploadedBytes;
                    row.chunksSkipped          = cs.chunksSkipped;
                    out.layers.push_back(std::move(row));

                    std::vector<uint32_t> keys;
                    layer->store().collectSectors(keys);

                    for (const uint32_t key : keys) {
                        const uint32_t lod = compute::svo::sectorKeyLod(key);
                        const uint32_t idx = compute::svo::sectorKeyIndex(key);
                        if (lod >= compute::svo::SVO_MAX_LODS) continue;

                        const compute::svo::SectorSpace* space = layer->cascades().cascade(lod);
                        if (!space || !space->isValid()) continue;

                        const std::vector<uint8_t>* container =
                            layer->store().getSector(lod, idx);
                        if (!container || container->size() < sizeof(compute::VoxelBitstreamHeader)) {
                            continue;
                        }

                        // Per-chunk compressed size, straight out of the container's table
                        // of contents. The TOC is ordered by data offset, so a chunk's size
                        // is the gap to the next entry and the last one runs to the end --
                        // which is the real number, not a sector total shared out evenly.
                        const uint8_t* base = container->data();
                        const auto* header =
                            reinterpret_cast<const compute::VoxelBitstreamHeader*>(base);

                        const uint32_t entries = header->chunkCount;
                        const size_t tocBytes = (size_t)entries * compute::kVoxelTOCEntrySize;
                        if (entries == 0
                            || entries > compute::kVoxelMaxChunksPerContainer
                            || sizeof(compute::VoxelBitstreamHeader) + tocBytes > container->size()) {
                            continue;
                        }

                        const auto* toc = reinterpret_cast<const compute::VoxelChunkTOCEntry*>(
                            base + sizeof(compute::VoxelBitstreamHeader));

                        const uint64_t occupancy = layer->store().occupancyOf(lod, idx);
                        const uint32_t total = static_cast<uint32_t>(container->size());

                        uint32_t entry = 0;
                        for (uint32_t slot = 0; slot < compute::svo::kPagesPerSector; ++slot) {
                            if ((occupancy & (1ull << slot)) == 0) continue;
                            if (entry >= entries) break;

                            const uint32_t unitIdx = space->pageAt(idx, slot);
                            if (unitIdx == UINT32_MAX) { ++entry; continue; }

                            const uint32_t start = toc[entry].dataOffset;
                            const uint32_t end   = (entry + 1 < entries)
                                                 ? toc[entry + 1].dataOffset : total;

                            core::BitstreamCacheChunk cell;
                            cell.layer       = layerIndex;
                            cell.lod         = lod;
                            cell.sectorIndex = idx;
                            cell.unitIdx     = unitIdx;
                            cell.ux          = toc[entry].chunkX;
                            cell.uy          = toc[entry].chunkY;
                            cell.uz          = toc[entry].chunkZ;
                            cell.bytes       = (end > start && end <= total) ? (end - start) : 0u;
                            cell.resident    = isUnpacked(lod, unitIdx);

                            scratch.push_back(cell);
                            ++entry;
                        }
                    }

                    ++layerIndex;
                }

                // Grouped strictly by cascade, and by nothing else. The chunks of one
                // cascade end up contiguous so the treemap can nest them inside that
                // cascade's own rectangle.
                std::stable_sort(scratch.begin(), scratch.end(),
                                 [](const core::BitstreamCacheChunk& a,
                                    const core::BitstreamCacheChunk& b) {
                                     if (a.lod != b.lod) return a.lod < b.lod;
                                     return a.bytes > b.bytes;
                                 });

                // A cold LOD0 can hold tens of thousands of chunks and every one of them
                // would be a rectangle under a pixel. The biggest are kept -- they are the
                // ones the view is about -- and what falls off the end is counted rather
                // than dropped silently.
                constexpr uint32_t kMaxChunksPerCascade = 2048;

                out.chunks.reserve(scratch.size());

                size_t i = 0;
                while (i < scratch.size()) {
                    const uint32_t lod = scratch[i].lod;

                    size_t end = i;
                    while (end < scratch.size() && scratch[end].lod == lod) ++end;

                    core::BitstreamCacheCascade cascade;
                    cascade.lod   = lod;
                    cascade.first = static_cast<uint32_t>(out.chunks.size());

                    std::unordered_set<uint32_t> sectors;

                    for (size_t k = i; k < end; ++k) {
                        const core::BitstreamCacheChunk& cell = scratch[k];

                        sectors.insert(cell.sectorIndex);
                        ++cascade.chunks;
                        cascade.bytes += cell.bytes;
                        if (cell.resident) ++cascade.resident;

                        if (cascade.count < kMaxChunksPerCascade) {
                            out.chunks.push_back(cell);
                            ++cascade.count;
                        } else {
                            ++cascade.elidedChunks;
                            cascade.elidedBytes += cell.bytes;
                        }
                    }

                    cascade.sectors = static_cast<uint32_t>(sectors.size());

                    out.totalBytes    += cascade.bytes;
                    out.totalChunks   += cascade.chunks;
                    out.totalResident += cascade.resident;

                    out.cascades.push_back(cascade);
                    i = end;
                }
            };
            ctx->queryGeometryCacheBlocks = [this](std::vector<core::GeometryCacheBlock>& out) {
                compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer();
                if (renderer) renderer->geometryCacheBlocks(out);
                else          out.clear();
            };

            ctx->queryVoxelMemoryBudget = [this]() -> core::VoxelMemoryBudget {
                compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer();
                return renderer ? renderer->voxelMemoryBudget() : engineConfig.voxelMemory;
            };
            ctx->queryVoxelMemoryRebuildPending = [this]() -> bool {
                compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer();
                return renderer && renderer->voxelMemoryRebuildPending();
            };
            ctx->cmdApplyVoxelMemoryBudget = [this](const core::VoxelMemoryBudget& budget) {
                engineConfig.voxelMemory = budget;
                engineConfig.clamp();

                if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
                    renderer->setVoxelMemoryBudget(engineConfig.voxelMemory);
                }
                if (!engineConfig.save(core::EngineConfig::defaultPath())) {
                    LOG_WARN("[Editor] Could not write '{}'; the new cache budget applies to this "
                             "session but will not survive a restart.",
                             core::EngineConfig::defaultPath());
                }
            };

            ctx->queryVoxelStorage = [this]() -> core::VoxelStorageSettings {
                return engineConfig.voxelStorage;
            };

            ctx->queryVoxelLayerStorage =
                [this](uint64_t uuid) -> core::EngineContext::VoxelLayerStorageReport {
                core::EngineContext::VoxelLayerStorageReport report;

                compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
                const compute::svo::VoxelLayer* layer = layers ? layers->find(uuid) : nullptr;
                if (!layer) return report;

                const compute::svo::VoxelLayerStats stats = layer->stats();

                report.known       = true;
                report.compressed  = layer->storageMode() == compute::svo::VoxelStorageMode::Compressed;
                report.chunks      = stats.totalChunks;
                report.storedBytes = stats.storedBytes;
                report.rawBytes    = stats.totalChunks * compute::svo::rawBytesPerChunk();
                report.fileBacked  = layer->isFileBacked();
                return report;
            };
            ctx->cmdApplyVoxelStorage = [this](const core::VoxelStorageSettings& storage) {
                engineConfig.voxelStorage = storage;

                offlineVoxelizer.setCompressionEnabled(storage.enableCompression);

                LOG_INFO("[Editor] Voxelize storage set to {}. Layers already baked keep the "
                         "format they were written in; this decides the next bake.",
                         storage.enableCompression ? "compressed (bitstream/SVO encoded)"
                                                   : "raw (dense 3D arrays)");

                if (!engineConfig.save(core::EngineConfig::defaultPath())) {
                    LOG_WARN("[Editor] Could not write '{}'; the storage mode applies to this "
                             "session but will not survive a restart.",
                             core::EngineConfig::defaultPath());
                }
            };

            ctx->cmdSetPageIdFeedback = [this](bool on) {
                compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
                compute::svo::VirtualGeometryManager* geometry = rm ? rm->geometry() : nullptr;
                if (!geometry) return;

                geometry->setFeedbackEnabled(on);
                LOG_INFO("[Editor] Vista-only mode {}. {}", on ? "OFF" : "ON",
                         on ? "Both pulls drive the cache."
                            : "The vista is now the only thing driving the cache, so what "
                              "the clipmaps cover is what you see.");
            };

            ctx->cmdSetVistaRenderMode = [this](uint32_t mode) {
                compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
                if (!rm) return;

                const compute::render::VistaRenderMode chosen =
                    (mode == 0) ? compute::render::VistaRenderMode::MaxDetailWithFallback
                                : compute::render::VistaRenderMode::SeamlessResidency;
                rm->setVistaRenderMode(chosen);

                LOG_INFO("[Editor] Render mode: {}.",
                         mode == 0 ? "max detail -- a missing sibling is plugged by the mesher "
                                     "and is a hole until the plug lands"
                                   : "seamless -- a group with a missing sibling draws as a "
                                     "group, so there is never a hole and never an overlap");
            };

            {
                EditorVoxelWorld* self = this;

                ctx->queryVoxelMeshDebugMode = [self]() -> uint32_t {
                    compute::render::VoxelRenderManager* rm = self->simEngine.getVoxelRenderer();
                    return rm ? rm->meshDebugMode() : 0u;
                };

                ctx->cmdSetVoxelMeshDebugMode = [self](uint32_t mode) {
                    if (compute::render::VoxelRenderManager* rm = self->simEngine.getVoxelRenderer()) {
                        rm->setMeshDebugMode(mode);
                    }
                };

                ctx->queryVoxelDrawLodMask = [self]() -> uint32_t {
                    compute::render::VoxelRenderManager* rm = self->simEngine.getVoxelRenderer();
                    return rm ? rm->drawLodMask()
                              : (1u << compute::svo::SVO_MAX_LODS) - 1u;
                };

                ctx->cmdSetVoxelDrawLodMask = [self](uint32_t mask) {
                    if (compute::render::VoxelRenderManager* rm = self->simEngine.getVoxelRenderer()) {
                        rm->setDrawLodMask(mask);
                    }
                };

                ctx->queryVoxelFallback = [self]() {
                    core::EngineContext::VoxelFallbackMetrics out;

                    compute::render::VoxelRenderManager* rm = self->simEngine.getVoxelRenderer();
                    if (!rm) return out;

                    const compute::render::MeshResolution::DrawResolution& res = rm->drawResolution();
                    out.available    = true;
                    out.exactUnits   = res.exactUnits;
                    out.coarserUnits = res.coarserUnits;
                    out.plugUnits    = res.plugUnits;
                    out.holeUnits    = res.holeUnits;
                    return out;
                };
            }
        }

        bringUpWaterfall();

        LOG_INFO("[Editor] Voxel world up (empty): {}x{}x{} chunks over [{}, {}] m. "
                 "No terrain is generated at startup -- a scene asks for one through its "
                 "world settings.",
                 settings.gridX, settings.gridY, settings.gridZ,
                 settings.worldMin.x, settings.worldMax.x);
        return true;
    }

    compute::render::VoxelRenderManager* EditorVoxelWorld::voxelRenderer() {
        return available ? simEngine.getVoxelRenderer() : nullptr;
    }

    bool EditorVoxelWorld::initializeRenderer(rhi::graphicsDevice* device,
                                              renderer::renderTargetManager* rtManager,
                                              HANDLE simFenceSharedHandle) {
        if (!available) return false;

        targets = rtManager;

        if (!simEngine.initializeSvoRenderer(device, rtManager,
                                              256 * 256,
                                              300000,
                                              256 * 256,
                                              0,
                                             engineConfig.voxelMemory,
                                             settings.renderMode)) {
            LOG_ERROR("[Editor] The voxel renderer's DX12 half failed to initialise; "
                      "editing still works but the viewport will not show the voxels.");
            return false;
        }

        if (simFenceSharedHandle) {
            simEngine.registerSyncFence(simFenceSharedHandle);
        }

        rendererReady = true;

        if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
            renderer->setRenderMode(settings.renderMode, cuda.getMainStream());
        }

        if (!ensureGlobalCanvas()) {
            LOG_WARN("[Editor] The global terrain canvas could not be created; the world will "
                     "show only what is promoted to 3D voxels.");
        }

        if (terrainRequested()) {
            requestTerrainLoad();
        }
        return true;
    }

    void EditorVoxelWorld::applyWorldSettings(const core::GlobalVoxelSettings& next) {
        if (!settingsAreSane(next)) {
            if (!rejectedSettings || !sameGrid(*rejectedSettings, next)) {
                LOG_ERROR("[Editor] Rejected voxel world settings: grid {}x{}x{} over "
                          "[{}, {}] x [{}, {}] x [{}, {}] m is outside the supported range. "
                          "The world is unchanged.",
                          next.gridX, next.gridY, next.gridZ,
                          next.worldMin.x, next.worldMax.x,
                          next.worldMin.y, next.worldMax.y,
                          next.worldMin.z, next.worldMax.z);
                rejectedSettings = next;
            }
            return;
        }
        rejectedSettings.reset();

        const bool gridChanged      = !sameGrid(settings, next);
        const bool terrainChanged   = !sameTerrain(settings, next);
        const bool modeChanged      = settings.renderMode != next.renderMode;
        const bool streamingChanged = !sameStreaming(settings, next);

        if (!gridChanged && !terrainChanged && !modeChanged && !streamingChanged) return;

        settings = next;

        if (!available) return;

        if (modeChanged) {
            if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
                renderer->setRenderMode(settings.renderMode, cuda.getMainStream());
            }
        }

        applyStreamingConfig();

        if (!gridChanged && !terrainChanged) return;

        simEngine.waitForVoxelWorkIdle();

        releaseTerrain();

        if (gridChanged) {
            if (!simEngine.reconfigureVoxelWorld(makeWorldConfig())) {
                LOG_ERROR("[Editor] Failed to rebuild the SVO at {}x{}x{}; voxel editing is now "
                          "disabled for this session.", settings.gridX, settings.gridY, settings.gridZ);
                available = false;
                return;
            }
        } else {
            simEngine.clearVoxelWorld();
        }

        placed.clear();
        replayPending = true;

        if (gridChanged) {
            bringUpWaterfall();
        } else {
            if (waterfallReady) waterfall.reset();
        }

        if (terrainRequested() && rendererReady) {
            requestTerrainLoad();
        }

        LOG_INFO("[Editor] Voxel world reconfigured: {}x{}x{} chunks over [{}, {}] m, terrain '{}'.",
                 settings.gridX, settings.gridY, settings.gridZ,
                 settings.worldMin.x, settings.worldMax.x,
                 terrainRequested() ? settings.heightmapUri : std::string("(none - empty world)"));
    }

    core::VoxelStreamingStatus EditorVoxelWorld::streamingStatus() const {
        core::VoxelStreamingStatus status{};
        if (!available) return status;

        if (const compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
            const compute::svo::VoxelStreamingStats& stats = streamer->stats();
            status.residentChunks = stats.residentChunks;
            status.desiredChunks  = stats.desiredChunks;
            status.pendingLoads   = stats.pendingLoads;
            status.pendingEvicts  = stats.pendingEvicts;
        }

        if (const compute::svo::SvoManager* svo = simEngine.getSvoManager()) {
            status.pagesInUse = svo->pagesInUse();
            status.maxPages   = svo->getMaxPages();
        }

        return status;
    }

    void EditorVoxelWorld::bringUpWaterfall() {
        shutdownWaterfall();
        if (!available) return;

        const compute::svo::SvoManager* svo = simEngine.getSvoManager();
        if (!svo) return;

        compute::streaming::PacketSpace space;
        compute::streaming::WorldBounds bounds{};
        bounds.min = { settings.worldMin.x, settings.worldMin.y, settings.worldMin.z };
        bounds.max = { settings.worldMax.x, settings.worldMax.y, settings.worldMax.z };

        if (!space.initialize(settings.gridX, settings.gridY, settings.gridZ, bounds)) {
            LOG_WARN("[Editor] Packet space could not be built for this grid; packet streaming is off.");
            return;
        }

        if (!packetStore.open("cache/voxelPackets")) {
            if (!warnedWaterfallUnavailable) {
                LOG_WARN("[Editor] No writable packet cache directory; packet streaming is off.");
                warnedWaterfallUnavailable = true;
            }
            return;
        }

        if (!packetIo.start(&packetStore, 4)) {
            LOG_WARN("[Editor] Packet I/O workers failed to start; packet streaming is off.");
            packetStore.close();
            return;
        }

        compute::streaming::RamCacheConfig ramConfig;
        if (!packetRam.initialize(&packetIo, ramConfig)) {
            LOG_WARN("[Editor] Packet RAM cache failed to start; packet streaming is off.");
            packetIo.stop();
            packetStore.close();
            return;
        }

        compute::streaming::IVramPacketTier* vramTier = nullptr;
        if (packetVram.initialize(&cuda, compute::streaming::VramPacketConfig{})) {
            vramTier = &packetVram;
        } else {
            LOG_WARN("[Editor] The compressed VRAM ring could not be allocated; "
                     "packets will stage in RAM only.");
        }

        compute::streaming::WaterfallConfig config;

        config.vramRadius      = settings.streamingRadius;
        config.vramEvictMargin = settings.streamingEvictMargin;
        config.ramRadius       = settings.streamingRadius * 2.5f;
        config.ramEvictMargin  = settings.streamingEvictMargin * 2.0f;
        config.enabled         = settings.streamingEnabled;

        if (!waterfall.initialize(space, &packetRam, vramTier, config)) {
            LOG_WARN("[Editor] The packet streamer failed to start; packet streaming is off.");
            packetVram.destroy();
            packetRam.shutdown();
            packetIo.stop();
            packetStore.close();
            return;
        }

        if (packetBitstreams.initialize(&packetRam, space)) {
            if (simEngine.setDensityBitstreamStore(&packetBitstreams)) {
                LOG_INFO("[Editor] Sculpted density now stages through the packet hierarchy; "
                         "banked procedural density stays in the L2 cache.");
            } else {
                packetBitstreams.shutdown();
            }
        } else {
            LOG_WARN("[Editor] The density bitstream store could not be built; sculpted density "
                     "will stay in unbounded host RAM for this session.");
        }

        waterfallReady = true;
        warnedWaterfallUnavailable = false;

        LOG_INFO("[Editor] Packet streaming up: {}x{}x{} packets of {}^3 chunks, "
                 "VRAM within {:.0f} m, RAM within {:.0f} m{}.",
                 space.packetGridX(), space.packetGridY(), space.packetGridZ(),
                 compute::streaming::kChunksPerPacketEdge,
                 config.vramRadius, config.ramRadius,
                 vramTier ? "" : " (no VRAM tier)");
    }

    void EditorVoxelWorld::shutdownWaterfall() {
        if (waterfallReady) {
            const uint32_t written = waterfall.flush();
            if (written) LOG_INFO("[Editor] Flushed {} dirty packet(s) to disk.", written);
        }

        simEngine.setDensityBitstreamStore(nullptr);
        packetBitstreams.shutdown();

        waterfall.shutdown();
        packetVram.destroy();
        packetRam.shutdown();
        packetIo.stop();
        packetStore.close();

        waterfallReady = false;
    }

    core::WaterfallMetrics EditorVoxelWorld::waterfallMetrics() const {
        core::WaterfallMetrics metrics{};
        if (!waterfallReady) return metrics;

        const compute::streaming::WaterfallStats& s = waterfall.stats();

        metrics.available = true;
        metrics.hasVram   = packetVram.isReady();

        metrics.packetsTracked = s.packetsTracked;
        metrics.packetsInRam   = s.inRam;
        metrics.packetsInVram  = s.inVram;
        metrics.desiredRam     = s.desiredRam;
        metrics.desiredVram    = s.desiredVram;

        metrics.diskReadsInFlight  = s.ram.readsInFlight;
        metrics.diskWritesInFlight = s.ram.writesInFlight;
        metrics.uploadsInFlight    = s.vram.uploadsInFlight;
        metrics.downloadsInFlight  = s.vram.downloadsInFlight;

        metrics.ramBytesUsed   = s.ram.bytesResident;
        metrics.ramBytesBudget = s.ram.bytesBudget;
        metrics.vramBytesUsed  = s.vram.bytesReserved;
        metrics.vramBytesPool  = s.vram.bytesPool;

        metrics.dirtyPackets  = s.ram.dirtyPackets;
        metrics.failedPackets = s.failed;
        metrics.ramCacheHits   = s.ram.hits;
        metrics.ramCacheMisses = s.ram.misses;
        metrics.vramPressure   = s.vram.allocFailures;
        metrics.illegalTransitions = s.illegalTransitions;

        metrics.diskBytesRead    = packetStore.bytesRead();
        metrics.diskBytesWritten = packetStore.bytesWritten();
        metrics.uploadBytes      = s.vram.uploadBytes;
        metrics.downloadBytes    = s.vram.downloadBytes;

        metrics.vramRadius = waterfall.config().vramRadius;
        metrics.ramRadius  = waterfall.config().ramRadius;
        return metrics;
    }

    void EditorVoxelWorld::applyStreamingConfig() {
        compute::svo::VoxelStreamer* streamer = simEngine.getStreamer();
        if (!streamer) return;

        compute::svo::VoxelStreamingConfig streaming = streamer->config();
        streaming.loadRadius  = settings.streamingRadius;

        streaming.evictRadius = settings.streamingRadius + settings.streamingEvictMargin;
        streaming.enabled     = settings.streamingEnabled;

        streamer->setConfig(streaming);

        if (waterfallReady) {
            compute::streaming::WaterfallConfig config = waterfall.config();
            config.vramRadius      = settings.streamingRadius;
            config.vramEvictMargin = settings.streamingEvictMargin;
            config.ramRadius       = settings.streamingRadius * 2.5f;
            config.ramEvictMargin  = settings.streamingEvictMargin * 2.0f;
            config.enabled         = settings.streamingEnabled;
            waterfall.setConfig(config);
        }
    }

    void EditorVoxelWorld::applyStartupRenderOptions() {
        if (!startupRender.pending) return;

        compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
        if (!rm) return;

        compute::svo::VirtualGeometryManager* geometry = rm->geometry();
        if (!geometry) return;

        startupRender.pending = false;

        if (startupRender.renderListModeSet) {
            rm->setVistaRenderMode(startupRender.seamless
                                       ? compute::render::VistaRenderMode::SeamlessResidency
                                       : compute::render::VistaRenderMode::MaxDetailWithFallback);
            LOG_INFO("[Editor] Render list mode: {} (--render-list).",
                     startupRender.seamless ? "seamless residency" : "max detail with plugs");
        }

        if (startupRender.disableFeedback) {
            geometry->setFeedbackEnabled(false);
            LOG_INFO("[Editor] Vista-only mode ON (--no-feedback) -- the clipmaps are the only "
                     "thing filling the cache.");
        }

        if (startupRender.traceHoles) {
            compute::svo::VirtualGeometryConfig config = geometry->config();
            config.traceHoles = true;
            geometry->setConfig(config);

            LOG_INFO("[Editor] Hole tracing ON -- every batched chunk keeps a bake journal "
                     "and the heartbeat cross-examines each hole against it.");
        }

        // --trace-geometry wins: a run launched to record somewhere specific must not be
        // redirected by a checkbox someone left ticked in a previous session.
        if (!startupRender.traceGeometryPath.empty()) {
            rm->beginGeometryTrace(startupRender.traceGeometryPath);
        } else if (engineConfig.editorTrace.recordOnStartup) {
            const std::string path = nextTracePath();
            if (path.empty()) {
                LOG_WARN("[Editor] Record-from-startup is armed, but '{}' could not be created; "
                         "no trace this run.", engineConfig.editorTrace.directory);
            } else if (rm->beginGeometryTrace(path)) {
                LOG_INFO("[Editor] Record-from-startup is armed -- recording to '{}'. Untick it "
                         "in the viewport's Trace menu.", path);
            }
        }
    }

    bool EditorVoxelWorld::geometryTraceAvailable() const {
        return available && rendererReady && simEngine.getVoxelRenderer() != nullptr;
    }

    bool EditorVoxelWorld::isGeometryTracing() const {
        const compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
        return rm && rm->isGeometryTracing();
    }

    uint64_t EditorVoxelWorld::geometryTraceFrames() const {
        const compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
        return rm ? rm->geometryTraceFrames() : 0;
    }

    std::string EditorVoxelWorld::geometryTracePath() const {
        const compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
        return rm ? rm->geometryTracePath() : std::string{};
    }

    std::string EditorVoxelWorld::nextTracePath() const {
        namespace fs = std::filesystem;

        const std::string& directory = engineConfig.editorTrace.directory;

        std::error_code error;
        fs::create_directories(directory, error);
        if (error) {
            LOG_WARN("[Editor] Could not create the trace directory '{}': {}",
                     directory, error.message());
            return {};
        }

        const std::time_t now = std::chrono::system_clock::to_time_t(
            std::chrono::system_clock::now());

        std::tm parts{};
        localtime_s(&parts, &now);

        char stamp[64] = {};
        std::strftime(stamp, sizeof(stamp), "geometry_%Y%m%d_%H%M%S.trace", &parts);

        return (fs::path(directory) / stamp).string();
    }

    bool EditorVoxelWorld::beginGeometryTrace(const std::string& path) {
        compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
        if (!rm) {
            LOG_WARN("[Editor] No render manager yet -- nothing to trace.");
            return false;
        }

        std::string target = path;
        if (target.empty()) {
            target = nextTracePath();
            if (target.empty()) return false;
        } else {
            // A path typed into the box may name a directory that does not exist yet.
            std::error_code error;
            const std::filesystem::path parent = std::filesystem::path(target).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent, error);
        }

        return rm->beginGeometryTrace(target);
    }

    void EditorVoxelWorld::endGeometryTrace() {
        if (compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer()) {
            rm->endGeometryTrace();
        }
    }

    void EditorVoxelWorld::setRecordTraceOnStartup(bool enabled) {
        if (engineConfig.editorTrace.recordOnStartup == enabled) return;

        engineConfig.editorTrace.recordOnStartup = enabled;

        if (!engineConfig.save(core::EngineConfig::defaultPath())) {
            LOG_WARN("[Editor] Could not write '{}'; record-from-startup applies to this session "
                     "but will not survive a restart -- which is the only thing it is for.",
                     core::EngineConfig::defaultPath());
            return;
        }

        LOG_INFO("[Editor] Record-from-startup {}. It arms the NEXT editor start.",
                 enabled ? "armed" : "disarmed");
    }

    void EditorVoxelWorld::requestTerrainLoad() {
        if (!assets || !terrainRequested()) return;

        heightmapHandle = assets->loadHeightmapAsync(settings.heightmapUri,
                                                     settings.heightmapWidth,
                                                     settings.heightmapHeight);
        warnedNoHeightmap = false;
    }

    void EditorVoxelWorld::releaseTerrain() {
        heightmapHandle.reset();

        if (compute::svo::Voxelizer* voxelizer = simEngine.getVoxelizer()) {
            voxelizer->invalidateTerrainSource();
        }

        if (heightmapTex)      { cuTexObjectDestroy(heightmapTex);            heightmapTex      = 0; }
        if (heightmapSurface)  { cuSurfObjectDestroy(heightmapSurface);       heightmapSurface  = 0; }
        if (heightmapMipArray) { cuMipmappedArrayDestroy(heightmapMipArray);  heightmapMipArray = nullptr; }
        if (heightmapExtMem)   { cuDestroyExternalMemory(heightmapExtMem);    heightmapExtMem   = nullptr; }

        terrainReady            = false;
        voxelisationStarted     = false;
        loggedWaitingForTerrain = false;
        terrainFailed           = false;
    }

    bool EditorVoxelWorld::extractForCamera(const XMFLOAT3& eye, const XMFLOAT3& focus,
                                            float fovY, float aspect, float nearZ, float farZ,
                                            uint64_t waitValue, uint64_t signalValue) {
        if (!available || !rendererReady) return false;

        compute::render::VoxelRenderManager* renderManager = simEngine.getVoxelRenderer();
        if (!renderManager) return false;

        core::camera camera;
        camera.setPosition(eye.x, eye.y, eye.z);
        camera.lookAt(focus.x, focus.y, focus.z);
        camera.setPerspective(fovY, aspect, nearZ, farZ);

        lastEye = eye;

        applyStartupRenderOptions();

        // The streamer takes a position and nothing else, the same as the vista. There
        // is no orientation to hand it: its prefetch is a sphere, so a camera that spins
        // lands on chunks that were already queued.
        {
            // The one driver. VoxelStreamer's radial pull is not called from the frame path
            // any more -- see the dormancy note on its declaration.
            PROFILE_CPU("StreamingManager::update");
            simEngine.tickStreaming(eye);
        }

        if (waterfallReady) {
            PROFILE_CPU("Waterfall::update");
            waterfall.update(compute::streaming::Float3{ eye.x, eye.y, eye.z });
        }

        {
            PROFILE_CPU("Density paging");
            simEngine.tickDensityPaging();
        }

        CUstream mainStream    = cuda.getMainStream();
        CUstream extractStream = cuda.getAsyncStream();

        compute::svo::VirtualGeometryManager* geometry = renderManager->geometry();

        // The geometry stream is a THIRD stream and it was never in this handshake. It
        // writes the vertex buffer the queue draws from and the indirection table the draws
        // are addressed through, so leaving it out meant the compaction of frame N ran
        // against the draws of frame N-1 with nothing between them.
        if (waitValue > 0) {
            simEngine.waitOnSyncFence(waitValue, mainStream);
            simEngine.waitOnSyncFence(waitValue, extractStream);
            if (geometry && geometry->stream()) {
                simEngine.waitOnSyncFence(waitValue, geometry->stream());
            }
        }

        // AND THE STREAMING STREAM, WHICH IS IN NEITHER HALF OF THAT HANDSHAKE. It is
        // created non-blocking on purpose -- a disk-fed decode must not serialise against
        // the frame -- so the only thing ordering Phase 3's page copies behind the decodes
        // that filled the cube is this explicit fence. Without it the copy reads the clear
        // the decode issued and the chunk meshes as air, intermittently and never under a
        // debugger. tickStreaming() above has already covered main and extract.
        if (geometry && geometry->stream()) {
            simEngine.fenceStreamingInto(geometry->stream());
        }

        if (geometry) geometry->setViewerPosition(eye.x, eye.y, eye.z);

        {
            PROFILE_CPU("updateGeometryCache");
            renderManager->updateGeometryCache();
        }

        // ...and the other direction. Everything after this point -- the draw list, the
        // indirect arguments, and the fence the queue waits on -- describes the layout the
        // compaction just produced, so it has to be ordered behind it.
        if (geometry) geometry->fenceInto(extractStream);

        {
            PROFILE_CPU("extractRenderData");
            renderManager->extractRenderData(camera, extractStream);
        }

        if ((extractCount++ % 120u) == 0u) {
            {
                using clock = std::chrono::steady_clock;
                static clock::time_point lastBeat{};
                const clock::time_point now = clock::now();
                if (lastBeat.time_since_epoch().count() != 0) {
                    const double ms = std::chrono::duration<double, std::milli>(now - lastBeat).count() / 120.0;
                    LOG_INFO("[Editor] Frame: {:.2f} ms ({:.1f} fps) averaged over the last 120 frames",
                             ms, ms > 0.0 ? 1000.0 / ms : 0.0);
                }
                lastBeat = now;
            }

            LOG_INFO("[Editor] Camera: eye ({:.1f}, {:.1f}, {:.1f}) looking at "
                     "({:.1f}, {:.1f}, {:.1f})",
                     eye.x, eye.y, eye.z, focus.x, focus.y, focus.z);

            const bool smooth = renderManager->isSmoothMeshEnabled();
            if (smooth) {
                LOG_INFO("[Editor] Voxel view: smooth mesh, indices per legacy mip {}/{}/{}",
                         renderManager->getSmoothMeshIndexCount(0),
                         renderManager->getSmoothMeshIndexCount(1),
                         renderManager->getSmoothMeshIndexCount(2));
            } else {
                LOG_INFO("[Editor] Voxel view: discrete cubes, extraction {}",
                         renderManager->isDataReady() ? "ready" : "not ready yet");
            }

            const core::GeometryCacheMetrics cacheMetrics = renderManager->geometryCacheMetrics();
            if (cacheMetrics.available) {
                const auto perCascade = [](const uint32_t* values, uint32_t count) {
                    std::string out;
                    for (uint32_t lod = 0; lod < count; ++lod) {
                        if (values[lod] == 0) continue;
                        if (!out.empty()) out += ' ';
                        out += "L" + std::to_string(lod) + ":" + std::to_string(values[lod]);
                    }
                    return out.empty() ? std::string("none") : out;
                };

                constexpr uint32_t kCascades = core::GeometryCacheMetrics::kCascades;

                LOG_INFO("[Editor] Cache: {} chunks, drawing {} | draw cmds [{}] | verts [{}]",
                         cacheMetrics.cachedChunks,
                         cacheMetrics.drawingCachedMesh ? "cached mesh" : "per-frame pool",
                         perCascade(cacheMetrics.meshCommands, kCascades),
                         perCascade(cacheMetrics.drawnVertices, kCascades));

                if (compute::svo::VoxelGenerationSource* gen = simEngine.getGenerationSource()) {
                    const compute::svo::VoxelGenerationStats& gs = gen->stats();
                    if (gs.generated > 0) {
                        LOG_INFO("[Editor] Generated: {} chunk(s) | {} CSG evaluation(s), "
                                 "{} layer blend(s) ({} layer-only) | {} outside the world, "
                                 "{} nested refusal",
                                 gs.generated, gs.csgEvaluations, gs.layerBlends,
                                 gs.layerOnlyChunks, gs.outOfWorld, gs.reentrantRefusals);
                    }
                }

                if (compute::svo::DensityCompositor* comp = simEngine.getCompositor()) {
                    const compute::svo::DensityCompositorStats& cs = comp->stats();
                    if (cs.chunksComposited > 0) {
                        LOG_INFO("[Editor] Composite: {} chunk(s) | {} layer blend(s) | "
                                 "{} miss, {} refusal",
                                 cs.chunksComposited, cs.layerBlends,
                                 cs.layerMisses, cs.layerRefusals);
                    }
                }

                {
                    const compute::render::MeshResolution::DrawResolution& res =
                        renderManager->drawResolution();

                    if (res.coarserUnits || res.plugUnits || res.holeUnits) {
                        LOG_INFO("[Editor] Draw resolution: {} exact, {} coarser than asked, "
                                 "{} plugged from a parent, {} HOLES",
                                 res.exactUnits, res.coarserUnits, res.plugUnits, res.holeUnits);
                    }
                }

                const compute::svo::VirtualGeometryStats& geometryStats =
                    renderManager->geometry()->stats();
                std::string baked;
                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    if (geometryStats.bakedAtLod[lod] == 0) continue;
                    if (!baked.empty()) baked += ' ';
                    baked += "L" + std::to_string(lod) + ":"
                           + std::to_string(geometryStats.bakedAtLod[lod]);
                }
                if (baked.empty()) baked = "none";

                const uint64_t allocFailDelta =
                    cacheMetrics.allocFailures - lastAllocFailures;
                lastAllocFailures = cacheMetrics.allocFailures;

                LOG_INFO("[Editor] Geometry frame: needed {}, add {}, evict {}, batch {} ({}), "
                         "requested {}, coarsest in batch LOD {}, baked [{}], "
                         "allocFail {} (+{} since last heartbeat, mesh pool)",
                         cacheMetrics.neededChunks, cacheMetrics.additionQueue,
                         cacheMetrics.evictionQueue, cacheMetrics.matchedBatch,
                         cacheMetrics.matchBound, cacheMetrics.requestedChunks,
                         cacheMetrics.schedulingLod,
                         baked, cacheMetrics.allocFailures, allocFailDelta);

                LOG_INFO("[Editor] Geometry deferrals: {} chunks batched, {} evictions "
                         "withheld, {} publishes withheld. evicted {} -- an eviction is half "
                         "of a committed operation, so evicted <= batched is an invariant. "
                         "Both withheld counters are work put off, not work lost.",
                         cacheMetrics.batchedChunks, cacheMetrics.evictionsWithheld,
                         cacheMetrics.publishesWithheld, cacheMetrics.chunksEvicted);


                LOG_INFO("[Editor] Mesh store: {}/{} vertices live ({:.0f}% dead), "
                         "{} promotions, scratch peak {} vertices, {} REFUSED",
                         cacheMetrics.liveVertices, cacheMetrics.poolVertices,
                         cacheMetrics.deadFraction * 100.0,
                         cacheMetrics.promotions, cacheMetrics.scratchHighWater,
                         cacheMetrics.failedRequests);

                LOG_INFO("[Editor] Compaction: {} runs ({} of them with nothing to move) over "
                         "{} blocks | GPU {} us last, {} us peak, {} us total. It is "
                         "unconditional -- there is no dead fraction to reason about.",
                         cacheMetrics.compactions, cacheMetrics.compactionSkips,
                         cacheMetrics.compactionBlocks, cacheMetrics.compactGpuMicros,
                         cacheMetrics.compactGpuMicrosPeak,
                         cacheMetrics.compactGpuMicrosTotal);

                std::string refused;
                for (uint32_t lod = 0; lod < core::GeometryCacheMetrics::kCascades; ++lod) {
                    if (cacheMetrics.refusedByLod[lod] == 0) continue;
                    if (!refused.empty()) refused += " ";
                    refused += "L" + std::to_string(lod) + ":"
                             + std::to_string(cacheMetrics.refusedByLod[lod]);
                }
                if (!refused.empty()) {
                    LOG_WARN("[Editor] Mesh store REFUSED by cascade: [{}]", refused);
                }

                if (const uint64_t* drops = renderManager->geometryBudgetDropsByLod()) {
                    std::string taken;
                    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                        if (drops[lod] == 0) continue;
                        if (!taken.empty()) taken += " ";
                        taken += "L" + std::to_string(lod) + ":" + std::to_string(drops[lod]);
                    }
                    LOG_INFO("[Editor] Capacity sweep took: [{}] ({} evictions, {} of them "
                             "visible). Distance demotes nothing -- a nonzero count here is "
                             "the mesh pool being full.",
                             taken.empty() ? "none" : taken,
                             renderManager->geometryBudgetPlan().evictions,
                             renderManager->geometryBudgetPlan().visibleEvictions);
                }

                const compute::svo::VirtualGeometryStats& geo = renderManager->geometry()->stats();
                const double dispatchPerTick = geo.updateTicks
                    ? (double)geo.meshingDispatches / (double)geo.updateTicks : 0.0;
                LOG_INFO("[Editor] Geometry CPU: update {} us (peak {} us) = phase1 {} + phase2 {} "
                         "+ phase3 {} + phase4 {} (estimate wait {} us) | {:.2f} batches dispatched "
                         "per tick over {} ticks",
                         geo.updateCpuMicros, geo.updateCpuMicrosPeak,
                         geo.phase1CpuMicros, geo.phase2CpuMicros,
                         geo.phase3CpuMicros, geo.phase4CpuMicros, geo.estimateWaitMicros,
                         dispatchPerTick, geo.updateTicks);

                if (geo.meshedChunks > 0) {
                    LOG_INFO("[Editor] Mesh dispatch: {} chunk(s) meshed over {} batch(es) in "
                             "{} wave(s) = {} kernel launch(es), {:.2f} per chunk | issuing "
                             "them cost {} us total, {} us worst batch ({:.1f} us per chunk). "
                             "A wave is one extract + one count + one scan + one generate over "
                             "every chunk in it, so launches scale with the WAVE and a batch "
                             "only needs a second one when its cells outgrow the arena "
                             "(widest so far {} cells).",
                             geo.meshedChunks, geo.meshingDispatches, geo.meshWaves,
                             geo.meshLaunches,
                             (double)geo.meshLaunches / (double)geo.meshedChunks,
                             geo.meshIssueMicros, geo.meshIssuePeakMicros,
                             (double)geo.meshIssueMicros / (double)geo.meshedChunks,
                             geo.meshWaveCells);

                    LOG_INFO("[Editor] Mesh dispatch GPU: {} us last batch, {} us peak over "
                             "{} chunk(s) / {} cell(s), {} us total ({:.1f} us per chunk). The "
                             "extract runs one block PER CHUNK in a single launch and the "
                             "scan/generate run once over the concatenation, so this is "
                             "occupancy across the whole batch rather than one chunk at a time.",
                             geo.meshGpuMicros, geo.meshGpuMicrosPeak,
                             geo.meshGpuPeakChunks, geo.meshGpuPeakCells,
                             geo.meshGpuMicrosTotal,
                             (double)geo.meshGpuMicrosTotal / (double)geo.meshedChunks);
                }

                const double residencyCollapse = geo.residencyAcquires
                    ? (double)geo.residencyRequests / (double)geo.residencyAcquires : 0.0;
                LOG_INFO("[Editor] Geometry residency: {} acquires for {} requests -- {:.2f}x "
                         "collapsed by the per-frame set, {} refusals",
                         geo.residencyAcquires, geo.residencyRequests, residencyCollapse,
                         geo.residencyRefusals);

                // WHAT THE BATCH COLLAPSED. `pages per dispatch` is the whole optimisation
                // -- a grant on the streamed path is a 32 KiB copy, and these used to be one
                // driver launch each. A ratio near 1 means the batch is not forming;
                // `composed` climbing on a baked scene means the window is being second
                // guessed and the per-frame CSG cost is back.
                const double perDispatch = geo.residencyDispatches
                    ? (double)geo.residencyPagesCopied / (double)geo.residencyDispatches : 0.0;
                LOG_INFO("[Editor] Residency batch: {} page(s) copied in {} dispatch(es) "
                         "({:.1f} per launch), {} table flush(es), {} composed on the "
                         "immediate path",
                         geo.residencyPagesCopied, geo.residencyDispatches, perDispatch,
                         geo.residencyTableFlushes, geo.residencyComposed);

                {
                    const compute::svo::VistaManager& vista =
                        renderManager->geometry()->vistaView();
                    const compute::svo::VistaStats& vs = vista.stats();

                    std::string shells;
                    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                        if (vs.perLod[lod] == 0) continue;
                        shells += " L" + std::to_string(lod) + ":" + std::to_string(vs.perLod[lod])
                                + "(box " + std::to_string(vs.boxChunks[lod])
                                + " hole " + std::to_string(vs.holeChunks[lod]) + ")";
                    }

                    LOG_INFO("[Editor] Vista: {} chunks, cubic clipmap half-extent {} units "
                             "[{} ], reach {} chunks across | {} rebuilds against {} ticks held "
                             "still | culled {} empty, {} in the cutout, {} off-grid",
                             vs.requested, vista.config().halfExtentUnits,
                             shells.empty() ? " none" : shells, vs.reachChunks,
                             vs.rebuilds, vs.heldStill,
                             vs.culledEmpty, vs.culledHole, vs.culledGrid);
                }

                LOG_INFO("[Editor] Pull sources: {} chunks from PageID feedback, {} from the "
                         "vista. Those are the only two, and a chunk counted once is counted "
                         "for whichever asked first.",
                         geo.feedbackChunks, geo.vistaChunks);

                LOG_INFO("[Editor] Density prediction: Phase 1 named {} pages and {} of them "
                         "were resident when Phase 4 read them. A shortfall is a chunk the "
                         "frame declined to mesh, never a page faulted in behind the plan.",
                         geo.densityNeeded, geo.densityResident);

                if (compute::svo::DensityPager* pager =
                        renderManager->geometry()->densityPager()) {
                    const compute::svo::CoordinatorResidencyStats& res = pager->residencyStats();
                    LOG_INFO("[Editor] On-demand density: {} pages granted outside the frame's "
                             "plan, {} boundary samples refused for want of one. The first "
                             "number is what the pull-only cache still owes: it must reach 0 "
                             "when the edit path and the streamer write durable instead.",
                             res.onDemandGrants, res.unpredicted);
                }
            }

            if (compute::svo::SvoManager* svoManager = simEngine.getSvoManager()) {
                const compute::svo::SvoManager::PageTableVram vram = svoManager->pageTableVram();

                std::string perCascade;
                for (uint32_t lod = 1; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    if (vram.coarseBytesPerBuffer[lod] == 0) continue;
                    if (!perCascade.empty()) perCascade += " ";
                    perCascade += "L" + std::to_string(lod) + ":"
                                + std::to_string(vram.coarseBytesPerBuffer[lod] / 1024) + "KiB";
                }

                LOG_INFO("[Editor] Page tables: fine {} B/buffer, {} coarse cascades {} B/buffer "
                         "[{}], {} B per buffer, x{} buffers = {} B VRAM ({:.3f} MiB), plus {} B "
                         "pinned host",
                         vram.fineBytesPerBuffer, vram.coarseCascades,
                         vram.coarseBytesPerBufferTotal,
                         perCascade.empty() ? "none up" : perCascade,
                         vram.deviceBytesPerBuffer, vram.buffers, vram.deviceBytesTotal,
                         vram.deviceBytesTotal / (1024.0 * 1024.0), vram.hostPinnedBytes);
            }

            if (const compute::svo::DensityPager* pager = simEngine.getDensityPager()) {
                const compute::svo::DensityArenaStats& arena = pager->arena().stats();

                LOG_INFO("[Editor] Arena: {}/{} slots used [{}], {} pinned | refusals {}, "
                         "{} refaults inside the window",
                         arena.slotsInUse, arena.slotsInUse + arena.freeSlots,
                         arena.freeSlots == 0
                             ? "FULL is the healthy steady state -- refusals is the fault signal"
                             : "has headroom",
                         arena.pinnedSlots, arena.acquireFailures, arena.refaults);

                if (compute::svo::GlobalPageManager* pages = simEngine.getPageManager()) {
                    const uint32_t broken = pages->coordinatorView().brokenMipChains();
                    LOG_INFO("[Editor] Broken mip-chains: {} resident pages have no resident "
                             "parent. The fallback walk climbs ancestors, so anything but 0 "
                             "is a hole nothing above it can fill -- and the ledger refuses "
                             "both halves of it, so a non-zero is a bypass rather than "
                             "pressure.", broken);
                }

                const compute::svo::DensityPagerStats& pagerStats = pager->stats();
                uint32_t ghosts = 0;
                for (uint32_t s = 0; s < pager->arena().config().slotCount; ++s) {
                    if (pager->slotIsGhostNeighbour(s)) ++ghosts;
                }
                LOG_INFO("[Editor] Arena ghosts: {} slots held for boundary sampling only | "
                         "{} announcements suppressed, {} of them later paid",
                         ghosts, pagerStats.boundarySampleFaults,
                         pagerStats.deferredAnnouncements);

                const uint32_t* byLod = pager->visibleByLod();

                uint32_t requestTotal = 0;
                std::string requestSplit;
                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    requestTotal += byLod[lod];
                    if (byLod[lod] == 0) continue;
                    if (!requestSplit.empty()) requestSplit += ' ';
                    requestSplit += "L" + std::to_string(lod) + ":" + std::to_string(byLod[lod]);
                }
                if (requestSplit.empty()) requestSplit = "none";

                LOG_INFO("[Editor] PageID: {} unique requests last frame [{}] | "
                         "arena hits {} misses {}",
                         requestTotal, requestSplit, arena.visibleHits, arena.visibleMisses);


                if (const compute::streaming::StreamingManager* sm =
                        simEngine.getStreamingManager()) {
                    const compute::streaming::StreamingManagerStats st = sm->stats();

                    LOG_INFO("[Editor] Streaming window: camera chunk [{},{},{}] | "
                             "{} dirty sector(s), {} read(s) in flight, {} pending decode(s) "
                             "| {} submitted / {} completed / {} failed / {} absent | "
                             "decoded {} from disk + {} from VRAM, {} refused | "
                             "{} stale, {} staging deferral(s)",
                             st.cameraChunk[0], st.cameraChunk[1], st.cameraChunk[2],
                             st.dirtySectors, st.readsInFlight, st.pendingDecodes,
                             st.readsSubmitted, st.readsCompleted, st.readsFailed,
                             st.sectorsAbsent,
                             st.decodesFromDisk, st.decodesFromVram, st.decodesRefused,
                             st.completionsStale, st.stagingDeferrals);

                    if (st.stagingDeferrals > 0) {
                        LOG_INFO("[Editor] {} completion(s) were held over because the pinned "
                                 "staging ring was full. Never dropped, but the window is "
                                 "filling slower than the disk is answering -- the knob is "
                                 "StreamingManagerConfig::stagingBytes.", st.stagingDeferrals);
                    }

                    const compute::svo::GpuBitstreamCacheStats bs = sm->bitstreams().snapshot();
                    LOG_INFO("[Editor] Streaming ring: {} spatial hit / {} miss | {} entries, "
                             "{:.1f} of {:.1f} MiB, {} window drop(s), {} wrap(s) | "
                             "compaction {} landed / {} abandoned, {} entr(y/ies) and "
                             "{:.1f} MiB relocated over {} flip(s)",
                             bs.spatialHits, bs.spatialMisses, bs.liveEntries,
                             bs.liveBytes / (1024.0 * 1024.0),
                             sm->bitstreams().capacityBytes() / (1024.0 * 1024.0),
                             bs.windowDrops, bs.wraps,
                             bs.compactions, bs.compactionsAborted,
                             bs.relocatedEntries,
                             bs.relocatedBytes / (1024.0 * 1024.0), bs.tableFlips);
                }

                if (compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer()) {
                    {
                        const compute::render::VistaRenderStats& vr = rm->vistaRenderStats();

                        std::string perCascade;
                        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                            if (vr.emittedAtLod[lod] == 0) continue;
                            if (!perCascade.empty()) perCascade += ' ';
                            perCascade += "L" + std::to_string(lod) + ":"
                                        + std::to_string(vr.emittedAtLod[lod]);
                        }
                        if (perCascade.empty()) perCascade = "none";

                        LOG_INFO("[Editor] Render list ({}): {} root(s), {} visited -> {} drawn "
                                 "[{}] | {} descent(s), {} held coarse, {} depth-capped | "
                                 "{} plug(s), {} HOLE(s) | {} culled empty, {} meshed empty | "
                                 "occupancy oracle {} call(s), {} us ({:.2f} us each)",
                                 rm->vistaRenderMode()
                                     == compute::render::VistaRenderMode::SeamlessResidency
                                     ? "seamless" : "max detail",
                                 vr.roots, vr.visited, vr.emitted, perCascade,
                                 vr.descents, vr.heldCoarse, vr.depthCapped,
                                 vr.plugs, vr.holes, vr.culledEmpty, vr.meshedEmpty,
                                 vr.occupancyCalls, vr.occupancyMicros,
                                 vr.occupancyCalls
                                     ? (double)vr.occupancyMicros / (double)vr.occupancyCalls
                                     : 0.0);

                        if (compute::svo::VirtualGeometryManager* geo = rm->geometry()) {
                            if (geo->config().traceHoles) geo->auditHoles();
                        }
                    }
                }

                if (const compute::svo::BitstreamArena* l2 = simEngine.getDensityWarmCache()) {
                    const compute::svo::BitstreamArenaStats s = l2->stats();

                    const uint64_t recoveries = pagerStats.decodes + pagerStats.regenerations;
                    const double decodedShare = recoveries
                        ? 100.0 * (double)pagerStats.decodes / (double)recoveries : 0.0;
                    const double perEncode = pagerStats.sectorEncodes
                        ? (double)pagerStats.sectorChunks / (double)pagerStats.sectorEncodes : 0.0;

                    LOG_INFO("[Editor] L2 recovery: {} decoded vs {} re-evaluated -- {:.1f}% "
                             "voxelized | {} discarded (live CSG) | batch {:.1f} chunks/encode "
                             "over {} encodes",
                             pagerStats.decodes, pagerStats.regenerations, decodedShare,
                             pagerStats.discards, perEncode, pagerStats.sectorEncodes);

                    // WHERE LOD0 ACTUALLY GOT ITS DENSITY. `window` should carry a baked
                    // scene almost entirely; `composer` is the deliberate LOD0 fallback --
                    // an edit, or live CSG outside every baked footprint. A composer number
                    // that tracks the window's misses inside a baked scene means
                    // setBakedCoverage() is not answering, and the per-frame CSG cost the
                    // toroidal window deleted is back.
                    {
                        const uint64_t looked = pagerStats.streamHits + pagerStats.streamMisses;
                        const double hitShare = looked
                            ? 100.0 * (double)pagerStats.streamHits / (double)looked : 0.0;

                        LOG_INFO("[Editor] LOD0 source: {} window hit / {} miss ({:.1f}% "
                                 "resident) | {} answered by the composer instead",
                                 pagerStats.streamHits, pagerStats.streamMisses, hitShare,
                                 pagerStats.composerFallbacks);
                    }

                    if (pagerStats.sectorFaultIns) {
                        LOG_INFO("[Editor] L2 prefetch: {} sector fault-ins unpacked {} chunks "
                                 "({:.1f} per request, {} partial)",
                                 pagerStats.sectorFaultIns, pagerStats.sectorPrefetched,
                                 (double)pagerStats.sectorPrefetched
                                     / (double)pagerStats.sectorFaultIns,
                                 pagerStats.sectorPartials);
                    }

                    const double bytesPerEntry = s.entries
                        ? (double)s.storedBytes / (double)s.entries : 0.0;
                    LOG_INFO("[Editor] L2 cache: {} entries ({} warm, {} durable, {} voxelized "
                             "sectors) | {:.0f} B avg per entry | stored {:.2f} MiB, held "
                             "{:.2f} MiB, pooled {:.2f} MiB of {:.0f} MiB budget",
                             s.entries, s.warmEntries, s.durableEntries, s.voxelizedEntries,
                             bytesPerEntry,
                             s.storedBytes / (1024.0 * 1024.0),
                             s.heldBytes / (1024.0 * 1024.0),
                             s.pooledBytes / (1024.0 * 1024.0),
                             l2->config().budgetBytes / (1024.0 * 1024.0));

                    if (compute::svo::GpuBitstreamCache* ring = simEngine.getSectorBitstreams()) {
                        const compute::svo::GpuBitstreamCacheStats bs = ring->snapshot();

                        uint64_t hits = 0, uploads = 0, bytes = 0, skipped = 0;
                        if (compute::svo::DensityPager* dp = simEngine.getDensityPager()) {
                            hits    += dp->decoder().cacheHits();
                            uploads += dp->decoder().uploads();
                            bytes   += dp->decoder().uploadedBytes();
                            skipped += dp->decoder().chunksSkipped();
                        }
                        if (compute::svo::CoarsePager* cp = simEngine.getCoarsePager()) {
                            hits    += cp->decoder().cacheHits();
                            uploads += cp->decoder().uploads();
                            bytes   += cp->decoder().uploadedBytes();
                            skipped += cp->decoder().chunksSkipped();
                        }

                        const uint64_t looks = hits + uploads;
                        if (looks) {
                            // crossStreamFences is the one to watch. The density pager is
                            // driven from BOTH the geometry frame and the voxel streamer's
                            // own tick, so a ring small enough to lap itself between the two
                            // pays a CPU-side event sync per recycled region.
                            LOG_INFO("[Editor] GPU bitstreams (pagers): {} hit / {} uploaded "
                                     "({:.0f}% resident), {:.1f} MiB across the bus | ring {} "
                                     "entries, {:.1f} of {:.0f} MiB, {} evicted, {} wrap(s), "
                                     "{} cross-stream fence(s) | {} chunk(s) skipped on the GPU",
                                     hits, uploads, 100.0 * (double)hits / (double)looks,
                                     bytes / (1024.0 * 1024.0),
                                     bs.liveEntries, bs.liveBytes / (1024.0 * 1024.0),
                                     ring->capacityBytes() / (1024.0 * 1024.0),
                                     bs.evictions, bs.wraps, bs.crossStreamFences, skipped);
                        }
                    }

                    if (compute::svo::VoxelLayerRegistry* reg = simEngine.getVoxelLayers()) {
                        for (const auto& owned : reg->layers()) {
                            const compute::svo::VoxelLayer* layer = owned.get();
                            if (!layer || !layer->isReady()) continue;

                            const compute::svo::VoxelLayerCacheStats lc = layer->cache().stats();
                            const uint64_t looks = lc.bitstreamHits + lc.bitstreamUploads;
                            if (looks == 0) continue;

                            const compute::svo::GpuBitstreamCacheStats bs =
                                layer->cache().bitstreams().snapshot();

                            LOG_INFO("[Editor] GPU bitstreams '{}': {} hit / {} uploaded "
                                     "({:.0f}% resident), {:.1f} MiB across the bus | ring "
                                     "{} entries, {:.1f} of {:.0f} MiB, {} evicted, {} wrap(s) "
                                     "| {} chunk(s) skipped on the GPU rather than trimmed on "
                                     "the CPU",
                                     layer->desc().name, lc.bitstreamHits, lc.bitstreamUploads,
                                     100.0 * (double)lc.bitstreamHits / (double)looks,
                                     lc.bitstreamUploadedBytes / (1024.0 * 1024.0),
                                     bs.liveEntries,
                                     bs.liveBytes / (1024.0 * 1024.0),
                                     layer->cache().bitstreams().capacityBytes()
                                         / (1024.0 * 1024.0),
                                     bs.evictions, bs.wraps,
                                     lc.chunksSkipped);
                        }
                    }

                    if (s.warmEvictions || s.budgetOverruns || s.oversizeRejects) {
                        LOG_INFO("[Editor] L2 pressure: {} warm entries dropped | {} budget "
                                 "OVERRUNS (durable bytes in the cache) | {} oversize rejects | "
                                 "hits {} misses {}",
                                 s.warmEvictions, s.budgetOverruns, s.oversizeRejects,
                                 s.hits, s.misses);
                    }
                }
            }

            const compute::svo::SvoManager* svoManager = simEngine.getSvoManager();
            if (const compute::svo::CoarsePager* coarse = simEngine.getCoarsePager()) {
                const compute::svo::CoarsePagerStats& cs = coarse->stats();
                for (uint32_t lod = 1; lod < compute::svo::SVO_MAX_LODS && svoManager; ++lod) {
                    if (!coarse->handles(lod)) continue;

                    const size_t groups = (size_t)svoManager->getCoarseGridX(lod)
                                        * svoManager->getCoarseGridY(lod)
                                        * svoManager->getCoarseGridZ(lod);

                    // STREAM HIT / MISS FIRST, because in a streamed world it is the only
                    // pair that can move: a miss is the window not covering a unit the
                    // traversal asked for, and without it printed a missing far field is
                    // indistinguishable from a far field nobody asked about.
                    LOG_INFO("[Editor] Coarse L{}: {} pages resident of {} groups it can address "
                             "({} chunks each), under no ceiling of its own | window {} hit / "
                             "{} miss ({} of them OUTSIDE the window) | fills {} refills {} "
                             "hits {} evictions {} full {} | decoded {} blends {} | split {} "
                             "into {} piece(s), {} truncated",
                             lod, coarse->residentPages(lod), groups,
                             compute::svo::coarseGroupChunks(lod),
                             cs.streamHits[lod], cs.streamMisses[lod],
                             cs.streamOutside[lod],
                             cs.fills[lod], cs.refills[lod], cs.hits[lod],
                             cs.evictions[lod], cs.arenaFull[lod],
                             cs.decodes[lod], cs.layerBlends[lod],
                             cs.subdivided[lod], cs.pieces[lod], cs.truncated[lod]);
                }
            }
        }

        simEngine.bridgeExtractionToMainStream();

        if (signalValue == 0 || !simEngine.hasSyncFence()) return false;

        simEngine.signalSyncFence(signalValue, mainStream);
        return true;
    }

    void EditorVoxelWorld::destroy() {
        if (!available) return;

        voxelizeTask.cancelAndJoin();
        pendingLayer.reset();
        drainStage  = VoxelizeDrain::Idle;
        drainCursor = compute::svo::LayerTopologyStampCursor{};
        voxelizeComplete = nullptr;

        if (ctx) {
            ctx->cmdApplyRock     = nullptr;
            ctx->cmdRemoveRock    = nullptr;
            ctx->cmdClearAllRocks = nullptr;
            ctx->queryWaterfallMetrics = nullptr;
            ctx->queryPageFeedbackMetrics = nullptr;
            ctx->queryDensityArenaMetrics = nullptr;
            ctx->queryDensityArenaSlots   = nullptr;
            ctx->queryBitstreamCache      = nullptr;
            ctx->cmdDumpDebugDiagnostics  = nullptr;
            ctx->cuda       = nullptr;
            ctx->sim        = nullptr;
            ctx->svoManager = nullptr;
            ctx->voxelizer  = nullptr;
        }

        placed.clear();
        releaseTerrain();

        shutdownWaterfall();

        releaseLayerTextures();

        simEngine.destroy();
        cuda.destroy();

        available    = false;
        terrainReady = false;
    }

    void EditorVoxelWorld::update(entt::registry& registry) {
        if (!available) return;

        updateTerrain();

        syncTerrainLayers(registry);

        replaySculptFrom(registry);

        syncRocks(registry);

        syncVoxelLayers(registry);

        tickVoxelize();
    }

    namespace {
        entt::entity entityWithUuid(const entt::registry& registry, uint64_t uuid) {
            auto view = registry.view<const core::UUIDComponent>();
            for (const entt::entity entity : view) {
                if (view.get<const core::UUIDComponent>(entity).value == uuid) return entity;
            }
            return entt::null;
        }
    }

    std::string EditorVoxelWorld::layerName(const entt::registry& registry, uint64_t uuid) {
        const entt::entity entity = entityWithUuid(registry, uuid);
        if (entity != entt::null && registry.all_of<core::NameComponent>(entity)) {
            return registry.get<core::NameComponent>(entity).name;
        }
        return "Voxel Layer";
    }

    core::VoxelBlendMode EditorVoxelWorld::layerBlendMode(const entt::registry& registry,
                                                          uint64_t uuid,
                                                          float& outRadius, int32_t& outOrder) {
        outRadius = 0.0f;
        outOrder  = 0;

        const entt::entity entity = entityWithUuid(registry, uuid);
        if (entity == entt::null || !registry.all_of<core::ProceduralLayerComponent>(entity)) {
            return core::VoxelBlendMode::Union;
        }

        const auto& layer = registry.get<core::ProceduralLayerComponent>(entity);
        outRadius = layer.blendRadius;
        outOrder  = layer.layerOrder;
        return layer.blendMode;
    }

    bool EditorVoxelWorld::estimateVoxelize(entt::registry& registry, uint64_t layerUuid,
                                            uint64_t& outPages, uint64_t& outBytes) {
        outPages = 0;
        outBytes = 0;
        if (!available || layerUuid == 0) return false;

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        if (!svo) return false;

        compute::svo::CsgTree tree;
        tree.rebuild(registry, compute::svo::csgContextFromSettings(settings));

        const compute::svo::WorldBounds bounds = tree.influenceBounds(layerUuid);
        if (bounds.isEmpty()) return false;

        compute::svo::VoxelizeFootprint footprint;
        if (!compute::svo::computeVoxelizeFootprint(svo->getWorldConfig(),
                                                    compute::svo::SVO_MAX_LODS,
                                                    bounds, footprint)) {
            return false;
        }

        outPages = footprint.totalPages();
        const compute::svo::VoxelStorageMode storage =
            (compute::svo::sectorCodecBypassed() || !engineConfig.voxelStorage.enableCompression)
                ? compute::svo::VoxelStorageMode::Raw
                : compute::svo::VoxelStorageMode::Compressed;

        outBytes = compute::svo::estimateVoxelizeBytes(footprint, storage);
        return true;
    }

    bool EditorVoxelWorld::beginVoxelize(entt::registry& registry, uint64_t sourceUuid,
                                         uint64_t voxelizedUuid,
                                         std::function<void(const VoxelizeOutcome&)> onComplete) {
        if (!available || sourceUuid == 0) return false;

        if (voxelizedUuid == 0) {
            LOG_ERROR("[Editor] Cannot voxelize: no uuid was minted for the baked entity. The "
                      "layer would be unreachable from the scene and could never be undone.");
            return false;
        }

        if (voxelizeRunning()) {
            LOG_WARN("[Editor] A layer is already baking or still publishing; refusing to start "
                     "another. The voxelizer owns one scratch pool and one encoder, and the "
                     "publish in flight still reads the footprint a second bake would "
                     "overwrite.");
            return false;
        }

        compute::svo::SvoManager*         svo    = simEngine.getSvoManager();
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();

        if (!svo || !layers) {
            LOG_ERROR("[Editor] Cannot voxelize: this world has no compositing pipeline, so the "
                      "density would be evaluated and then have nowhere to live.");
            return false;
        }

        if (!offlineVoxelizer.isReady() && !offlineVoxelizer.initialize(&cuda, svo)) {
            LOG_ERROR("[Editor] Cannot voxelize: the offline voxelizer would not come up.");
            return false;
        }

        const compute::svo::CsgTreeContext context = compute::svo::csgContextFromSettings(settings);

        compute::svo::CsgTree tree;
        tree.rebuild(registry, context);

        const compute::svo::WorldBounds bounds = tree.influenceBounds(sourceUuid);
        if (bounds.isEmpty()) {
            LOG_WARN("[Editor] Layer {:016x} has no influence inside the world; nothing to bake.",
                     sourceUuid);
            return false;
        }

        pendingFootprint = compute::svo::VoxelizeFootprint{};
        if (!compute::svo::computeVoxelizeFootprint(svo->getWorldConfig(),
                                                    compute::svo::SVO_MAX_LODS,
                                                    bounds, pendingFootprint)
            || pendingFootprint.box[0].empty) {
            LOG_WARN("[Editor] Layer {:016x} has no fine footprint inside this world; nothing to "
                     "bake.", sourceUuid);
            return false;
        }

        pendingLayerDesc = compute::svo::VoxelLayerDesc{};
        pendingLayerDesc.uuid  = voxelizedUuid;
        pendingLayerDesc.name  = layerName(registry, sourceUuid);
        pendingLayerDesc.blend = layerBlendMode(registry, sourceUuid,
                                                pendingLayerDesc.blendRadius,
                                                pendingLayerDesc.order);

        const compute::svo::PageBox& fine = pendingFootprint.box[0];
        pendingLayerDesc.minCx = fine.minX; pendingLayerDesc.maxCx = fine.maxX;
        pendingLayerDesc.minCy = fine.minY; pendingLayerDesc.maxCy = fine.maxY;
        pendingLayerDesc.minCz = fine.minZ; pendingLayerDesc.maxCz = fine.maxZ;

        offlineVoxelizer.setCompressionEnabled(engineConfig.voxelStorage.enableCompression);

        const compute::svo::VoxelStorageMode storage =
            compute::svo::sectorCodecBypassed() ? compute::svo::VoxelStorageMode::Raw
                                                : compute::svo::VoxelStorageMode::Inherit;

        const compute::svo::VoxelStorageMode resolved = offlineVoxelizer.resolveStorage(storage);
        pendingLayerDesc.storage = resolved;

        LOG_INFO("[Editor] Voxelizing layer {:016x} into {} storage ({}).", sourceUuid,
                 compute::svo::toString(resolved),
                 compute::svo::sectorCodecBypassed()
                     ? "forced by the codec bypass"
                     : (engineConfig.voxelStorage.enableCompression
                            ? "engineConfig voxelStorage.enableCompression = true"
                            : "engineConfig voxelStorage.enableCompression = false"));

        pendingLayer = std::make_unique<compute::svo::VoxelLayer>();
        if (!pendingLayer->initialize(&cuda, pendingLayerDesc,
                                      svo->getGridX(), svo->getGridY(), svo->getGridZ())) {
            LOG_ERROR("[Editor] Could not create the voxel layer the bake streams into; nothing "
                      "has started and the CSG stack is untouched.");
            pendingLayer.reset();
            return false;
        }

        voxelizeProgressState.reset();

        uint32_t cascadesWithWork = 0;
        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
            if (!pendingFootprint.box[lod].empty) ++cascadesWithWork;
        }
        voxelizeBakePhases = cascadesWithWork;

        compute::svo::VoxelizeTaskDesc task;
        task.layerUuid      = sourceUuid;
        task.bounds         = bounds;
        task.maxLod         = compute::svo::SVO_MAX_LODS;
        task.bandMetres     = context.bandMetres;
        task.storage        = storage;
        task.sink           = compute::svo::sectorStoreSink(pendingLayer->store());
        task.progress       = &voxelizeProgressState;
        task.reservedPhases = 1;

        if (!voxelizeTask.start(&cuda, &offlineVoxelizer, tree, task)) {
            pendingLayer.reset();
            return false;
        }

        voxelizingUuid          = voxelizedUuid;
        voxelizingSourceUuid    = sourceUuid;
        voxelizeComplete        = std::move(onComplete);
        voxelizeSourceSignature = sourceSignature(sourceUuid);
        return true;
    }

    uint64_t EditorVoxelWorld::sourceSignature(uint64_t sourceUuid) const {
        if (sourceUuid == 0) return 0;

        const compute::svo::RockModifierSystem* rocks =
            const_cast<compute::SimulationEngine&>(simEngine).getRockSystem();
        if (!rocks) return 0;

        return rocks->csgTree().subtreeSignature(sourceUuid);
    }

    bool EditorVoxelWorld::bindCudaContextToThisThread() {
        if (!available) return false;

        const CUresult bound = cuCtxSetCurrent(cuda.getContext());
        if (bound != CUDA_SUCCESS) {
            LOG_ERROR("[Editor] This thread could not bind the CUDA context ({}); every CUDA call "
                      "made from it would fail.", static_cast<int>(bound));
            return false;
        }
        return true;
    }

    void EditorVoxelWorld::syncVoxelLayers(entt::registry& registry) {
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
        if (!layers || layers->empty()) return;

        std::vector<uint64_t> claimed;
        auto view = registry.view<const core::VoxelLayerComponent, const core::UUIDComponent>();
        for (const entt::entity entity : view) {
            claimed.push_back(view.get<const core::UUIDComponent>(entity).value);
        }

        std::vector<uint64_t> registered;
        registered.reserve(layers->layers().size());
        for (const auto& layer : layers->layers()) {
            if (layer) registered.push_back(layer->uuid());
        }

        const std::vector<uint64_t> collect =
            planVoxelLayerReconcile(registered, claimed, voxelizingUuid);
        if (collect.empty()) return;

        struct Orphan { uint64_t uuid; compute::svo::WorldBounds region; };
        std::vector<Orphan> orphaned;
        orphaned.reserve(collect.size());

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        const compute::svo::SvoWorldConfig config =
            svo ? svo->getWorldConfig() : compute::svo::SvoWorldConfig{};

        for (const uint64_t uuid : collect) {
            const compute::svo::VoxelLayer* layer = layers->find(uuid);
            if (!layer) continue;

            const compute::svo::VoxelLayerDesc& desc = layer->desc();
            const float sx = config.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;
            const float sy = config.getVoxelSizeY() * compute::svo::SVO_PAGE_DIM;
            const float sz = config.getVoxelSizeZ() * compute::svo::SVO_PAGE_DIM;

            compute::svo::WorldBounds region;
            region.min = { config.worldMin.x + desc.minCx * sx,
                           config.worldMin.y + desc.minCy * sy,
                           config.worldMin.z + desc.minCz * sz };
            region.max = { config.worldMin.x + (desc.maxCx + 1) * sx,
                           config.worldMin.y + (desc.maxCy + 1) * sy,
                           config.worldMin.z + (desc.maxCz + 1) * sz };

            orphaned.push_back({ uuid, region });
        }

        for (const Orphan& orphan : orphaned) {
            LOG_INFO("[Editor] Voxel layer {:016x} has no entity in the scene any more; "
                     "unregistering it and repainting its footprint. Whatever the CSG stack "
                     "says about that region takes over again.", orphan.uuid);
            layers->remove(orphan.uuid);
        }

        if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
            for (const Orphan& orphan : orphaned) rocks->markDensityDirty(orphan.region);
        }
    }

    std::string EditorVoxelWorld::layerDirectoryFor(const std::string& scenePath) {
        if (scenePath.empty()) return {};

        const std::filesystem::path scene(scenePath);
        std::filesystem::path dir = scene.parent_path();
        dir /= scene.stem().string() + ".layers";
        return dir.string();
    }

    namespace {
        std::string layerFilePath(const std::string& dir, uint64_t uuid) {
            char name[32] = {};
            std::snprintf(name, sizeof(name), "%016llx.voxel",
                          static_cast<unsigned long long>(uuid));
            return (std::filesystem::path(dir) / name).string();
        }
    }

    void EditorVoxelWorld::saveVoxelLayers(entt::registry& registry,
                                           const std::string& scenePath) {
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
        if (!layers || layers->empty()) return;

        const std::string dir = layerDirectoryFor(scenePath);
        if (dir.empty()) return;

        layerDirectory = dir;

        std::vector<uint64_t> claimed;
        auto view = registry.view<const core::VoxelLayerComponent, const core::UUIDComponent>();
        for (const entt::entity entity : view) {
            claimed.push_back(view.get<const core::UUIDComponent>(entity).value);
        }

        uint32_t written = 0, failed = 0;
        for (const auto& layer : layers->layers()) {
            if (!layer) continue;
            if (std::find(claimed.begin(), claimed.end(), layer->uuid()) == claimed.end()) continue;

            if (layer->saveTo(layerFilePath(dir, layer->uuid()))) ++written; else ++failed;
        }

        if (written || failed) {
            LOG_INFO("[Editor] Voxel layer sidecars for '{}': {} written, {} failed, into '{}'.",
                     scenePath, written, failed, dir);
        }
    }

    void EditorVoxelWorld::loadVoxelLayers(entt::registry& registry,
                                           const std::string& scenePath) {
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        if (!layers || !svo) return;

        const std::string dir = layerDirectoryFor(scenePath);
        if (dir.empty()) return;

        layerDirectory = dir;

        std::error_code error;
        if (!std::filesystem::exists(dir, error)) return;

        const uint32_t gridX = svo->getGridX();
        const uint32_t gridY = svo->getGridY();
        const uint32_t gridZ = svo->getGridZ();

        uint32_t opened = 0, missing = 0;

        auto view = registry.view<const core::VoxelLayerComponent, const core::UUIDComponent>();
        for (const entt::entity entity : view) {
            const uint64_t uuid = view.get<const core::UUIDComponent>(entity).value;

            if (view.get<const core::VoxelLayerComponent>(entity).source
                != core::VoxelLayerSource::Frozen) {
                continue;
            }

            if (layers->find(uuid)) continue;

            const std::string path = layerFilePath(dir, uuid);
            if (!std::filesystem::exists(path, error)) {
                ++missing;
                LOG_WARN("[Editor] Voxel layer {:016x} has no '{}'. The entity is in the scene "
                         "and its density is not; it will composite nothing.", uuid, path);
                continue;
            }

            auto owned = std::make_unique<compute::svo::VoxelLayer>();
            if (!owned->openFile(&cuda, path, gridX, gridY, gridZ)) continue;

            const compute::svo::VoxelLayerDesc desc = owned->desc();
            if (!layers->add(std::move(owned))) continue;
            ++opened;

            if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
                // The same footprint math the bake and the occupancy oracle use. The grid
                // pitch is uniform in X on every axis, so deriving Y and Z from
                // getVoxelSizeY/Z here put the region a whole chunk row out.
                rocks->markDensityDirty(
                    compute::svo::layerFootprintBounds(desc, svo->getWorldConfig()));
            }

            noteVoxelLayersChanged();
        }

        if (opened > 0) {
            const compute::svo::LayerTopologyStamp stamp =
                compute::svo::stampAllLayerTopology(*svo, *layers);

            LOG_INFO("[Editor] Layer topology merged into the SVO: {} page(s) stamped across "
                     "cascades 0x{:03x} (placeable 0x{:03x}) from {} sector(s); {} cell(s) were "
                     "already claimed.",
                     stamp.totalStamped(), stamp.stampedCascades, stamp.placeableCascades,
                     stamp.sectorsWalked, stamp.alreadyClaimed);

            const uint32_t gaps = stamp.layerCascades & ~stamp.placeableCascades;
            if (gaps != 0) {
                LOG_WARN("[Editor] Cascades 0x{:03x} exist in a layer's file and were not "
                         "stamped -- those cascades are dormant in this build. The renderer's "
                         "walk up the tree has nothing to find there.", gaps);
            }

            if (stamp.unplaceable > 0) {
                LOG_WARN("[Editor] {} stamped page(s) could not be placed in this world.",
                         stamp.unplaceable);
            }
        }

        if (opened || missing) {
            LOG_INFO("[Editor] Voxel layer sidecars for '{}': {} opened, {} missing, from '{}'. "
                     "No density has been read -- the streamer faults sectors in by radius.",
                     scenePath, opened, missing, dir);
        }
    }

    void EditorVoxelWorld::noteVoxelLayersChanged() {
        compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer();
        compute::svo::VirtualGeometryManager* geometry = rm ? rm->geometry() : nullptr;
        if (geometry) geometry->vista().invalidate();
    }

    void EditorVoxelWorld::cancelVoxelize() {
        if (!voxelizeTask.isRunning() && drainStage == VoxelizeDrain::Idle) return;

        if (drainStage != VoxelizeDrain::Idle) {
            LOG_WARN("[Editor] The bake of layer {:016x} is already publishing; cancelling now "
                     "would leave half its pages stamped. Letting it finish.", voxelizingUuid);
            return;
        }

        LOG_INFO("[Editor] Voxelize cancelled at {:.0f}%. Nothing was written to the world; the "
                 "layer the bake was streaming into is dropped whole.",
                 100.0f * voxelizeProgressState.fraction());

        voxelizeTask.cancel();

        voxelizeComplete     = nullptr;
        voxelizingUuid       = 0;
        voxelizingSourceUuid = 0;
    }

    void EditorVoxelWorld::abandonVoxelize(const char* reason) {
        pendingLayer.reset();

        voxelizeComplete     = nullptr;
        voxelizingUuid       = 0;
        voxelizingSourceUuid = 0;
        voxelizeSourceSignature = 0;
        drainStage = VoxelizeDrain::Idle;
        drainCursor = compute::svo::LayerTopologyStampCursor{};

        voxelizeProgressState.finish(false, reason);
    }

    void EditorVoxelWorld::watchVoxelizeSource() {
        if (voxelizingSourceUuid == 0 || voxelizeSourceSignature == 0) return;

        const uint64_t live = sourceSignature(voxelizingSourceUuid);
        if (live == 0 || live == voxelizeSourceSignature) return;

        LOG_WARN("[Editor] The CSG under layer {:016x} changed while it was baking, so the bake "
                 "in flight describes a shape that no longer exists. Cancelling it at {:.0f}% "
                 "rather than freezing a stale one.",
                 voxelizingSourceUuid, 100.0f * voxelizeProgressState.fraction());

        voxelizeTask.cancel();

        voxelizeComplete     = nullptr;
        voxelizingUuid       = 0;
        voxelizingSourceUuid = 0;
    }

    bool EditorVoxelWorld::settleVoxelize(const compute::svo::OfflineVoxelizeResult& result) {
        compute::svo::SvoManager*         svo    = simEngine.getSvoManager();
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
        if (!svo || !layers || !pendingLayer) return false;

        const uint64_t live = sourceSignature(voxelizingSourceUuid);
        if (live != 0 && voxelizeSourceSignature != 0 && live != voxelizeSourceSignature) {
            LOG_WARN("[Editor] The CSG under layer {:016x} changed while it baked; the finished "
                     "layer describes a shape the scene no longer has, so it is discarded "
                     "rather than published.", voxelizingSourceUuid);
            return false;
        }

        pendingLayer->desc().storage = result.storage;

        compute::svo::VoxelLayer* owned = layers->add(std::move(pendingLayer));
        pendingLayer.reset();
        if (!owned) return false;

        if (!compute::svo::beginLayerTopologyStamp(*svo, *owned, drainCursor)) {
            LOG_ERROR("[Editor] The baked layer could not be stamped into this world's page "
                      "tables, so nothing would ever find its density. Unregistering it rather "
                      "than leaving a layer the compositor walks and the renderer cannot reach.");
            layers->remove(owned->uuid());
            return false;
        }

        drainStats = result.stats;
        drainTicks = 0;
        drainStage = VoxelizeDrain::Stamping;

        voxelizeProgressState.beginPhase(voxelizeBakePhases, voxelizeBakePhases + 1,
                                         "Publishing baked pages");
        return true;
    }

    void EditorVoxelWorld::drainVoxelizeStamp() {
        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        if (!svo) {
            abandonVoxelize("The world went away while the bake was publishing");
            return;
        }

        compute::svo::stampLayerTopologySlice(*svo, drainCursor, kStampSectorsPerFrame);
        ++drainTicks;

        voxelizeProgressState.setPhaseFraction(drainCursor.fraction());

        if (!drainCursor.done()) return;

        const compute::svo::LayerTopologyStamp& stamp = drainCursor.stamp;

        LOG_INFO("[Editor] Baked layer topology merged: {} page(s) stamped, {} already claimed, "
                 "over {} sector(s) -- sliced across {} frame(s) at {} sector(s) per frame, so no "
                 "frame carried the whole walk.",
                 stamp.totalStamped(), stamp.alreadyClaimed, stamp.sectorsWalked,
                 drainTicks, kStampSectorsPerFrame);

        if (const uint32_t gaps = stamp.layerCascades & ~stamp.placeableCascades) {
            LOG_WARN("[Editor] Cascades 0x{:03x} of the baked layer could not be placed in this "
                     "world -- those cascades are dormant in this build, and the renderer's walk "
                     "up the tree has nothing to find there.", gaps);
        }

        if (stamp.unplaceable > 0) {
            LOG_WARN("[Editor] {} baked page(s) could not be placed in this world.",
                     stamp.unplaceable);
        }

        if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
            rocks->markDensityDirty(
                compute::svo::pageBoxWorldBounds(svo->getWorldConfig(), 0,
                                                 pendingFootprint.box[0]));
        }

        noteVoxelLayersChanged();

        // The encoder's own answer, read back through the same VoxelLayer::stats() the
        // outliner's compression bar reads. The "complete" line below reports what the bake
        // streamed; this reports what the layer is holding, and they are different queries.
        if (compute::svo::VoxelLayerRegistry* registry = simEngine.getVoxelLayers()) {
            if (const compute::svo::VoxelLayer* baked = registry->find(voxelizingUuid)) {
                const compute::svo::VoxelLayerStats st = baked->stats();
                const uint64_t raw = st.totalChunks * compute::svo::rawBytesPerChunk();

                LOG_INFO("[Editor] Layer {:016x} storage: {} -- {:.2f} MiB over {} chunk(s), "
                         "against {:.2f} MiB raw ({:.0f}% of raw).",
                         voxelizingUuid,
                         compute::svo::toString(baked->storageMode()),
                         st.storedBytes / (1024.0 * 1024.0), st.totalChunks,
                         raw / (1024.0 * 1024.0),
                         raw > 0 ? 100.0 * (double)st.storedBytes / (double)raw : 0.0);
            }
        }

        VoxelizeOutcome outcome;
        outcome.sourceUuid    = voxelizingSourceUuid;
        outcome.voxelizedUuid = voxelizingUuid;

        auto done = std::move(voxelizeComplete);

        LOG_INFO("[Editor] Voxelize complete: source layer {:016x} is now the codec-backed layer "
                 "{:016x}. {} sectors, {} pages [{}], {:.2f} MiB, streamed into the layer as it "
                 "was encoded.",
                 outcome.sourceUuid, outcome.voxelizedUuid, drainStats.sectorsEncoded,
                 drainStats.totalWritten(),
                 compute::svo::formatPerCascade(drainStats.written),
                 drainStats.bytes / (1024.0 * 1024.0));

        voxelizeComplete        = nullptr;
        voxelizingUuid          = 0;
        voxelizingSourceUuid    = 0;
        voxelizeSourceSignature = 0;
        drainStage  = VoxelizeDrain::Idle;
        drainCursor = compute::svo::LayerTopologyStampCursor{};
        drainTicks  = 0;

        voxelizeProgressState.finish(true, "Baked");

        if (done) done(outcome);
    }

    void EditorVoxelWorld::tickVoxelize() {
        if (drainStage == VoxelizeDrain::Stamping) {
            drainVoxelizeStamp();
            return;
        }

        compute::svo::OfflineVoxelizeResult result;
        if (!voxelizeTask.poll(result)) {
            if (voxelizeTask.isRunning()) watchVoxelizeSource();
            return;
        }

        if (!result.ok) {
            if (voxelizingUuid != 0) {
                LOG_ERROR("[Editor] The bake of layer {:016x} did not complete; the layer it was "
                          "streaming into is dropped whole and the CSG stack still describes the "
                          "region.", voxelizingSourceUuid);
            }
            abandonVoxelize("The bake did not complete");
            return;
        }

        if (voxelizingUuid == 0 || !voxelizeComplete) {
            LOG_INFO("[Editor] A completed bake arrived after the request was cancelled; "
                     "dropping the {:.2f} MiB layer it filled.",
                     result.stats.bytes / (1024.0 * 1024.0));
            abandonVoxelize("Cancelled");
            return;
        }

        if (!settleVoxelize(result)) {
            abandonVoxelize("The baked layer could not be published");
            return;
        }
    }

    void EditorVoxelWorld::updateTerrain() {
        if (!terrainRequested()) return;

        if (terrainReady) {
            if (!replayPending && !loggedWaitingForTerrain) return;
            if (loggedWaitingForTerrain) {
                LOG_INFO("[Editor] Terrain is up; replaying rocks authored before it.");
                loggedWaitingForTerrain = false;
            }
            return;
        }

        if (voxelisationStarted) return;

        if (heightmapTex) {
            dispatchVoxelisation(settings.heightmapWidth, settings.heightmapHeight);
            return;
        }

        if (!heightmapHandle) return;

        if (heightmapHandle->state == core::AssetState::Failed) {
            if (!warnedNoHeightmap) {
                LOG_ERROR("[Editor] Heightmap '{}' could not be loaded. The world stays empty; "
                          "edits still work and restore to air.", settings.heightmapUri);
                warnedNoHeightmap = true;
            }
            terrainFailed = true;
            heightmapHandle.reset();
            return;
        }

        if (heightmapHandle->state != core::AssetState::Ready) return;

        rhi::gpuTexture* texture = heightmapHandle->texture.get();
        if (!texture) {
            LOG_ERROR("[Editor] Heightmap reported Ready with no texture; voxelisation skipped. "
                      "The world stays empty and remains editable.");
            terrainFailed = true;
            heightmapHandle.reset();
            return;
        }

        const bool imported = cuda.importDx12TextureAndSurface(
            texture->getSharedHandle(),
            texture->getAllocationSize(),
            texture->getWidth(),
            texture->getHeight(),
            texture->getMipLevels(),
            texture->getFormat(),
            &heightmapExtMem,
            &heightmapMipArray,
            &heightmapTex,
            &heightmapSurface);

        if (!imported) {
            LOG_ERROR("[Editor] CUDA import of the heightmap failed; the voxel world stays empty "
                      "and remains editable.");
            terrainFailed = true;
            heightmapHandle.reset();
            return;
        }

        dispatchVoxelisation(texture->getWidth(), texture->getHeight());

        heightmapHandle.reset();
    }

    void EditorVoxelWorld::dispatchVoxelisation(uint32_t width, uint32_t height) {
        compute::svo::SvoManager* svo       = simEngine.getSvoManager();
        compute::svo::Voxelizer*  voxelizer = simEngine.getVoxelizer();
        if (!svo || !voxelizer || !heightmapTex) return;

        const compute::svo::SvoWorldConfig config = svo->getWorldConfig();

        compute::svo::VoxelizeOptions opts{};
        opts.worldMinX = config.worldMin.x;
        opts.worldMinY = config.worldMin.y;
        opts.worldMinZ = config.worldMin.z;
        opts.worldMaxX = config.worldMax.x;
        opts.worldMaxZ = config.worldMax.z;

        opts.worldMaxY = config.worldMin.y + settings.terrainHeightMetres;
        opts.heightmapWidth  = width;
        opts.heightmapHeight = height;

        LOG_INFO("[Editor] Voxelising the terrain...");

        voxelizer->voxelizeHeightmap(heightmapTex, opts, [this]() {
            CUDA_CHECK(cuStreamSynchronize(cuda.getAsyncStream()));
            replayPending = true;
            terrainReady  = true;
            LOG_INFO("[Editor] Terrain voxelised - voxel editing is live.");
        });

        voxelisationStarted = true;
    }

    template <typename Component, typename SameFn, typename DispatchFn, typename StoreFn>
    void EditorVoxelWorld::reconcileModifier(entt::registry& registry,
                                             compute::svo::ModifierShape shape,
                                             SameFn&& same, DispatchFn&& dispatch, StoreFn&& store) {
        auto view = registry.view<Component, core::transform, core::UUIDComponent>();

        for (const entt::entity entity : view) {
            const auto& component = view.get<Component>(entity);
            auto&       xf        = view.get<core::transform>(entity);
            const uint64_t key    = view.get<core::UUIDComponent>(entity).value;

            if (key == core::EngineContext::kDebugRockKey) continue;

            if (registry.all_of<core::VoxelNodeComponent>(entity)) continue;

            auto it = placed.find(key);
            const bool isNew = (it == placed.end());

            const bool changed = isNew || replayPending
                              || it->second.shape != shape
                              || !same(it->second, component)
                              || !sameFloat3(it->second.position, xf.position)
                              || !sameFloat3(it->second.rotation, xf.rotation)
                              || !sameFloat3(it->second.scale,    xf.scale);

            if (changed) {
                xf.currentMatrix = xf.getMatrix();

                if (!dispatch(key, component, xf)) {
                    if (it != placed.end()) it->second.seen = true;
                    continue;
                }

                AppliedRock& applied = placed[key];
                applied.shape    = shape;
                store(applied, component);
                applied.position = xf.position;
                applied.rotation = xf.rotation;
                applied.scale    = xf.scale;
                applied.seen     = true;
            } else {
                it->second.seen = true;
            }
        }
    }

    void EditorVoxelWorld::syncRocks(entt::registry& registry) {
        if (!isWorldReady()) {
            if (!loggedWaitingForTerrain) {
                const auto pending = registry.view<core::VoxelRockComponent>().size()
                                   + registry.view<core::VoxelSphereComponent>().size();
                if (pending > 0) {
                    LOG_INFO("[Editor] {} voxel modifier(s) are waiting for the terrain to finish voxelising.",
                             static_cast<uint32_t>(pending));
                    loggedWaitingForTerrain = true;
                }
            }
            return;
        }

        if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
            const auto worldSettings = core::SceneSerializer::voxelSettingsOf(registry);
            rocks->setCsgTree(registry, compute::svo::csgContextFromSettings(worldSettings));

            rocks->applyCsgEdits(cuda.getAsyncStream());
        }

        if (compute::svo::CoarsePager* coarse = simEngine.getCoarsePager()) {
            const auto worldSettings = core::SceneSerializer::voxelSettingsOf(registry);
            coarse->setCsgTree(registry, compute::svo::csgContextFromSettings(worldSettings));
        }

        for (auto& entry : placed) entry.second.seen = false;

        reconcileModifier<core::VoxelRockComponent>(
            registry, compute::svo::ModifierShape::Rock,
            [](const AppliedRock& a, const core::VoxelRockComponent& c) { return sameRock(a.rock, c); },
            [this](uint64_t key, const core::VoxelRockComponent& c, const core::transform& xf) {
                return simEngine.applyRockModifier(key, c, xf);
            },
            [](AppliedRock& a, const core::VoxelRockComponent& c) { a.rock = c; });

        reconcileModifier<core::VoxelSphereComponent>(
            registry, compute::svo::ModifierShape::Sphere,
            [](const AppliedRock& a, const core::VoxelSphereComponent& c) { return sameSphere(a.sphere, c); },
            [this](uint64_t key, const core::VoxelSphereComponent& c, const core::transform& xf) {
                return simEngine.applySphereModifier(key, c, xf);
            },
            [](AppliedRock& a, const core::VoxelSphereComponent& c) { a.sphere = c; });

        reconcileModifier<core::VoxelCaveComponent>(
            registry, compute::svo::ModifierShape::Cave,
            [](const AppliedRock& a, const core::VoxelCaveComponent& c) { return sameCave(a.cave, c); },
            [this](uint64_t key, const core::VoxelCaveComponent& c, const core::transform& xf) {
                return simEngine.applyCaveModifier(key, c, xf);
            },
            [](AppliedRock& a, const core::VoxelCaveComponent& c) { a.cave = c; });

        for (auto it = placed.begin(); it != placed.end(); ) {
            if (it->second.seen) {
                ++it;
                continue;
            }
            simEngine.removeRockModifier(it->first);
            it = placed.erase(it);
        }

        replayPending = false;
    }

    void EditorVoxelWorld::clearRocks() {
        if (!available) return;

        simEngine.clearAllRockModifiers();
        placed.clear();
    }

    bool EditorVoxelWorld::ensureGlobalCanvas() {
        // Heightmaps are disabled engine-wide. Everything downstream of this -- sculpting,
        // the layer stack, the 2.5D fallback -- is reached through here and is therefore
        // off with it. See ARCHITECTURE_ROADMAP.md, "the heightmap purge".
        return false;
    }

    bool EditorVoxelWorld::canSculpt() const {
        if (!available) return false;
        const compute::svo::SvoManager* svo = simEngine.getSvoManager();
        if (!svo) return false;

        const compute::svo::TerrainCanvas* canvas = svo->getTerrainCanvas();
        return canvas && canvas->isReady();
    }

    bool EditorVoxelWorld::sculptAlongRay(const DirectX::XMFLOAT3& origin,
                                          const DirectX::XMFLOAT3& dir,
                                          float radius, float strength) {
        if (!available) return false;

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        compute::svo::TerrainCanvas* canvas = svo ? svo->getTerrainCanvas() : nullptr;
        if (!canvas || !canvas->isReady()) return false;

        DirectX::XMFLOAT3 hit{};
        if (!canvas->raycast(origin.x, origin.y, origin.z, dir.x, dir.y, dir.z, &hit)) {
            return false;
        }

        return canvas->sculpt(hit.x, hit.z, radius, strength, cuda.getMainStream());
    }

    void EditorVoxelWorld::captureSculptInto(entt::registry& registry) {
        if (!available) return;

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        compute::svo::TerrainCanvas* canvas = svo ? svo->getTerrainCanvas() : nullptr;
        if (!canvas) return;

        core::SculptLayerData data;
        if (!canvas->captureSculpt(data)) {
            registry.ctx().insert_or_assign(core::SculptLayerData{});
            return;
        }

        registry.ctx().insert_or_assign(std::move(data));
    }

    void EditorVoxelWorld::replaySculptFrom(entt::registry& registry) {
        core::SculptLayerData* data = registry.ctx().find<core::SculptLayerData>();
        if (!data || data->replayed) return;

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        compute::svo::TerrainCanvas* canvas = svo ? svo->getTerrainCanvas() : nullptr;
        if (!canvas || !canvas->isReady()) return;

        data->replayed = true;

        canvas->restoreSculpt(*data, cuda.getMainStream());
    }

    CUtexObject EditorVoxelWorld::resolveLayerTexture(const core::VoxelHeightmapComponent& layer) {
        if (layer.heightmapUri.empty() || !assets || !rendererReady) return 0;

        ResolvedHeightmap& entry = layerTextures[layer.heightmapUri];
        entry.seen = true;

        if (entry.tex)    return entry.tex;
        if (entry.failed) return 0;

        if (!entry.handle) {
            entry.handle = assets->loadHeightmapAsync(layer.heightmapUri,
                                                      layer.heightmapWidth,
                                                      layer.heightmapHeight);
            if (!entry.handle) {
                entry.failed = true;
                LOG_ERROR("[Editor] Terrain layer '{}' could not be requested; it composites "
                          "as a flat plane.", layer.heightmapUri);
                return 0;
            }
        }

        if (entry.handle->state == core::AssetState::Failed) {
            LOG_ERROR("[Editor] Terrain layer '{}' failed to load; it composites as a flat plane.",
                      layer.heightmapUri);
            entry.failed = true;
            entry.handle.reset();
            return 0;
        }

        if (entry.handle->state != core::AssetState::Ready) return 0;

        rhi::gpuTexture* texture = entry.handle->texture.get();
        if (!texture) {
            LOG_ERROR("[Editor] Terrain layer '{}' reported Ready with no texture.",
                      layer.heightmapUri);
            entry.failed = true;
            entry.handle.reset();
            return 0;
        }

        const bool imported = cuda.importDx12TextureAndSurface(
            texture->getSharedHandle(),
            texture->getAllocationSize(),
            texture->getWidth(),
            texture->getHeight(),
            texture->getMipLevels(),
            texture->getFormat(),
            &entry.extMem,
            &entry.mipArray,
            &entry.tex,
            &entry.surface);

        if (!imported) {
            LOG_ERROR("[Editor] CUDA import of terrain layer '{}' failed; it composites as a "
                      "flat plane.", layer.heightmapUri);
            entry.failed = true;
            entry.handle.reset();
            entry.tex = 0;
            return 0;
        }

        LOG_INFO("[Editor] Terrain layer '{}' resolved ({}x{}).",
                 layer.heightmapUri, texture->getWidth(), texture->getHeight());
        return entry.tex;
    }

    void EditorVoxelWorld::releaseLayerTextures() {
        for (auto& [uri, entry] : layerTextures) {
            if (entry.tex)      { cuTexObjectDestroy(entry.tex);            entry.tex      = 0; }
            if (entry.surface)  { cuSurfObjectDestroy(entry.surface);       entry.surface  = 0; }
            if (entry.mipArray) { cuMipmappedArrayDestroy(entry.mipArray);  entry.mipArray = nullptr; }
            if (entry.extMem)   { cuDestroyExternalMemory(entry.extMem);    entry.extMem   = nullptr; }
            entry.handle.reset();
        }
        layerTextures.clear();
        appliedLayers.clear();
    }

    void EditorVoxelWorld::syncTerrainLayers(entt::registry& registry) {
        if (!ensureGlobalCanvas()) return;

        compute::svo::SvoManager*   svo    = simEngine.getSvoManager();
        compute::svo::TerrainCanvas* canvas = svo ? svo->getTerrainCanvas() : nullptr;
        if (!canvas) return;

        const compute::svo::SvoWorldConfig config = svo->getWorldConfig();
        const uint32_t canvasRes = canvas->resolution();

        for (auto& [uri, entry] : layerTextures)  entry.seen = false;
        for (auto& [key, applied] : appliedLayers) applied.seen = false;

        std::vector<compute::svo::TerrainLayer> stack;
        compute::svo::BakeRect dirty;
        bool changed = false;

        auto view = registry.view<core::VoxelHeightmapComponent, core::UUIDComponent>();
        for (const entt::entity entity : view) {
            const auto&    component = view.get<core::VoxelHeightmapComponent>(entity);
            const uint64_t key       = view.get<core::UUIDComponent>(entity).value;

            const CUtexObject tex = resolveLayerTexture(component);
            const compute::svo::BakeRect rect =
                compute::svo::collectHeightmapBakeRect(config, canvasRes, component);

            compute::svo::TerrainLayer layer;
            layer.stableId   = key;
            layer.layerOrder = component.layerOrder;
            layer.tex        = tex;
            layer.rect       = rect;

            layer.params.minX        = component.footprintMin.x;
            layer.params.minZ        = component.footprintMin.z;
            layer.params.maxX        = component.footprintMax.x;
            layer.params.maxZ        = component.footprintMax.z;
            layer.params.amplitude   = component.amplitude;
            layer.params.baseHeight  = component.baseHeight;
            layer.params.blendRadius = component.blendRadius;
            layer.params.blendOp     = component.blendOp;
            layer.params.hasTexture  = (tex != 0) ? 1u : 0u;
            layer.params.materialId  = component.materialId;

            stack.push_back(layer);

            auto it = appliedLayers.find(key);
            const bool isNew = (it == appliedLayers.end());

            const bool layerChanged = isNew
                                   || it->second.tex != tex
                                   || !sameHeightmapLayer(it->second.authored, component);

            if (layerChanged) {
                if (!isNew) dirty.unionWith(it->second.rect);
                dirty.unionWith(rect);
                changed = true;
            }

            AppliedTerrainLayer& applied = appliedLayers[key];
            applied.authored = component;
            applied.tex      = tex;
            applied.rect     = rect;
            applied.seen     = true;
        }

        for (auto it = appliedLayers.begin(); it != appliedLayers.end(); ) {
            if (it->second.seen) { ++it; continue; }
            dirty.unionWith(it->second.rect);
            changed = true;
            it = appliedLayers.erase(it);
        }

        for (auto it = layerTextures.begin(); it != layerTextures.end(); ) {
            if (it->second.seen) { ++it; continue; }

            ResolvedHeightmap& entry = it->second;
            if (entry.tex)      cuTexObjectDestroy(entry.tex);
            if (entry.surface)  cuSurfObjectDestroy(entry.surface);
            if (entry.mipArray) cuMipmappedArrayDestroy(entry.mipArray);
            if (entry.extMem)   cuDestroyExternalMemory(entry.extMem);
            it = layerTextures.erase(it);
        }

        if (!changed) return;

        canvas->setLayers(std::move(stack));

        compute::svo::BakeRect rebuild = dirty;
        rebuild.dilate(1);
        rebuild.clipToCanvas(canvasRes);

        canvas->recomposite(rebuild, cuda.getMainStream());

        LOG_TRACE("[Editor] Terrain canvas recomposited over {}x{} texels ({} layer(s)).",
                  rebuild.width(), rebuild.height(),
                  static_cast<uint32_t>(canvas->layers().size()));
    }

    void EditorVoxelWorld::clearVoxelWorld(entt::registry& registry) {
        if (!available) return;

        simEngine.clearVoxelWorld();

        if (terrainRequested() && heightmapTex) {
            voxelisationStarted = false;
            terrainReady        = false;
        }

        placed.clear();
        replayPending = true;

        LOG_INFO("[Editor] Voxel world cleared. Re-dispatching {} modifier(s) from the scene.",
                 static_cast<uint32_t>(registry.view<core::VoxelRockComponent>().size()
                                     + registry.view<core::VoxelSphereComponent>().size()));

        update(registry);
    }

    std::string EditorVoxelWorld::dumpDebugDiagnostics() {
        namespace fs = std::filesystem;

        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm local{};
        localtime_s(&local, &now);

        char stamp[32] = {};
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &local);

        const fs::path dir = fs::path("logs") / "diagnostics" / stamp;
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (ec) {
            LOG_ERROR("[Diagnostics] Could not create {}: {}", dir.string(), ec.message());
            return {};
        }

        std::ofstream summary(dir / "summary.txt");
        if (!summary) {
            LOG_ERROR("[Diagnostics] Could not write into {}", dir.string());
            return {};
        }
        summary << "Paging diagnostics -- " << stamp << "\n\n";

        if (ctx && ctx->queryDensityArenaMetrics) {
            const core::DensityArenaMetrics m = ctx->queryDensityArenaMetrics();
            summary << "[density]\n"
                    << "available      " << (m.available ? "yes" : "no") << "\n"
                    << "liveCascades   " << m.liveCascades << "\n"
                    << "slots          " << m.slotsInUse << " / " << m.slotCount
                    << "  (free " << m.freeSlots << ")\n"
                    << "pinned         " << m.pinnedSlots << "\n"
                    << "ghosts         " << m.ghostSlots << "\n"
                    << "acquireFails   " << m.acquireFailures << "\n"
                    << "evictions      " << m.evictions << "\n"
                    << "brokenChains   " << (m.mipChainsChecked
                                             ? std::to_string(m.brokenMipChains)
                                             : std::string("not checked")) << "\n\n";

            // No slots column. No level has a capacity of its own, and the number this used
            // to print was the level ADDRESS SPACE being read as a limit.
            summary << "[levels] lod,live,resident,pinned,groups,chunksPerGroup,fills,blends,"
                       "evictions,poolFull\n";
            for (uint32_t lod = 0; lod < core::DensityArenaMetrics::kCascades; ++lod) {
                const core::DensityCascadeResidency& c = m.cascade[lod];
                summary << lod << "," << (c.live ? 1 : 0) << "," << c.inUse << "," << c.pinned
                        << "," << c.groups << "," << c.chunksPerGroup << "," << c.fills
                        << "," << c.layerBlends << "," << c.evictions << "," << c.arenaFull << "\n";
            }
            summary << "\n";
        }

        if (ctx && ctx->queryDensityArenaSlots) {
            std::vector<core::DensityArenaSlot> slots;
            ctx->queryDensityArenaSlots(slots);

            std::ofstream out(dir / "density_slots.csv");
            out << "index,lod,kind,macroIdx,cx,cy,cz,pins,locked,age\n";
            for (size_t i = 0; i < slots.size(); ++i) {
                const core::DensityArenaSlot& s = slots[i];
                const char* kind = s.kind == core::DensitySlotKind::Free           ? "free"
                                 : s.kind == core::DensitySlotKind::GhostNeighbour ? "ghost"
                                                                                   : "resident";
                out << i << "," << static_cast<uint32_t>(s.lod) << "," << kind << ","
                    << s.macroIdx << "," << s.cx << "," << s.cy << "," << s.cz << ","
                    << s.pins << "," << (s.locked ? 1 : 0) << "," << s.age << "\n";
            }
            summary << "[files] density_slots.csv  " << slots.size() << " slot(s)\n";
        }

        if (ctx && ctx->queryGeometryCacheBlocks) {
            std::vector<core::GeometryCacheBlock> blocks;
            ctx->queryGeometryCacheBlocks(blocks);

            std::ofstream out(dir / "geometry_blocks.csv");
            out << "macroIdx,cx,cy,cz,lod,state,elements,capacity,bytes,usedBytes,generation\n";
            for (const core::GeometryCacheBlock& b : blocks) {
                const char* state = b.state == core::GeometryCacheState::Empty    ? "empty"
                                  : b.state == core::GeometryCacheState::Baking   ? "baking"
                                  : b.state == core::GeometryCacheState::Resident ? "resident"
                                                                                  : "stale";
                out << b.macroIdx << "," << b.cx << "," << b.cy << "," << b.cz << ","
                    << static_cast<uint32_t>(b.lod) << "," << state << "," << b.elements << ","
                    << b.capacity << "," << b.bytes << "," << b.usedBytes << ","
                    << b.generation << "\n";
            }
            summary << "[files] geometry_blocks.csv  " << blocks.size() << " block(s)\n";
        }

        if (const compute::svo::DensityPager* pager = simEngine.getDensityPager()) {
            const std::vector<uint32_t>& packed = pager->lastVisiblePacked();

            std::ofstream out(dir / "pageid_requests.csv");
            out << "packed,valid,lod,chunk\n";
            for (uint32_t v : packed) {
                out << v << "," << (core::pageIdIsValid(v) ? 1 : 0) << ","
                    << core::pageIdLod(v) << "," << core::pageIdChunk(v) << "\n";
            }

            const uint32_t* byLod = pager->visibleByLod();
            summary << "\n[pageid] lod,requests\n";
            for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                summary << lod << "," << byLod[lod] << "\n";
            }
            summary << "[files] pageid_requests.csv  " << packed.size() << " request(s)\n";
        }

        if (const compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
            const compute::svo::VoxelStreamingStats& st = streamer->stats();
            summary << "\n[streamer]\n"
                    << "residentChunks    " << st.residentChunks << "\n"
                    << "desiredChunks     " << st.desiredChunks << "\n"
                    << "activeLoadRadius  " << st.activeLoadRadius << "\n"
                    << "prefetchRequested " << st.prefetchRequested << "\n"
                    << "prefetchLoaded    " << st.prefetchLoaded << "\n"
                    << "visibleRequested  " << st.visibleRequested << "\n"
                    << "visibleLoaded     " << st.visibleLoaded << "\n";
        }

        summary.flush();

        const std::string written = fs::absolute(dir).string();
        LOG_INFO("[Diagnostics] Snapshot written to {}", written);
        return written;
    }

    // ---- the toroidal clipmap snapshot -----------------------------------------------

    bool EditorVoxelWorld::snapshotToroidalCache(ToroidalCacheView& out) const {
        out = ToroidalCacheView{};

        if (!available) return false;

        const compute::streaming::StreamingManager* sm = simEngine.getStreamingManager();
        const compute::svo::SvoManager* svo = simEngine.getSvoManager();
        if (!sm || !svo) return false;

        const compute::svo::SvoWorldConfig world = svo->getWorldConfig();

        // X-UNIFORM. getVoxelSizeY is not the grid pitch, and using it here would put every
        // box a whole chunk row off on Y -- which is exactly the misalignment this view is
        // meant to detect, manufactured by the view itself. See [[world-grid-is-x-uniform]].
        const float chunkSpan = world.getVoxelSizeX() * static_cast<float>(compute::svo::SVO_PAGE_DIM);
        if (!(chunkSpan > 0.0f)) return false;

        out.worldMin   = world.worldMin;
        out.chunkSpan  = chunkSpan;
        out.sectorEdge = compute::svo::kSectorEdge;

        sm->cameraChunk(out.cameraChunk[0], out.cameraChunk[1], out.cameraChunk[2]);

        // BOTH CLIPMAPS. Taking the ring's snapshot alone is what made a fully resident
        // window read as empty: the compressed container is a cache, and it is dropped for
        // three reasons that say nothing about whether the density is there. See
        // StreamingManager::snapshotStreamingWindows.
        std::vector<compute::streaming::StreamingWindowSnapshot> windows;
        std::vector<compute::streaming::StreamingCellSnapshot>   cells;
        sm->snapshotStreamingWindows(windows, cells);

        out.cascades = static_cast<uint32_t>(windows.size());
        out.windows.reserve(windows.size());

        for (const compute::streaming::StreamingWindowSnapshot& window : windows) {
            ToroidalWindowRow row;
            row.lod        = window.lod;
            row.originSx   = window.originSx;
            row.originSy   = window.originSy;
            row.originSz   = window.originSz;
            row.dimSectors = window.dimSectors;
            row.populated  = window.withContainer;
            row.bytes      = window.bytes;

            row.cells          = window.cells;
            row.answered       = window.answered;
            row.resident       = window.resident;
            row.withContainer  = window.withContainer;
            row.residentChunks = window.residentChunks;
            row.bakedChunks    = window.bakedChunks;

            // The cascade's whole sector grid, so the flat view can draw the window against
            // everything that exists rather than only against itself. Sectors, rounded UP:
            // a cascade 5 units across still has the sector that contains unit 4.
            const compute::svo::CoarseGrid units =
                compute::svo::coarseGridFor(world.gridX, world.gridY, world.gridZ, window.lod);

            const uint32_t sectorEdge = compute::svo::kSectorEdge;
            row.sectorGridX = (units.x + sectorEdge - 1u) / sectorEdge;
            row.sectorGridY = (units.y + sectorEdge - 1u) / sectorEdge;
            row.sectorGridZ = (units.z + sectorEdge - 1u) / sectorEdge;

            // The camera in THIS cascade's sectors. floorDiv twice, never a shift: the
            // camera goes negative outside the world and an arithmetic shift would fold
            // chunk -1 and chunk 0 into one cell, putting the readout half a sector out
            // exactly where the window is hardest to judge by eye.
            const int32_t span = static_cast<int32_t>(compute::svo::coarseGroupSpan(window.lod));
            const int32_t edge = static_cast<int32_t>(compute::svo::kSectorEdge);

            const auto sectorOf = [&](int32_t chunk) {
                const int32_t unit = compute::svo::clipFloorTo(chunk, span) / span;
                return compute::svo::clipFloorTo(unit, edge) / edge;
            };
            row.cameraSx = sectorOf(out.cameraChunk[0]);
            row.cameraSy = sectorOf(out.cameraChunk[1]);
            row.cameraSz = sectorOf(out.cameraChunk[2]);

            out.windows.push_back(row);
        }

        // BUDGETED, and the overflow is REPORTED. Silently truncating would draw a partial
        // clipmap that is indistinguishable from a partially filled one -- which is the
        // single thing this view must never be ambiguous about.
        const size_t budget = renderer::kMaxDebugBoxes > out.windows.size()
                            ? renderer::kMaxDebugBoxes - out.windows.size()
                            : 0;

        out.cells.reserve(std::min(budget, cells.size()));

        for (const compute::streaming::StreamingCellSnapshot& cell : cells) {
            if (out.cells.size() >= budget) { ++out.droppedCells; continue; }

            ToroidalCellRow row;
            row.lod         = cell.lod;
            row.sx          = cell.sx;
            row.sy          = cell.sy;
            row.sz          = cell.sz;
            row.sectorIndex = cell.sectorIndex;
            row.key         = cell.key;
            row.bytes       = cell.bytes;
            row.chunks      = cell.chunks;

            row.answered       = cell.answered;
            row.hasContainer   = cell.hasContainer;
            row.occupancy      = cell.occupancy;
            row.residentChunks = cell.residentChunks;

            out.cells.push_back(row);
        }

        out.available = true;
        return true;
    }

}
