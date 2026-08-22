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
#include "compute/streaming/voxelPacket.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/voxelStreamer.h"
#include "compute/svo/voxelizer.h"
#include "scene/camera.h"
#include "core/debugRegistry.h"
#include "core/debugVariable.h"
#include "core/engineContext.h"
#include "core/logger.h"
#include "scene/sceneSerializer.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "core/pageIdFeedback.h"
#include "core/renderContracts.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>

using namespace DirectX;

namespace {

    // ==========================================================================
    // WORLD LAYOUT
    //
    // Authored, not hardcoded. It used to be six constants and a heightmap URI
    // right here, dispatched unconditionally at startup -- so every scene opened
    // onto the same mountain whether or not it wanted one, and there was no way
    // to express a world that did not. The description now travels with the
    // document (core::GlobalVoxelSettings, written into the .scene file) and the
    // defaults describe an EMPTY world.
    //
    // The grid still has to agree between the editor and the game for a given
    // scene: rock transforms are stored in world metres, and two different
    // configs put the same rock in two different chunks -- the authored file
    // correct and both views of it wrong. Carrying the config in the file rather
    // than in two sets of constants is what now makes them agree by construction.
    // ==========================================================================

    /// The scene grid must be at least this many chunks bigger than nothing, and
    /// its extent non-degenerate, before the SVO is asked to allocate for it.
    bool settingsAreSane(const core::GlobalVoxelSettings& s) {
        const bool gridOk = s.gridX >= core::kVoxelGridMin && s.gridX <= core::kVoxelGridMax
                         && s.gridY >= core::kVoxelGridMin && s.gridY <= core::kVoxelGridMax
                         && s.gridZ >= core::kVoxelGridMin && s.gridZ <= core::kVoxelGridMax;

        const bool spanOk = (s.worldMax.x - s.worldMin.x) >= core::kVoxelWorldSpanMin
                         && (s.worldMax.y - s.worldMin.y) >= core::kVoxelWorldSpanMin
                         && (s.worldMax.z - s.worldMin.z) >= core::kVoxelWorldSpanMin;

        return gridOk && spanOk;
    }

    /// True when the two describe the same GRID -- the part a change to which
    /// invalidates every page index in flight and forces the storage to be
    /// rebuilt. The heightmap fields are deliberately not compared here; they
    /// are a cheaper kind of change.
    bool sameGrid(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.gridX == b.gridX && a.gridY == b.gridY && a.gridZ == b.gridZ
            && a.worldMin.x == b.worldMin.x && a.worldMin.y == b.worldMin.y && a.worldMin.z == b.worldMin.z
            && a.worldMax.x == b.worldMax.x && a.worldMax.y == b.worldMax.y && a.worldMax.z == b.worldMax.z;
    }

    /// True when both ask for the same streaming window. Its own comparison
    /// because a change to it is the cheapest kind there is: the streamer picks
    /// new radii up on its next tick, with no reallocation and no rebuild.
    bool sameStreaming(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.streamingRadius      == b.streamingRadius
            && a.streamingEvictMargin == b.streamingEvictMargin
            && a.streamingEnabled     == b.streamingEnabled;
    }

    /// True when both name the same terrain -- including "neither names any".
    bool sameTerrain(const core::GlobalVoxelSettings& a, const core::GlobalVoxelSettings& b) {
        return a.heightmapUri        == b.heightmapUri
            && a.heightmapWidth      == b.heightmapWidth
            && a.heightmapHeight     == b.heightmapHeight
            && a.terrainHeightMetres == b.terrainHeightMetres;
    }

    bool sameFloat3(const XMFLOAT3& a, const XMFLOAT3& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    // Exact comparison, deliberately. The question is not "are these two rocks
    // visually similar" but "did anything the kernel reads change since the last
    // dispatch", and the values come from a slider or a gizmo that wrote them
    // bit-for-bit. A tolerance here would swallow the last increment of a slow
    // drag, which is exactly the edit the user is watching for.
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

    /// Exact, for the same reason sameRock() is.
    bool sameSphere(const core::VoxelSphereComponent& a, const core::VoxelSphereComponent& b) {
        return a.radius      == b.radius
            && a.blendRadius == b.blendRadius
            && a.blendMode   == b.blendMode
            && a.layerOrder  == b.layerOrder
            && sameFloat3(a.centreOffset, b.centreOffset);
    }

    /// Exact, for the same reason. A cave's fields match the sphere's but the
    /// comparison is its own function rather than a shared one taking two
    /// radii -- the two components reach opposite CSG operators, and a shared
    /// comparator is the first step towards a shared dispatch.
    bool sameCave(const core::VoxelCaveComponent& a, const core::VoxelCaveComponent& b) {
        return a.radius      == b.radius
            && a.blendRadius == b.blendRadius
            && a.blendMode   == b.blendMode
            && a.layerOrder  == b.layerOrder
            && sameFloat3(a.centreOffset, b.centreOffset);
    }

    /// Exact, for the same reason the two above are -- and EVERY authored field
    /// is compared, including the two that only affect ordering. layerOrder
    /// changes nothing about this layer's own contribution but changes when it
    /// is composited relative to the ones it carves into, so a stack whose
    /// orders were edited without any footprint moving still has to be replayed.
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

        // BEFORE CUDA, because a missing file is the normal case and reading it
        // cannot fail in a way that matters -- load() leaves the defaults in
        // place and says so. Doing it here rather than in initializeRenderer()
        // means the value exists before anything sizes a pool from it.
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

        // ==================================================================
        // THE PAGE POOL IS SIZED HERE, AND IT CANNOT BE RESIZED LATER.
        //
        // Non-zero turns density paging on and makes the pool `slotCount` pages
        // instead of 32,768 -- see SimulationEngine::initializeSvo(). Zero keeps
        // every byte of the pre-shift-15 behaviour, which is what
        // densityPagingEnabled == false selects.
        //
        // Read from engineConfig rather than fixed, because this is a HARDWARE
        // policy in exactly the sense engineConfig.h's header describes: how
        // much of THIS card the density arena may occupy.
        // ==================================================================
        const uint32_t arenaSlots = engineConfig.voxelMemory.densityPagingEnabled
                                  ? engineConfig.voxelMemory.densityArenaSlots
                                  : 0u;

        // The coarse cascades, on the same terms as the arena: a hardware policy
        // out of engineConfig, and all zero when paging is off because a coarse
        // group cannot page against a fully-resident fine cascade. See
        // core::VoxelMemoryBudget::coarsePages for what the schedule buys.
        const uint32_t* coarse = engineConfig.voxelMemory.densityPagingEnabled
                               ? engineConfig.voxelMemory.coarsePages : nullptr;

        if (!simEngine.initializeSvo(makeWorldConfig(), /*maxPages*/ 32768,
                                     /*maxChunks*/ 256 * 256 * 128, arenaSlots,
                                     coarse,
                                     core::VoxelMemoryBudget::kCascades)) {
            LOG_ERROR("[Editor] SVO storage failed to initialise; voxel editing is disabled.");
            simEngine.destroy();
            cuda.destroy();
            return false;
        }

        available = true;

        if (ctx) {
            ctx->cuda       = &cuda;
            ctx->sim        = &simEngine;
            ctx->svoManager = simEngine.getSvoManager();
            ctx->voxelizer  = simEngine.getVoxelizer();

            // The same hooks core::Engine publishes, with the same contract: the
            // edit lands before the caller returns, because the panel that raised
            // it expects the next frame to show the result of the value it is
            // currently displaying.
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

                // ⚠️ THE LOOP BOUND IS THE DESTINATION'S SIZE, NOT SVO_MAX_LODS,
                // and the two agreeing is not something to rely on: the array
                // was three long while the chain was, and the deep chain turned
                // this into eight uint32s written past its end -- a live stack
                // corruption on every frame the panel was open.
                //
                // The TOTAL still counts every cascade: it is a count, not a
                // bucket, and truncating it would make the percentages add up to
                // more than 100 the moment a deep cascade is asked for.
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
                m.dirtySlots    = a.dirtySlots;
                m.editedSlots   = a.editedSlots;
                m.encodingSlots = a.encodingSlots;
                m.lockedSlots   = pager->arena().lockedSlots();
                m.slotBytes     = compute::svo::kArenaSlotBytes;

                // Counted here rather than carried by the arena: "held only for
                // a neighbour" is the PAGER's notion, because the arena has no
                // idea why anybody wanted a chunk. One pass over the slots, and
                // the window is the only caller.
                for (uint32_t s = 0; s < m.slotCount; ++s) {
                    if (pager->slotIsGhostNeighbour(s)) ++m.ghostSlots;
                }

                m.acquires           = a.acquires;
                m.evictions          = a.evictions;
                m.uneditedDiscards   = a.uneditedDiscards;
                m.acquireFailures    = a.acquireFailures;
                m.workingSetRefusals = a.workingSetRefusals;
                m.evictionSearches   = a.evictionSearches;
                m.evictionScanSteps  = a.evictionScanSteps;

                m.boundarySampleFaults  = p.boundarySampleFaults;
                m.deferredAnnouncements = p.deferredAnnouncements;

                // ══════════════════ ALL ELEVEN CASCADES ══════════════════
                //
                // The window used to show the fine arena alone, which was the
                // whole truth when there was one pageable cascade. It is now
                // actively misleading: rule 4's walk up the tree crosses these
                // arenas, and "2048/2048 and the picture has holes" reads as a
                // sizing problem when what it may mean is that nothing COARSER
                // is resident to fall back to. Only the eleven together can tell
                // those apart.
                core::DensityCascadeResidency& fine = m.cascade[0];
                fine.live           = true;
                fine.slots          = m.slotCount;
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
                            const compute::svo::DensityArena* arena = cp->arena(lod);
                            if (!arena || !cp->handles(lod)) continue;

                            const compute::svo::DensityArenaStats& as = arena->stats();
                            core::DensityCascadeResidency& c = m.cascade[lod];

                            c.live           = true;
                            c.slots          = as.slotsInUse + as.freeSlots;
                            c.inUse          = as.slotsInUse;
                            c.pinned         = as.pinnedSlots;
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

                // ONE WINDOW, ELEVEN ARENAS. The fine arena is DensityPager's;
                // every coarse cascade has one of its own inside CoarsePager.
                // They are the same class with the same slot states, and rule 4
                // walks ACROSS them -- a hole means the walk found nothing in
                // any of them, which a view of one cascade at a time cannot say.
                for (uint32_t lod = 0; lod < core::DensityArenaMetrics::kCascades; ++lod) {
                    const bool coarse = lod > 0;
                    const compute::svo::DensityArena* arena =
                        coarse ? (coarsePager ? coarsePager->arena(lod) : nullptr)
                               : &pager->arena();
                    if (!arena) continue;
                    if (coarse && !coarsePager->handles(lod)) continue;

                    // ⚠️ THE COARSE GRID FOR A COARSE CASCADE. A coarse slot
                    // holds a GROUP, and its index is a cell of that cascade's
                    // own table -- decoding it against the macro-chunk grid
                    // would put the tooltip in an unrelated part of the world.
                    const uint32_t gridX = coarse ? svo->getCoarseGridX(lod) : svo->getGridX();
                    const uint32_t gridZ = coarse ? svo->getCoarseGridZ(lod) : svo->getGridZ();
                    const uint64_t now   = arena->currentTick();

                    arena->collectSlots(arenaSlotScratch);
                    out.reserve(out.size() + arenaSlotScratch.size());

                    for (uint32_t s = 0; s < arenaSlotScratch.size(); ++s) {
                        const compute::svo::DensityArena::SlotView& v = arenaSlotScratch[s];
                        core::DensityArenaSlot cell;
                        cell.lod = static_cast<uint8_t>(lod);

                        if (v.state == compute::svo::SlotState::Free) {
                            out.push_back(cell);            // Free, macroIdx UINT32_MAX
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
                        cell.dirty  = v.dirty;
                        cell.edited = v.edited;
                        cell.locked = v.workingSetLocked;
                        cell.age    = now > v.lastSeenTick ? now - v.lastSeenTick : 0;

                        // ⚠️ ENCODING OUTRANKS GHOST. A slot being read by an
                        // encode is unavailable for a reason the viewer can do
                        // nothing about; being a ghost neighbour is a reason
                        // they can, and showing the actionable state under the
                        // transient one hides it exactly while the arena is
                        // busiest.
                        //
                        // ⚠️ THE GHOST TEST IS THE FINE PAGER'S AND ONLY THE
                        // FINE PAGER'S: it asks about slot s of ITS arena, and
                        // a coarse group is never a ghost because the coarse
                        // pager has no halo.
                        cell.kind = v.state == compute::svo::SlotState::Encoding
                                        ? core::DensitySlotKind::Encoding
                                  : (!coarse && pager->slotIsGhostNeighbour(s))
                                        ? core::DensitySlotKind::GhostNeighbour
                                        : core::DensitySlotKind::Resident;
                        out.push_back(cell);
                    }
                }
            };
            // ══════════════════════════════════════════════════════════════
            // THE L2 BITSTREAM CACHE
            //
            // ⚠️ EVERY FIGURE HERE IS PER LAYER, because every layer has its own
            // pool, budget and file. A total would answer "how much RAM is L2
            // using" and would hide the only question the window is for -- which
            // layer, and WHERE around the camera.
            //
            // The distance is computed here rather than in the UI because this is
            // the side that knows the world's metres-per-chunk; handing the panel
            // an SvoWorldConfig so it could do the arithmetic would be the second
            // place that arithmetic lives.
            // ══════════════════════════════════════════════════════════════
            ctx->cmdDumpDebugDiagnostics = [this]() { return dumpDebugDiagnostics(); };
            ctx->queryBitstreamCache = [this](core::BitstreamCacheView& out) {
                out.layers.clear();
                out.sectors.clear();
                out.available = false;
                out.loadRadius = 0.0f;

                compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
                compute::svo::SvoManager* svo = simEngine.getSvoManager();
                if (!layers || !svo || layers->empty()) return;

                out.available = true;
                if (const compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
                    out.loadRadius = streamer->stats().activeLoadRadius;
                }

                const compute::svo::SvoWorldConfig config = svo->getWorldConfig();
                const float sx = config.getVoxelSizeX() * compute::svo::SVO_PAGE_DIM;
                const float sy = config.getVoxelSizeY() * compute::svo::SVO_PAGE_DIM;
                const float sz = config.getVoxelSizeZ() * compute::svo::SVO_PAGE_DIM;

                uint32_t layerIndex = 0;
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
                    out.layers.push_back(std::move(row));

                    std::vector<uint32_t> keys;
                    layer->store().collectSectors(keys);

                    for (const uint32_t key : keys) {
                        const uint32_t lod = compute::svo::sectorKeyLod(key);
                        const uint32_t idx = compute::svo::sectorKeyIndex(key);

                        const compute::svo::SectorSpace* space = layer->space().isValid()
                            ? &layer->space() : nullptr;
                        if (!space || lod != 0) continue;   // one cascade per layer today

                        core::BitstreamCacheSector cell;
                        cell.layer       = layerIndex;
                        cell.lod         = lod;
                        cell.sectorIndex = idx;
                        cell.bytes       = static_cast<uint32_t>(layer->pool().bytesOf(key));
                        cell.chunks      = static_cast<uint32_t>(
                            compute::streaming::popcount64(layer->store().occupancyOf(lod, idx)));

                        uint32_t ox = 0, oy = 0, oz = 0;
                        if (space->sectorOrigin(idx, ox, oy, oz)) {
                            cell.ox = ox; cell.oy = oy; cell.oz = oz;

                            // The sector's centre: its min corner plus two chunks
                            // (a sector is 4x4x4 pages, and at LOD0 a page is a
                            // chunk).
                            const float cxm = config.worldMin.x + (ox + 2.0f) * sx;
                            const float cym = config.worldMin.y + (oy + 2.0f) * sy;
                            const float czm = config.worldMin.z + (oz + 2.0f) * sz;

                            const float dx = cxm - lastEye.x;
                            const float dy = cym - lastEye.y;
                            const float dz = czm - lastEye.z;
                            cell.distance = std::sqrt(dx * dx + dy * dy + dz * dz);
                        }

                        out.sectors.push_back(cell);
                    }

                    ++layerIndex;
                }
            };
            ctx->queryGeometryCacheBlocks = [this](std::vector<core::GeometryCacheBlock>& out) {
                compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer();
                if (renderer) renderer->geometryCacheBlocks(out);
                else          out.clear();
            };
            // --- The cache's pool sizes ------------------------------------
            //
            // The query answers from the RENDERER rather than from
            // engineConfig, so the panel shows what the pools are actually
            // running on. The two differ for exactly the frame between an apply
            // and the rebuild that services it, and that frame is precisely when
            // a panel reporting the config file would be lying.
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

                // The renderer first: it is the thing the user is waiting on,
                // and it clamps to the same bounds. Persisting is a side effect
                // of applying, deliberately -- an Apply that took effect but did
                // not survive the restart is the bug this whole path exists to
                // fix, so there is no separate Save to forget to press.
                if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
                    renderer->setVoxelMemoryBudget(engineConfig.voxelMemory);
                }
                if (!engineConfig.save(core::EngineConfig::defaultPath())) {
                    LOG_WARN("[Editor] Could not write '{}'; the new cache budget applies to this "
                             "session but will not survive a restart.",
                             core::EngineConfig::defaultPath());
                }
            };

            ctx->cmdSetCachedGeometry = [](bool on) {
                // Straight at the registry: the variable is the single source of
                // truth and VoxelRenderManager reads it live. Routing this
                // through the renderer would add a setter whose only job is to
                // write a global the renderer already reads.
                if (core::DebugVariable* var = core::DebugRegistry::get().find("r_voxelCachedGeometry")) {
                    var->set(on);
                }
            };

            // ⚠️ THE MODE LIVES ON THE RENDERER, NOT ON THE PANEL. It decides
            // how the draw pass GROUPS its ExecuteIndirects, so a copy owned by
            // the UI would be a second opinion the pass could disagree with for
            // a frame -- and the frame it disagreed on would draw the fallback
            // run with the wrong push constant, i.e. the wrong colour, which is
            // exactly the kind of wrong a debug view must never be.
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

        // After the SVO, because the packet space is derived from the same grid
        // and there is no point building one for a world that failed to come up.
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

        // Held for the session. The canvas has to be rebuilt after every grid
        // change and those happen long after boot -- see ensureGlobalCanvas().
        targets = rtManager;

        // The pool sizes and the render mode go in HERE rather than being pushed
        // afterwards: together they decide which geometry-cache pool is
        // allocated and how big it is, and setting them later means allocating
        // the default pool and freeing it again a frame later.
        //
        // The four numbers before them are initializeSvoRenderer's own defaults,
        // spelled out because a positional argument list cannot skip them.
        if (!simEngine.initializeSvoRenderer(device, rtManager,
                                             /*maxTiles*/ 256 * 256,
                                             /*maxShellVoxels*/ 300000,
                                             /*maxMcCells*/ 256 * 256,
                                             /*maxTotalSmoothVertices*/ 0,
                                             engineConfig.voxelMemory,
                                             settings.renderMode)) {
            LOG_ERROR("[Editor] The voxel renderer's DX12 half failed to initialise; "
                      "editing still works but the viewport will not show the voxels.");
            return false;
        }

        // The shared fence. Without it the queue has nothing to wait on and the
        // voxel draw races the extraction that fills its buffers.
        if (simFenceSharedHandle) {
            simEngine.registerSyncFence(simFenceSharedHandle);
        }

        rendererReady = true;

        // The render manager's buffers exist only now, so this is the earliest
        // point the authored mode can be pushed into it. Before the first
        // extraction, so the opening frame builds the representation the scene
        // asked for rather than a frame of the default one.
        if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
            renderer->setRenderMode(settings.renderMode, cuda.getMainStream());
        }

        // THE GROUND. Brought up here, before the first frame, so the editor
        // opens onto a world with a floor in it rather than onto empty space
        // that acquires one a frame later. A failure is reported and stepped
        // over like every other failure in this file: the 3D path still works,
        // the world simply has no 2.5D fallback under it.
        if (!ensureGlobalCanvas()) {
            LOG_WARN("[Editor] The global terrain canvas could not be created; the world will "
                     "show only what is promoted to 3D voxels.");
        }

        // NOTHING IS LOADED HERE.
        //
        // This is where a 65 MB heightmap used to be requested unconditionally,
        // which is what made "a new scene" and "the mountain" the same thing.
        // The editor now comes up on an empty world and requests terrain only
        // when a scene's settings name one -- see updateTerrain(), which is
        // driven by settings.heightmapUri and does nothing while it is empty.
        if (terrainRequested()) {
            requestTerrainLoad();
        }
        return true;
    }

    // ==========================================================================
    // WORLD SETTINGS
    // ==========================================================================

    void EditorVoxelWorld::applyWorldSettings(const core::GlobalVoxelSettings& next) {
        if (!settingsAreSane(next)) {
            // Once per distinct bad value, not once per frame. This is
            // reconciled every frame against the open document, so a scene file
            // with a degenerate grid would otherwise fill the console at the
            // frame rate and bury whatever the user was actually reading.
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

        if (!available) return;   // settings recorded; nothing to rebuild yet

        // The render mode is the cheap one: it reallocates nothing and rebuilds
        // no density, it only changes which extraction pass runs next frame. So
        // it is applied on its own, before the two expensive branches below, and
        // a mode switch on its own returns without touching the world.
        if (modeChanged) {
            if (compute::render::VoxelRenderManager* renderer = simEngine.getVoxelRenderer()) {
                renderer->setRenderMode(settings.renderMode, cuda.getMainStream());
            }
        }

        applyStreamingConfig();

        if (!gridChanged && !terrainChanged) return;

        // Anything below reallocates or zeroes memory the GPU may still be
        // reading. Both the CUDA side and the DX12 side have to be idle first --
        // see the note in SimulationEngine::clearVoxelWorld(), which does the
        // same for the same reason.
        simEngine.waitForVoxelWorkIdle();

        // The terrain always goes, whichever changed. A grid change invalidates
        // the voxelisation it produced just as surely as pointing at a different
        // heightmap does.
        releaseTerrain();

        if (gridChanged) {
            // The page table is sized by the grid and every page index in flight
            // names a cell of the OLD one, so this is a rebuild rather than a
            // reconfigure. The modifier registry goes with it: its footprints
            // are macro indices into a grid that no longer exists.
            if (!simEngine.reconfigureVoxelWorld(makeWorldConfig())) {
                LOG_ERROR("[Editor] Failed to rebuild the SVO at {}x{}x{}; voxel editing is now "
                          "disabled for this session.", settings.gridX, settings.gridY, settings.gridZ);
                available = false;
                return;
            }
        } else {
            // Same grid, different terrain: the storage stands, its contents do
            // not.
            simEngine.clearVoxelWorld();
        }

        // Forget what was written where. Every entry here describes a dispatch
        // into a world that no longer exists, and leaving one behind is a
        // modifier whose next sync finds "nothing changed" and never re-stamps
        // it -- an entity in the outliner with nothing in the viewport.
        placed.clear();
        replayPending = true;

        if (gridChanged) {
            // Same argument as `placed` above, one tier down: every packet
            // index the coordinator holds addresses a cell of the old packet
            // grid. bringUpWaterfall() flushes the dirty ones on the way past
            // and rebuilds the space from the new settings.
            bringUpWaterfall();
        } else {
            // The grid stands, so the packet indices still mean what they said;
            // but the density behind them is gone, so the resident set is
            // describing content that no longer exists.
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

    // ==========================================================================
    // THE WATERFALL
    //
    // A second streaming system alongside VoxelStreamer, and the division of
    // labour between them is worth stating because it is not obvious from the
    // names. VoxelStreamer decides which macro-chunks have DENSITY PAGES behind
    // them; this decides which PACKETS of compressed bitstream are in RAM and in
    // VRAM. The first is a VRAM budget over the working set, the second is the
    // storage hierarchy underneath it -- and the second is what will feed the
    // first once the decoder is wired in (step 5 of
    // docs/virtualVoxelPaging/design.md). Until then it streams the packets and
    // nothing consumes them, which is deliberate: the residency machinery is
    // worth having correct and observable before anything depends on it.
    // ==========================================================================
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

        // Relative to the content root, which EditorApp has already made the
        // working directory. One directory per world would be better once
        // several scenes can be open at once; today there is exactly one.
        if (!packetStore.open("cache/voxelPackets")) {
            if (!warnedWaterfallUnavailable) {
                LOG_WARN("[Editor] No writable packet cache directory; packet streaming is off.");
                warnedWaterfallUnavailable = true;
            }
            return;
        }

        // Four workers. Enough to keep an NVMe busy and few enough that the
        // queue, rather than the disk, is what limits a burst -- which is the
        // side the budget knobs are on.
        if (!packetIo.start(&packetStore, 4)) {
            LOG_WARN("[Editor] Packet I/O workers failed to start; packet streaming is off.");
            packetStore.close();
            return;
        }

        compute::streaming::RamCacheConfig ramConfig;   // defaults: 384 MiB, farthest-first
        if (!packetRam.initialize(&packetIo, ramConfig)) {
            LOG_WARN("[Editor] Packet RAM cache failed to start; packet streaming is off.");
            packetIo.stop();
            packetStore.close();
            return;
        }

        // The VRAM tier is OPTIONAL and its absence is not an error: without it
        // packets simply top out in RAM, which is a complete and useful system.
        compute::streaming::IVramPacketTier* vramTier = nullptr;
        if (packetVram.initialize(&cuda, compute::streaming::VramPacketConfig{})) {
            vramTier = &packetVram;
        } else {
            LOG_WARN("[Editor] The compressed VRAM ring could not be allocated; "
                     "packets will stage in RAM only.");
        }

        compute::streaming::WaterfallConfig config;
        // Derived from the authored density radii rather than invented, so one
        // slider moves the whole hierarchy: VRAM holds roughly what has pages,
        // and RAM pre-fetches a good way beyond it.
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

        // ==================================================================
        // AND THE PAGER'S DURABLE TIER, OVER THE TIER THAT HAS JUST COME UP.
        //
        // This is what makes turning the pager on a RECLAIM rather than a
        // trade. Without it, irreproducible density falls back to the pager's
        // own HostBitstreamStore -- one std::vector per chunk on an unbounded
        // heap, which design.md 3.1 calls a non-starter at world scale and is
        // right -- and nothing writes it to disk, so a sculpted world does not
        // survive the session.
        //
        // ⚠️ THIS SETS THE DURABLE HALF, NOT THE WHOLE STORE. Since the L2 warm
        // cache exists, the pager's one slot holds a TieredBitstreamStore owned
        // by SimulationEngine, which routes by BitstreamClass: sculpted density
        // here, banked procedural density into a bounded RAM arena that is
        // allowed to forget it. Handing the packet store the whole slot would
        // send reproducible density to DISK and grow the save file with how far
        // the user flew -- which is exactly what the source tagging prevents.
        // See SimulationEngine::setDensityBitstreamStore().
        //
        // Attached AFTER the tiers are up and detached BEFORE they go down (see
        // shutdownWaterfall), because the tiered store holds this by raw pointer.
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
            // BEFORE the packet flush, because it is what produces the packets
            // to flush. Anything the user sculpted since the last debounce is
            // still only in an arena slot; with the bitstream as the save format
            // that is unsaved work, and the arena is about to lose its store.
            simEngine.flushDensityToStore();

            // Dirty packets are user data. A grid change invalidates the
            // COORDINATES they are filed under, so this has to happen before
            // the space is rebuilt -- afterwards there is nothing to write them
            // against.
            const uint32_t written = waterfall.flush();
            if (written) LOG_INFO("[Editor] Flushed {} dirty packet(s) to disk.", written);
        }

        // THE POINTER FIRST, BEFORE ANYTHING IT POINTS INTO. The durable tier is
        // a raw pointer inside the tiered store and the packets it pins live in
        // packetRam, which is shut down four lines below. Detaching first means
        // the durable tier falls back to the pager's owned host store -- which is
        // empty, so a chunk encoded before this and asked for after comes back
        // "never authored". That is why flushDensityToStore() runs above:
        // whatever was sculpted is written through to disk before the tier is
        // taken away.
        //
        // ⚠️ THE L2 CACHE IS DELIBERATELY LEFT ATTACHED, and that is not an
        // oversight to be tidied. Banking is still ON after this returns, and a
        // detach that took the warm tier with it would send every subsequent
        // procedural encode into the unbounded host store instead.
        //
        // Its entries stay valid across THIS call because the grid has not moved:
        // they are keyed by macro index, and a detach of the packet tier says
        // nothing about what chunk 4,102 is. The call that DOES invalidate them is
        // clearVoxelWorld(), which drops them beside the arena's residency for
        // exactly that reason -- see the comment there, because a stale warm entry
        // is decoded perfectly into the wrong cell.
        simEngine.setDensityBitstreamStore(nullptr);
        packetBitstreams.shutdown();

        // Unconditionally, and in this order. Each step is safe on something
        // that was never brought up, which is what lets the failure paths in
        // bringUpWaterfall() call this instead of unwinding by hand.
        waterfall.shutdown();
        packetVram.destroy();
        packetRam.shutdown();
        packetIo.stop();          // joins the workers BEFORE the store goes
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

        // Stored as a MARGIN in the authored settings and as an absolute radius
        // here, so the two can never be edited into the wrong order. A UI that
        // exposed both as absolutes would let the user set evict < load, and the
        // symptom is a chunk that is simultaneously wanted and unwanted --
        // loaded and evicted on alternate ticks, forever.
        streaming.evictRadius = settings.streamingRadius + settings.streamingEvictMargin;
        streaming.enabled     = settings.streamingEnabled;

        streamer->setConfig(streaming);

        // The packet hierarchy tracks the same slider, so one control moves the
        // whole thing. Live, like the density radii above and for the same
        // reason: the radii are found by dragging and watching the counters,
        // and that only works when the counters move.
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

    void EditorVoxelWorld::requestTerrainLoad() {
        if (!assets || !terrainRequested()) return;

        // Requested here rather than in the compute phase: it is a large read off
        // disk that finishes as a DX12 texture, so the device has to be up and
        // the AssetManager's upload path live before it is worth starting.
        heightmapHandle = assets->loadHeightmapAsync(settings.heightmapUri,
                                                     settings.heightmapWidth,
                                                     settings.heightmapHeight);
        warnedNoHeightmap = false;
    }

    void EditorVoxelWorld::releaseTerrain() {
        heightmapHandle.reset();

        // BEFORE the texture object is destroyed, not after. The voxeliser holds
        // it as the source every per-chunk restore is dispatched against, and a
        // restore against a destroyed texture does not fault -- it samples freed
        // memory and writes terrain-shaped garbage into the chunk.
        if (compute::svo::Voxelizer* voxelizer = simEngine.getVoxelizer()) {
            voxelizer->invalidateTerrainSource();
        }

        // Views onto the imported memory go first; the external memory handle
        // owns the mapping and must outlive them.
        if (heightmapTex)      { cuTexObjectDestroy(heightmapTex);            heightmapTex      = 0; }
        if (heightmapSurface)  { cuSurfObjectDestroy(heightmapSurface);       heightmapSurface  = 0; }
        if (heightmapMipArray) { cuMipmappedArrayDestroy(heightmapMipArray);  heightmapMipArray = nullptr; }
        if (heightmapExtMem)   { cuDestroyExternalMemory(heightmapExtMem);    heightmapExtMem   = nullptr; }

        // NOTHING TO CLEAR ON THE SVO ANY MORE.
        //
        // This used to call setGlobalFallback(0, 0, 0, 0) because the imported
        // heightmap WAS the world's fallback surface, so releasing it here left
        // the tile pass sampling freed memory. The fallback is now the
        // TerrainCanvas, which the SvoManager owns outright and which has no
        // relationship to this texture -- so releasing the legacy terrain must
        // NOT disturb it. Zeroing the handles here would blank the ground.

        terrainReady            = false;
        voxelisationStarted     = false;
        loggedWaitingForTerrain = false;
        terrainFailed           = false;   // the next terrain gets a clean verdict
    }

    // ==========================================================================
    // EXTRACTION
    //
    // What turns the density pool into something drawable. It is the engine's own
    // VoxelRenderManager doing all of it -- shell cubes or the Marching Cubes
    // surface, chosen by r_voxelSmoothMesh, budgeted by VramBudgetManager, at the
    // LOD the camera distance selects.
    //
    // Not routed through SimulationEngine::update(): that finds its camera by
    // scanning the registry for a CameraComponent marked isMain, and the editor's
    // camera is not in the document. Putting one there would serialise it into
    // every .scene file and list it in the outliner. The fence bridging it also
    // does is reproduced here rather than skipped.
    // ==========================================================================
    void EditorVoxelWorld::extractForCamera(const XMFLOAT3& eye, const XMFLOAT3& focus,
                                            float fovY, float aspect, float nearZ, float farZ,
                                            uint64_t waitValue, uint64_t signalValue) {
        if (!available || !rendererReady) return;

        compute::render::VoxelRenderManager* renderManager = simEngine.getVoxelRenderer();
        if (!renderManager) return;

        core::camera camera;
        camera.setPosition(eye.x, eye.y, eye.z);
        camera.lookAt(focus.x, focus.y, focus.z);
        camera.setPerspective(fovY, aspect, nearZ, farZ);

        // One streaming tick, from the same eye position the extraction below
        // measures its LOD bands against. Before the extraction, so a chunk that
        // arrives this tick is meshed on this frame rather than the next.
        //
        // It issues its work on its own low-priority stream and returns without
        // touching the device, so the cost here is a few integer comparisons in
        // the common case -- see VoxelStreamer's header for the three separate
        // mechanisms that keep it that way.
        lastEye = eye;

        if (compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
            // ══ THE SCOUT'S VIEW, PUSHED BEFORE THE TICK THAT MARCHES IT ═════
            //
            // The streamer is handed a POSITION and nothing else, because until
            // this shift nothing it did depended on where the camera was
            // pointing -- a radius is a sphere. The scout marches rays, so it
            // needs an orientation and a field of view, and it has to be THIS
            // frame's: a march against last frame's basis reports what was
            // needed for a picture that has already been drawn, which turns a
            // fast rotation into a permanent one-frame lag.
            //
            // The basis is taken from the camera this function already built,
            // so the scout, the extraction and the draw are all looking at the
            // same thing. Deriving it a second time here is how the three end
            // up disagreeing by a frame.
            compute::svo::ScoutView view;
            view.eye     = eye;
            view.forward = camera.getForward();
            view.fovY    = fovY;
            view.aspect  = aspect;
            view.nearZ   = nearZ;

            // ⚠️ THE BASIS IS COMPLETED THE WAY XMMatrixLookAtLH COMPLETES IT,
            // which is the one thing that has to match: the camera is
            // left-handed, so right = normalize(cross(worldUp, forward)) and up
            // = cross(forward, right). Deriving it right-handed produces a view
            // that is mirrored horizontally -- and because the scout only
            // reports RESIDENCY, the symptom is not a mirrored picture but pages
            // streaming in on the wrong side of the screen, which reads as a
            // streaming bug rather than as a sign error.
            {
                using namespace DirectX;
                const XMVECTOR fwd = XMVector3Normalize(XMLoadFloat3(&view.forward));
                const XMVECTOR worldUp = XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);

                XMVECTOR right = XMVector3Cross(worldUp, fwd);

                // Looking straight up or down makes that cross product zero, and
                // a zero basis vector is a march every ray of which points at
                // the camera's own position. Any perpendicular will do -- the
                // roll is arbitrary when the view is vertical -- so X is picked.
                if (XMVectorGetX(XMVector3LengthSq(right)) < 1e-12f) {
                    right = XMVectorSet(1.0f, 0.0f, 0.0f, 0.0f);
                }
                right = XMVector3Normalize(right);

                XMStoreFloat3(&view.right, right);
                XMStoreFloat3(&view.up, XMVector3Normalize(XMVector3Cross(fwd, right)));
            }

            // ⚠️ NOT `farZ`, AND THE DIFFERENCE IS THE POINT OF THE DEEP CHAIN.
            // The far plane bounds what is RASTERISED; the scout bounds what is
            // REQUESTED, and cascades 3..10 exist precisely so that something
            // past the far plane can be asked for at a page that costs almost
            // nothing. Zero means "the world's diagonal", which is what a
            // deep chain should be allowed to reach.
            view.scoutDistance = 0.0f;

            streamer->setScoutView(view);
            streamer->update(eye);

            // ══ THE COARSE HALF, HANDED TO THE BAKE ══════════════════════════
            //
            // The streamer serves the scout's cascade-0 requests itself -- they
            // are macro chunks and become resident on its own stream. Everything
            // deeper is a GROUP, and turning one into something visible is two
            // steps this layer does not own: CoarsePager makes the page
            // resident and the bake turns it into geometry. Marking the group
            // owed is what starts both, because the bake acquires coarse
            // residency itself when it builds the job (see acquireResidency).
            //
            // ⚠️ DRAINED HERE RATHER THAN INSIDE THE STREAMER, and not for want
            // of a pointer. A coarse fill runs `CsgEvaluator`, which reuses one
            // program buffer and one chunk list -- safe per STREAM. A fourth
            // driver on a stream that already had one cost
            // CUDA_ERROR_ILLEGAL_ADDRESS on `Big.scene`. Requesting is not
            // filling: this only sets a bit, and the bake's own tick does the
            // work on the bake's own stream.
            if (compute::render::VoxelRenderManager* rm = simEngine.getVoxelRenderer()) {
                if (compute::svo::VoxelBakePipeline* bake = rm->bakePipeline()) {
                    if (streamer->takeCoarseScoutRequests(scoutCoarseScratch) > 0) {
                        for (const compute::svo::SvoScout::CoarseRequest& request : scoutCoarseScratch) {
                            bake->requestUnit(request.lod, request.groupIndex);
                        }
                    }
                }
            }
        }

        // ...and one packet-streaming tick, from the same eye. It harvests
        // whatever the I/O workers and the transfer queue finished, decides what
        // should be where, and issues a budgeted amount of work. Like the tick
        // above it never blocks: no file handle is touched on this thread and
        // the only CUDA calls are cuEventQuery and an async memcpy.
        if (waterfallReady) {
            waterfall.update(compute::streaming::Float3{ eye.x, eye.y, eye.z });
        }

        // ...and one density-paging tick. Polls the encode in flight, advances
        // the debounce and the arena's eviction clock, and starts the next
        // encode. UNCONDITIONAL: it used to hang off the geometry cache's update
        // and therefore off a diagnostic toggle, which silently decided whether
        // sculpted density was ever encoded at all. Never blocks.
        simEngine.tickDensityPaging();

        CUstream mainStream    = cuda.getMainStream();
        CUstream extractStream = cuda.getAsyncStream();

        // 1. Wait for DX12 to be done with the shared buffers before overwriting
        //    them. Both streams: the edit runs on the main one, extraction on the
        //    async one, and both write memory D3D12 reads.
        if (waitValue > 0) {
            simEngine.waitOnSyncFence(waitValue, mainStream);
            simEngine.waitOnSyncFence(waitValue, extractStream);
        }

        // One bake tick, BEFORE the extraction and before the render graph is
        // built. Publication has to happen at a defined point in the frame or a
        // draw can name a block that was freed a moment ago (design.md R6).
        //
        // The fence pair is the sim fence's, which is the one bracketing every
        // shared buffer this path writes: `signalValue` is what will be
        // signalled for the frame being recorded, `waitValue` what DX12 has
        // already reported done. Passing the frame counter instead would be a
        // second clock that nothing keeps in step with the first.
        // The same eye the streamer and the extraction below use, so all three
        // agree about where the viewer is. It decides the ORDER the bake drains
        // its backlog in, which with a backlog larger than a tick's throughput
        // is what decides whether the geometry in front of the camera appears
        // before the geometry behind it -- see setViewerPosition().
        if (compute::svo::VoxelBakePipeline* bake = renderManager->bakePipeline()) {
            bake->setViewerPosition(eye.x, eye.y, eye.z);
        }

        renderManager->updateGeometryCache(signalValue, waitValue);

        renderManager->extractRenderData(camera, extractStream);

        // A periodic account of what the voxel pass will actually have to draw.
        // Cheap (three CPU-side counters), and the only way to tell "the pass ran
        // and drew the world" apart from "the pass ran" without a frame capture.
        if ((extractCount++ % 120u) == 0u) {
            // ⚠️ WALL-CLOCK FRAME TIME, AND IT IS THE FIRST LINE FOR A REASON.
            // Every other number in this heartbeat is a counter, and a counter
            // that has gone UP is indistinguishable from progress until you know
            // what it cost: raising the bake's throughput fivefold once dropped
            // the editor to ~14 FPS, and nothing already printed here said so.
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

            // WHERE THE EYE IS, printed beside the counters that depend on it.
            // Every cascade count, every band and the whole eviction ranking are
            // functions of this position, and without it a camera that has
            // wandered off the terrain is indistinguishable from a cache that
            // stopped working: a drop in LOD0 draws was once read as an eviction
            // fault when the eye had in fact drifted to (-436, 180, 143), which is
            // empty space. One line, once every 120 frames.
            LOG_INFO("[Editor] Camera: eye ({:.1f}, {:.1f}, {:.1f}) looking at "
                     "({:.1f}, {:.1f}, {:.1f})",
                     eye.x, eye.y, eye.z, focus.x, focus.y, focus.z);

            const bool smooth = renderManager->isSmoothMeshEnabled();
            if (smooth) {
                // ⚠️ THREE IS CORRECT HERE AND IS NOT THE CASCADE CHAIN. The
                // per-frame smooth path draws out of the LEGACY per-chunk mip
                // chain (SVO_LEGACY_LODS), which is 32 -> 16 -> 8 and a
                // different thing from a cascade. Said in the label so this is
                // not read as the deep chain reporting only three levels.
                LOG_INFO("[Editor] Voxel view: smooth mesh, indices per legacy mip {}/{}/{}",
                         renderManager->getSmoothMeshIndexCount(0),
                         renderManager->getSmoothMeshIndexCount(1),
                         renderManager->getSmoothMeshIndexCount(2));
            } else {
                LOG_INFO("[Editor] Voxel view: discrete cubes, extraction {}",
                         renderManager->isDataReady() ? "ready" : "not ready yet");
            }

            // ══ WHAT THE CACHE IS ACTUALLY DRAWING, PER CASCADE ═══════════════
            //
            // The line above reports the PER-FRAME pool, which is the fallback
            // path -- it says nothing about the cache, and the cache is what a
            // SmoothMesh scene is normally drawn from. Without
            // this, an unattended run cannot tell "the near field is being drawn
            // at LOD0" from "the near field is being drawn at all", which is the
            // one question the scheduler work exists to answer and the one
            // nothing headless can check.
            //
            // Every number here is a CPU-side counter already computed for the
            // panel, so this costs a struct copy every two seconds.
            const core::GeometryCacheMetrics cacheMetrics = renderManager->geometryCacheMetrics();
            if (cacheMetrics.available) {
                // ══ EVERY CASCADE, NOT THE FIRST THREE ═══════════════════════
                //
                // ⚠️ THIS LINE IS WHY THE OOM READ AS A BUDGET PROBLEM. It used
                // to print L0/L1/L2 and stop, so a far field being drawn at a
                // cascade sixty-four times more expensive than it needed had no
                // number against it -- what showed instead was `allocFail`
                // climbing, which reads as "the pool is too small" rather than
                // "the chain is too shallow". A cascade with nothing in it is
                // skipped, so the line stays short on a small world and gets
                // longer exactly when there is something to see.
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

                // ⚠️ WHERE A COMPOSITED PAGE'S DENSITY ACTUALLY CAME FROM, and
                // it is the line that tells a working layer from a silent one.
                // Every other counter in this heartbeat reads identically
                // whether a baked layer is compositing or is being skipped:
                // chunks go resident, mips are built, the bake meshes them and
                // finds air, and the picture is empty with `dirty 0`.
                //
                // `blends` is what the layers contributed. `misses` is the
                // footprint box over-reaching its own directory, which is normal
                // at a layer's edge and must NOT be the majority. `refusals` is
                // the layer's unpack cache declining -- fully pinned, or a
                // decode that failed -- and is a stale picture rather than a
                // lost one, but a figure that climbs is a cache too small for
                // the chunk rate.
                if (compute::svo::DensityCompositor* comp = simEngine.getCompositor()) {
                    const compute::svo::DensityCompositorStats& cs = comp->stats();
                    if (cs.chunksComposited > 0) {
                        LOG_INFO("[Editor] Composite: {} chunk(s) | {} CSG evaluation(s), "
                                 "{} layer blend(s) ({} layer-only) | {} miss, {} refusal",
                                 cs.chunksComposited, cs.csgEvaluations, cs.layerBlends,
                                 cs.layerOnlyChunks, cs.layerMisses, cs.layerRefusals);
                    }
                }

                // ⚠️ RULE 4, AND THE ONLY LINE THAT CAN REPORT A HOLE. A hole
                // draws no pixel, raises no error, reports no PageID sample and
                // is ranked coldest by every cache it touches -- so it is
                // invisible in every other number on this heartbeat.
                //
                // `plugged` is rule 4 working: a chunk whose own density was
                // missing, meshed from its resident coarse parent and confined
                // to its own cells. It should rise during a bake storm and fall
                // to zero as the world settles. `HOLES` should be zero always.
                {
                    const compute::render::MeshResolution::DrawResolution& res =
                        renderManager->drawResolution();

                    if (res.coarserUnits || res.plugUnits || res.holeUnits) {
                        LOG_INFO("[Editor] Draw resolution: {} exact, {} coarser than asked, "
                                 "{} plugged from a parent, {} HOLES",
                                 res.exactUnits, res.coarserUnits, res.plugUnits, res.holeUnits);
                    }
                }

                const compute::svo::VoxelBakeStats& bakeStats = renderManager->bakePipeline()->stats();
                std::string baked;
                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    if (bakeStats.bakedAtLod[lod] == 0) continue;
                    if (!baked.empty()) baked += ' ';
                    baked += "L" + std::to_string(lod) + ":"
                           + std::to_string(bakeStats.bakedAtLod[lod]);
                }
                if (baked.empty()) baked = "none";

                // ⚠️ THE DELTA, NOT JUST THE TOTAL -- see lastAllocFailures.
                // `allocFail` counts MESH POOL block refusals (meshPoolMB), it
                // is cumulative and never reset, and it is NOT the density
                // arena; the two run out with different symptoms and
                // engineConfig.h documents which is which. A big total with
                // `+0` is a cold-start transient that has already drained,
                // which is the opposite of the fault a big total looks like.
                const uint64_t allocFailDelta =
                    cacheMetrics.allocFailures - lastAllocFailures;
                lastAllocFailures = cacheMetrics.allocFailures;

                LOG_INFO("[Editor] Bake: dirty {} chunks ({} pairs), near field {}, "
                         "draining LOD {}, jobs {}/{}, baked [{}], "
                         "allocFail {} (+{} since last heartbeat, mesh pool)",
                         cacheMetrics.dirtyChunks, cacheMetrics.dirtyLodPairs,
                         cacheMetrics.nearFieldChunks, cacheMetrics.schedulingLod,
                         cacheMetrics.jobsInFlight, cacheMetrics.maxJobsInFlight,
                         baked, cacheMetrics.allocFailures, allocFailDelta);

                // THE LAZY-COMPACTION CLAIM, AS A NUMBER. `compactions` far
                // below `promotions` is the design working: a promotion is one
                // copy of the tick's scratch, a compaction is a full copy of the
                // live set. The two converging means the store is compacting
                // nearly every frame, which is bufferMB too small rather than a
                // policy to retune. `swapsDeferred` climbing alongside says the
                // same thing from the other side.
                LOG_INFO("[Editor] Mesh store: {}/{} vertices live ({:.0f}% dead), "
                         "{} promotions, {} compactions, {} swaps deferred, "
                         "scratch peak {} vertices, {} REFUSED",
                         cacheMetrics.liveVertices, cacheMetrics.poolVertices,
                         cacheMetrics.deadFraction * 100.0,
                         cacheMetrics.promotions, cacheMetrics.compactions,
                         cacheMetrics.swapsDeferred, cacheMetrics.scratchHighWater,
                         cacheMetrics.failedRequests);

                // WHICH CASCADE LOST GEOMETRY, which the total cannot say. Any
                // entry above L0 is coverage being dropped -- a hole on the
                // horizon -- and is the failure the coarse-first law forbids.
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

                // ...and what the GOVERNOR took, per cascade. Detail being freed
                // to fund coverage is the law working; coverage being freed is
                // the law being broken, and only this line can tell them apart.
                if (const uint64_t* drops = renderManager->geometryBudgetDropsByLod()) {
                    std::string taken;
                    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                        if (drops[lod] == 0) continue;
                        if (!taken.empty()) taken += " ";
                        taken += "L" + std::to_string(lod) + ":" + std::to_string(drops[lod]);
                    }
                    LOG_INFO("[Editor] Budget governor took: [{}] ({} demotions, {} evictions, "
                             "{} of them visible)",
                             taken.empty() ? "none" : taken,
                             renderManager->geometryBudgetPlan().demotions,
                             renderManager->geometryBudgetPlan().evictions,
                             renderManager->geometryBudgetPlan().visibleEvictions);
                }

                // ⚠️ THE COST OF THE BAKE TO THE EDITOR THREAD, WHICH IS NOT
                // THE COST OF THE BAKE. update() issues the work: several
                // driver calls per chunk-LOD pair, from this thread, while the
                // GPU may be idle. Uncapping how many jobs advance per tick
                // multiplied this by the queue depth. `peak` is
                // the number that matters -- most ticks advance nothing.
                const compute::svo::VoxelBakeStats& bake = renderManager->bakePipeline()->stats();
                const double advancePerTick = bake.updateTicks
                    ? (double)bake.meshingDispatches / (double)bake.updateTicks : 0.0;
                LOG_INFO("[Editor] Bake CPU: update {} us (peak {} us) = retire {} + dispatch {} "
                         "+ select {} + build {} | {:.2f} jobs advanced per tick over {} ticks",
                         bake.updateCpuMicros, bake.updateCpuMicrosPeak,
                         bake.retireCpuMicros, bake.dispatchCpuMicros,
                         bake.selectCpuMicros, bake.buildCpuMicros,
                         advancePerTick, bake.updateTicks);

                // The per-job residency set's collapse factor. Read WITH the
                // `build` figure above: build is what it costs, this is why.
                // 1.0 means the job's chunks share no neighbours and the set is
                // buying nothing, which is what a nearly-empty backlog looks
                // like; it should be several during a cascade sweep.
                const double residencyCollapse = bake.residencyAcquires
                    ? (double)bake.residencyRequests / (double)bake.residencyAcquires : 0.0;
                LOG_INFO("[Editor] Bake residency: {} acquires for {} requests -- {:.2f}x collapsed "
                         "by the per-job set",
                         bake.residencyAcquires, bake.residencyRequests, residencyCollapse);
            }

            // The arena, from the same two-second heartbeat. Nothing else prints
            // these: `workingSetRefusals` is the number engineConfig.h tells the
            // user to size densityArenaSlots from, and the scan average is what
            // says whether findEvictionVictim()'s linear search has become a
            // real cost now that the bake queue is 32 jobs deep.
            if (const compute::svo::DensityPager* pager = simEngine.getDensityPager()) {
                const compute::svo::DensityArenaStats& arena = pager->arena().stats();
                const double avgScan = arena.evictionSearches
                    ? (double)arena.evictionScanSteps / (double)arena.evictionSearches : 0.0;
                // ⚠️ `slotsInUse == capacity` IS THE HEALTHY STEADY STATE AND
                // HAS BEEN READ AS A DEADLOCK. An LRU cache that is not full is
                // one that is wasting the memory it was given; the number that
                // says the arena is actually in trouble is `refusals`, beside
                // it, and the scan average that says a victim was found. The
                // word is in the line so the pair cannot be split apart again.
                LOG_INFO("[Editor] Arena: {}/{} slots used [{}], {} pinned, {} dirty | refusals {} "
                         "(working set {}) | victim search {:.1f} slots avg over {} searches",
                         arena.slotsInUse, arena.slotsInUse + arena.freeSlots,
                         arena.freeSlots == 0
                             ? "FULL is the healthy steady state for an LRU -- refusals is the fault signal"
                             : "has headroom",
                         arena.pinnedSlots, arena.dirtySlots,
                         arena.acquireFailures, arena.workingSetRefusals,
                         avgScan, arena.evictionSearches);

                // ══ THE GHOST NEIGHBOURS, WHICH NOTHING ELSE REPORTS ═════════
                //
                // Slots held only so somebody else's mesh could sample across a
                // boundary. Each of these used to be announced as new density,
                // queued for a mesh of its own, dragging its own
                // eight-neighbour halo into the backlog behind it -- so the
                // count printed here is, per fault-in, the work that is no
                // longer being manufactured.
                //
                // ⚠️ THE PAIR IS THE POINT, and the second number is what keeps
                // this honest. `deferred` counts the ones that were later wanted
                // properly and announced after all. Suppression alone would be
                // easy and would put HOLES in the world -- density resident and
                // nothing ever meshing it -- and a hole and a saving look
                // identical from the first number on its own.
                const compute::svo::DensityPagerStats& pagerStats = pager->stats();
                uint32_t ghosts = 0;
                for (uint32_t s = 0; s < pager->arena().config().slotCount; ++s) {
                    if (pager->slotIsGhostNeighbour(s)) ++ghosts;
                }
                LOG_INFO("[Editor] Arena ghosts: {} slots held for boundary sampling only | "
                         "{} announcements suppressed, {} of them later paid",
                         ghosts, pagerStats.boundarySampleFaults,
                         pagerStats.deferredAnnouncements);

                // The feedback loop, which nothing else prints and which every
                // other counter reports as a quiet frame when it stops
                // arriving. The per-cascade split is what says the packing is
                // live rather than merely compiling: a run in which every
                // request is LOD0 is one where the band table never reached the
                // shader.
                //
                // ⚠️ EVERY CASCADE, NOT THREE. This printed L0/L1/L2 and summed
                // the same three into the total, which was the whole truth while
                // the chain was three deep and became a heartbeat that could not
                // mention the deep field at all -- in the line whose only job is
                // saying which cascades the screen is asking for.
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

                // ══ ...AND WHAT THAT FEEDBACK ACTUALLY GOT, WHICH IS THE
                //    READING SHIFT 24 ADDED AND THE ONE THAT SAYS THE LOOP IS
                //    CLOSING ═══════════════════════════════════════════════════
                //
                // The line above says what the screen ASKED for. Since the
                // radius streamer was re-aimed at L2, this is very nearly the
                // whole of L1's fill rate -- so `loaded` sitting at zero while
                // `requested` climbs is the loop failing to close, and it is
                // invisible in every other counter here (the arena would simply
                // read as quiet).
                //
                // ⚠️ AND THE SCOUT IS THE OTHER HALF OF THE SAME QUESTION, which
                // is why the two are on one line. The screen can only confirm
                // what it is already drawing; the SCOUT is the only thing that
                // can ask for a page nothing is drawing yet, so on a cold start
                // or a fast rotation the scout's numbers move first and the
                // screen's follow. Both at zero with an empty picture is the
                // empty-world fixed point (voxelStreamer.h); the scout finding
                // things while the screen stays at zero means the requests are
                // arriving and the geometry is not being built from them.
                if (const compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
                    const compute::svo::VoxelStreamingStats& ss = streamer->stats();
                    LOG_INFO("[Editor] Screen-space L1: {} requested / {} loaded this tick | "
                             "scout {} requested / {} loaded | "
                             "L2 sectors {} asked, {} read, {} already held",
                             ss.visibleRequested, ss.visibleLoaded,
                             ss.scoutRequested, ss.scoutLoaded,
                             ss.sectorsRequested, ss.sectorsFaulted, ss.sectorsAlreadyResident);

                    // ══ WHERE THE SCOUT'S ATTENTION WENT, PER CASCADE ═════════
                    //
                    // ⚠️ THIS IS THE READING THAT SAYS THE DEEP CASCADES ARE
                    // BEING REACHED AT ALL, and nothing else here can say it.
                    // Every other counter in this heartbeat is about L1, and the
                    // whole argument for the deep chain is that the far field
                    // stops arriving in L1 -- so a chain that is working shows
                    // up HERE, as requests at cascades 3 and beyond, and shows
                    // up everywhere else as an absence.
                    if (streamer->scoutReady()) {
                        const compute::svo::SvoScoutStats& sc = streamer->scoutStats();

                        // Named `perCascade` and not `byLod`: an enclosing lambda
                        // in this function already has a `byLod`, and /W4's C4456
                        // is right that two things a hundred lines apart with one
                        // name is how the wrong one gets read.
                        std::string perCascade;
                        for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                            if (sc.foundByLod[lod] == 0) continue;
                            if (!perCascade.empty()) perCascade += ' ';
                            perCascade += "L" + std::to_string(lod) + ":"
                                        + std::to_string(sc.foundByLod[lod]);
                        }
                        if (perCascade.empty()) perCascade = "none";

                        LOG_INFO("[Editor] Scout: {} rays, {} unique pages last march [{}] | "
                                 "{} fine + {} coarse served, {} list overflows",
                                 sc.rays, sc.lastFound, perCascade,
                                 sc.fineServed, sc.coarseServed, sc.overflowed);
                    }
                }

                // ══ THE HYBRID, AS TWO RATIOS ═════════════════════════════════
                //
                // ⚠️ `decodes` AGAINST `regenerations` NO LONGER MEASURES A CACHE
                // THAT COULD BE TURNED OFF. Under the hybrid rule it measures the
                // SPLIT OF THE WORLD: decodes are the voxelized half, which has no
                // alternative, and regenerations are the live CSG half, which
                // §0.12.10 measured as the cheaper answer. In a world nothing has
                // voxelized, 0% is correct and is not a verdict on anything.
                //
                // AND `sectorChunks / sectorEncodes` IS THE BATCHING RATIO. It
                // was 1.0 -- one chunk per encode against an eviction rate of
                // thousands a second -- and now approaches 64. A figure near 1 means
                // the batch is finding no siblings, which is a voxelize pass
                // visiting chunks out of sector order, not a tuning problem.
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

                    if (pagerStats.sectorFaultIns) {
                        LOG_INFO("[Editor] L2 prefetch: {} sector fault-ins unpacked {} chunks "
                                 "({:.1f} per request, {} partial)",
                                 pagerStats.sectorFaultIns, pagerStats.sectorPrefetched,
                                 (double)pagerStats.sectorPrefetched
                                     / (double)pagerStats.sectorFaultIns,
                                 pagerStats.sectorPartials);
                    }

                    // ⚠️ BYTES PER ENTRY, AND *NOT* AN AGGREGATE COMPRESSION
                    // RATIO. The obvious line here is `entries * 32768 / stored`,
                    // and it is actively misleading: this world is mostly air, an
                    // air chunk encodes to about 100 bytes, so that figure CLIMBS
                    // as the cache fills with emptiness. A measured 290x was
                    // observed on a run whose cache was doing nothing useful
                    // whatsoever -- a metric that improves the more useless work
                    // is done is worse than no metric.
                    //
                    // The average entry size does not have that property: ~100 B
                    // says the cache is holding air, ~2 KB says it is holding
                    // terrain. Read it with the recovery line above, which is what
                    // says whether either kind is being asked for again.
                    //
                    // `held` is what the BUDGET spends and `stored` is what the
                    // codec produced, so the gap between them is what the size
                    // classes cost; both against `pooled`, which is the RAM the
                    // process is actually holding.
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

                    // ⚠️ THE TWO NUMBERS THAT ARE PROBLEMS RATHER THAN COSTS.
                    // `evictions` is the budget working as designed -- each one is
                    // a future CSG re-evaluation and is expected to be non-zero in
                    // a session that flies a long way. `overruns` is not: it means
                    // the cache was asked to hold save-format bytes and grew past
                    // its budget rather than drop them, which says the durable
                    // tier is missing. `oversize` must stay zero -- the top size
                    // class holds the codec's worst case for one chunk.
                    if (s.warmEvictions || s.budgetOverruns || s.oversizeRejects) {
                        LOG_INFO("[Editor] L2 pressure: {} warm entries dropped | {} budget "
                                 "OVERRUNS (durable bytes in the cache) | {} oversize rejects | "
                                 "hits {} misses {}",
                                 s.warmEvictions, s.budgetOverruns, s.oversizeRejects,
                                 s.hits, s.misses);
                    }
                }
            }

            // ══ THE COARSE CASCADES, AND THE ONE RATIO THAT SAYS THEY WORK ═══
            //
            // A coarse page covers 8 or 64 chunks, so `resident/groups` is a
            // residency FRACTION rather than a count -- the migration's claim is
            // that the far field is affordable, and this is where that stops
            // being an argument. Read `fills` against `hits`: fills are CSG
            // evaluations actually issued, hits are asks a resident page already
            // answered, and a fills rate that stays high once the backlog has
            // drained means groups are being evicted and immediately re-asked
            // for -- the coarse pool is too small for the view.
            //
            // `refills` is separate from `fills` on purpose. It counts pages
            // re-evaluated because the CSG tree moved under them, so it should
            // spike on an edit and sit at zero otherwise; it climbing while
            // nothing is being edited means invalidateFills() is being driven by
            // something that is not a real change.
            const compute::svo::SvoManager* svoManager = simEngine.getSvoManager();
            if (const compute::svo::CoarsePager* coarse = simEngine.getCoarsePager()) {
                const compute::svo::CoarsePagerStats& cs = coarse->stats();
                for (uint32_t lod = 1; lod < compute::svo::SVO_MAX_LODS && svoManager; ++lod) {
                    if (!coarse->handles(lod)) continue;

                    const compute::svo::DensityArena* arena = coarse->arena(lod);
                    if (!arena) continue;

                    const compute::svo::DensityArenaStats& as = arena->stats();
                    const size_t groups = (size_t)svoManager->getCoarseGridX(lod)
                                        * svoManager->getCoarseGridY(lod)
                                        * svoManager->getCoarseGridZ(lod);

                    // ⚠️ `blends` IS THE ONE TO READ ON A BAKED SCENE. `fills`
                    // climbing while it stays at 0 means every group of this
                    // cascade was evaluated against a CSG stack that no longer
                    // exists, i.e. the far field is resident and empty.
                    LOG_INFO("[Editor] Coarse L{}: {}/{} slots hold {} groups ({} chunks each) | "
                             "fills {} refills {} hits {} evictions {} full {} | decoded {} "
                             "blends {}",
                             lod, as.slotsInUse, as.slotsInUse + as.freeSlots, groups,
                             compute::svo::coarseGroupChunks(lod),
                             cs.fills[lod], cs.refills[lod], cs.hits[lod],
                             cs.evictions[lod], cs.arenaFull[lod],
                             cs.decodes[lod], cs.layerBlends[lod]);
                }
            }
        }

        // 2. The signal below runs on the main stream, so it has to be ordered
        //    after the extraction that runs on the async one -- otherwise DX12 is
        //    told the buffers are ready while they are still being filled.
        simEngine.bridgeExtractionToMainStream();

        if (signalValue > 0) {
            simEngine.signalSyncFence(signalValue, mainStream);
        }
    }

    void EditorVoxelWorld::destroy() {
        if (!available) return;

        // The command hooks close over `this`. Whoever still holds the context
        // must not be able to call into a destroyed SimulationEngine.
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

        // Before SimulationEngine::destroy() and before cuda.destroy(): the
        // VRAM tier holds a device allocation, a pinned host allocation and a
        // stream, and freeing those after the context is gone is a driver error
        // at exit that looks like a CUDA bug and is not one. It also flushes
        // dirty packets, which is the last chance to save them.
        shutdownWaterfall();

        // Before SimulationEngine::destroy(): these are CUDA mappings of DX12
        // textures and tearing them down talks to the driver, which is a thing
        // to do while the context is still whole.
        releaseLayerTextures();

        simEngine.destroy();
        cuda.destroy();

        available    = false;
        terrainReady = false;
    }

    void EditorVoxelWorld::update(entt::registry& registry) {
        if (!available) return;

        updateTerrain();

        // Before the rocks, not after. A rock's restore reads the terrain field
        // it is being carved out of, so compositing first means an edit made in
        // the same frame as a terrain change is stamped against the new ground
        // rather than against last frame's.
        syncTerrainLayers(registry);

        // And after the layers, because restoring strokes recomposites the whole
        // canvas -- doing it before syncTerrainLayers() would have this frame's
        // layer edits composited on top of a canvas that was about to be
        // rebuilt anyway, which is one wasted full-canvas pass per load.
        replaySculptFrom(registry);

        syncRocks(registry);

        // AFTER syncRocks(), because it is the pass that raises the dirty rects
        // this one adds to -- and BEFORE tickVoxelize(), because a layer the user
        // has just undone must not be composited into the chunks the migration is
        // about to read.
        syncVoxelLayers(registry);

        // LAST. It no longer READS anything the passes above write -- the bake
        // runs on a worker over its own scratch -- but it is where a finished
        // bake becomes a registered layer, and registering one is a change to
        // what the next chunk fault composites. Doing it after this frame's
        // edits keeps "the layer arrived" ordered behind "the scene changed",
        // which is the order the completion callback's entity creation assumes.
        tickVoxelize();
    }

    // ==========================================================================
    // "VOXELIZE PROCEDURAL LAYER"
    //
    // The migration from live CSG maths onto the codec's rails. offlineVoxelizer.h
    // has the mechanism and the reasoning, and voxelizeTask.h has the threading;
    // what lives here is the three things that need the EDITOR: which layer, what
    // it will cost, and who destroys the primitives at the end.
    // ==========================================================================

    namespace {
        /// The entity carrying @p uuid, or entt::null. A linear scan over the
        /// UUID pool, which is tens of entries and runs once per voxelize -- the
        /// editor has no uuid index and building one for this would be a cache to
        /// keep in step for no measurable gain.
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

    // ⚠️ THE BLEND COMES FROM THE LAYER BEING VOXELIZED, NOT FROM A DEFAULT.
    //
    // A voxelized layer has to composite exactly as its procedural ancestor
    // composited, or pressing the button changes the picture -- which is the one
    // thing the migration promises it does not (§0.13.7). Union is the fallback
    // only for a root that is not a ProceduralLayer at all, where there was no
    // authored blend to preserve.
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

        // The tree, re-derived from the registry exactly as the fill paths do.
        // Cheap -- tens of nodes -- and it is what makes the influence box the
        // same one the bake would use rather than a second derivation.
        compute::svo::CsgTree tree;
        tree.rebuild(registry, compute::svo::csgContextFromSettings(settings));

        const compute::svo::WorldBounds bounds = tree.influenceBounds(layerUuid);
        if (bounds.isEmpty()) return false;

        // ⚠️ THE SAME FUNCTION THE BAKE WALKS, not a second derivation of it.
        // A dialog quoting a page count the pass does not spend is how a
        // footprint acquires two authorities -- see voxelizeFootprint.h, whose
        // whole reason for existing is that this arithmetic used to be written
        // out at each point of use.
        compute::svo::VoxelizeFootprint footprint;
        if (!compute::svo::computeVoxelizeFootprint(svo->getWorldConfig(),
                                                    compute::svo::SVO_MAX_LODS,
                                                    bounds, footprint)) {
            return false;
        }

        outPages = footprint.totalPages();
        outBytes = compute::svo::estimateVoxelizeBytes(footprint);
        return true;
    }

    bool EditorVoxelWorld::beginVoxelize(entt::registry& registry, uint64_t sourceUuid,
                                         uint64_t voxelizedUuid,
                                         std::function<void(const VoxelizeOutcome&)> onComplete) {
        if (!available || sourceUuid == 0) return false;

        // The baked uuid is what the layer is KEYED BY, so a zero would produce a
        // layer nothing can ever name -- unremovable, and composited forever. See
        // the header on why the two uuids are separate.
        if (voxelizedUuid == 0) {
            LOG_ERROR("[Editor] Cannot voxelize: no uuid was minted for the baked entity. The "
                      "layer would be unreachable from the scene and could never be undone.");
            return false;
        }

        if (voxelizeTask.isRunning()) {
            LOG_WARN("[Editor] A layer is already baking; refusing to start another. The "
                     "voxelizer owns one scratch pool and one encoder.");
            return false;
        }

        compute::svo::SvoManager*         svo    = simEngine.getSvoManager();
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();

        // The registry, not the global sector tier, is what a voxelize needs: the
        // bytes go to the layer. Its absence means the compositor did not come
        // up, and without a compositor nothing could rebuild a layer's chunks --
        // so refusing here is refusing to create data the engine cannot serve.
        if (!svo || !layers) {
            LOG_ERROR("[Editor] Cannot voxelize: this world has no compositing pipeline, so the "
                      "density would be evaluated and then have nowhere to live.");
            return false;
        }

        // ══ THE BAKE IS OFFLINE, SO IT NEEDS ITS OWN MACHINE ════════════════
        //
        // Brought up lazily: a session that never presses the button never pays
        // the 2 MiB of scratch or the encoder's pinned staging buffers.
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

        // ══ WHAT THE RESULT INHERITS, CAPTURED NOW ══════════════════════════
        //
        // While the registry is in hand and before a worker touches anything.
        // The footprint is filled in at the END, from the bake's own footprint,
        // so the layer is described by the box that was actually walked rather
        // than by a second rounding of the same world bounds.
        pendingLayerDesc = compute::svo::VoxelLayerDesc{};
        pendingLayerDesc.uuid  = voxelizedUuid;                       // keyed to the SCENE ENTITY
        pendingLayerDesc.name  = layerName(registry, sourceUuid); // ...named after its ancestor
        pendingLayerDesc.blend = layerBlendMode(registry, sourceUuid,
                                                pendingLayerDesc.blendRadius,
                                                pendingLayerDesc.order);

        // The mode is chosen HERE and travels on the request, so the worker does not
        // read process state a tick later than the decision was made. The global
        // bypass supplies the default, which is what keeps `--raw-codec` end to end.
        const compute::svo::VoxelStorageMode storage =
            compute::svo::sectorCodecBypassed() ? compute::svo::VoxelStorageMode::Raw
                                                : compute::svo::VoxelStorageMode::Compressed;

        if (!voxelizeTask.start(&cuda, &offlineVoxelizer, tree, sourceUuid, bounds,
                                compute::svo::SVO_MAX_LODS, context.bandMetres, storage)) {
            return false;
        }

        voxelizingUuid       = voxelizedUuid;
        voxelizingSourceUuid = sourceUuid;
        voxelizeComplete     = std::move(onComplete);
        return true;
    }

    // ==========================================================================
    // THE LAYER'S LIFETIME IS THE SCENE ENTITY'S
    //
    // An engine VoxelLayer is not a thing the user can see. What they can see is
    // an entity in the outliner carrying VoxelLayerComponent, and every way they
    // have of getting rid of one -- Delete, Ctrl+Z over the voxelize itself, a
    // scene load, Stop after a Play snapshot -- ends with that entity gone.
    //
    // ⚠️ THE UNDO CASE IS THE ONE THIS EXISTS FOR. Ctrl+Z revives the CSG
    // primitives. If the engine layer survived that, the region would be
    // described TWICE -- once by the restored expression and once by the layer --
    // which for a Union is invisible and for a Subtract removes what it should
    // have kept. That is not a stale cache; it is two live authorities over one
    // volume, which is the same class of bug as the phantom CSG orphan.
    //
    // A reconcile rather than an entt::on_destroy hook, for the reason syncRocks()
    // reconciles: the undo stack, the Play/Stop snapshot and a scene load all
    // replace entities wholesale, and the signal fires for each in ways that are
    // hard to tell apart from a real delete. "Does a live entity still claim this
    // layer" answers all of them the same way and cannot be forgotten by a new
    // code path.
    // ==========================================================================
    void EditorVoxelWorld::syncVoxelLayers(entt::registry& registry) {
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
        if (!layers || layers->empty()) return;

        // The uuids the scene still claims. Gathered once rather than searched
        // per layer: the registry holds a handful of layers and the view is a
        // few tens of entities, so this is one pass over each.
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

        // ⚠️ THE RULE ITSELF LIVES IN voxelLayerReconcile.h, WHICH NEEDS NO
        // ENGINE. It decides what gets DELETED, and a whole voxelize pass was
        // once lost to it being fed a claim list built from the wrong uuid,
        // so the decision is asserted directly rather than only through this
        // function -- which cannot run without CUDA and a world. `voxelizingUuid`
        // is the in-flight exemption: between begin() and the completion
        // callback nothing in the scene claims that layer and it is not an
        // orphan, it is unborn.
        const std::vector<uint64_t> collect =
            planVoxelLayerReconcile(registered, claimed, voxelizingUuid);
        if (collect.empty()) return;

        // The footprint is captured BEFORE the removal, because it is the thing
        // that has to be repainted and the layer is what knows it.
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

        // ⚠️ AND THE FOOTPRINT HAS TO BE REPAINTED, or the chunks the layer was
        // compositing into keep its density until something happens to evict
        // them -- the "wrong until you fly away and come back" failure that reads
        // as a streaming bug. Removing an input is exactly as much a change as
        // moving a node, and the tree has no way to notice because nothing in it
        // ever referred to the layer.
        //
        // ⚠️ AFTER the removal, not before: applyCsgEdits() ends by compositing
        // every REGISTERED layer back over the chunks it repainted, so a rect
        // raised while the layer was still in the registry would be undone by the
        // same pass that serviced it.
        if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
            for (const Orphan& orphan : orphaned) rocks->markDensityDirty(orphan.region);
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // PERSISTENCE
    //
    // Read the block over the declarations in editorVoxelWorld.h first: one
    // `.voxel` per layer, in a `<scene stem>.layers` directory beside the
    // `.scene`, named by the layer's uuid.
    // ══════════════════════════════════════════════════════════════════════

    std::string EditorVoxelWorld::layerDirectoryFor(const std::string& scenePath) {
        if (scenePath.empty()) return {};

        const std::filesystem::path scene(scenePath);
        std::filesystem::path dir = scene.parent_path();
        dir /= scene.stem().string() + ".layers";
        return dir.string();
    }

    namespace {
        /// `<dir>/<uuid as 16 hex digits>.voxel`. One place, because a save that
        /// spells this differently from the load is a layer that vanishes on
        /// reload with both halves looking correct.
        std::string layerFilePath(const std::string& dir, uint64_t uuid) {
            char name[32] = {};
            std::snprintf(name, sizeof(name), "%016llx.voxel",
                          static_cast<unsigned long long>(uuid));
            return (std::filesystem::path(dir) / name).string();
        }
    } // namespace

    void EditorVoxelWorld::saveVoxelLayers(entt::registry& registry,
                                           const std::string& scenePath) {
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
        if (!layers || layers->empty()) return;

        const std::string dir = layerDirectoryFor(scenePath);
        if (dir.empty()) return;

        layerDirectory = dir;

        // ⚠️ ONLY THE LAYERS THE DOCUMENT STILL CLAIMS. An engine layer with no
        // entity is one syncVoxelLayers() is about to collect (an undone
        // voxelize, a cancelled one), and writing it would put a file on disk
        // that the very next load would find, register, and composite -- reviving
        // a layer the user deleted, which for a Subtract removes what it should
        // have kept. The same "does a live entity claim this" question the
        // reconcile asks, asked at the other end of the layer's life.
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

            // ⚠️ ONLY Frozen LAYERS HAVE DENSITY OF THEIR OWN. A Canvas layer is
            // the terrain substrate and is described by the scene; asking for a
            // `.voxel` for one would look for a file that correctly does not
            // exist and log a miss for every scene ever authored.
            if (view.get<const core::VoxelLayerComponent>(entity).source
                != core::VoxelLayerSource::Frozen) {
                continue;
            }

            if (layers->find(uuid)) continue;   // already registered; a reload of the same scene

            const std::string path = layerFilePath(dir, uuid);
            if (!std::filesystem::exists(path, error)) {
                // A Frozen layer entity with no sidecar. Not fatal and worth a
                // line: it is what a scene saved by a build before this shift
                // looks like, and what a hand-copied `.scene` without its
                // `.layers` directory looks like. The entity stays, the outliner
                // shows it, and it composites nothing.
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

            // ⚠️ AND THE FOOTPRINT IS REPAINTED, exactly as removing a layer
            // repaints it. Adding an input is as much a change as removing one,
            // and the CSG tree cannot notice because nothing in it refers to the
            // layer -- so any chunk of that region already resident would keep
            // compositing without it until something happened to evict it. The
            // mirror image of syncVoxelLayers()' removal half, and the same
            // failure if it is left out.
            if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
                const compute::svo::SvoWorldConfig config = svo->getWorldConfig();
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
                rocks->markDensityDirty(region);
            }
        }

        // ⚠️ AND THE TOPOLOGY IS MERGED INTO THE GLOBAL TABLES, WHICH IS THE
        // DIFFERENCE BETWEEN A LOADED SCENE AND A VISIBLE ONE.
        //
        // Everything above deliberately reads no density: `openFile()` takes a
        // header and a directory and stops, which is what lets a world-covering
        // layer load instantly. The cost of that is a page table still full of
        // SVO_PAGE_EMPTY -- and EMPTY does not mean "not resident", it means
        // "there was never anything here", so `svo_scout.cu` takes the
        // empty-space skip over the entire world, reports nothing, and the next
        // frame's rays see the same empty world. `Big_Vox.scene` sat in that
        // fixed point with every counter reading normal.
        //
        // Stamping the directories breaks it. It reads no payload either -- it
        // transcribes what the file already told us -- so the instant load is
        // preserved and the world becomes discoverable. See svoLayerTopology.h.
        if (opened > 0) {
            const compute::svo::LayerTopologyStamp stamp =
                compute::svo::stampAllLayerTopology(*svo, *layers);

            LOG_INFO("[Editor] Layer topology merged into the SVO: {} page(s) stamped across "
                     "cascades 0x{:03x} (placeable 0x{:03x}) from {} sector(s); {} cell(s) were "
                     "already claimed.",
                     stamp.totalStamped(), stamp.stampedCascades, stamp.placeableCascades,
                     stamp.sectorsWalked, stamp.alreadyClaimed);

            // ⚠️ A CASCADE GAP IS A GAP IN THE FALLBACK CHAIN. Rule 4 walks UP
            // the cascade chain when a mesh is missing, and it can only find a
            // parent that something was asked to produce. A layer whose file
            // stops at cascade 2 has no ancestors above it, so the walk runs off
            // the top and the renderer draws nothing -- which looks like a
            // meshing bug and is a bake that was run with a shallow maxLod.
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

    void EditorVoxelWorld::cancelVoxelize() {
        if (!voxelizeTask.isRunning()) return;

        // WARNING: NOTHING IS ROLLED BACK, BECAUSE NOTHING WAS COMMITTED. This is
        // the property the offline bake bought and the old cursor could not have:
        // a cancelled migration used to leave a half-populated VoxelLayer that no
        // scene entity would ever claim, plus whatever it had already forced
        // through the global arena. The bake writes to its own scratch and hands
        // back host bytes, so cancelling drops a vector -- the world has not been
        // touched at any point, and the CSG stack is still describing the region
        // exactly as it did before the button was pressed.
        LOG_INFO("[Editor] Voxelize cancelled at {:.0f}%. Nothing was written to the world.",
                 100.0f * voxelizeTask.progress());

        voxelizeTask.cancel();

        // The worker is asked to stop and is collected by tickVoxelize() on a
        // later frame -- joining here would block the editor for up to one
        // sector's encode. The callback is dropped now so a bake that lands
        // between the cancel and the collect cannot fire it.
        voxelizeComplete     = nullptr;
        voxelizingUuid       = 0;
        voxelizingSourceUuid = 0;
    }

    // ==========================================================================
    // COLLECTING A BAKE
    //
    // WARNING: EVERYTHING HERE IS MAIN THREAD, AND THAT IS THE DIVISION OF
    // LABOUR. The worker produced host bytes and nothing else; a VoxelLayer needs
    // the CudaManager, and a SectorBitstreamStore over a BitstreamArena is not
    // thread-safe. So the layer is CONSTRUCTED here, in one tick, from a result
    // that is already complete -- which is why there is no moment at which a
    // half-built layer is registered and no window in which syncVoxelLayers()
    // could collect one.
    // ==========================================================================
    bool EditorVoxelWorld::finishVoxelize(const compute::svo::OfflineVoxelizeResult& result) {
        compute::svo::SvoManager*         svo    = simEngine.getSvoManager();
        compute::svo::VoxelLayerRegistry* layers = simEngine.getVoxelLayers();
        if (!svo || !layers) return false;

        // WARNING: THE FOOTPRINT COMES FROM THE BAKE, not from a second rounding
        // of the world bounds. It is the box that was actually walked, so the
        // layer cannot claim coverage of a chunk it never stored -- which
        // composites as air and is the hole half of the bug this shift opened on.
        const compute::svo::PageBox& fine = result.footprint.box[0];
        if (fine.empty) return false;

        compute::svo::VoxelLayerDesc desc = pendingLayerDesc;
        desc.minCx = fine.minX; desc.maxCx = fine.maxX;
        desc.minCy = fine.minY; desc.maxCy = fine.maxY;
        desc.minCz = fine.minZ; desc.maxCz = fine.maxZ;

        auto layer = std::make_unique<compute::svo::VoxelLayer>();
        if (!layer->initialize(&cuda, desc, svo->getGridX(), svo->getGridY(), svo->getGridZ())) {
            LOG_ERROR("[Editor] Could not create the voxel layer; the bake is discarded and the "
                      "CSG stack is untouched.");
            return false;
        }

        // WARNING: FILED BEFORE THE LAYER IS REGISTERED. A layer in the registry
        // is composited from the very next chunk fault, so registering one whose
        // store is still empty would paint air over the region for however many
        // frames the install took.
        if (!compute::svo::installVoxelize(result, layer->store())) {
            LOG_ERROR("[Editor] The layer's store rejected part of the bake; the whole result is "
                      "discarded rather than registering a layer with a hole in it.");
            return false;
        }

        compute::svo::VoxelLayer* owned = layers->add(std::move(layer));
        if (!owned) return false;

        // ⚠️ THE SAME STAMP THE LOAD PATH MAKES, FOR THE SAME REASON, AND IT IS
        // NOT REDUNDANT HERE. A freshly baked layer's chunks were composited
        // from the CSG stack a moment ago, so many of their cells hold live page
        // indices and the stamp leaves those alone. The ones it does write are
        // the pages the bake produced that nothing had made resident -- the
        // whole far half of the footprint, which is exactly the part a camera
        // has to be able to discover once it turns towards it. Without this the
        // layer would only ever be visible where it happened to already be.
        const compute::svo::LayerTopologyStamp stamp =
            compute::svo::stampLayerTopology(*svo, *owned);
        LOG_INFO("[Editor] Baked layer topology merged: {} page(s) stamped, {} already claimed.",
                 stamp.totalStamped(), stamp.alreadyClaimed);

        // WARNING: AND THE FOOTPRINT HAS TO BE REPAINTED. The chunks the layer
        // covers were composited before it existed, so they hold the CSG stack's
        // answer and nothing has told them otherwise. Destroying the primitives
        // raises its own dirty rect through the tree, but that is the CALLER's
        // business and may not happen at all -- the source layer can have been
        // deleted while the bake ran. Raising it here makes the repaint a
        // property of the layer arriving rather than of what happens afterwards.
        //
        // Derived through pageBoxWorldBounds() and not from getVoxelSizeY(): the
        // grid is uniform in the X-derived voxel size, and a region built the
        // other way drifts a whole chunk row by mid-height. voxelizeFootprint.h
        // has the measurement.
        if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
            rocks->markDensityDirty(
                compute::svo::pageBoxWorldBounds(svo->getWorldConfig(), 0, fine));
        }
        return true;
    }

    void EditorVoxelWorld::tickVoxelize() {
        compute::svo::OfflineVoxelizeResult result;
        if (!voxelizeTask.poll(result)) return;    // still baking, or nothing started

        // A cancelled or failed bake. poll() has joined the worker and released
        // the tree; there is nothing to undo because nothing was committed.
        if (!result.ok) {
            if (voxelizingUuid != 0) {
                LOG_ERROR("[Editor] The bake of layer {:016x} did not complete; no layer has been "
                          "created and the CSG stack still describes the region.",
                          voxelizingSourceUuid);
            }
            voxelizingUuid       = 0;
            voxelizingSourceUuid = 0;
            voxelizeComplete     = nullptr;
            return;
        }

        // Cancelled between the worker finishing and this collect: the callback
        // was dropped by cancelVoxelize() and the result is deliberately thrown
        // away rather than installed behind the user's back.
        if (voxelizingUuid == 0 || !voxelizeComplete) {
            LOG_INFO("[Editor] A completed bake arrived after the request was cancelled; "
                     "discarding {} sector(s).",
                     static_cast<uint32_t>(result.sectors.size()));
            voxelizeComplete = nullptr;
            return;
        }

        if (!finishVoxelize(result)) {
            voxelizingUuid       = 0;
            voxelizingSourceUuid = 0;
            voxelizeComplete     = nullptr;
            return;
        }

        // == THE PRIMITIVES GO NOW AND NOT ONE TICK EARLIER ====================
        //
        // Until this instant the CSG stack was the only description of the
        // region, and it was correct. The layer is registered and filed as of the
        // line above, so the two now describe it identically -- which is the one
        // moment at which the primitives can be destroyed without anything
        // flickering.
        //
        // WARNING: BOTH UUIDS, AND THE CALLBACK NEEDS BOTH. voxelizingUuid is
        // what the engine keyed the new VoxelLayer by and is what the entity the
        // callback creates has to carry; voxelizingSourceUuid names the CSG
        // subtree the callback destroys. Handing over only the first makes the
        // callback look the voxelized uuid up in the
        // scene, find nothing (its entity does not exist yet, and creating it is
        // the callback's whole job), give up, and leave a freshly encoded layer
        // that syncVoxelLayers() collects on the next frame. See VoxelizeOutcome.
        VoxelizeOutcome outcome;
        outcome.sourceUuid = voxelizingSourceUuid;
        outcome.voxelizedUuid  = voxelizingUuid;

        auto done = std::move(voxelizeComplete);

        voxelizingUuid       = 0;
        voxelizingSourceUuid = 0;
        voxelizeComplete     = nullptr;

        LOG_INFO("[Editor] Voxelize complete: source layer {:016x} is now the codec-backed layer "
                 "{:016x}. {} sectors, {} pages [{}], {:.2f} MiB.",
                 outcome.sourceUuid, outcome.voxelizedUuid, result.stats.sectorsEncoded,
                 result.stats.totalWritten(),
                 compute::svo::formatPerCascade(result.stats.written),
                 result.stats.bytes / (1024.0 * 1024.0));

        if (done) done(outcome);
    }

    // ==========================================================================
    // TERRAIN
    //
    // OPTIONAL. An empty world has none, and that is now a fully supported and
    // default state rather than a broken one: RockModifierSystem restores a
    // chunk to air when there is no heightmap to restore it to (see
    // restoreBaseField()), so an edit in an empty world lands and can be taken
    // back out again.
    //
    // Everything below is therefore a no-op until a scene's settings name a
    // heightmap.
    // ==========================================================================
    void EditorVoxelWorld::updateTerrain() {
        if (!terrainRequested()) return;

        // The completion callback below is what flips terrainReady, and it runs
        // on the voxeliser's worker thread. Picking that up here, on the frame
        // after it happens, is what schedules the replay.
        if (terrainReady) {
            if (!replayPending && !loggedWaitingForTerrain) return;
            if (loggedWaitingForTerrain) {
                LOG_INFO("[Editor] Terrain is up; replaying rocks authored before it.");
                loggedWaitingForTerrain = false;
            }
            return;
        }

        if (voxelisationStarted) return;

        // Already imported, and the world was wiped out from under it -- a
        // "Clear Voxel World" on a scene that does want terrain. The texture is
        // still mapped into CUDA, so the whole asset load is skipped and the
        // voxelisation is simply dispatched again. Without this branch the
        // asset handle has long since been released (see the end of
        // dispatchVoxelisation) and the terrain would never come back.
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

        if (heightmapHandle->state != core::AssetState::Ready) return; // still streaming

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

        // The fallback is NOT published from here any more. This handed the
        // imported heightmap to the SvoManager as the world's 2.5D surface,
        // which is precisely the arrangement the hybrid rework replaced: the
        // fallback is now the composited TerrainCanvas, and a scene's terrain
        // reaches it as a VoxelHeightmapComponent layer rather than as this
        // one privileged texture. Publishing here would overwrite the canvas
        // handles with a normalised heightfield, and the tile shader -- which
        // now reads absolute metres -- would draw it at 1/300th of its height.

        dispatchVoxelisation(texture->getWidth(), texture->getHeight());

        // Released once the import has succeeded: CUDA now holds its own
        // mapping of the texture and a re-voxelisation goes through the
        // heightmapTex branch above rather than through the asset system again.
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

        // Not config.worldMax.y: the heightmap's full range maps onto
        // settings.terrainHeightMetres above the world floor, and the space above
        // that is headroom for the editor to build in. Passing the grid's ceiling
        // instead would stretch the terrain to fill it.
        opts.worldMaxY = config.worldMin.y + settings.terrainHeightMetres;
        opts.heightmapWidth  = width;
        opts.heightmapHeight = height;

        LOG_INFO("[Editor] Voxelising the terrain...");

        // terrainReady is set HERE, from the worker, and not next to the call.
        // voxelizeHeightmap() is asynchronous, and the terrain source the
        // per-chunk restore reads is recorded by that worker -- so treating the
        // dispatch as completion opens a window in which every rock edit is
        // restored against air instead of against the terrain that is about to
        // exist. That window is exactly where a scene's rocks land when the
        // editor opens one at startup.
        voxelizer->voxelizeHeightmap(heightmapTex, opts, [this]() {
            CUDA_CHECK(cuStreamSynchronize(cuda.getAsyncStream()));
            replayPending = true;   // rocks authored while there was no terrain
            terrainReady  = true;   // published last: it is what gates the replay
            LOG_INFO("[Editor] Terrain voxelised - voxel editing is live.");
        });

        voxelisationStarted = true;
    }

    // ==========================================================================
    // ROCK RECONCILIATION
    //
    // Runs every frame and dispatches nothing in the common case. The comparison
    // is against what was last *written into the world*, not against the previous
    // frame's registry, so a value that is dragged away and back to where it
    // started costs one dispatch out and one back rather than one per frame in
    // between.
    // ==========================================================================
    template <typename Component, typename SameFn, typename DispatchFn, typename StoreFn>
    void EditorVoxelWorld::reconcileModifier(entt::registry& registry,
                                             compute::svo::ModifierShape shape,
                                             SameFn&& same, DispatchFn&& dispatch, StoreFn&& store) {
        auto view = registry.view<Component, core::transform, core::UUIDComponent>();

        for (const entt::entity entity : view) {
            const auto& component = view.get<Component>(entity);
            auto&       xf        = view.get<core::transform>(entity);
            const uint64_t key    = view.get<core::UUIDComponent>(entity).value;

            // Zero is the debug panel's reserved key; an entity carrying it would
            // fight that rock for the same placement.
            if (key == core::EngineContext::kDebugRockKey) continue;

            // ==============================================================
            // A TREE NODE IS NOT A PLACEMENT.
            //
            // An entity carrying VoxelNodeComponent is dispatched by the AST
            // interpreter, which evaluates the whole expression for a chunk in
            // one pass. Leaving it in the flat registry as well would apply it
            // TWICE per chunk -- once by the interpreter and once by the legacy
            // per-placement launch that follows it -- and the second
            // application would compose against a field that already contains
            // the first. For a union that is nearly invisible; for a subtract
            // it carves the void out of itself and the shape reads as
            // corrupted rather than as doubled.
            //
            // The sweep at the end of syncRocks() then removes any placement
            // this entity used to own, so promoting an existing modifier into
            // the tree takes its old density out of the world on the same frame.
            // ==============================================================
            if (registry.all_of<core::VoxelNodeComponent>(entity)) continue;

            auto it = placed.find(key);
            const bool isNew = (it == placed.end());

            // The shape test is what makes swapping the component on an entity
            // work: the key is unchanged and the transform is unchanged, so
            // without it the parameters of the *other* shape would be compared,
            // find nothing different, and leave the old shape in the world.
            const bool changed = isNew || replayPending
                              || it->second.shape != shape
                              || !same(it->second, component)
                              || !sameFloat3(it->second.position, xf.position)
                              || !sameFloat3(it->second.rotation, xf.rotation)
                              || !sameFloat3(it->second.scale,    xf.scale);

            if (changed) {
                // The modifier inverts this matrix to build its world -> local
                // affine, so a stale one puts the shape where the gizmo was last
                // frame. The panels edit the TRS fields and leave the matrix to
                // whoever consumes it, which here is us.
                xf.currentMatrix = xf.getMatrix();

                // Only a dispatch that actually landed is recorded. A refused one
                // -- the page pool is full, the shape is outside the world, the
                // terrain went away -- must stay uncached, or the next frame's
                // comparison finds nothing changed and it is never retried.
                // Silence, permanently, is the worst possible response to a
                // transient failure.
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
        // Held only while a terrain the scene ASKED for is still voxelising. In
        // an empty world isWorldReady() is true immediately and this falls
        // straight through -- which is the whole point of the distinction: the
        // old test was `!terrainReady`, so a world with no heightmap held its
        // modifiers forever and looked, from the outliner, exactly like a world
        // whose modifiers had silently failed.
        //
        // Where the scene does want terrain, holding here keeps the log quiet
        // during the second or two a world takes to voxelise -- which is
        // precisely when a startup scene's rocks are first seen.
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

        // ------------------------------------------------------------------
        // THE CSG TREE, RE-DERIVED ONCE PER FRAME.
        //
        // Ahead of the per-modifier reconciliation below, and unconditionally.
        // The dispatcher reads the tree when it writes a chunk, so a tree that
        // is one frame stale puts a shape where the gizmo was last frame -- and
        // the reconciliation below is exactly what triggers those writes.
        //
        // Cheap enough to do every frame rather than behind a dirty flag: three
        // linear passes over tens of nodes. An incremental version would be the
        // sort of optimisation whose bug is a stale global transform, which is
        // self-consistently wrong and fires no assert.
        // ------------------------------------------------------------------
        if (compute::svo::RockModifierSystem* rocks = simEngine.getRockSystem()) {
            const auto worldSettings = core::SceneSerializer::voxelSettingsOf(registry);
            rocks->setCsgTree(registry, compute::svo::csgContextFromSettings(worldSettings));

            // ...and then act on whatever that rebuild found had moved. A node
            // is not a placement, so nothing in the reconciliation below will
            // ever dispatch one: the tree drives itself off its own dirty
            // rects, which is the whole reason CsgTree accumulates them.
            //
            // A no-op on the frames where nothing changed, which is almost all
            // of them -- it costs one empty-vector test.
            rocks->applyCsgEdits(cuda.getAsyncStream());
        }

        // ------------------------------------------------------------------
        // ...AND THE SAME TREE, FOR THE COARSE CASCADES' FILL.
        //
        // A second evaluator over the same registry, not a second tree: the
        // coarse fill runs on the bake's stream and the edit path on the main
        // one, and CsgEvaluator's chunk-list and program scratch may only be
        // driven by one stream at a time (see CoarsePager::initialize()). What
        // they must share is the SCENE, and re-deriving is how they share it --
        // three linear passes over tens of nodes, which is why the fine path
        // above already does it unconditionally every frame.
        //
        // This call is also the coarse invalidation: it compares the rebuilt
        // tree's version and, when it has moved, stops believing every resident
        // coarse page. Deriving that here rather than from an edit callback
        // means there is no edit path that can forget to declare itself.
        // ------------------------------------------------------------------
        if (compute::svo::CoarsePager* coarse = simEngine.getCoarsePager()) {
            const auto worldSettings = core::SceneSerializer::voxelSettingsOf(registry);
            coarse->setCsgTree(registry, compute::svo::csgContextFromSettings(worldSettings));
        }

        for (auto& entry : placed) entry.second.seen = false;

        // Both shapes, against one cache and one key space -- which is what lets
        // the sweep below remove either without knowing which it is removing.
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

        // The subtractive one. Through the same cache and the same key space as
        // the two above, so the sweep below removes a cave without knowing it is
        // one -- and so swapping a Sphere component for a Cave on the same
        // entity re-dispatches rather than reading the wrong parameter block.
        reconcileModifier<core::VoxelCaveComponent>(
            registry, compute::svo::ModifierShape::Cave,
            [](const AppliedRock& a, const core::VoxelCaveComponent& c) { return sameCave(a.cave, c); },
            [this](uint64_t key, const core::VoxelCaveComponent& c, const core::transform& xf) {
                return simEngine.applyCaveModifier(key, c, xf);
            },
            [](AppliedRock& a, const core::VoxelCaveComponent& c) { a.cave = c; });

        // Whatever was not seen is an entity that was deleted, or one whose
        // modifier component was removed. Either way its density has to come out
        // of the world -- nothing else will ever mention that key again.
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

    // ==========================================================================
    // THE 2.5D TERRAIN CANVAS
    //
    // Terrain is no longer voxelised. A heightfield is a function of world X and
    // Z, and storing it as voxels spends a whole third dimension representing
    // "solid, all the way down" -- which is where the page budget went. It is
    // now composited into a 2D G-buffer (compute::svo::TerrainCanvas) and a
    // macro-chunk is promoted to real voxels only where something genuinely
    // non-heightfield lives in it.
    //
    // Everything below is the editor's half of that: bringing the canvas up, and
    // keeping its layer stack in step with the document.
    // ==========================================================================

    bool EditorVoxelWorld::ensureGlobalCanvas() {
        if (!available || !rendererReady || !targets) return false;

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        if (!svo) return false;

        // Already up. The common path by an enormous margin -- this is called
        // once per frame from update().
        if (svo->getTerrainCanvas()) return true;

        // Not a flag, because the canvas can go away underneath us: a grid
        // change routes through SimulationEngine::reconfigureVoxelWorld(), which
        // destroys and rebuilds the SvoManager IN PLACE to preserve the address
        // three other systems hold -- and the canvas is owned by the object
        // whose contents were just replaced. Asking the SvoManager whether it
        // has one, every frame, is what makes the recovery automatic instead of
        // something applyWorldSettings() has to remember to trigger.
        if (!svo->initGlobalCanvas(targets, compute::svo::kDefaultCanvasResolution)) {
            return false;
        }

        // Every layer in the document now describes a composite into a canvas
        // that no longer holds it. Dropping the cache is what makes the next
        // sync replay the whole stack, exactly as dropping `placed` replays
        // every rock.
        appliedLayers.clear();
        return true;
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
            return false;   // brushed against the sky
        }

        // The dab goes into the PERSISTENT SCULPT LAYER, not onto the canvas.
        // TerrainCanvas::sculpt() accumulates the delta and then recomposites the
        // brush rect from the layer stack with the sculpt layer applied last, so
        // the stroke rides on top of the procedural result and survives the next
        // recomposite of it. See PersistentSculptLayer.
        return canvas->sculpt(hit.x, hit.z, radius, strength, cuda.getMainStream());
    }

    void EditorVoxelWorld::captureSculptInto(entt::registry& registry) {
        if (!available) return;

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        compute::svo::TerrainCanvas* canvas = svo ? svo->getTerrainCanvas() : nullptr;
        if (!canvas) return;

        core::SculptLayerData data;
        if (!canvas->captureSculpt(data)) {
            // Nothing sculpted. An EMPTY block is still stored rather than the
            // key simply being left alone: the context survives a registry
            // clear, so a stale block from a previously loaded scene would
            // otherwise be written into this file as if it were this scene's.
            registry.ctx().insert_or_assign(core::SculptLayerData{});
            return;
        }

        registry.ctx().insert_or_assign(std::move(data));
    }

    // ==========================================================================
    // REPLAYING SERIALISED STROKES
    //
    // Driven from update() rather than from a load hook, and the `replayed` flag
    // is what makes that work: loading a scene rebuilds the registry context, so
    // a freshly parsed block arrives with the flag false and the next frame
    // pushes it into the canvas. Nothing has to know when a load happened.
    //
    // The flag also handles the case the canvas is not up yet. A scene can be
    // loaded before initializeRenderer() has run, so this may find no canvas for
    // several frames; it simply leaves the block unreplayed and tries again.
    // ==========================================================================
    void EditorVoxelWorld::replaySculptFrom(entt::registry& registry) {
        core::SculptLayerData* data = registry.ctx().find<core::SculptLayerData>();
        if (!data || data->replayed) return;

        compute::svo::SvoManager* svo = simEngine.getSvoManager();
        compute::svo::TerrainCanvas* canvas = svo ? svo->getTerrainCanvas() : nullptr;
        if (!canvas || !canvas->isReady()) return;   // no canvas yet; try next frame

        // Marked BEFORE the call, not after. restoreSculpt() legitimately
        // returns false for a resolution mismatch or a malformed block, and
        // retrying that every frame would log the same complaint at the frame
        // rate for as long as the scene is open. One attempt per load is the
        // right number.
        data->replayed = true;

        canvas->restoreSculpt(*data, cuda.getMainStream());
    }

    CUtexObject EditorVoxelWorld::resolveLayerTexture(const core::VoxelHeightmapComponent& layer) {
        // A layer with no URI is authored but not yet pointed at anything. It
        // composites as a flat plane rather than as nothing, which is what lets
        // a user add the component and then find the file.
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

        if (entry.handle->state != core::AssetState::Ready) return 0;   // still streaming

        rhi::gpuTexture* texture = entry.handle->texture.get();
        if (!texture) {
            LOG_ERROR("[Editor] Terrain layer '{}' reported Ready with no texture.",
                      layer.heightmapUri);
            entry.failed = true;
            entry.handle.reset();
            return 0;
        }

        // NO EXPLICIT BARRIER HERE, and that is not an oversight. AssetManager
        // does not publish AssetState::Ready until its upload has been submitted
        // and the copy queue drained, so the texture is already in a shader-read
        // state by the time this line can run; the CUDA import maps the
        // allocation rather than reading it through the graphics pipeline, and
        // the first kernel to sample it is ordered behind the same stream the
        // canvas composites on. This is the identical contract updateTerrain()
        // has always relied on for the legacy heightmap import.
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
            // Views before the external memory that owns their mapping, exactly
            // as releaseTerrain() does.
            if (entry.tex)      { cuTexObjectDestroy(entry.tex);            entry.tex      = 0; }
            if (entry.surface)  { cuSurfObjectDestroy(entry.surface);       entry.surface  = 0; }
            if (entry.mipArray) { cuMipmappedArrayDestroy(entry.mipArray);  entry.mipArray = nullptr; }
            if (entry.extMem)   { cuDestroyExternalMemory(entry.extMem);    entry.extMem   = nullptr; }
            entry.handle.reset();
        }
        layerTextures.clear();
        appliedLayers.clear();
    }

    // ==========================================================================
    // LAYER RECONCILIATION
    //
    // Same shape as syncRocks(), and for the same reasons -- compare against
    // what was last written into the WORLD rather than against last frame's
    // registry, and never cache a dispatch that was refused.
    //
    // THE DIRTY RECT IS THE UNION OF OLD AND NEW.
    //
    // Compositing is destructive over the rect it runs on: the only way to take
    // a layer back out of a stack with no per-layer storage is to clear the rect
    // and replay everything into it. So a layer that MOVED has dirtied two
    // places -- where it is now, and where it no longer is -- and rebuilding
    // only the former leaves a copy of the hill stamped at the old position,
    // with nothing in the document that mentions it. Same for a layer that was
    // deleted, which is why the sweep below unions before it erases.
    // ==========================================================================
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
        compute::svo::BakeRect dirty;   // empty is the identity for unionWith()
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

            // The texture handle is compared as well as the parameters, because
            // resolving is ASYNCHRONOUS: a layer composites as a flat plane
            // while its file streams in, and the arrival of the texture changes
            // nothing a user typed. Without this test the layer would stay flat
            // until something else happened to dirty it.
            const bool layerChanged = isNew
                                   || it->second.tex != tex
                                   || !sameHeightmapLayer(it->second.authored, component);

            if (layerChanged) {
                if (!isNew) dirty.unionWith(it->second.rect);   // where it was
                dirty.unionWith(rect);                          // where it is
                changed = true;
            }

            AppliedTerrainLayer& applied = appliedLayers[key];
            applied.authored = component;
            applied.tex      = tex;
            applied.rect     = rect;
            applied.seen     = true;
        }

        // Deleted layers, and layers whose component was removed. Their ground
        // has to be rebuilt without them; nothing else will ever name that key.
        for (auto it = appliedLayers.begin(); it != appliedLayers.end(); ) {
            if (it->second.seen) { ++it; continue; }
            dirty.unionWith(it->second.rect);
            changed = true;
            it = appliedLayers.erase(it);
        }

        // Heightmaps no live layer names any more. Released here rather than
        // left resident because these are the largest single textures the editor
        // imports, and a user retyping a URI would otherwise accumulate every
        // spelling of it in VRAM for the session.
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

        // SORTED INSIDE setLayers(), not here. The stack was built by walking an
        // entt view and that order is an implementation detail which changes as
        // components are added and removed; TerrainCanvas sorts by
        // (layerOrder, stableId) before any dispatch so the determinism is a
        // property of the system rather than of this call site.
        canvas->setLayers(std::move(stack));

        // One texel of skirt. The compositor writes exactly the texels a layer
        // covers, which leaves the canvas correct but its DERIVATIVES wrong on
        // the boundary -- and the tile shader reconstructs its normal from
        // neighbouring texels, so the first row outside an un-dilated rect would
        // light as if the edit had not happened.
        compute::svo::BakeRect rebuild = dirty;
        rebuild.dilate(1);
        rebuild.clipToCanvas(canvasRes);

        canvas->recomposite(rebuild, cuda.getMainStream());

        LOG_TRACE("[Editor] Terrain canvas recomposited over {}x{} texels ({} layer(s)).",
                  rebuild.width(), rebuild.height(),
                  static_cast<uint32_t>(canvas->layers().size()));
    }

    // ==========================================================================
    // THE NUKE
    //
    // clearRocks() above asks the modifier registry to take its placements back
    // out, chunk by chunk, and is correct exactly as far as that registry is an
    // accurate account of the world. This does not ask: it zeroes the storage.
    //
    // The difference is what the user sees. Density that no placement claims --
    // a voxelised terrain, a dispatch that failed after its chunks were
    // materialised, a page leaked before SvoManager could reclaim one -- is
    // invisible to the registry and survives every clearRocks() ever issued.
    // That is the geometry that "refuses to clear".
    //
    // The re-dispatch afterwards is not a separate step: dropping `placed` is
    // all it takes. syncRocks() compares the registry against that cache, so an
    // empty cache means every modifier in the document reads as new and is
    // stamped again on the very next update() -- against the freshly emptied
    // world, in the same order it would have been built in from a file.
    // ==========================================================================
    void EditorVoxelWorld::clearVoxelWorld(entt::registry& registry) {
        if (!available) return;

        simEngine.clearVoxelWorld();

        // The terrain survives a wipe of the density it produced -- the imported
        // texture is still mapped and the settings still name it -- so it has to
        // be voxelised again, exactly as on a fresh load.
        if (terrainRequested() && heightmapTex) {
            voxelisationStarted = false;
            terrainReady        = false;
        }

        placed.clear();
        replayPending = true;

        LOG_INFO("[Editor] Voxel world cleared. Re-dispatching {} modifier(s) from the scene.",
                 static_cast<uint32_t>(registry.view<core::VoxelRockComponent>().size()
                                     + registry.view<core::VoxelSphereComponent>().size()));

        // Immediately rather than next frame, so the viewport the user is
        // looking at when they press the button shows the result of pressing it.
        update(registry);
    }
    // ==========================================================================
    // THE DIAGNOSTIC DUMP
    //
    // Answers one question no live panel can: WHY is there a hole here when the
    // pools are not full. That needs four things looked at together and none of
    // them survives a screenshot --
    //
    //   density_slots.csv    every slot of every live arena, so "the walk up the
    //                        tree had nowhere to land" is checkable per cascade.
    //   geometry_blocks.csv  what the geometry cache is actually holding.
    //   pageid_requests.csv  the last raster readback verbatim, not a histogram.
    //   spike_tiles.csv      the scout's per-ray outcome for the whole screen.
    //
    // The last two are the pair that separates "nobody asked" from "somebody
    // asked and it never arrived", which is the Silhouette view's question with
    // the numbers attached.
    // ==========================================================================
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

        // --- The density arenas ----------------------------------------------
        if (ctx && ctx->queryDensityArenaMetrics) {
            const core::DensityArenaMetrics m = ctx->queryDensityArenaMetrics();
            summary << "[density]\n"
                    << "available      " << (m.available ? "yes" : "no") << "\n"
                    << "liveCascades   " << m.liveCascades << "\n"
                    << "slots          " << m.slotsInUse << " / " << m.slotCount
                    << "  (free " << m.freeSlots << ")\n"
                    << "pinned         " << m.pinnedSlots << "\n"
                    << "locked         " << m.lockedSlots << "\n"
                    << "ghosts         " << m.ghostSlots << "\n"
                    << "acquireFails   " << m.acquireFailures << "\n"
                    << "wsRefusals     " << m.workingSetRefusals << "\n"
                    << "evictions      " << m.evictions << "\n\n";

            summary << "[cascades] lod,live,inUse,slots,groups,chunksPerGroup,fills,blends,"
                       "evictions,arenaFull\n";
            for (uint32_t lod = 0; lod < core::DensityArenaMetrics::kCascades; ++lod) {
                const core::DensityCascadeResidency& c = m.cascade[lod];
                summary << lod << "," << (c.live ? 1 : 0) << "," << c.inUse << "," << c.slots
                        << "," << c.groups << "," << c.chunksPerGroup << "," << c.fills
                        << "," << c.layerBlends << "," << c.evictions << "," << c.arenaFull << "\n";
            }
            summary << "\n";
        }

        if (ctx && ctx->queryDensityArenaSlots) {
            std::vector<core::DensityArenaSlot> slots;
            ctx->queryDensityArenaSlots(slots);

            std::ofstream out(dir / "density_slots.csv");
            out << "index,lod,kind,macroIdx,cx,cy,cz,pins,dirty,edited,locked,age\n";
            for (size_t i = 0; i < slots.size(); ++i) {
                const core::DensityArenaSlot& s = slots[i];
                const char* kind = s.kind == core::DensitySlotKind::Free           ? "free"
                                 : s.kind == core::DensitySlotKind::Resident       ? "resident"
                                 : s.kind == core::DensitySlotKind::GhostNeighbour ? "ghost"
                                                                                   : "encoding";
                out << i << "," << static_cast<uint32_t>(s.lod) << "," << kind << ","
                    << s.macroIdx << "," << s.cx << "," << s.cy << "," << s.cz << ","
                    << s.pins << "," << (s.dirty ? 1 : 0) << "," << (s.edited ? 1 : 0) << ","
                    << (s.locked ? 1 : 0) << "," << s.age << "\n";
            }
            summary << "[files] density_slots.csv  " << slots.size() << " slot(s)\n";
        }

        // --- The geometry cache ----------------------------------------------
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

        // --- The PageID readback ---------------------------------------------
        //
        // The DEDUPLICATED list the pass handed the pager, which is the per-tile
        // buffer with its duplicates removed: 32,400 tiles naming a few hundred
        // pages is the reason the dedup pass exists, and the raw grid would say
        // nothing the Silhouette view does not already draw.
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

        // --- The scout's per-ray records --------------------------------------
        if (compute::svo::VoxelStreamer* streamer = simEngine.getStreamer()) {
            const compute::svo::SvoScoutStats& st = streamer->scoutStats();
            summary << "\n[scout]\n"
                    << "dispatches     " << st.dispatches << "\n"
                    << "rays           " << st.rays << "\n"
                    << "lastFound      " << st.lastFound << "\n"
                    << "overflowed     " << st.overflowed << "\n"
                    << "ancestorsAdded " << st.ancestorsAdded << "\n"
                    << "foundByLod lod,count\n";
            for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                summary << lod << "," << st.foundByLod[lod] << "\n";
            }

            std::vector<uint32_t> tiles;
            uint32_t tilesX = 0, tilesY = 0;
            if (streamer->readbackScoutTiles(tiles, tilesX, tilesY) && tilesX > 0) {
                uint64_t byOutcome[renderer::kSpikeOutcomeCount] = {};
                uint64_t holes = 0;

                std::ofstream out(dir / "spike_tiles.csv");
                out << "tx,ty,outcome,outcomeName,holes,lod\n";
                for (uint32_t i = 0; i < tiles.size(); ++i) {
                    const uint32_t record  = tiles[i];
                    const uint32_t outcome = record >> 28;
                    const uint32_t rayHoles = (record >> 8) & 0xFFFFFu;

                    if (outcome < renderer::kSpikeOutcomeCount) ++byOutcome[outcome];
                    holes += rayHoles;

                    out << (i % tilesX) << "," << (i / tilesX) << "," << outcome << ","
                        << (outcome < renderer::kSpikeOutcomeCount
                                ? renderer::kSpikeOutcome[outcome].name : "?")
                        << "," << rayHoles << "," << (record & 0xFFu) << "\n";
                }

                summary << "\n[spike] grid " << tilesX << "x" << tilesY
                        << ", holes reported " << holes << "\noutcome,name,tiles\n";
                for (uint32_t i = 0; i < renderer::kSpikeOutcomeCount; ++i) {
                    summary << i << "," << renderer::kSpikeOutcome[i].name << ","
                            << byOutcome[i] << "\n";
                }
                summary << "[files] spike_tiles.csv  " << tiles.size() << " ray(s)\n";
            } else {
                summary << "\n[spike] no tile buffer attached, or nothing has dispatched.\n";
            }
        }

        summary.flush();

        const std::string written = fs::absolute(dir).string();
        LOG_INFO("[Diagnostics] Snapshot written to {}", written);
        return written;
    }
}
