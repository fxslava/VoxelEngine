#include "compute/simulationEngine.h"
#include "compute/svo/cudaTransferTrace.h"
#include "compute/svo/voxelDataProvider.h"
#include "compute/svo/vistaManager.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizer.h"
#include "compute/svo/voxelRenderManager.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/voxelStreamer.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/globalPageManager.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/tieredBitstreamStore.h"
#include "compute/svo/coarsePager.h"
#include "compute/svo/csgBounds.h"
#include "compute/svo/voxelLayer.h"
#include "core/debugVariable.h"
#include "core/engineConfig.h"
#include "compute/streaming/streamingManager.h"
#include "core/logger.h"
#include "scene/components.h"

core::DebugVariable g_voxelRendererEnabled("r_voxExt", true, "Enable Voxel renderer");

namespace compute {
    bool CudaParticlePool::initialize(CudaManager* , uint32_t maxTotalParticles) {
        m_capacity = (size_t)maxTotalParticles * 72 + CUB_TEMP_RESERVE * 16;
        CUresult res = cuMemAlloc(&m_pool, m_capacity);
        if (res != CUDA_SUCCESS) {
            LOG_CRITICAL("CudaParticlePool: cuMemAlloc failed ({} bytes)", m_capacity);
            return false;
        }
        cuMemsetD8(m_pool, 0, m_capacity);
        return true;
    }

    ParticleSlice CudaParticlePool::alloc(uint32_t count) {
        ParticleSlice slice{};
        slice.count = count;
        slice.frame = 0;

        size_t pos_sz    = alignUp((size_t)count * 16);
        size_t vel_sz    = alignUp((size_t)count * 16);
        size_t mask_sz   = alignUp((size_t)count *  4);
        size_t prefix_sz = alignUp((size_t)count *  4);
        size_t cnt_sz    = alignUp(4);
        size_t cub_sz    = alignUp(CUB_TEMP_RESERVE);

        size_t total = pos_sz * 2 + vel_sz * 2 + mask_sz + prefix_sz + cnt_sz + cub_sz;

        if (m_head + total > m_capacity) {
            LOG_ERROR("CudaParticlePool: out of memory for {} particles", count);
            return slice;
        }

        CUdeviceptr base = m_pool + m_head;
        size_t off = 0;

        slice.positions[0]   = base + off; off += pos_sz;
        slice.positions[1]   = base + off; off += pos_sz;
        slice.velocities[0]  = base + off; off += vel_sz;
        slice.velocities[1]  = base + off; off += vel_sz;
        slice.aliveMask      = base + off; off += mask_sz;
        slice.prefixSums     = base + off; off += prefix_sz;
        slice.compactedCount = base + off; off += cnt_sz;
        slice.cubTemp        = base + off;
        slice.cubTempBytes   = CUB_TEMP_RESERVE;

        m_head += total;
        return slice;
    }

    void CudaParticlePool::destroy() {
        if (m_pool) { cuMemFree(m_pool); m_pool = 0; }
        m_head = 0;
    }

    bool SimulationEngine::initialize(CudaManager* cudaManager, uint32_t maxTotalParticles) {
        m_cuda = cudaManager;
        if (!m_cuda || !m_cuda->isAvailable()) return false;
        if (!m_particlePool.initialize(m_cuda, maxTotalParticles)) return false;

        if (cuEventCreate(&m_extractDoneEvent, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            LOG_ERROR("SimulationEngine: cuEventCreate failed — extraction sync event unavailable");
            m_extractDoneEvent = nullptr;
        }
        if (cuEventCreate(&m_simDoneEvent, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            LOG_ERROR("SimulationEngine: cuEventCreate failed — sim sync event unavailable");
            m_simDoneEvent = nullptr;
        }
        return true;
    }

    SimulationEngine::SimulationEngine()  = default;
    SimulationEngine::~SimulationEngine() = default;

    bool SimulationEngine::initializeSvo(const svo::SvoWorldConfig& config,
                                         uint32_t maxPages,
                                         uint32_t maxChunks,
                                         uint32_t densityArenaSlots,
                                         uint32_t cascadeCount) {
        if (!m_cuda || !m_cuda->isAvailable()) return false;

        static_assert(core::VoxelMemoryBudget::kCascades == svo::SVO_MAX_LODS,
                      "core::VoxelMemoryBudget must name one cascade per SVO LOD");

        const uint32_t liveCascades = std::min<uint32_t>(cascadeCount, svo::SVO_MAX_LODS);
        const bool     anyCoarse    = liveCascades > 1;

        const bool paging = densityArenaSlots > 0;
        const uint32_t poolPages = paging ? densityArenaSlots : maxPages;

        m_gridMaxChunks = maxChunks;
        m_gridArenaSlots = densityArenaSlots;
        m_gridCascades  = cascadeCount;
        if (!m_svoManager) m_svoManager = std::make_unique<svo::SvoManager>();
        if (!m_svoManager->initialize(m_cuda, poolPages, config)) {
            m_svoManager.reset();
            LOG_ERROR("SimulationEngine: SvoManager init failed");
            return false;
        }

        if (!m_voxelizer) m_voxelizer = std::make_unique<svo::Voxelizer>();
        if (!m_voxelizer->initialize(m_cuda, m_svoManager.get(), maxChunks)) {
            m_voxelizer.reset();
            m_svoManager.reset();
            LOG_ERROR("SimulationEngine: Voxelizer init failed");
            return false;
        }

        m_rockSystem = std::make_unique<svo::RockModifierSystem>();
        if (!m_rockSystem->initialize(m_cuda, m_svoManager.get(), m_voxelizer.get())) {
            LOG_WARN("SimulationEngine: RockModifierSystem init failed; voxel editing disabled");
            m_rockSystem.reset();
        }

        if (m_rockSystem) {
            m_streamer = std::make_unique<svo::VoxelStreamer>();
            if (!m_streamer->initialize(m_cuda, m_svoManager.get(), m_rockSystem.get())) {
                LOG_WARN("SimulationEngine: VoxelStreamer init failed; the world will not stream");
                m_streamer.reset();
            }
        }

        if (paging) {
            svo::CascadeBudgetConfig budget;
            budget.maxLod = svo::SVO_MAX_LODS;

            m_pageManager = std::make_unique<svo::GlobalPageManager>();
            if (!m_pageManager->initialize(m_svoManager.get(), m_svoManager->unifiedPool(),
                                           budget)) {
                LOG_ERROR("SimulationEngine: the global page manager would not come up; density "
                          "paging cannot run without one ledger over the pool.");
                m_pageManager.reset();
                m_streamer.reset();
                m_rockSystem.reset();
                m_voxelizer.reset();
                m_svoManager.reset();
                return false;
            }

            svo::DensityArenaConfig arena;
            arena.slotCount = densityArenaSlots;

            m_densityWarmCache = std::make_unique<svo::BitstreamArena>();
            m_densityWarmCache->initialize();

            auto pager = std::make_unique<svo::DensityPager>();
            pager->setPageManager(m_pageManager.get());
            if (!pager->initialize(m_cuda, m_svoManager.get(), arena)) {
                LOG_ERROR("SimulationEngine: DensityPager init failed with a pool sized for its "
                          "arena ({} slots). Refusing to continue with a pool too small to hold "
                          "the world unpaged.", densityArenaSlots);
                m_pageManager.reset();
                m_streamer.reset();
                m_rockSystem.reset();
                m_voxelizer.reset();
                m_svoManager.reset();
                return false;
            }
            m_densityPager = std::move(pager);

            m_pagerOwnedStore = m_densityPager->store();

            m_densityStore = std::make_unique<svo::TieredBitstreamStore>();
            m_densityStore->initialize(m_pagerOwnedStore, m_densityWarmCache.get());
            m_densityPager->setStore(m_densityStore.get());

            m_sectorSpace = std::make_unique<svo::CascadeSectorSpace>();
            if (!m_sectorSpace->initialize(m_svoManager->getGridX(),
                                           m_svoManager->getGridY(),
                                           m_svoManager->getGridZ())) {
                LOG_ERROR("SimulationEngine: the sector space refused a {}x{}x{} grid; the "
                          "voxelized half of the hybrid is OFF for this world.",
                          m_svoManager->getGridX(), m_svoManager->getGridY(),
                          m_svoManager->getGridZ());
                m_sectorSpace.reset();
            } else {
                m_sectorStore = std::make_unique<svo::SectorBitstreamStore>();
                if (m_sectorStore->initialize(m_densityWarmCache.get(), m_sectorSpace.get())) {
                    m_densityPager->setSectorStore(m_sectorStore.get(), m_sectorSpace.get());

                    // THE VRAM HALF OF L2. Without it every fault re-uploads its whole
                    // container through the decoder's pinned ring, which for a sector
                    // faulted by 64 successive pages is 64 copies of the same ~700 KiB.
                    //
                    // Sized against the DENSITY ARENA it feeds, not against the store: a
                    // container is worth keeping only while some page it decodes into is
                    // still wanted, and that horizon is the arena's. 128 MiB is roughly 180
                    // sectors, comfortably past the 2048-slot (32 sector) default arena.
                    //
                    // Not fatal. A cache that will not come up leaves the decoder on its own
                    // transfer buffer, which is slower and still correct.
                    svo::GpuBitstreamCacheConfig bitstreams;
                    bitstreams.bytes = 128ull * 1024 * 1024;

                    auto cache = std::make_unique<svo::GpuBitstreamCache>();
                    if (cache->initialize(m_cuda, bitstreams)) {
                        m_sectorBitstreams = std::move(cache);
                        m_densityPager->setBitstreamCache(m_sectorBitstreams.get());

                        // THE STORE IS THE ONE AUTHORITY ON WHEN THESE BYTES CHANGE, so the
                        // invalidation hangs off it rather than off either pager: a re-bake
                        // reaches the store through OfflineVoxelizer, an edit through
                        // encodeSectorNow, a trim through erasePage, and none of those runs
                        // inside a pager. The decoder's own guard is a byte-length compare,
                        // which a re-bake that happens to compress to the same length walks
                        // straight through -- and the result would be last week's terrain
                        // decoded out of VRAM with nothing logged.
                        svo::GpuBitstreamCache* ring = m_sectorBitstreams.get();
                        m_sectorStore->setBytesChangedCallback([ring](uint32_t key) {
                            ring->invalidate(
                                svo::makeBitstreamCacheKey(svo::kEngineSectorStoreTag, key));
                        });
                    }
                } else {
                    m_sectorStore.reset();
                }
            }

            if (m_rockSystem) {
                if (!m_voxelLayers) m_voxelLayers = std::make_unique<svo::VoxelLayerRegistry>();
                m_densityPager->setLayerRegistry(m_voxelLayers.get());
                m_densityPager->setProceduralCoverage([this](int32_t x, int32_t y, int32_t z) {
                    if (!m_rockSystem || !m_rockSystem->hasGenerativeWork()) return false;
                    return m_rockSystem->placementCount() || m_rockSystem->csgTree().mayAffect(
                        svo::csgChunkQueryBounds(m_svoManager->getWorldConfig(), x, y, z));
                });
                m_compositor   = std::make_unique<svo::DensityCompositor>();

                if (m_compositor->initialize(m_cuda, m_svoManager.get(),
                                             m_rockSystem.get(), m_voxelLayers.get())) {
                    svo::DensityCompositor* compositor = m_compositor.get();

                    m_rockSystem->setCompositor(compositor);

                    m_generation = std::make_unique<svo::VoxelGenerationSource>();
                    m_generation->initialize(m_cuda, m_svoManager.get(), m_rockSystem.get(),
                                             compositor);

                    svo::VoxelGenerationSource* source = m_generation.get();
                    m_densityPager->setRegenerator(
                        [source](int32_t cx, int32_t cy, int32_t cz,
                                 uint32_t pageIndex, CUstream stream) {
                            return source->generate(cx, cy, cz, pageIndex, stream, true);
                        });
                    m_densityPager->setLiveComposer(
                        [source](int32_t cx, int32_t cy, int32_t cz,
                                 uint32_t pageIndex, CUstream stream) {
                            return source->composeLive(cx, cy, cz, pageIndex, stream);
                        });
                } else {
                    LOG_ERROR("SimulationEngine: the density compositor would not initialise. "
                              "Falling back to CSG-only regeneration; layers cannot be "
                              "voxelized in this session.");
                    m_compositor.reset();
                    m_densityPager->setLayerRegistry(nullptr);
                    m_voxelLayers.reset();

                    svo::RockModifierSystem* rocks = m_rockSystem.get();
                    m_densityPager->setRegenerator(
                        [](int32_t, int32_t, int32_t, uint32_t, CUstream) { return true; });
                    m_densityPager->setLiveComposer(
                        [rocks](int32_t cx, int32_t cy, int32_t cz,
                                uint32_t pageIndex, CUstream stream) {
                            return rocks->regenerateChunk(cx, cy, cz, pageIndex, stream, false, true);
                        });
                }
            }

            if (m_streamer) {
                m_streamer->setDensityPager(m_densityPager.get());
                m_streamer->setLayerRegistry(m_voxelLayers.get());
            }

            LOG_INFO("SimulationEngine: density paging ON -- {} arena slots ({:.1f} MiB of LOD0), "
                     "page pool sized to match instead of {} pages.",
                     densityArenaSlots,
                     m_densityPager->arena().arenaBytes() / (1024.0 * 1024.0), maxPages);
            LOG_INFO("SimulationEngine: HYBRID density -- live CSG is discarded and re-evaluated, "
                     "voxelized/edited density is banked in 4x4x4 sectors into a {:.0f} MiB L2 "
                     "budget. Sector tier {}. Watch `sectorChunks / sectorEncodes`: 1.0 is shift "
                     "21's per-chunk banking and 64 is the batch working.",
                     m_densityWarmCache->config().budgetBytes / (1024.0 * 1024.0),
                     m_sectorStore ? "attached" : "ABSENT -- nothing can be voxelized");
        }

        if (paging && anyCoarse) {
            svo::CoarsePagerConfig coarse;
            coarse.cascadeCount = liveCascades;

            auto pager = std::make_unique<svo::CoarsePager>();
            pager->setPageManager(m_pageManager.get());
            if (pager->initialize(m_cuda, m_svoManager.get(), coarse)) {
                m_coarsePager = std::move(pager);

                if (m_sectorStore && m_sectorSpace) {
                    m_coarsePager->setSectorStore(m_sectorStore.get(), m_sectorSpace.get());
                }

                // The SAME ring the density pager reads. makeSectorKey() carries the
                // cascade, so LOD0's containers and a coarse cascade's share the budget
                // without sharing an entry -- and a sector both want crosses the bus once.
                m_coarsePager->setBitstreamCache(m_sectorBitstreams.get());

                m_coarsePager->setLayerRegistry(m_voxelLayers.get());

                m_densityPager->setCoarseKeyed(true);

                size_t coarseBytes = 0;
                std::string chain;
                for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
                    const uint32_t pages = m_svoManager->getCoarsePageCount(lod);
                    if (pages == 0) continue;
                    coarseBytes += static_cast<size_t>(pages) * svo::kCoarsePageBytes;
                    chain += "  LOD" + std::to_string(lod) + ": up to " + std::to_string(pages)
                           + " pages, " + std::to_string(svo::coarseGroupSpan(lod))
                           + "^3 chunks each\n";
                }
                LOG_INFO("SimulationEngine: coarse cascades ON, ceilings totalling {:.1f} MiB "
                         "over {} cascades. These are caps on one shared pool, not reservations "
                         "-- an idle cascade costs nothing:\n{}",
                         coarseBytes / (1024.0 * 1024.0), svo::SVO_MAX_LODS - 1, chain);
            } else {
                LOG_ERROR("SimulationEngine: coarse cascade bring-up failed; staying on the "
                          "per-chunk mip pools.");
            }
        } else if (anyCoarse) {
            LOG_WARN("SimulationEngine: coarse cascades were asked for without a density arena. "
                     "Refused -- see initializeSvo().");
        }

        if (!m_voxelRenderer) m_voxelRenderer = std::make_unique<render::VoxelRenderManager>();

        return true;
    }

    bool SimulationEngine::bringUpStreaming(const core::VoxelStreamingSettings& settings) {
        if (!m_cuda || !m_cuda->isAvailable()) return false;

        if (!m_voxelLayers) {
            LOG_WARN("SimulationEngine: there is no layer registry, so there is nothing on "
                     "disk to stream. The coarse cascades will be empty and LOD0 will show "
                     "only what the CSG tree and the edit stores can produce.");
            return false;
        }

        streaming::StreamingManagerConfig config;
        config.cascades       = std::min<uint32_t>(svo::SVO_MAX_LODS, svo::SVO_MAX_LODS);
        config.pageCubeDim    = settings.pageCubeDim;
        config.bitstreamBytes = (size_t)settings.bitstreamCacheMB * 1024 * 1024;
        config.ioThreads      = settings.ioThreads;

        // THE WORLD, so a cascade is not given a window wider than the world it covers. A
        // 128-chunk world is four units across at LOD5 and one at LOD7; without this every
        // one of those cascades pays a full cube to hold a handful of occupied slots.
        if (m_svoManager) {
            const svo::SvoWorldConfig world = m_svoManager->getWorldConfig();
            config.worldGridX = world.gridX;
            config.worldGridY = world.gridY;
            config.worldGridZ = world.gridZ;
        }

        auto manager = std::make_unique<streaming::StreamingManager>();
        if (!manager->initialize(m_cuda, m_voxelLayers.get(), config)) {
            LOG_ERROR("SimulationEngine: the streamer would not come up. There is no fault "
                      "path to fall back to any more: every coarse cascade reads this "
                      "window, so the far field will be empty for this session.");
            return false;
        }

        m_gridStreaming = settings;
        m_streaming = std::move(manager);

        // BOTH PAGERS. The coarse cascades read it exclusively; LOD0 reads it FIRST and
        // keeps its composer behind it, for the two things a bake cannot contain -- a live
        // CSG tree, and an edit made since the bake.
        if (m_densityPager) m_densityPager->setToroidalCache(&m_streaming->pages());
        if (m_coarsePager)  m_coarsePager->setToroidalCache(&m_streaming->pages());

        // WHERE THE WINDOW IS AUTHORITATIVE. Inside a baked layer's footprint the streamer
        // owns the answer, so a LOD0 miss there must wait for the read rather than rebuild
        // the chunk from CSG -- that rebuild is the whole of the cost this shift deleted.
        // Outside it there is no window to wait for, and the composer is the only source.
        //
        // ⚠️ anyStreamedCovers, NOT anyCovers. A RAW layer is on path B: the streamer skips
        // its sectors (StreamingManager::resolveSector) and VoxelLayerCache serves them on
        // demand instead. Calling the window authoritative over a chunk the sweep has been
        // told to refuse would turn every one of that layer's chunks into a hole that waits
        // forever for a read nobody will ever file.
        if (m_densityPager) {
            svo::VoxelLayerRegistry* layers = m_voxelLayers.get();
            m_densityPager->setBakedCoverage(
                [layers](int32_t cx, int32_t cy, int32_t cz) {
                    return layers->anyStreamedCovers(cx, cy, cz);
                });
        }

        LOG_INFO("SimulationEngine: streaming ON -- {:.1f} MiB of toroidal window over {} "
                 "cascade(s). Coarse cascades are streamed and nothing else; LOD0 reads the "
                 "window first and falls back to its composer only outside a baked footprint.",
                 m_streaming->vramBytes() / (1024.0 * 1024.0), svo::SVO_MAX_LODS);
        return true;
    }

    void SimulationEngine::shutdownStreaming() {
        // THE PAGERS FIRST. They hold a pointer into the manager's page cache, and one of
        // them reading it after the VRAM behind it is freed is a fault with no stack.
        if (m_densityPager) {
            m_densityPager->setToroidalCache(nullptr);
            m_densityPager->setBakedCoverage(nullptr);
        }
        if (m_coarsePager)  m_coarsePager->setToroidalCache(nullptr);

        if (m_streaming) { m_streaming->destroy(); m_streaming.reset(); }
    }

    void SimulationEngine::tickStreaming(const DirectX::XMFLOAT3& cameraWorldPos) {
        if (!m_streaming || !m_svoManager) return;

        const svo::SvoWorldConfig config = m_svoManager->getWorldConfig();

        // X-UNIFORM. getVoxelSizeY is not the grid pitch -- using it puts the window a whole
        // chunk row away from the camera on the Y axis, which reads as the world streaming
        // in above or below where it is being looked at.
        const float chunkSize = config.getVoxelSizeX() * svo::SVO_PAGE_DIM;
        if (!(chunkSize > 0.0f)) return;

        const int32_t cx = (int32_t)std::floor((cameraWorldPos.x - config.worldMin.x) / chunkSize);
        const int32_t cy = (int32_t)std::floor((cameraWorldPos.y - config.worldMin.y) / chunkSize);
        const int32_t cz = (int32_t)std::floor((cameraWorldPos.z - config.worldMin.z) / chunkSize);

        m_streaming->setCameraChunk(cx, cy, cz);
        m_streaming->update();

        // THE DECODES ARE QUEUED; NOW SAY SO. Everything below runs on main or async and
        // may copy a page out of the cube this frame.
        m_streaming->fenceInto(m_cuda->getMainStream());
        m_streaming->fenceInto(m_cuda->getAsyncStream());
    }

    void SimulationEngine::fenceStreamingInto(CUstream stream) {
        if (m_streaming && stream) m_streaming->fenceInto(stream);
    }

    void SimulationEngine::tickDensityPaging() {
        if (!m_densityPager || !m_cuda || !m_cuda->isAvailable()) return;

        m_densityPager->update(m_cuda->getAsyncStream());

        if (m_compositor) m_compositor->tick();
    }

    bool SimulationEngine::setDensityBitstreamStore(svo::IBitstreamStore* store) {
        if (!m_densityPager) return false;

        if (m_densityStore) {
            m_densityStore->setDurableTier(store ? store : m_pagerOwnedStore);
            return true;
        }

        m_densityPager->setStore(store);
        return true;
    }

    bool SimulationEngine::initializeSvoRenderer(rhi::graphicsDevice*           device,
                                                  renderer::renderTargetManager* rtManager,
                                                  uint32_t maxTiles,
                                                  uint32_t maxShellVoxels,
                                                  uint32_t maxMcCells,
                                                  uint32_t maxTotalSmoothVertices,
                                                  const core::VoxelMemoryBudget& cacheBudget,
                                                  core::VoxelRenderMode initialRenderMode) {
        if (!m_voxelRenderer || !m_svoManager) {
            LOG_ERROR("SimulationEngine: call initializeSvo() before initializeSvoRenderer()");
            return false;
        }

        m_meshBuilder = std::make_unique<svo::MeshBuilder>();
        if (!m_meshBuilder->initialize(m_cuda, maxMcCells)) {
            LOG_ERROR("SimulationEngine: MeshBuilder init failed");
            return false;
        }

        if (!m_voxelRenderer->initialize(device, m_cuda, m_svoManager.get(), m_meshBuilder.get(), rtManager, maxTiles, maxShellVoxels, maxMcCells, maxTotalSmoothVertices,
                                         cacheBudget, initialRenderMode)) {
            LOG_ERROR("SimulationEngine: VoxelRenderManager init failed");
            return false;
        }

        bindVoxelSources();
        return true;
    }

    void SimulationEngine::bindVoxelSources() {
        m_voxelRenderer->setVoxelLayers(m_voxelLayers.get());

        if (m_rockSystem) {
            render::VoxelRenderManager* renderer = m_voxelRenderer.get();
            m_rockSystem->setGlobalMaskChangedCallback([renderer] {
                renderer->invalidateAllCached();
            });
            m_rockSystem->setChunksChangedCallback(
                [renderer](const std::vector<svo::ChunkRef>& chunks) {
                    renderer->invalidateCachedChunks(chunks);
                });

            // Empty-space culling. The vista asks for a sphere; the world's two density
            // sources are what say which of it could hold anything. Without this the shells
            // request sky and bedrock at every cascade and the batch budget goes to chunks
            // that mesh to nothing.
            if (svo::VirtualGeometryManager* geometry = m_voxelRenderer->geometry()) {
                svo::RockModifierSystem*  rocks  = m_rockSystem.get();
                svo::VoxelLayerRegistry*  layers = m_voxelLayers.get();
                svo::SvoManager*          svo    = m_svoManager.get();

                // CSG and baked files use the spatial index. The versioned
                // provider separately answers camera-local occupancy queries.
                //
                // THE AST IS ONLY HALF THE ANSWER. Voxelizing a layer destroys the primitives
                // it baked, so a world whose every shape has been baked has an EMPTY CSG tree
                // and this oracle used to answer "air" for all of it -- every root culled
                // empty, nothing drawn, the geometry gone the instant the bake published. A
                // baked layer is world; its footprint has to be asked about too.
                if (!m_csgIndex) m_csgIndex = std::make_unique<svo::CsgSpatialIndex>();
                svo::CsgSpatialIndex* index = m_csgIndex.get();

                // Rebuilt lazily, and the check is two integer compares -- which is what
                // lets it sit at the head of a query the traversal makes thousands of times
                // a frame. The old oracle recomputed CsgTree::worldBounds(), a union over
                // every node in the tree, on EVERY one of those calls: 1,681 bounds x ~4,000
                // queries = 6.9 M unions and 72 ms a frame, to answer one AABB test.
                const auto refresh = [rocks, layers, svo, index]() {
                    const uint64_t treeVersion = rocks->csgTree().version();
                    const uint64_t layerGen    = layers ? layers->generation() : 0u;
                    if (index->isCurrentFor(treeVersion, layerGen)) return;

                    // A BAKED LAYER IS WORLD. Voxelizing destroys the primitives it baked,
                    // so a scene that has been fully baked has an EMPTY tree -- indexing the
                    // AST alone would answer "air" for all of it.
                    std::vector<svo::WorldBounds> footprints;
                    svo::SvoWorldConfig config{};
                    if (svo) {
                        config = svo->getWorldConfig();
                        if (layers) {
                            footprints.reserve(layers->size());
                            for (const auto& layer : layers->layers()) {
                                if (layer) footprints.push_back(layer->worldBounds(config));
                            }
                        }
                    }

                    index->build(rocks->csgTree(), config, footprints, layerGen);
                };

                // The vista's own sweep walks unit COORDINATES, so it asks in world boxes.
                geometry->setVistaOccupancy([index, refresh](const svo::WorldBounds& box) {
                    refresh();
                    return index->mayHoldGeometry(box);
                });

                // The render traversal already holds a cascade and a unit index, which is
                // the index's own key -- so it asks in that address and pays no conversion.
                geometry->setVistaUnitOccupancy([this, index, refresh](uint32_t lod, uint32_t unitIdx) {
                    refresh();
                    if (index->mayHoldGeometry(lod, unitIdx)) return true;
                    auto* edits = m_densityPager ? m_densityPager->provider() : nullptr;
                    if (!edits) return false;
                    const auto& w = m_svoManager->getWorldConfig();
                    const auto grid = svo::coarseGridFor(w.gridX,w.gridY,w.gridZ,lod);
                    if (unitIdx >= grid.cells()) return false;
                    return svo::VistaManager::storedOccupancy(edits, lod, int(unitIdx % grid.x),
                        int(unitIdx / grid.x / grid.z), int((unitIdx / grid.x) % grid.z));
                });

                // The layer caches decode on the geometry stream, so their zones belong on
                // the same lane and in the same per-frame block as the mesher's. Wired HERE
                // rather than beside the density pager: the renderer is built long after
                // the pager, so up there geometry() is still null and this silently did
                // nothing -- the GPU lane simply had no decode bar in it.
                if (m_voxelLayers) m_voxelLayers->setGpuProfiler(geometry->gpuProfiler());

                // Diagnostics only, and deliberately a different question: the oracle above
                // is one box around the WHOLE tree, so it answers "inside the authored
                // region". This answers "how many shapes actually reach here", which is what
                // the ray picker needs to tell an empty chunk from a chunk inside the hull.
                //
                // A CUTTER IS NOT EVIDENCE OF MATTER. Counting every primitive whose solid
                // bounds reach the box counted the subtrahend of a Subtract too, so a box
                // of empty air 27 m past the last rock read "1 shape reaches here" because
                // a subtract sphere's AABB happened to cover it. Nothing can be removed
                // from air: with no additive shape here, the removers are silent.
                geometry->setAstProbe([rocks](const svo::WorldBounds& box) {
                    uint32_t additive = 0;
                    uint32_t reaching = 0;

                    const svo::CsgTree& tree = rocks->csgTree();
                    for (const svo::CsgNode& node : tree.nodes()) {
                        if (!node.isPrimitive) continue;
                        const svo::WorldBounds solid = tree.solidBounds(node.uuid);
                        if (solid.isEmpty()) continue;
                        if (!svo::boundsOverlap(solid, box)) continue;

                        ++reaching;
                        if (tree.addsMatter(node.uuid)) ++additive;
                    }

                    // Once something additive is here the cutters matter again -- they are
                    // what carves it -- so they are counted alongside it.
                    return (additive == 0) ? 0u : reaching;
                });
            }
        }

        if (m_densityPager) {
            if (svo::VirtualGeometryManager* geometry = m_voxelRenderer->geometry()) {
                geometry->setPageManager(m_pageManager.get());
                geometry->setDensityPager(m_densityPager.get());

                geometry->setCoarsePager(m_coarsePager.get());
            }

            svo::DensityPager* pager = m_densityPager.get();
            m_voxelRenderer->setPageVisibilitySink(
                [pager](const uint32_t* macroIds, uint32_t count) {
                    pager->notePageVisibility(macroIds, count, false);
                });
        }
    }

    void SimulationEngine::waitForVoxelWorkIdle() {
        if (!m_cuda || !m_cuda->isAvailable()) return;

        CUDA_CHECK(traffic::contextSync(traffic::Interop, 1301));
    }

    void SimulationEngine::clearVoxelWorld() {
        if (!m_cuda || !m_cuda->isAvailable()) return;

        waitForVoxelWorkIdle();

        CUstream stream = m_cuda->getMainStream();

        if (m_streamer)      m_streamer->reset();
        if (m_rockSystem)    m_rockSystem->forgetPlacements();

        if (m_densityPager) m_densityPager->resetResidency();

        if (m_sectorStore)      m_sectorStore->clear();
        if (m_densityWarmCache) m_densityWarmCache->clear();

        if (m_coarsePager) m_coarsePager->resetResidency();

        if (m_svoManager)    m_svoManager->clearAll(stream);
        if (m_voxelRenderer) m_voxelRenderer->clearAll(stream);

        CUDA_CHECK(traffic::streamSync(traffic::Interop, 1302, stream));

        LOG_INFO("[SimulationEngine] Voxel world cleared.");
    }

    bool SimulationEngine::reconfigureVoxelWorld(const svo::SvoWorldConfig& config) {
        if (!m_cuda || !m_cuda->isAvailable() || !m_svoManager) return false;

        waitForVoxelWorkIdle();

        // Keep the objects held by the editor and graphics pipeline at stable
        // addresses. Retire consumers before replacing the SVO's unified pool.
        const auto maxPages = m_svoManager->getMaxPages();
        const bool streaming = bool(m_streaming);
        const bool geometry = m_voxelRenderer && m_voxelRenderer->suspendGrid();
        if (m_voxelLayers) m_voxelLayers->setGpuProfiler(nullptr);
        releaseVoxelSources();
        m_voxelizer->invalidateTerrainSource();
        m_svoManager->destroy();
        if (!initializeSvo(config, maxPages, m_gridMaxChunks, m_gridArenaSlots, m_gridCascades))
            return false;
        if (streaming && !bringUpStreaming(m_gridStreaming)) return false;
        if (geometry && !m_voxelRenderer->resumeGrid()) return false;
        if (m_meshBuilder) {
            if (!m_rockSystem) return false;
            bindVoxelSources();
            m_voxelRenderer->clearAll(m_cuda->getMainStream());
            CUDA_CHECK(traffic::streamSync(traffic::Interop, 1303, m_cuda->getMainStream()));
        }
        return true;
    }

    bool SimulationEngine::registerSyncFence(HANDLE fenceSharedHandle) {
        if (!m_cuda) return false;
        m_sharedFence = m_cuda->importDx12Fence(fenceSharedHandle);
        return m_sharedFence != nullptr;
    }

    void SimulationEngine::releaseVoxelSources() {
        shutdownStreaming();

        if (m_densityPager) m_densityPager->setRegenerator(nullptr);

        if (m_rockSystem) m_rockSystem->setCompositor(nullptr);
        if (m_generation) { m_generation->destroy(); m_generation.reset(); }
        if (m_compositor) { m_compositor->destroy(); m_compositor.reset(); }

        m_csgIndex.reset();

        if (m_streamer)      { m_streamer->destroy();      m_streamer.reset(); }
        if (m_rockSystem)    { m_rockSystem->destroy();    m_rockSystem.reset(); }

        if (m_coarsePager)   { m_coarsePager->destroy();   m_coarsePager.reset(); }
        if (m_densityPager)  { m_densityPager->destroy();  m_densityPager.reset(); }

        // After both pagers: their decoders hold the pointer and synchronise on the way
        // down, so nothing is left reading the ring when it is freed.
        if (m_sectorBitstreams) { m_sectorBitstreams->destroy();   m_sectorBitstreams.reset(); }

        if (m_sectorStore)      { m_sectorStore->shutdown();      m_sectorStore.reset(); }
        if (m_densityStore)     { m_densityStore->shutdown();     m_densityStore.reset(); }
        if (m_densityWarmCache) { m_densityWarmCache->shutdown(); m_densityWarmCache.reset(); }
        m_sectorSpace.reset();
        m_pagerOwnedStore = nullptr;
        m_pageManager.reset();
    }

    void SimulationEngine::destroy() {
        waitForVoxelWorkIdle();
        if (m_voxelLayers) m_voxelLayers->setGpuProfiler(nullptr);
        if (m_voxelRenderer) {
            m_voxelRenderer->setVoxelLayers(nullptr);
            m_voxelRenderer->destroy();
            m_voxelRenderer.reset();
        }
        if (m_meshBuilder) { m_meshBuilder->destroy(); m_meshBuilder.reset(); }
        releaseVoxelSources();
        m_voxelLayers.reset();

        if (m_voxelizer)     { m_voxelizer->destroy();     m_voxelizer.reset(); }
        if (m_svoManager)    { m_svoManager->destroy();    m_svoManager.reset(); }

        if (m_sharedFence) {
            cuDestroyExternalSemaphore(m_sharedFence);
            m_sharedFence = nullptr;
        }
        if (m_extractDoneEvent) {
            cuEventDestroy(m_extractDoneEvent);
            m_extractDoneEvent = nullptr;
        }
        if (m_simDoneEvent) {
            cuEventDestroy(m_simDoneEvent);
            m_simDoneEvent = nullptr;
        }
        m_activeGraphs.clear();
        m_particlePool.destroy();
    }

    void SimulationEngine::waitOnSyncFence(uint64_t value, CUstream stream) {
        if (!m_sharedFence || value == 0) return;

        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waitParams = {};
        waitParams.params.fence.value = value;
        traffic::fence(traffic::Interop, 1304, &m_sharedFence, &waitParams, 1, stream);
    }

    void SimulationEngine::signalSyncFence(uint64_t value, CUstream stream) {
        if (!m_sharedFence || value == 0) return;

        CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sigParams = {};
        sigParams.params.fence.value = value;
        cuSignalExternalSemaphoresAsync(&m_sharedFence, &sigParams, 1, stream);
    }

    void SimulationEngine::bridgeExtractionToMainStream() {
        if (!m_extractDoneEvent || !m_cuda) return;

        cuEventRecord(m_extractDoneEvent, m_cuda->getAsyncStream());
        traffic::wait(traffic::Interop, 1305, m_cuda->getMainStream(), m_extractDoneEvent, 0);
    }

    bool SimulationEngine::applyRockModifier(uint64_t key,
                                             const core::VoxelRockComponent& rock,
                                             const core::transform& xf) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        if (!m_rockSystem->apply(key, rock, xf, stream)) return false;
        return true;
    }

    bool SimulationEngine::applySphereModifier(uint64_t key,
                                               const core::VoxelSphereComponent& sphere,
                                               const core::transform& xf) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        if (!m_rockSystem->apply(key, sphere, xf, stream)) return false;
        return true;
    }

    bool SimulationEngine::applyCaveModifier(uint64_t key,
                                             const core::VoxelCaveComponent& cave,
                                             const core::transform& xf) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        if (!m_rockSystem->apply(key, cave, xf, stream)) return false;
        return true;
    }

    bool SimulationEngine::removeRockModifier(uint64_t key) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        if (!m_rockSystem->remove(key, stream)) return false;
        return true;
    }

    bool SimulationEngine::clearAllRockModifiers() {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        if (!m_rockSystem->clearAll(stream)) return false;
        return true;
    }

    bool SimulationEngine::applyRockModifier(const core::VoxelRockComponent& rock,
                                             const core::transform& xf) {
        return applyRockModifier(svo::kSingletonRockKey, rock, xf);
    }

    bool SimulationEngine::clearRockModifier() {
        return removeRockModifier(svo::kSingletonRockKey);
    }

    ParticleSlice SimulationEngine::allocParticleSlice(uint32_t count) {
        return m_particlePool.alloc(count);
    }

    uint32_t SimulationEngine::createGraph(SimDataBundle bundle, const std::string& name) {
        uint32_t id;
        if (!m_freeGraphIds.empty()) {
            id = m_freeGraphIds.back();
            m_freeGraphIds.pop_back();
            m_activeGraphs[id] = std::make_unique<SimGraph>(name);
        } else {
            id = static_cast<uint32_t>(m_activeGraphs.size());
            m_activeGraphs.push_back(std::make_unique<SimGraph>(name));
        }
        m_activeGraphs[id]->initialize(m_cuda, bundle);
        return id;
    }

    SimGraph* SimulationEngine::getGraph(uint32_t id) {
        if (id < m_activeGraphs.size()) return m_activeGraphs[id].get();
        return nullptr;
    }

    void SimulationEngine::destroyGraph(uint32_t id) {
        if (id < m_activeGraphs.size() && m_activeGraphs[id]) {
            m_activeGraphs[id]->destroy();
            m_activeGraphs[id].reset();
            m_freeGraphIds.push_back(id);

        }
    }

    void SimulationEngine::update(entt::registry& registry, float dt,
                                  uint64_t waitValue, uint64_t signalValue) {
        if (!m_cuda || !m_cuda->isAvailable()) return;

        core::CameraComponent mainCamera;
        bool hasMainCamera = false;
        auto camView = registry.view<core::CameraComponent>();
        for (auto entity : camView) {
            auto& camComp = camView.get<core::CameraComponent>(entity);
            if (camComp.isMain) {
                mainCamera = camComp;
                hasMainCamera = true;
                break;
            }
        }

        CUstream stream = m_cuda->getMainStream();

        if (m_sharedFence && waitValue > 0) {
            CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waitParams = {};
            waitParams.params.fence.value = waitValue;
            traffic::fence(traffic::Interop, 1306, &m_sharedFence, &waitParams, 1, stream);

            traffic::fence(traffic::Interop, 1307, &m_sharedFence, &waitParams, 1, m_cuda->getAsyncStream());
        }

        auto view = registry.view<scene::LagrangianSimulationComponent>();
        for (auto entity : view) {
            auto& simComp = view.get<scene::LagrangianSimulationComponent>(entity);
            if (simComp.graphId == 0xFFFFFFFF) continue;

            SimGraph* graph = getGraph(simComp.graphId);
            if (!graph) continue;

            if (!simComp.isGraphBaked) {
                graph->bake(dt);
                simComp.isGraphBaked = true;
            } else {
                graph->updateRuntimeParams(dt);
            }

            graph->launch(stream);
        }

        if (g_voxelRendererEnabled.asBool() && m_voxelRenderer && hasMainCamera) {
            CUstream extractStream = m_cuda->getAsyncStream();

            if (m_simDoneEvent) {
                cuEventRecord(m_simDoneEvent, stream);
                traffic::wait(traffic::Interop, 1308, extractStream, m_simDoneEvent, 0);
            }

            m_voxelRenderer->extractRenderData(mainCamera.cam, extractStream);

            if (m_extractDoneEvent) {
                cuEventRecord(m_extractDoneEvent, extractStream);
                traffic::wait(traffic::Interop, 1309, stream, m_extractDoneEvent, 0);
            }
        }

        if (m_sharedFence && signalValue > 0) {
            CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sigParams = {};
            sigParams.params.fence.value = signalValue;
            cuSignalExternalSemaphoresAsync(&m_sharedFence, &sigParams, 1, stream);
        }
    }

}
