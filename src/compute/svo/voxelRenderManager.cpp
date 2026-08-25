#include "voxelRenderManager.h"
#include "core/debugVariable.h"
#include "core/logger.h"
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/svo/coarsePageSpace.h"
#include "core/pageIdFeedback.h"
#include "compute/debug/dumpIntermediateBuffers.h"

namespace compute::render {
    namespace {
        uint32_t chunksPerBatchFor(uint32_t inFlightBudget) {
            constexpr uint32_t kPairsPerUnitOfBudget = 8;
            return std::clamp(inFlightBudget * kPairsPerUnitOfBudget, 8u, 512u);
        }
    }

    void VoxelRenderManager::setRenderMode(core::VoxelRenderMode mode, CUstream stream) {
        if (mode == m_renderMode) return;

        LOG_INFO("[VoxelRenderManager] Voxel render mode: {} -> {}",
                 core::kVoxelRenderModeNames[static_cast<uint32_t>(m_renderMode)],
                 core::kVoxelRenderModeNames[static_cast<uint32_t>(mode)]);

        m_renderMode = mode;

        if (m_cacheEnabled) m_cacheRebuildPending = true;

        clearInactiveRepresentation(stream);
    }

    void VoxelRenderManager::clearInactiveRepresentation(CUstream ) {
        if (isSmoothMeshEnabled()) return;

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_smoothMeshes[lod]     = {};
            m_smoothPoolOffset[lod] = 0;
        }
    }

    bool VoxelRenderManager::initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells, uint32_t maxTotalSmoothVertices,
                                        const core::VoxelMemoryBudget& cacheBudget,
                                        core::VoxelRenderMode initialRenderMode) {
        m_renderMode = initialRenderMode;
        setVoxelMemoryBudget(cacheBudget);

        m_cuda = cuda;
        m_svo  = svo;
        m_device      = device;
        m_rtManager   = rtManager;
        m_meshBuilder = meshBuilder;
        m_maxTiles = maxTiles;
        m_maxShellVoxels = maxShellVoxels;
        m_maxMcCells     = maxMcCells;

        m_maxSmoothVertices = smoothPoolVertices();
        if (m_maxSmoothVertices == 0) {
            m_maxSmoothVertices = maxTotalSmoothVertices ? maxTotalSmoothVertices : maxMcCells * 15;
        }

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel",
            "shaders/render.ptx|clamp_count_kernel",
            "shaders/mc.ptx|mc_estimate_chunk_cost_kernel"
        });

        auto required = [](rhi::gpuBuffer* buffer, const char* what) {
            if (buffer) return true;
            LOG_ERROR("[VoxelRenderManager] '{}' could not be allocated. The voxel renderer "
                      "cannot start; the rest of the editor is unaffected.", what);
            return false;
        };

        renderer::bufferDesc tileArgDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndexedIndirectArgs), true, true);
        renderer::bufferDesc tileInstDesc = renderer::bufferDesc::structured(maxTiles, sizeof(renderer::TileInstance), true, true);

        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            const std::string slotSuffix = "_S" + std::to_string(s);
            m_dxTileArgs[s] = rtManager->getPersistentBuffer(tileArgDesc, ("TileIndirectArgs" + slotSuffix).c_str());
            m_dxTileInstances[s] = rtManager->getPersistentBuffer(tileInstDesc, ("TileInstances" + slotSuffix).c_str());

            if (!required(m_dxTileArgs[s], "TileIndirectArgs")) return false;
            if (!required(m_dxTileInstances[s], "TileInstances")) return false;

            m_tileSrvIdx[s] = device->getRegistry()->allocate();
            device->getRegistry()->createSrvBuffer(device->getNativeDevice(), m_dxTileInstances[s]->getNative(), maxTiles, sizeof(renderer::TileInstance), m_tileSrvIdx[s]);

            m_dTileIndirectArgs[s] = m_cuda->importDx12Buffer(m_dxTileArgs[s]->getSharedHandle(), sizeof(renderer::DrawIndexedIndirectArgs), &m_extMemTileArgs[s]);
            m_dTileInstances[s]    = m_cuda->importDx12Buffer(m_dxTileInstances[s]->getSharedHandle(), maxTiles * sizeof(renderer::TileInstance), &m_extMemTileInst[s]);

            renderer::DrawIndexedIndirectArgs tileArgsInit = { 5766, 0, 0, 0, 0 };
            CUDA_CHECK(cuMemcpyHtoD(m_dTileIndirectArgs[s], &tileArgsInit, sizeof(renderer::DrawIndexedIndirectArgs)));
        }

        std::vector<uint32_t> patchIndices;
        patchIndices.reserve(31 * 31 * 6);
        for (uint32_t z = 0; z < 31; ++z) {
            for (uint32_t x = 0; x < 31; ++x) {
                uint32_t topLeft = z * 32 + x;
                uint32_t bottomRight = (z + 1) * 32 + x + 1;
                patchIndices.push_back(topLeft); patchIndices.push_back(bottomRight); patchIndices.push_back(topLeft + 1);
                patchIndices.push_back(topLeft); patchIndices.push_back((z + 1) * 32 + x); patchIndices.push_back(bottomRight);
            }
        }

        renderer::bufferDesc patchIbDesc = renderer::bufferDesc::structured(static_cast<uint32_t>(patchIndices.size()), sizeof(uint32_t), true, true);
        m_dxPatchIndexBuffer = rtManager->getPersistentBuffer(patchIbDesc, "PatchIndexBuffer");
        if (!required(m_dxPatchIndexBuffer, "PatchIndexBuffer")) return false;

        m_dPatchIndexBuffer = m_cuda->importDx12Buffer(m_dxPatchIndexBuffer->getSharedHandle(), patchIndices.size() * sizeof(uint32_t), &m_extMemPatchIndex);
        CUDA_CHECK(cuMemcpyHtoD(m_dPatchIndexBuffer, patchIndices.data(), patchIndices.size() * sizeof(uint32_t)));

        m_patchIbView.BufferLocation = m_dxPatchIndexBuffer->getGpuAddress();
        m_patchIbView.SizeInBytes = static_cast<UINT>(patchIndices.size() * sizeof(uint32_t));
        m_patchIbView.Format = DXGI_FORMAT_R32_UINT;

        renderer::bufferDesc shellArgDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndirectArgs), true, true);
        for (uint32_t i = 0; i < svo::SVO_LEGACY_LODS; ++i) {
            renderer::bufferDesc mcCellDesc = renderer::bufferDesc::structured(maxMcCells, sizeof(renderer::ShellInstance), true, true);

            m_dxMcArgs[i] = rtManager->getPersistentBuffer(shellArgDesc, ("McIndirectArgs_LOD" + std::to_string(i)).c_str());
            m_dxMcCells[i] = rtManager->getPersistentBuffer(mcCellDesc, ("McCells_LOD" + std::to_string(i)).c_str());

            if (!required(m_dxMcArgs[i], "McIndirectArgs")) return false;
            if (!required(m_dxMcCells[i], "McCells")) return false;

            m_dMcIndirectArgs[i] = m_cuda->importDx12Buffer(m_dxMcArgs[i]->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemMcArgs[i]);
            m_dMcCells[i] = m_cuda->importDx12Buffer(m_dxMcCells[i]->getSharedHandle(), maxMcCells * sizeof(renderer::ShellInstance), &m_extMemMcCells[i]);
        }

        {
            const uint32_t wanted = m_maxSmoothVertices;
            m_maxSmoothVertices = 0;

            uint32_t ladder[3] = {};
            uint32_t rungs = 0;
            poolFallbackLadder(m_cacheBudget.smoothPoolMB,
                               core::VoxelMemoryBudget{}.smoothPoolMB, ladder, rungs);

            if (!trySmoothPoolAt(wanted)) {
                for (uint32_t r = 0; r < rungs && m_maxSmoothVertices == 0; ++r) {
                    const uint32_t verts = verticesForSmoothMB(ladder[r]);
                    if (verts == wanted) continue;

                    LOG_WARN("[VoxelRenderManager] Falling back to a {} MiB smooth pool.",
                             ladder[r]);
                    trySmoothPoolAt(verts);
                }
            }

            if (m_maxSmoothVertices == 0) {
                LOG_ERROR("[VoxelRenderManager] No smooth pool could be allocated at any budget "
                          "down to {} MiB. The editor runs; a SmoothMesh scene will not draw "
                          "until VRAM is freed. Nothing else here is affected.",
                          core::kVoxelPoolMinMB);
            }

            m_smoothPoolBroughtUp = true;
        }

        configureSmoothBudget();

        CUDA_CHECK(cuMemAlloc(&m_dExactCounts, svo::SVO_LEGACY_LODS * 2 * sizeof(uint32_t)));

        bringUpGeometryCache();

        return true;
    }

    uint32_t VoxelRenderManager::verticesForSmoothMB(uint32_t megabytes) {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        constexpr uint64_t perVertex = kSmoothVertexStride + sizeof(uint32_t);
        const uint64_t bytes = (uint64_t)megabytes * kMiB;
        return static_cast<uint32_t>(std::min<uint64_t>(bytes / perVertex, UINT32_MAX));
    }

    uint32_t VoxelRenderManager::smoothPoolVertices() const {
        return verticesForSmoothMB(m_cacheBudget.smoothPoolMB);
    }

    void VoxelRenderManager::poolFallbackLadder(uint32_t wantedMB, uint32_t defaultMB,
                                                uint32_t* outMB, uint32_t& outCount) {
        outCount = 0;
        const uint32_t rungs[3] = { wantedMB, defaultMB, core::kVoxelPoolMinMB };
        for (uint32_t i = 0; i < 3; ++i) {
            if (rungs[i] == 0) continue;

            if (outCount > 0 && rungs[i] >= outMB[outCount - 1]) continue;

            outMB[outCount++] = rungs[i];
        }
        if (outCount == 0) outMB[outCount++] = core::kVoxelPoolMinMB;
    }

    bool VoxelRenderManager::trySmoothPoolAt(uint32_t vertices) {
        m_maxSmoothVertices = 0;

        if (vertices == 0 || !m_cuda || !m_rtManager) return false;

        auto abandon = [this](const char* why, uint32_t verts) {
            LOG_ERROR("[VoxelRenderManager] The smooth pool could not be created at {} vertices "
                      "({:.1f} MiB VB + IB): {}.",
                      verts,
                      (double)verts * (kSmoothVertexStride + sizeof(uint32_t)) / (1024.0 * 1024.0),
                      why);

            if (m_extMemSmoothVerts) { cuDestroyExternalMemory(m_extMemSmoothVerts); m_extMemSmoothVerts = nullptr; }
            if (m_extMemSmoothInds)  { cuDestroyExternalMemory(m_extMemSmoothInds);  m_extMemSmoothInds  = nullptr; }
            m_dSmoothVertexPool  = 0;
            m_dSmoothIndexPool   = 0;
            m_dxSmoothVertexPool = nullptr;
            m_dxSmoothIndexPool  = nullptr;
            m_maxSmoothVertices  = 0;
            return false;
        };

        renderer::bufferDesc vbDesc = renderer::bufferDesc::structured(vertices, kSmoothVertexStride, true, true);
        renderer::bufferDesc ibDesc = renderer::bufferDesc::structured(vertices, sizeof(uint32_t), true, true);

        m_dxSmoothVertexPool = m_rtManager->getPersistentBuffer(vbDesc, "SmoothMeshVertexPool");
        m_dxSmoothIndexPool  = m_rtManager->getPersistentBuffer(ibDesc, "SmoothMeshIndexPool");

        if (!m_dxSmoothVertexPool || !m_dxSmoothIndexPool) {
            return abandon("the DX12 allocation was refused", vertices);
        }

        m_dSmoothVertexPool = m_cuda->importDx12Buffer(m_dxSmoothVertexPool->getSharedHandle(),
                                                       (size_t)vertices * kSmoothVertexStride,
                                                       &m_extMemSmoothVerts);
        m_dSmoothIndexPool  = m_cuda->importDx12Buffer(m_dxSmoothIndexPool->getSharedHandle(),
                                                       (size_t)vertices * sizeof(uint32_t),
                                                       &m_extMemSmoothInds);

        if (!m_dSmoothVertexPool || !m_dSmoothIndexPool) {
            return abandon("CUDA would not import it", vertices);
        }

        m_maxSmoothVertices = vertices;
        return true;
    }

    void VoxelRenderManager::configureSmoothBudget() {
        memory::GeometryBudget budget;
        budget.maxTotalVertices  = m_maxSmoothVertices;
        budget.maxTotalIndices   = m_maxSmoothVertices;
        budget.vertexStrideBytes = kSmoothVertexStride;
        budget.indexStrideBytes  = sizeof(uint32_t);

        m_budget.configure(budget, svo::SVO_LEGACY_LODS - 1);

        LOG_INFO("[VoxelRenderManager] Smooth geometry budget: {} vertices ({:.1f} MiB VB + IB), shared across {} per-frame LODs",
                 m_maxSmoothVertices, budget.totalBytes() / (1024.0 * 1024.0), svo::SVO_LEGACY_LODS);
    }

    void VoxelRenderManager::rebuildSmoothPool() {
        m_smoothRebuildPending = false;
        if (!m_cuda || !m_rtManager) return;

        const uint32_t wanted = smoothPoolVertices();
        if (wanted == 0 || wanted == m_maxSmoothVertices) return;

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_smoothMeshes[lod]     = {};
            m_smoothPoolOffset[lod] = 0;
        }

        if (m_extMemSmoothVerts) { cuDestroyExternalMemory(m_extMemSmoothVerts); m_extMemSmoothVerts = nullptr; }
        if (m_extMemSmoothInds)  { cuDestroyExternalMemory(m_extMemSmoothInds);  m_extMemSmoothInds  = nullptr; }
        m_dSmoothVertexPool = 0;
        m_dSmoothIndexPool  = 0;

        uint32_t ladder[3] = {};
        uint32_t rungs = 0;
        poolFallbackLadder(m_cacheBudget.smoothPoolMB,
                           core::VoxelMemoryBudget{}.smoothPoolMB, ladder, rungs);

        for (uint32_t r = 0; r < rungs; ++r) {
            if (trySmoothPoolAt(verticesForSmoothMB(ladder[r]))) {
                if (r > 0) {
                    LOG_WARN("[VoxelRenderManager] The {} MiB smooth pool was refused; running at "
                             "{} MiB instead. The setting is unchanged -- lower it, or free VRAM, "
                             "and apply again.", m_cacheBudget.smoothPoolMB, ladder[r]);
                }
                configureSmoothBudget();
                return;
            }
        }

        LOG_ERROR("[VoxelRenderManager] The smooth pool could not be re-created at any budget "
                  "from {} MiB down to {} MiB. The smooth mesh will not draw until VRAM is "
                  "freed; the geometry cache and the rest of the frame are unaffected.",
                  m_cacheBudget.smoothPoolMB, ladder[rungs - 1]);

        configureSmoothBudget();
    }

    void VoxelRenderManager::cachePoolSizesFor(uint32_t megabytes, uint32_t& vertices) const {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        const uint64_t bytes = (uint64_t)megabytes * kMiB;

        vertices = static_cast<uint32_t>(std::min<uint64_t>(bytes / PingPongMeshCache::kVertexStride,
                                                            UINT32_MAX));
    }

    PingPongMeshCacheConfig VoxelRenderManager::meshCacheConfigFor(uint32_t megabytes) const {
        PingPongMeshCacheConfig config;
        config.bufferMB = megabytes;

        config.scratchMB = 128;
        return config;
    }

    void VoxelRenderManager::cachePoolSizes(uint32_t& vertices) const {
        cachePoolSizesFor(m_cacheBudget.meshPoolMB, vertices);
    }

    bool VoxelRenderManager::bringUpGeometryCache() {
        if (m_cacheEnabled) return true;
        if (!m_cuda || !m_svo || !m_device || !m_rtManager) return false;

        const uint32_t wantedMB  = m_cacheBudget.meshPoolMB;
        const uint32_t defaultMB = core::VoxelMemoryBudget{}.meshPoolMB;

        uint32_t ladder[3] = {};
        uint32_t rungs = 0;
        poolFallbackLadder(wantedMB, defaultMB, ladder, rungs);

        uint32_t poolVertices = 0;
        uint32_t grantedMB = 0;

        bool cacheUp = false;
        for (uint32_t r = 0; r < rungs && !cacheUp; ++r) {
            cachePoolSizesFor(ladder[r], poolVertices);

            if (r > 0) {
                LOG_WARN("[VoxelRenderManager] The {} MiB geometry cache was refused; trying {} MiB.",
                         ladder[r - 1], ladder[r]);
            }

            cacheUp = m_pingPong.initialize(m_cuda, m_rtManager, meshCacheConfigFor(ladder[r]));
            if (cacheUp) grantedMB = ladder[r];
            else         m_pingPong.destroy();
        }

        if (!cacheUp) {
            LOG_WARN("[VoxelRenderManager] The geometry cache pool could not be shared with CUDA at "
                     "any budget from {} MiB down to {} MiB. Running on the per-frame path.",
                     wantedMB, ladder[rungs - 1]);
            return false;
        }

        svo::VirtualGeometryConfig geometryConfig;

        geometryConfig.maxChunksPerBatch = chunksPerBatchFor(m_cacheBudget.maxInFlightBakes);

        m_resolution.setRunSource(&m_pingPong);
        if (!m_geometry.initialize(m_cuda, m_svo, &m_pingPong, &m_resolution, geometryConfig)) {
            LOG_WARN("[VoxelRenderManager] the geometry manager refused to start; cache disabled.");
            m_pingPong.destroy();
            return false;
        }

        m_maxChunkCommands = std::max(1u, m_svo->getGridX() * m_svo->getGridY() * m_svo->getGridZ());

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            const size_t units = svo::coarseTableCells(m_svo->getGridX(), m_svo->getGridY(),
                                                       m_svo->getGridZ(), lod);
            m_lodCommandCapacity[lod] = std::max<uint32_t>(
                1u, static_cast<uint32_t>(std::min<size_t>(units, m_maxChunkCommands)));
        }

        bool ok = true;
        for (uint32_t s = 0; s < kFrameSlots && ok; ++s) {
            for (uint32_t i = 0; i < svo::SVO_MAX_LODS && ok; ++i) {
                const uint32_t capacity = m_lodCommandCapacity[i];

                renderer::bufferDesc meshCmdDesc = renderer::bufferDesc::structured(
                    capacity, sizeof(renderer::DrawIndirectArgs), true, true);

                const std::string meshName = "MeshChunkCommands_LOD" + std::to_string(i) + "_S" + std::to_string(s);
                m_dxMeshCmds[s][i] = m_rtManager->getPersistentBuffer(meshCmdDesc, meshName.c_str());
                ok = m_dxMeshCmds[s][i] != nullptr;
                if (!ok) break;

                m_dMeshCmds[s][i] = m_cuda->importDx12Buffer(
                    m_dxMeshCmds[s][i]->getSharedHandle(),
                    (size_t)capacity * sizeof(renderer::DrawIndirectArgs),
                    &m_extMemMeshCmds[s][i]);
                ok = m_dMeshCmds[s][i] != 0;
            }
        }

        if (!ok) {
            LOG_WARN("[VoxelRenderManager] the indirect command buffers could not be shared; cache disabled.");
            tearDownGeometryCache();
            return false;
        }

        m_cacheEnabled = true;

        m_svo->requestDensityRescan();

        LOG_INFO("[VoxelRenderManager] Geometry cache ON: {} vertices per buffer at {} MiB{}.",
                 m_pingPong.capacityVertices(), grantedMB,
                 (grantedMB == wantedMB) ? "" : " (the requested budget was refused)");
        return true;
    }

    void VoxelRenderManager::tearDownGeometryCache() {
        m_geometry.destroy();
        m_pingPong.destroy();
        m_resolution.clear();

        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
                if (m_extMemMeshCmds[s][i]) {
                    cuDestroyExternalMemory(m_extMemMeshCmds[s][i]);
                    m_extMemMeshCmds[s][i] = nullptr;
                }
                m_dMeshCmds[s][i]  = 0;
                m_dxMeshCmds[s][i] = nullptr;
                m_meshCmdCount[s][i] = 0;
            }
        }

        m_cacheEnabled = false;
    }

    void VoxelRenderManager::rebuildGeometryCache() {
        m_cacheRebuildPending = false;
        if (!m_device || !m_rtManager) return;

        if (!m_cacheEnabled) return;

        tearDownGeometryCache();
        bringUpGeometryCache();
    }

    void VoxelRenderManager::setVoxelMemoryBudget(const core::VoxelMemoryBudget& budget) {
        core::VoxelMemoryBudget clamped = budget;
        clamped.meshPoolMB   = std::clamp(clamped.meshPoolMB,   core::kVoxelPoolMinMB, core::kVoxelPoolMaxMB);
        clamped.cubesPoolMB  = std::clamp(clamped.cubesPoolMB,  core::kVoxelPoolMinMB, core::kVoxelPoolMaxMB);
        clamped.smoothPoolMB = std::clamp(clamped.smoothPoolMB, core::kVoxelPoolMinMB, core::kVoxelPoolMaxMB);

        clamped.smoothPoolMB = std::max(clamped.smoothPoolMB,
                                        core::smoothPoolFloorFor(clamped.meshPoolMB));
        clamped.maxInFlightBakes = std::clamp(clamped.maxInFlightBakes,
                                              core::kBakeInFlightMin, core::kBakeInFlightMax);

        if (clamped == m_cacheBudget) return;

        const bool cacheChanged  = clamped.meshPoolMB   != m_cacheBudget.meshPoolMB
                                || clamped.cubesPoolMB  != m_cacheBudget.cubesPoolMB;
        const bool smoothChanged = clamped.smoothPoolMB != m_cacheBudget.smoothPoolMB;
        const bool bakesChanged  = clamped.maxInFlightBakes != m_cacheBudget.maxInFlightBakes;

        m_cacheBudget = clamped;

        if (bakesChanged && m_cacheEnabled) {
            svo::VirtualGeometryConfig geometryConfig = m_geometry.config();
            geometryConfig.maxChunksPerBatch = chunksPerBatchFor(m_cacheBudget.maxInFlightBakes);
            m_geometry.setConfig(geometryConfig);
        }

        if (cacheChanged  && m_cacheEnabled)          m_cacheRebuildPending  = true;

        if (smoothChanged && m_smoothPoolBroughtUp)   m_smoothRebuildPending = true;
    }

    void VoxelRenderManager::enforceGeometryBudget(CUstream stream) {
        if (!m_cacheEnabled || !m_pingPong.isReady()) return;
        if (!m_bandsKnown) return;

        const uint64_t ceiling =
            (static_cast<uint64_t>(m_pingPong.capacityVertices()) * kBudgetHeadroomPercent) / 100u;

        const memory::MeshBudgetRings rings =
            memory::makeCascadeRings(m_lastLodMaxDist[0], m_lastLodMaxDist[1], ceiling);

        MeshResolution::CoarseDrawGrid coarseGrid;
        coarseGrid.gridX = m_svo->getGridX();
        coarseGrid.gridY = m_svo->getGridY();
        coarseGrid.gridZ = m_svo->getGridZ();
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            coarseGrid.coarse[lod] = m_svo->samplingFor(lod).coarse;
        }

        m_budgetReleased.clear();
        m_lastBudgetPlan = m_resolution.enforceBudget(
            m_lastCamVox[0], m_lastCamVox[1], m_lastCamVox[2], rings, m_budgetReleased, coarseGrid);

        for (const ReleasedRun& dropped : m_budgetReleased) {
            m_pingPong.releaseRun(dropped.macroIdx, dropped.lod, dropped.run.storageTag);
            if (dropped.lod < svo::SVO_MAX_LODS) ++m_budgetDropsByLod[dropped.lod];
        }
        if (!m_budgetReleased.empty()) m_pingPong.publishTable(stream);
    }

    void VoxelRenderManager::updateGeometryCache() {
        if (m_smoothRebuildPending) rebuildSmoothPool();
        if (m_cacheRebuildPending)  rebuildGeometryCache();

        if (!m_cacheEnabled) {
            if (m_svo && m_cuda) m_svo->flipPageTables(m_cuda->getAsyncStream());
            return;
        }

        if (m_dataReady) primeCacheFromNewDensity();

        if (m_geometry.stream() && m_resolution.visibleChunkCount() != 0) {
            enforceGeometryBudget(m_geometry.stream());
        }

        m_geometry.update();
    }

    void VoxelRenderManager::primeCacheFromNewDensity() {
        const bool resync = m_svo->drainChunksWithNewDensity(m_newDensityScratch);

        if (resync) {
            const uint32_t* pageTable = m_svo->getHostPageTable();
            if (pageTable) {
                const size_t cells = (size_t)m_svo->getGridX() * m_svo->getGridY() * m_svo->getGridZ();
                m_newDensityScratch.reserve(m_newDensityScratch.size() + 1024);
                for (size_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
                    if (svo::svoPageIsResident(pageTable[macroIdx]) ||
                        pageTable[macroIdx] == svo::SVO_PAGE_SOLID) {
                        m_newDensityScratch.push_back(static_cast<uint32_t>(macroIdx));
                    }
                }
            }
        }

        if (m_newDensityScratch.empty()) return;

        const uint32_t gridX = m_svo->getGridX(), gridZ = m_svo->getGridZ();
        uint32_t queued = 0;

        for (const uint32_t macroIdx : m_newDensityScratch) {
            const auto existing = m_resolution.records().find(macroIdx);
            if (existing != m_resolution.records().end() &&
                existing->second.state == ChunkMeshState::Resident) {
                continue;
            }

            if (m_resolution.isKnownEmptyAt(macroIdx, 0)) continue;

            const int32_t cy = (int32_t)(macroIdx / (gridX * gridZ));
            const uint32_t rem = macroIdx % (gridX * gridZ);
            m_geometry.invalidateChunk((int32_t)(rem % gridX), cy, (int32_t)(rem / gridX));
            ++queued;
        }

        if (queued > 0) {
            LOG_INFO("[VoxelRenderManager] {} chunks gained density and were invalidated. That "
                     "marks them stale; it does not ask the cache for them -- only PageID "
                     "feedback puts a chunk in the addition queue.", queued);
        }
    }

    void VoxelRenderManager::invalidateCachedChunk(int32_t cx, int32_t cy, int32_t cz) {
        if (!m_cacheEnabled) return;
        m_geometry.invalidateChunk(cx, cy, cz);
    }

    // The cache is the only draw path there is. This is a CAPABILITY, not a preference:
    // it is false only when bringUpGeometryCache() could not share its pools with CUDA at
    // any budget, which cannot be changed without a restart.
    bool VoxelRenderManager::isCachedGeometryPreferred() const {
        return m_cacheEnabled;
    }

    bool VoxelRenderManager::hasCachedMesh() const {
        if (!isCachedGeometryPreferred()) return false;
        if (!m_pingPong.activeBuffer()) return false;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (m_meshCmdCount[m_frameSlot][lod] > 0) return true;
        }
        return false;
    }

    D3D12_GPU_VIRTUAL_ADDRESS VoxelRenderManager::getCachedMeshVB() const {
        rhi::gpuBuffer* pool = m_pingPong.activeBuffer();
        return pool ? pool->getGpuAddress() : 0;
    }

    core::GeometryCacheMetrics VoxelRenderManager::geometryCacheMetrics() const {
        core::GeometryCacheMetrics m;
        m.available = m_cacheEnabled;
        if (!m_cacheEnabled) return m;


        const PingPongMeshCacheStats& vtx = m_pingPong.stats();
        m.poolVertices     = vtx.capacityVertices;
        m.liveVertices     = vtx.liveVertices;
        m.reservedVertices = vtx.activeHead;
        m.freeListVertices = vtx.deadVertices;
        m.tailVertices     = vtx.capacityVertices - vtx.activeHead;
        m.liveBlocks       = vtx.liveMeshes;
        m.failedRequests   = vtx.scratchRefusals + vtx.promoteRefusals;
        m.vertexBytes      = (uint64_t)vtx.capacityVertices * PingPongMeshCache::kVertexStride;

        m.cachedChunks   = static_cast<uint32_t>(m_resolution.residentChunks());

        m.promotions       = vtx.promotions;
        m.compactions      = vtx.compactions;
        m.compactionSkips  = vtx.compactionSkips;
        m.compactionBlocks = vtx.compactionBlocks;
        m.compactGpuMicros      = vtx.compactGpuMicros;
        m.compactGpuMicrosPeak  = vtx.compactGpuMicrosPeak;
        m.compactGpuMicrosTotal = vtx.compactGpuMicrosTotal;
        m.scratchHighWater = vtx.scratchHighWater;
        m.deadFraction     = vtx.deadFraction();
        for (uint32_t lod = 0; lod < reportedCascades(); ++lod) {
            m.refusedByLod[lod] = vtx.promoteRefusalsByLod[lod] + vtx.scratchRefusalsByLod[lod];
        }

        const svo::VirtualGeometryStats& geometry = m_geometry.stats();
        m.requestedChunks = geometry.requestedChunks;
        m.neededChunks    = geometry.neededChunks;
        m.additionQueue   = geometry.additions;
        m.evictionQueue   = geometry.evictions;
        m.matchedBatch    = geometry.matched;
        m.matchBound      = svo::toString(geometry.bound);
        m.schedulingLod   = geometry.schedulingLod;
        m.chunksBaked     = geometry.chunksBaked;
        m.chunksEvicted   = geometry.chunksEvicted;
        m.allocFailures   = geometry.allocFailures;

        m.batchedChunks     = geometry.batchedChunks;
        m.evictionsWithheld = geometry.evictionsWithheld;
        m.publishesWithheld = geometry.publishesWithheld;

        m.drawingCachedMesh = hasCachedMesh();

        const uint32_t reported = reportedCascades();
        for (uint32_t lod = 0; lod < reported; ++lod) {
            m.meshCommands[lod]  = m_meshCmdCount[m_frameSlot][lod];
            m.drawnVertices[lod] = m_resolution.drawnVertices(lod);
        }
        return m;
    }

    void VoxelRenderManager::geometryCacheBlocks(std::vector<core::GeometryCacheBlock>& out) const {
        out.clear();
        if (!m_cacheEnabled) return;

        static_assert(static_cast<uint8_t>(ChunkMeshState::Empty)    == static_cast<uint8_t>(core::GeometryCacheState::Empty),    "state mirror drifted");
        static_assert(static_cast<uint8_t>(ChunkMeshState::Baking)   == static_cast<uint8_t>(core::GeometryCacheState::Baking),   "state mirror drifted");
        static_assert(static_cast<uint8_t>(ChunkMeshState::Resident) == static_cast<uint8_t>(core::GeometryCacheState::Resident), "state mirror drifted");
        static_assert(static_cast<uint8_t>(ChunkMeshState::Stale)    == static_cast<uint8_t>(core::GeometryCacheState::Stale),    "state mirror drifted");

        const auto& records = m_resolution.records();
        out.reserve(records.size());

        for (const auto& [macroIdx, rec] : records) {
            const auto emit = [&](const MeshRun& block, uint32_t lod) {
                if (!block.valid()) return;
                constexpr uint64_t stride = PingPongMeshCache::kVertexStride;

                core::GeometryCacheBlock b;
                b.macroIdx   = macroIdx;
                b.cx         = rec.cx;
                b.cy         = rec.cy;
                b.cz         = rec.cz;
                b.lod        = static_cast<uint8_t>(lod);
                b.elements   = block.vertexCount;
                b.capacity   = block.capacity;
                b.bytes      = static_cast<uint64_t>(block.capacity) * stride;
                b.usedBytes  = static_cast<uint64_t>(block.vertexCount) * stride;
                b.state      = static_cast<core::GeometryCacheState>(rec.state);
                b.generation = rec.generation;
                out.push_back(b);
            };

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) emit(rec.lod[lod], lod);
        }
    }

    const std::vector<MeshDrawItem>& VoxelRenderManager::activeDrawList(uint32_t lod) const {
        return m_geometry.vistaRenderView().drawList(lod);
    }

    void VoxelRenderManager::buildCachedMeshCommands(CUstream stream) {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) m_meshCmdCount[m_frameSlot][lod] = 0;
        if (!m_cacheEnabled) return;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            const std::vector<MeshDrawItem>& items = activeDrawList(lod);
            if (items.empty()) continue;

            m_meshCmdStaging.clear();
            m_meshCmdStaging.reserve(items.size());

            for (const MeshDrawItem& item : items) {
                if (item.vertexCount == 0) continue;
                if (m_meshCmdStaging.size() >= m_lodCommandCapacity[lod]) {
                    LOG_WARN("[VoxelRenderManager] LOD{} wants more mesh commands than the cascade has "
                             "groups ({}); truncating.", lod, m_lodCommandCapacity[lod]);
                    break;
                }

                renderer::DrawIndirectArgs cmd{};
                cmd.VertexCountPerInstance = item.vertexCount;
                cmd.InstanceCount          = 1;
                cmd.StartVertexLocation    = item.firstVertex;
                cmd.StartInstanceLocation  = 0;
                m_meshCmdStaging.push_back(cmd);
            }

            if (m_meshCmdStaging.empty()) continue;

            CUDA_CHECK(cuMemcpyHtoDAsync(m_dMeshCmds[m_frameSlot][lod], m_meshCmdStaging.data(),
                                         m_meshCmdStaging.size() * sizeof(renderer::DrawIndirectArgs),
                                         stream));
            m_meshCmdCount[m_frameSlot][lod] = static_cast<uint32_t>(m_meshCmdStaging.size());
        }
    }

    void VoxelRenderManager::invalidateCachedChunks(const std::vector<svo::ChunkRef>& chunks) {
        if (!m_cacheEnabled || chunks.empty()) return;

        m_invalidator.attachDensity(m_geometry.densityPager());
        m_invalidator.attachGeometry(&m_pingPong, &m_resolution);
        m_invalidator.setRequeue([this](int32_t cx, int32_t cy, int32_t cz) {
            m_geometry.invalidateChunk(cx, cy, cz);
        });

        m_invalidator.invalidate(chunks);
    }

    void VoxelRenderManager::invalidateAllCached() {
        if (!m_cacheEnabled) return;
        m_geometry.invalidateAll();
    }

    void VoxelRenderManager::destroy() {
        tearDownGeometryCache();
        m_cacheRebuildPending = false;

        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            if (m_extMemTileArgs[s]) { cuDestroyExternalMemory(m_extMemTileArgs[s]); m_extMemTileArgs[s] = nullptr; }
            if (m_extMemTileInst[s]) { cuDestroyExternalMemory(m_extMemTileInst[s]); m_extMemTileInst[s] = nullptr; }
            m_dTileIndirectArgs[s] = 0; m_dTileInstances[s] = 0;

        }
        if (m_extMemPatchIndex) { cuDestroyExternalMemory(m_extMemPatchIndex); m_extMemPatchIndex = nullptr; }

        for (uint32_t i = 0; i < svo::SVO_LEGACY_LODS; ++i) {
            if (m_extMemMcArgs[i])    { cuDestroyExternalMemory(m_extMemMcArgs[i]); m_extMemMcArgs[i] = nullptr; }
            if (m_extMemMcCells[i])   { cuDestroyExternalMemory(m_extMemMcCells[i]); m_extMemMcCells[i] = nullptr; }

            m_dMcIndirectArgs[i] = 0; m_dMcCells[i] = 0;
        }

        if (m_extMemSmoothVerts) { cuDestroyExternalMemory(m_extMemSmoothVerts); m_extMemSmoothVerts = nullptr; }
        if (m_extMemSmoothInds)  { cuDestroyExternalMemory(m_extMemSmoothInds);  m_extMemSmoothInds  = nullptr; }
        m_dSmoothVertexPool = 0; m_dSmoothIndexPool = 0;
        m_dxSmoothVertexPool = nullptr; m_dxSmoothIndexPool = nullptr;

        if (m_dChunkRequests)    { cuMemFree(m_dChunkRequests);    m_dChunkRequests = 0; }
        if (m_dChunkActiveCells) { cuMemFree(m_dChunkActiveCells); m_dChunkActiveCells = 0; }
        if (m_dChunkVertices)    { cuMemFree(m_dChunkVertices);    m_dChunkVertices = 0; }
        if (m_dExactCounts)      { cuMemFree(m_dExactCounts);      m_dExactCounts = 0; }
        m_requestCapacity = 0;

        m_dPatchIndexBuffer = 0;
    }

    void VoxelRenderManager::clearAll(CUstream stream) {
        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            if (m_dTileIndirectArgs[s]) {
                CUDA_CHECK(cuMemsetD32Async(
                    m_dTileIndirectArgs[s] + offsetof(renderer::DrawIndexedIndirectArgs, InstanceCount),
                    0, 1, stream));
            }
            if (m_dTileInstances[s] && m_maxTiles) {
                CUDA_CHECK(cuMemsetD8Async(m_dTileInstances[s], 0,
                                           (size_t)m_maxTiles * sizeof(renderer::TileInstance), stream));
            }

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_meshCmdCount[s][lod] = 0;
            }
        }

        if (m_cacheEnabled) {
            m_resolution.clear();
            m_pingPong.clear(stream);

        }

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            if (m_dMcIndirectArgs[lod]) {
                CUDA_CHECK(cuMemsetD32Async(
                    m_dMcIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount),
                    0, 1, stream));
            }
            if (m_dMcCells[lod] && m_maxMcCells) {
                CUDA_CHECK(cuMemsetD8Async(m_dMcCells[lod], 0,
                                           (size_t)m_maxMcCells * sizeof(renderer::ShellInstance), stream));
            }
        }

        if (m_dSmoothVertexPool && m_maxSmoothVertices) {
            CUDA_CHECK(cuMemsetD8Async(m_dSmoothVertexPool, 0,
                                       (size_t)m_maxSmoothVertices * kSmoothVertexStride, stream));
        }
        if (m_dSmoothIndexPool && m_maxSmoothVertices) {
            CUDA_CHECK(cuMemsetD8Async(m_dSmoothIndexPool, 0,
                                       (size_t)m_maxSmoothVertices * sizeof(uint32_t), stream));
        }

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_smoothMeshes[lod]     = {};
            m_smoothPoolOffset[lod] = 0;
            m_lodRequestOffset[lod] = 0;
            m_lodRequestCount[lod]  = 0;
        }

        m_candidateChunks.clear();
        m_seamColumns.clear();
        m_candidateTableVersion = UINT64_MAX;
        m_chunkRequests.clear();
        m_budgetRequests.clear();
        m_budgetGrants.clear();

        m_dataReady     = false;
        m_wasOverBudget = false;
        m_wasTruncating = false;

        LOG_INFO("[VoxelRenderManager] Render state cleared: indirect args and instance data zeroed "
                 "in {} frame slots, smooth pool ({} vertices) zeroed, candidate cache dropped.",
                 kFrameSlots, m_maxSmoothVertices);
    }

    bool VoxelRenderManager::beginGeometryTrace(const std::string& path) {
        if (!m_svo) return false;

        // The forensics the replay reads are accumulated under traceHoles; a trace taken
        // without it would carry empty batch outcomes and record no reason for any hole.
        svo::VirtualGeometryConfig geometryConfig = m_geometry.config();
        if (!geometryConfig.traceHoles) {
            geometryConfig.traceHoles = true;
            m_geometry.setConfig(geometryConfig);
        }

        return m_geometryTrace.open(path, m_svo->getGridX(), m_svo->getGridY(),
                                    m_svo->getGridZ());
    }

    void VoxelRenderManager::recordGeometryTrace(const core::camera& camera,
                                                 float camVoxX, float camVoxY, float camVoxZ,
                                                 const VoxelRenderExtractionConfig& config,
                                                 const MeshResolution::CoarseDrawGrid& coarseGrid) {
        if (!m_geometryTrace.isOpen()) return;

        svo::GeometryTraceFrame& out = m_geometryTraceScratch;

        out.frame   = m_geometryTrace.framesWritten();
        out.camVoxX = camVoxX;
        out.camVoxY = camVoxY;
        out.camVoxZ = camVoxZ;

        // Yaw and pitch are derived, not carried: the camera arrives here as an eye and a
        // target. The convention is the editor camera's own -- forward is +Z rotated by
        // RollPitchYaw(pitch, yaw, 0) -- so a pose recorded here restores exactly.
        {
            const DirectX::XMFLOAT3 eye     = camera.getPosition();
            const DirectX::XMFLOAT3 target  = camera.getTarget();
            const DirectX::XMFLOAT3 forward = camera.getForward();

            svo::TraceCameraPose& pose = out.camera;
            pose.eyeX = eye.x;
            pose.eyeY = eye.y;
            pose.eyeZ = eye.z;

            pose.pitch = -std::asin(std::clamp(forward.y, -1.0f, 1.0f));
            pose.yaw   = std::atan2(forward.x, forward.z);

            const float dx = target.x - eye.x;
            const float dy = target.y - eye.y;
            const float dz = target.z - eye.z;
            pose.pivotDistance = std::sqrt(dx * dx + dy * dy + dz * dz);

            pose.fovY      = camera.getFov();
            pose.nearPlane = camera.getNearZ();
            pose.farPlane  = camera.getFarZ();
        }

        out.coarseMask = 0;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            out.lodMinDist[lod] = config.lodMinDist[lod];
            out.lodMaxDist[lod] = config.lodMaxDist[lod];
            if (coarseGrid.coarse[lod]) out.coarseMask |= (1u << lod);
        }

        m_geometry.fillTrace(out);

        out.drawHoleUnits  = m_resolution.drawResolution().holeUnits;
        out.vistaHoleUnits = m_geometry.vistaRenderView().stats().holes;

        out.records.clear();
        out.holes.clear();

        if (out.drawHoleUnits != 0) {
            out.records.reserve(m_resolution.records().size());
            for (const auto& [macroIdx, record] : m_resolution.records()) {
                svo::TraceRecord entry;
                entry.macroIdx = macroIdx;
                entry.cx = record.cx; entry.cy = record.cy; entry.cz = record.cz;
                entry.fallbackMask = record.fallbackMask;
                entry.state = static_cast<uint8_t>(record.state);

                for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                    if (!record.lod[lod].valid()) continue;
                    entry.storedMask |= static_cast<uint16_t>(1u << lod);
                    if (m_resolution.resolveRun(record.lod[lod]).valid()) {
                        entry.resolvedMask |= static_cast<uint16_t>(1u << lod);
                    }
                }

                out.records.push_back(entry);
            }

            for (const MeshResolution::DrawHole& hole : m_resolution.drawHoles()) {
                svo::TraceDrawHole entry;
                entry.macroIdx = hole.macroIdx;
                entry.cx = hole.cx; entry.cy = hole.cy; entry.cz = hole.cz;
                entry.desired        = hole.desired;
                entry.finestMesh     = hole.finestMesh;
                entry.storedMask     = hole.storedMask;
                entry.resolvedMask   = hole.resolvedMask;
                entry.coarseMask     = hole.coarseMask;
                entry.groupValidMask = hole.groupValidMask;
                entry.needsFinerMask = hole.needsFinerMask;
                entry.anchorRunMask  = hole.anchorRunMask;
                out.holes.push_back(entry);
            }
        }

        m_geometryTrace.writeFrame(out);
    }

    void VoxelRenderManager::extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config) {
        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
        if (gridX == 0 || gridY == 0 || gridZ == 0) return;

        m_frameSlot = (m_frameSlot + 1) % kFrameSlots;

        auto worldConfig = m_svo->getWorldConfig();
        DirectX::XMFLOAT3 camPos = camera.getPosition();

        const float voxelStep = worldConfig.getVoxelSizeX();
        float camVoxX = (camPos.x - worldConfig.worldMin.x) / voxelStep;
        float camVoxY = (camPos.y - worldConfig.worldMin.y) / voxelStep;
        float camVoxZ = (camPos.z - worldConfig.worldMin.z) / voxelStep;

        {
            const float toWorld = worldConfig.getVoxelSizeX();
            m_pageFeedbackBands.cameraPos = camPos;
            m_pageFeedbackBands.coarseCascadeMask = 0u;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_pageFeedbackBands.lodMaxWorld[lod] = config.lodMaxDist[lod] * toWorld;
                if (m_svo->samplingFor(lod).coarse) {
                    m_pageFeedbackBands.coarseCascadeMask |= (1u << lod);
                }
            }
        }

        if (m_cacheEnabled) {
            render::MeshResolution::CoarseDrawGrid coarseGrid;
            coarseGrid.gridX = m_svo->getGridX();
            coarseGrid.gridY = m_svo->getGridY();
            coarseGrid.gridZ = m_svo->getGridZ();

            coarseGrid.layers = m_voxelLayers;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                coarseGrid.coarse[lod] = m_svo->samplingFor(lod).coarse;
            }

            m_resolution.buildDrawLists(camVoxX, camVoxY, camVoxZ,
                                       config.lodMinDist, config.lodMaxDist, config.lodBlendVoxels,
                                       coarseGrid);

            // The vista's list is built AFTER the record walk, not instead of it. The
            // record walk still feeds the budget governor and the draw-resolution
            // counters; only the draw COMMANDS come from the vista.
            m_geometry.buildVistaRenderList(camVoxX, camVoxY, camVoxZ,
                                            config.lodMinDist, config.lodMaxDist);

            recordGeometryTrace(camera, camVoxX, camVoxY, camVoxZ, config, coarseGrid);

            m_lastCamVox[0] = camVoxX;
            m_lastCamVox[1] = camVoxY;
            m_lastCamVox[2] = camVoxZ;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_lastLodMaxDist[lod] = config.lodMaxDist[lod];
            }
            m_bandsKnown = true;

            buildCachedMeshCommands(stream);

            const float toWorld = worldConfig.getVoxelSizeX();
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                MeshLodBlend blend;

                // The top-down list is a partition, not a blend: a unit is drawn at one
                // cascade or at none. Cross-fading two cascades over one volume is the
                // overlap the traversal exists to make impossible, so every item is solid
                // and none of them fades.
                const uint32_t count =
                    static_cast<uint32_t>(m_geometry.vistaRenderView().drawList(lod).size());
                blend.solidCount      = count;
                blend.proceduralCount = count;

                blend.halfWidth       = config.lodBlendVoxels * toWorld;
                blend.fadeOutBoundary = config.lodMaxDist[lod] * toWorld;
                blend.fadeInBoundary  = (lod > 0 ? config.lodMaxDist[lod - 1] : 0.0f) * toWorld;

                m_meshLodBlend[lod] = blend;
            }

        }

        CUdeviceptr tileCountPtr = m_dTileIndirectArgs[m_frameSlot] + offsetof(renderer::DrawIndexedIndirectArgs, InstanceCount);
        CUDA_CHECK(cuMemsetD32Async(tileCountPtr, 0, 1, stream));

        if (hasCachedMesh()) {
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_smoothMeshes[lod] = {};
            }
        } else {
            extractSmoothMesh(camVoxX, camVoxY, camVoxZ, config, stream);
        }

        m_dataReady = true;
    }

    void VoxelRenderManager::refreshCandidateChunks() {
        const uint64_t version = m_svo->getTableVersion();
        if (version == m_candidateTableVersion) return;
        m_candidateTableVersion = version;

        m_candidateChunks.clear();

        const uint32_t* table = m_svo->getHostPageTable();
        if (!table) return;

        const int gridX = static_cast<int>(m_svo->getGridX());
        const int gridY = static_cast<int>(m_svo->getGridY());
        const int gridZ = static_cast<int>(m_svo->getGridZ());

        auto uniformClass = [](uint32_t state) -> int {
            if (state == svo::SVO_PAGE_EMPTY || state == svo::SVO_PAGE_FALLBACK ||
                svo::svoPageIsPending(state)) return 0;
            if (state == svo::SVO_PAGE_SOLID) return 1;
            return -1;
        };
        auto stateAt = [&](int cx, int cy, int cz) -> uint32_t {
            if (cx < 0 || cy < 0 || cz < 0 || cx >= gridX || cy >= gridY || cz >= gridZ) {
                return svo::SVO_PAGE_EMPTY;
            }
            return table[(size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx];
        };

        for (int cy = 0; cy < gridY; ++cy) {
            for (int cz = 0; cz < gridZ; ++cz) {
                for (int cx = 0; cx < gridX; ++cx) {
                    const int self = uniformClass(stateAt(cx, cy, cz));
                    bool contributes = (self < 0);

                    for (int dz = 0; dz <= 1 && !contributes; ++dz) {
                        for (int dy = 0; dy <= 1 && !contributes; ++dy) {
                            for (int dx = 0; dx <= 1 && !contributes; ++dx) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                if (uniformClass(stateAt(cx + dx, cy + dy, cz + dz)) != self) {
                                    contributes = true;
                                }
                            }
                        }
                    }

                    if (contributes) {
                        m_candidateChunks.push_back(
                            static_cast<uint32_t>((size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx));
                    }
                }
            }
        }

        const size_t columns = (size_t)gridX * gridZ;
        m_seamColumns.assign(columns, 0u);

        std::vector<uint8_t> promoted(columns, 0u);
        for (int cz = 0; cz < gridZ; ++cz) {
            for (int cx = 0; cx < gridX; ++cx) {
                for (int cy = 0; cy < gridY; ++cy) {
                    if (uniformClass(stateAt(cx, cy, cz)) < 0) {
                        promoted[(size_t)cz * gridX + cx] = 1u;
                        break;
                    }
                }
            }
        }

        for (int cz = 0; cz < gridZ; ++cz) {
            for (int cx = 0; cx < gridX; ++cx) {
                const size_t here = (size_t)cz * gridX + cx;
                if (!promoted[here]) continue;

                auto promotedAt = [&](int nx, int nz) -> bool {
                    if (nx < 0 || nz < 0 || nx >= gridX || nz >= gridZ) return false;
                    return promoted[(size_t)nz * gridX + nx] != 0u;
                };

                if (!promotedAt(cx - 1, cz) || !promotedAt(cx + 1, cz) ||
                    !promotedAt(cx, cz - 1) || !promotedAt(cx, cz + 1)) {
                    m_seamColumns[here] = 1u;
                }
            }
        }

        LOG_TRACE("[VoxelRenderManager] Candidate chunk set rebuilt: {} of {} macro-chunks can produce surface geometry",
                  m_candidateChunks.size(), (size_t)gridX * gridY * gridZ);
    }

    void VoxelRenderManager::buildChunkRequests(float camVoxX, float camVoxY, float camVoxZ,
                                                const VoxelRenderExtractionConfig& config) {
        refreshCandidateChunks();

        m_requestScratch.clear();
        m_budgetScratch.clear();

        const uint32_t gridX = m_svo->getGridX();
        const uint32_t gridZ = m_svo->getGridZ();

        uint32_t perLod[svo::SVO_LEGACY_LODS] = {0};

        if (config.region && config.region->empty()) {
            for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
                m_lodRequestOffset[lod] = 0;
                m_lodRequestCount[lod]  = 0;
            }
            m_chunkRequests.clear();
            m_budgetRequests.clear();
            return;
        }

        for (uint32_t macroIdx : m_candidateChunks) {
            const uint32_t cx = macroIdx % gridX;
            const uint32_t cz = (macroIdx / gridX) % gridZ;
            const uint32_t cy = macroIdx / (gridX * gridZ);

            if (config.region && !config.region->contains(cx, cy, cz)) continue;

            const float dx = cx * 32.0f + 16.0f - camVoxX;
            const float dy = cy * 32.0f + 16.0f - camVoxY;
            const float dz = cz * 32.0f + 16.0f - camVoxZ;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            uint32_t desiredLod = svo::SVO_MAX_LODS;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (dist >= config.lodMinDist[lod] && dist <= config.lodMaxDist[lod]) {
                    desiredLod = lod;
                    break;
                }
            }
            if (desiredLod >= svo::SVO_MAX_LODS) continue;

            desiredLod = std::min(desiredLod, svo::SVO_LEGACY_LODS - 1u);

            if (!m_seamColumns.empty() && m_seamColumns[(size_t)cz * gridX + cx]) {
                desiredLod = 0;
            }

            svo::McChunkRequest request{};
            request.cx  = static_cast<uint16_t>(cx);
            request.cy  = static_cast<uint16_t>(cy);
            request.cz  = static_cast<uint16_t>(cz);
            request.lod = static_cast<uint16_t>(desiredLod);
            m_requestScratch.push_back(request);

            memory::ChunkBudgetRequest budgetRequest{};
            budgetRequest.chunkIndex = macroIdx;
            budgetRequest.desiredLod = desiredLod;
            budgetRequest.distance   = dist;
            m_budgetScratch.push_back(budgetRequest);

            ++perLod[desiredLod];
        }

        uint32_t cursor = 0;
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_lodRequestOffset[lod] = cursor;
            m_lodRequestCount[lod]  = perLod[lod];
            cursor += perLod[lod];
        }

        m_chunkRequests.resize(m_requestScratch.size());
        m_budgetRequests.resize(m_budgetScratch.size());

        uint32_t writeCursor[svo::SVO_LEGACY_LODS];
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) writeCursor[lod] = m_lodRequestOffset[lod];

        for (size_t i = 0; i < m_requestScratch.size(); ++i) {
            const uint32_t lod = m_budgetScratch[i].desiredLod;
            const uint32_t slot = writeCursor[lod]++;
            m_chunkRequests[slot]  = m_requestScratch[i];
            m_budgetRequests[slot] = m_budgetScratch[i];
        }
    }

    bool VoxelRenderManager::applyBudgetGrants() {
        bool changed = false;
        uint32_t perLod[svo::SVO_LEGACY_LODS] = {0};

        for (size_t i = 0; i < m_budgetGrants.size(); ++i) {
            const memory::ChunkBudgetGrant& grant = m_budgetGrants[i];
            if (grant.grantedLod == memory::VramBudgetManager::kCulledLod) {
                changed = true;
                continue;
            }
            if (grant.grantedLod != m_budgetRequests[i].desiredLod) changed = true;
            ++perLod[grant.grantedLod];
        }

        if (!changed) return false;

        uint32_t cursor = 0;
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_lodRequestOffset[lod] = cursor;
            m_lodRequestCount[lod]  = perLod[lod];
            cursor += perLod[lod];
        }

        m_requestScratch.assign(cursor, svo::McChunkRequest{});

        uint32_t writeCursor[svo::SVO_LEGACY_LODS];
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) writeCursor[lod] = m_lodRequestOffset[lod];

        for (size_t i = 0; i < m_budgetGrants.size(); ++i) {
            const uint32_t lod = m_budgetGrants[i].grantedLod;
            if (lod == memory::VramBudgetManager::kCulledLod) continue;

            svo::McChunkRequest request = m_chunkRequests[i];
            request.lod = static_cast<uint16_t>(lod);
            m_requestScratch[writeCursor[lod]++] = request;
        }

        m_chunkRequests.swap(m_requestScratch);
        return true;
    }

    bool VoxelRenderManager::ensureRequestCapacity(uint32_t requestCount) {
        if (requestCount <= m_requestCapacity) return true;

        const uint32_t newCapacity = std::max(requestCount, m_requestCapacity ? m_requestCapacity * 2 : 4096u);

        if (m_dChunkRequests)    cuMemFree(m_dChunkRequests);
        if (m_dChunkActiveCells) cuMemFree(m_dChunkActiveCells);
        if (m_dChunkVertices)    cuMemFree(m_dChunkVertices);
        m_dChunkRequests = m_dChunkActiveCells = m_dChunkVertices = 0;
        m_requestCapacity = 0;

        if (cuMemAlloc(&m_dChunkRequests, (size_t)newCapacity * sizeof(svo::McChunkRequest)) != CUDA_SUCCESS ||
            cuMemAlloc(&m_dChunkActiveCells, (size_t)newCapacity * sizeof(uint32_t)) != CUDA_SUCCESS ||
            cuMemAlloc(&m_dChunkVertices, (size_t)newCapacity * sizeof(uint32_t)) != CUDA_SUCCESS) {
            LOG_ERROR("[VoxelRenderManager] Out of VRAM growing the chunk request buffers to {} entries; "
                      "smooth mesh disabled this frame", newCapacity);
            return false;
        }

        m_requestCapacity = newCapacity;
        m_hostChunkVertices.resize(newCapacity);
        return true;
    }

    void VoxelRenderManager::extractSmoothMesh(float camVoxX, float camVoxY, float camVoxZ,
                                               const VoxelRenderExtractionConfig& config, CUstream stream) {
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_smoothMeshes[lod] = {};
            m_smoothPoolOffset[lod] = 0;
        }

        if (!m_meshBuilder || !config.buildSmoothMesh || !isSmoothMeshEnabled() || m_maxSmoothVertices == 0) return;

        buildChunkRequests(camVoxX, camVoxY, camVoxZ, config);
        uint32_t requestCount = static_cast<uint32_t>(m_chunkRequests.size());
        if (requestCount == 0) return;
        if (!ensureRequestCapacity(requestCount)) return;

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkRequests, m_chunkRequests.data(),
                                     (size_t)requestCount * sizeof(svo::McChunkRequest), stream));
        CUDA_CHECK(cuMemsetD32Async(m_dChunkVertices, 0, requestCount, stream));
        CUDA_CHECK(cuMemsetD32Async(m_dChunkActiveCells, 0, requestCount, stream));

        const uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            if (m_lodRequestCount[lod] == 0) continue;
            const uint32_t lodDim = svo::getLegacyLodDim(lod);
            const uint32_t blockDim = (lodDim < 16) ? lodDim : 16;

            m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                m_lodRequestCount[lod], 1, 1,  blockDim, blockDim, 1,  stream,
                m_dChunkRequests, m_lodRequestOffset[lod], m_lodRequestCount[lod],
                m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                gridX, gridY, gridZ, static_cast<int>(lodDim),
                m_dChunkActiveCells, m_dChunkVertices,

                (CUdeviceptr)0, 0u
            );
        }

        cuMemcpyDtoHAsync(m_hostChunkVertices.data(), m_dChunkVertices,
                          (size_t)requestCount * sizeof(uint32_t), stream);
        cuStreamSynchronize(stream);

        for (uint32_t i = 0; i < requestCount; ++i) {
            m_budgetRequests[i].estimatedVertices = m_hostChunkVertices[i];
        }

        const memory::BudgetReport& report = m_budget.evaluateAndRedistribute(m_budgetRequests, m_budgetGrants);

        if (report.overBudget && !m_wasOverBudget) {
            LOG_WARN("[VoxelRenderManager] Smooth geometry over budget: {} vertices requested, {} granted "
                     "({} chunks coarsened, {} culled). Per-LOD grant: {} / {} / {}",
                     report.requestedVertices, report.grantedVertices,
                     report.downgradedChunks, report.culledChunks,
                     report.grantedPerLod[0], report.grantedPerLod[1], report.grantedPerLod[2]);
        } else if (!report.overBudget && m_wasOverBudget) {
            LOG_INFO("[VoxelRenderManager] Smooth geometry back inside budget ({} of {} vertices)",
                     report.grantedVertices, m_maxSmoothVertices);
        }
        m_wasOverBudget = report.overBudget;

        if (applyBudgetGrants()) {
            requestCount = static_cast<uint32_t>(m_chunkRequests.size());
            if (requestCount == 0) return;
            CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkRequests, m_chunkRequests.data(),
                                         (size_t)requestCount * sizeof(svo::McChunkRequest), stream));
        }

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            CUdeviceptr mcCountPtr = m_dMcIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount);
            CUDA_CHECK(cuMemsetD32Async(mcCountPtr, 0, 1, stream));

            if (m_lodRequestCount[lod] == 0) continue;
            const uint32_t lodDim = svo::getLegacyLodDim(lod);
            const uint32_t blockDim = (lodDim < 16) ? lodDim : 16;

            m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                m_lodRequestCount[lod], 1, 1,  blockDim, blockDim, 1,  stream,
                m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                gridX, gridY, gridZ, static_cast<int>(lodDim),
                m_dChunkRequests, m_lodRequestOffset[lod], m_lodRequestCount[lod],
                m_dMcIndirectArgs[lod], m_dMcCells[lod], m_maxMcCells,
                (CUdeviceptr)0, 0u
            );

            m_cuda->launchKernel("shaders/render.ptx|clamp_count_kernel", 1, 1, 1,  1, 1, 1,  stream,
                mcCountPtr, m_maxMcCells);
        }

        uint32_t cellCounts[svo::SVO_LEGACY_LODS] = {0};
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            cuMemcpyDtoHAsync(&cellCounts[lod],
                              m_dMcIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount),
                              sizeof(uint32_t), stream);
        }
        cuStreamSynchronize(stream);

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            cellCounts[lod] = std::min(cellCounts[lod], m_maxMcCells);
            m_meshBuilder->estimateGeometryAsync(m_dMcCells[lod], cellCounts[lod],
                                                 m_dExactCounts + lod * 2 * sizeof(uint32_t),
                                                 m_svo, lod, stream);
        }

        uint32_t exactCounts[svo::SVO_LEGACY_LODS * 2] = {0};
        cuMemcpyDtoHAsync(exactCounts, m_dExactCounts, sizeof(exactCounts), stream);
        cuStreamSynchronize(stream);

        uint32_t poolCursor = 0;
        bool truncated = false;
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            if (cellCounts[lod] == 0) continue;

            uint32_t required = exactCounts[lod * 2 + 1];
            if (required == 0) continue;

            const uint32_t available = (poolCursor < m_maxSmoothVertices) ? (m_maxSmoothVertices - poolCursor) : 0u;
            if (required > available) {
                if (!m_wasTruncating) {
                    LOG_WARN("[VoxelRenderManager] LOD{} needs {} vertices, {} left in the pool — truncating. "
                             "The governor's downgrade model is under-predicting this scene.",
                             lod, required, available);
                }
                truncated = true;
                required = available;
            }
            if (required == 0) continue;

            m_smoothPoolOffset[lod] = poolCursor;
            m_smoothMeshes[lod] = m_meshBuilder->generateMesh(
                m_dMcCells[lod], cellCounts[lod],
                m_dSmoothVertexPool + (size_t)poolCursor * kSmoothVertexStride,
                m_dSmoothIndexPool  + (size_t)poolCursor * sizeof(uint32_t),
                required,
                m_svo, lod, stream
            );

            poolCursor += m_smoothMeshes[lod].vertexCount;
        }

        m_wasTruncating = truncated;
    }

    DirectX::XMMATRIX VoxelRenderManager::getWorldMatrix(uint32_t lod) const {
        if (!m_svo) return DirectX::XMMatrixIdentity();

        auto config = m_svo->getWorldConfig();
        float lodScale = static_cast<float>(1 << lod);
        float uniformVoxelSize = config.getVoxelSizeX();

        DirectX::XMMATRIX scaleMat = DirectX::XMMatrixScaling(
            uniformVoxelSize * lodScale,
            uniformVoxelSize * lodScale,
            uniformVoxelSize * lodScale
        );

        DirectX::XMMATRIX transMat = DirectX::XMMatrixTranslation(
            config.worldMin.x,
            config.worldMin.y,
            config.worldMin.z
        );

        return scaleMat * transMat;
    }

    void VoxelRenderManager::submitPageVisibility(const uint32_t* macroIds, uint32_t count) {
        if (m_onPageVisibility) m_onPageVisibility(macroIds, count);

        if (!m_cacheEnabled) return;

        m_geometry.submitVisible(macroIds, count);

        m_visibleScratch.clear();

        if (macroIds && m_svo) {
            const uint32_t gridX = m_svo->getGridX();
            const uint32_t gridY = m_svo->getGridY();
            const uint32_t gridZ = m_svo->getGridZ();

            m_visibleScratch.reserve(count);

            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t packed = macroIds[i];
                if (!core::pageIdIsValid(packed)) continue;

                const uint32_t lod   = core::pageIdLod(packed);
                const uint32_t index = core::pageIdChunk(packed);

                if (lod == 0) {
                    m_visibleScratch.push_back(index);
                    continue;
                }
                if (lod >= svo::SVO_MAX_LODS) continue;

                const svo::GroupAnchor anchor =
                    svo::coarseGroupAnchor(index, lod, gridX, gridY, gridZ);
                if (!anchor.valid) continue;

                m_visibleScratch.push_back(static_cast<uint32_t>(anchor.cy) * gridX * gridZ
                                         + static_cast<uint32_t>(anchor.cz) * gridX
                                         + static_cast<uint32_t>(anchor.cx));
            }
        }

        m_resolution.setVisibleChunks(m_visibleScratch.data(),
                                     static_cast<uint32_t>(m_visibleScratch.size()));
    }

}
