#include "voxelRenderManager.h"
#include "core/debugVariable.h"
#include "core/logger.h"
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/debug/dumpIntermediateBuffers.h"

namespace compute::render {

    // Which implementation of the Cubes representation draws: the persistent
    // cache, or the per-frame extraction it replaces.
    //
    // A console variable rather than a scene setting on purpose -- this selects
    // an IMPLEMENTATION, not a representation, and it exists to be toggled
    // against the old path on the same scene without a rebuild. ON by default
    // as of the draw path landing; turning it OFF is the one-keystroke way to
    // establish whether a geometry artefact belongs to the cache or was there
    // all along, and that comparison is the only verification this change has.
    //
    // It becomes dead the day the per-frame extraction is deleted, and deleting
    // that extraction should wait until the comparison has actually been made.
    static core::DebugVariable g_voxelCachedGeometry(
        "r_voxelCachedGeometry", true,
        "Draw Cubes from the persistent geometry cache instead of the per-frame extraction");

    // =======================================================================
    // RENDER MODE
    //
    // Which of the two surface representations the frame is built from. It
    // decides what gets EXTRACTED, not merely what gets drawn -- see
    // extractRenderData() for why the two pipelines cannot be allowed to run
    // side by side.
    //
    // Held as a member fed from the authored scene settings, rather than as the
    // debug console variable it used to be. The console variable was fine while
    // this was a diagnostic; it stopped being fine once the choice became
    // something a scene carries, because the settings and the variable were then
    // two sources of truth for one decision and nothing reconciled them.
    // =======================================================================
    void VoxelRenderManager::setRenderMode(core::VoxelRenderMode mode, CUstream stream) {
        if (mode == m_renderMode) return;

        LOG_INFO("[VoxelRenderManager] Voxel render mode: {} -> {}",
                 core::kVoxelRenderModeNames[static_cast<uint32_t>(m_renderMode)],
                 core::kVoxelRenderModeNames[static_cast<uint32_t>(mode)]);

        m_renderMode = mode;

        // The representation just switched away from is cleared NOW rather than
        // left to expire on its own.
        //
        // It would expire: extractRenderData() zeroes the shell counters every
        // frame whether or not it extracts into them, and extractSmoothMesh()
        // resets the mesh counts before its own early-out. But "would expire"
        // depends on extraction continuing to run, and on it running for both
        // frame slots before either is drawn again -- two conditions that hold
        // today and neither of which the mode switch itself guarantees. A user
        // toggling a combo box and seeing one frame of the old representation
        // would be reported as ghost geometry, and they would be right.
        clearInactiveRepresentation(stream);
    }

    void VoxelRenderManager::clearInactiveRepresentation(CUstream stream) {
        const bool smooth = isSmoothMeshEnabled();

        if (smooth) {
            // Leaving Cubes: zero the shell instance counts in EVERY frame slot,
            // not just the current one. Extraction only ever resets the slot it
            // is about to write, on the assumption that the other is mid-flight
            // and gets its turn next frame -- an assumption a mode switch is
            // exactly the event that breaks.
            for (uint32_t s = 0; s < kFrameSlots; ++s) {
                for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                    if (!m_dShellIndirectArgs[s][lod]) continue;
                    CUDA_CHECK(cuMemsetD32Async(
                        m_dShellIndirectArgs[s][lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount),
                        0, 1, stream));
                }
            }
        } else {
            // Leaving SmoothMesh. The CPU-side counts are what actually stop the
            // draw -- the smooth path issues a direct DrawIndexedInstanced from
            // them rather than an ExecuteIndirect, so a stale count here draws
            // stale geometry regardless of what the buffers hold.
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_smoothMeshes[lod]     = {};
                m_smoothPoolOffset[lod] = 0;
            }
        }
    }


    bool VoxelRenderManager::initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells, uint32_t maxTotalSmoothVertices) {
        m_cuda = cuda;
        m_svo  = svo;
        m_meshBuilder = meshBuilder;
        m_maxTiles = maxTiles;
        m_maxShellVoxels = maxShellVoxels;
        m_maxMcCells     = maxMcCells;

        // One pool for every LOD instead of a worst case each. The old figure was
        // maxMcCells * 15 PER LOD, which reserved 5 triangles for every cell of every
        // cascade at once — a bill the scene never actually presents, and the reason
        // raising maxMcCells for the near field was unaffordable. The governor keeps
        // the frame inside this number; see VramBudgetManager.
        m_maxSmoothVertices = maxTotalSmoothVertices ? maxTotalSmoothVertices : maxMcCells * 15;

        memory::GeometryBudget budget;
        budget.maxTotalVertices  = m_maxSmoothVertices;
        budget.maxTotalIndices   = m_maxSmoothVertices; // mc.cu emits one index per vertex
        budget.vertexStrideBytes = kSmoothVertexStride;
        budget.indexStrideBytes  = sizeof(uint32_t);
        m_budget.configure(budget, svo::SVO_MAX_LODS - 1);

        LOG_INFO("[VoxelRenderManager] Smooth geometry budget: {} vertices ({:.1f} MiB VB + IB), shared across {} LODs",
                 m_maxSmoothVertices, budget.totalBytes() / (1024.0 * 1024.0), svo::SVO_MAX_LODS);

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            "shaders/render.ptx|extract_shell_voxels_lod_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel", // [NEW] Warm up the new kernel
            "shaders/render.ptx|clamp_count_kernel",          // [FIX] Clamp for indirect counters
            "shaders/mc.ptx|mc_estimate_chunk_cost_kernel"    // [NEW] Budget pre-pass
        });

        // =========================================================
        // 1. Tile initialization (multi-buffered per frame slot:
        //    CUDA writes slot N while the GPU reads slot N-1 — no cross-frame WAR/RAW)
        // =========================================================
        renderer::bufferDesc tileArgDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndexedIndirectArgs), true, true);
        renderer::bufferDesc tileInstDesc = renderer::bufferDesc::structured(maxTiles, sizeof(renderer::TileInstance), true, true);

        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            const std::string slotSuffix = "_S" + std::to_string(s);
            m_dxTileArgs[s] = rtManager->getPersistentBuffer(tileArgDesc, ("TileIndirectArgs" + slotSuffix).c_str());
            m_dxTileInstances[s] = rtManager->getPersistentBuffer(tileInstDesc, ("TileInstances" + slotSuffix).c_str());

            m_tileSrvIdx[s] = device->getRegistry()->allocate();
            device->getRegistry()->createSrvBuffer(device->getNativeDevice(), m_dxTileInstances[s]->getNative(), maxTiles, sizeof(renderer::TileInstance), m_tileSrvIdx[s]);

            m_dTileIndirectArgs[s] = m_cuda->importDx12Buffer(m_dxTileArgs[s]->getSharedHandle(), sizeof(renderer::DrawIndexedIndirectArgs), &m_extMemTileArgs[s]);
            m_dTileInstances[s]    = m_cuda->importDx12Buffer(m_dxTileInstances[s]->getSharedHandle(), maxTiles * sizeof(renderer::TileInstance), &m_extMemTileInst[s]);

            renderer::DrawIndexedIndirectArgs tileArgsInit = { 5766, 0, 0, 0, 0 };
            CUDA_CHECK(cuMemcpyHtoD(m_dTileIndirectArgs[s], &tileArgsInit, sizeof(renderer::DrawIndexedIndirectArgs)));
        }

        // =========================================================
        // 1.5. Index buffer generation for the 32x32 patch (unchanged)
        // =========================================================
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
        m_dPatchIndexBuffer = m_cuda->importDx12Buffer(m_dxPatchIndexBuffer->getSharedHandle(), patchIndices.size() * sizeof(uint32_t), &m_extMemPatchIndex);
        CUDA_CHECK(cuMemcpyHtoD(m_dPatchIndexBuffer, patchIndices.data(), patchIndices.size() * sizeof(uint32_t)));

        m_patchIbView.BufferLocation = m_dxPatchIndexBuffer->getGpuAddress();
        m_patchIbView.SizeInBytes = static_cast<UINT>(patchIndices.size() * sizeof(uint32_t));
        m_patchIbView.Format = DXGI_FORMAT_R32_UINT;

        // =========================================================
        // 2. Shell voxel and MC cell initialization
        // =========================================================
        renderer::bufferDesc shellArgDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndirectArgs), true, true);

        for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
            // Classic voxels (multi-buffered per frame slot)
            renderer::bufferDesc shellInstDesc = renderer::bufferDesc::structured(maxShellVoxels, sizeof(renderer::ShellInstance), true, true);

            for (uint32_t s = 0; s < kFrameSlots; ++s) {
                const std::string lodSlot = "_LOD" + std::to_string(i) + "_S" + std::to_string(s);
                m_dxShellArgs[s][i] = rtManager->getPersistentBuffer(shellArgDesc, ("ShellIndirectArgs" + lodSlot).c_str());
                m_dxShellInstances[s][i] = rtManager->getPersistentBuffer(shellInstDesc, ("ShellInstances" + lodSlot).c_str());

                m_shellSrvIdx[s][i] = device->getRegistry()->allocate();
                device->getRegistry()->createSrvBuffer(device->getNativeDevice(), m_dxShellInstances[s][i]->getNative(), maxShellVoxels, sizeof(renderer::ShellInstance), m_shellSrvIdx[s][i]);

                m_dShellIndirectArgs[s][i] = m_cuda->importDx12Buffer(m_dxShellArgs[s][i]->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemShellArgs[s][i]);
                m_dShellInstances[s][i]    = m_cuda->importDx12Buffer(m_dxShellInstances[s][i]->getSharedHandle(), maxShellVoxels * sizeof(renderer::ShellInstance), &m_extMemShellInst[s][i]);

                renderer::DrawIndirectArgs shellArgsInit = { 36, 0, 0, 0 };
                CUDA_CHECK(cuMemcpyHtoD(m_dShellIndirectArgs[s][i], &shellArgsInit, sizeof(renderer::DrawIndirectArgs)));
            }

            // Marching Cubes cells — sized by the independent MC budget.
            renderer::bufferDesc mcCellDesc = renderer::bufferDesc::structured(maxMcCells, sizeof(renderer::ShellInstance), true, true);

            m_dxMcArgs[i] = rtManager->getPersistentBuffer(shellArgDesc, ("McIndirectArgs_LOD" + std::to_string(i)).c_str());
            m_dxMcCells[i] = rtManager->getPersistentBuffer(mcCellDesc, ("McCells_LOD" + std::to_string(i)).c_str());

            m_dMcIndirectArgs[i] = m_cuda->importDx12Buffer(m_dxMcArgs[i]->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemMcArgs[i]);
            m_dMcCells[i] = m_cuda->importDx12Buffer(m_dxMcCells[i]->getSharedHandle(), maxMcCells * sizeof(renderer::ShellInstance), &m_extMemMcCells[i]);
        }

        // =========================================================
        // 2.5. Shared smooth-mesh pool (DX12 + CUDA interop)
        //
        // Allocated once, sub-allocated per frame from the governor's grants. The
        // LODs are laid out near-to-far, so if the prediction runs slightly hot the
        // shortfall lands on the horizon rather than under the camera.
        // =========================================================
        {
            renderer::bufferDesc vbDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, kSmoothVertexStride, true, true);
            renderer::bufferDesc ibDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, sizeof(uint32_t), true, true);

            m_dxSmoothVertexPool = rtManager->getPersistentBuffer(vbDesc, "SmoothMeshVertexPool");
            m_dxSmoothIndexPool  = rtManager->getPersistentBuffer(ibDesc, "SmoothMeshIndexPool");

            m_dSmoothVertexPool = m_cuda->importDx12Buffer(m_dxSmoothVertexPool->getSharedHandle(),
                                                           (size_t)m_maxSmoothVertices * kSmoothVertexStride, &m_extMemSmoothVerts);
            m_dSmoothIndexPool  = m_cuda->importDx12Buffer(m_dxSmoothIndexPool->getSharedHandle(),
                                                           (size_t)m_maxSmoothVertices * sizeof(uint32_t), &m_extMemSmoothInds);
        }

        // Two uint32 (active cells, vertices) per LOD, so the exact-demand pre-pass
        // for every cascade can be read back behind a single synchronisation.
        CUDA_CHECK(cuMemAlloc(&m_dExactCounts, svo::SVO_MAX_LODS * 2 * sizeof(uint32_t)));

        // =========================================================
        // 3. Buffer allocation for the scan pipeline (for LOD 2 cubes)
        // =========================================================
        uint32_t maxPages = m_svo->getMaxPages();
        size_t maxColumnsWorstCase = (size_t)maxPages * 32 * 32;

        CUDA_CHECK(cuMemAlloc(&m_dActiveChunkIndices, maxPages * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dActiveChunkCount, sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dVoxelMarks, maxColumnsWorstCase * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dVoxelOffsets, maxColumnsWorstCase * sizeof(uint32_t)));

        // Compute the scan scratch size exactly (instead of hardcoding 1 MB):
        // a silent overflow here corrupts adjacent GPU memory.
        m_cubTempStorageBytes = std::max<size_t>(
            compute::algo::exclusiveScanTempBytes(static_cast<uint32_t>(std::min<size_t>(maxColumnsWorstCase, UINT32_MAX))),
            1024 * 1024);
        CUDA_CHECK(cuMemAlloc(&m_dCubTempStorage, m_cubTempStorageBytes));

        buildScanGraph(2);

        // --- The persistent cache, if it was asked for ------------------------
        //
        // Last, and non-fatal on failure: the whole point of the flag is that a
        // machine which cannot share a second pool with CUDA still runs the
        // editor on the per-frame path. A false return from here would take the
        // voxel renderer down with it for a feature that is off by default.
        if (g_voxelCachedGeometry.asBool()) {
            // Sized from the measured cost in design.md: ~7,700 vertices per
            // surface chunk at LOD0 and 1.31x that for all three LODs, so this
            // is a chunk-residency policy written as a vertex count. The shell
            // pool is a quarter as many ELEMENTS at an eighth the stride, which
            // is what R2 means by cubes being affordable for every loaded chunk.
            constexpr uint32_t kCachePoolVertices = 8u * 1024u * 1024u;  // 480 MiB
            constexpr uint32_t kCachePoolShells   = 4u * 1024u * 1024u;  //  32 MiB

            if (!m_meshCache.initialize(cuda, rtManager, kCachePoolVertices, kCachePoolShells)) {
                LOG_WARN("[VoxelRenderManager] r_voxelCachedGeometry is on but the cache pools could not "
                         "be shared with CUDA. Running on the per-frame path.");
            } else {
                svo::VoxelBakeConfig bakeConfig;   // defaults; see VoxelBakeConfig
                if (!m_bakePipeline.initialize(cuda, svo, &m_meshCache, bakeConfig)) {
                    LOG_WARN("[VoxelRenderManager] the bake pipeline refused to start; cache disabled.");
                    m_meshCache.destroy();
                } else {
                    // One indirect command per drawn chunk. The ceiling is the
                    // whole grid: buildDrawLists() emits at most one command per
                    // cached chunk per LOD, and a chunk is only in one LOD's
                    // list, so the grid size bounds all three lists together.
                    m_maxShellChunkCommands = std::max(1u, svo->getGridX() * svo->getGridY() * svo->getGridZ());

                    renderer::bufferDesc cmdDesc = renderer::bufferDesc::structured(
                        m_maxShellChunkCommands, sizeof(renderer::ShellChunkCommand), true, true);

                    bool ok = true;
                    for (uint32_t s = 0; s < kFrameSlots && ok; ++s) {
                        for (uint32_t i = 0; i < svo::SVO_MAX_LODS && ok; ++i) {
                            const std::string name = "ShellChunkCommands_LOD" + std::to_string(i) + "_S" + std::to_string(s);
                            m_dxShellCmds[s][i] = rtManager->getPersistentBuffer(cmdDesc, name.c_str());
                            ok = m_dxShellCmds[s][i] != nullptr;
                            if (!ok) break;

                            m_dShellCmds[s][i] = m_cuda->importDx12Buffer(
                                m_dxShellCmds[s][i]->getSharedHandle(),
                                (size_t)m_maxShellChunkCommands * sizeof(renderer::ShellChunkCommand),
                                &m_extMemShellCmds[s][i]);
                            ok = m_dShellCmds[s][i] != 0;
                        }
                    }

                    m_shellPoolSrvIdx = device->getRegistry()->allocate();
                    device->getRegistry()->createSrvBuffer(device->getNativeDevice(),
                        m_meshCache.dxShellPool()->getNative(),
                        m_meshCache.shellPoolInstances(), sizeof(renderer::ShellInstance), m_shellPoolSrvIdx);

                    if (!ok) {
                        LOG_WARN("[VoxelRenderManager] the indirect command buffers could not be shared; cache disabled.");
                        m_bakePipeline.destroy();
                        m_meshCache.destroy();
                    } else {
                        m_cacheEnabled = true;
                        LOG_INFO("[VoxelRenderManager] Persistent geometry cache ON "
                                 "(r_voxelCachedGeometry). The per-frame path still runs alongside it.");
                    }
                }
            }
        }

        return true;
    }

    void VoxelRenderManager::updateGeometryCache(uint64_t frameFenceValue, uint64_t completedFenceValue) {
        if (!m_cacheEnabled) return;

        // One priming pass, the first tick after the world has density in it.
        //
        // Priming is not invalidation and does not replace it: edits arrive
        // through RockModifierSystem's chunks-changed callback
        // (invalidateCachedChunks). This covers the density that was already
        // there when the cache came up -- terrain voxelised before the first
        // tick, or a scene loaded with rocks in it -- which no edit will ever
        // announce because no edit made it.
        // Re-scanned whenever the page table changes, not just once.
        //
        // The edit callback only announces chunks RockModifierSystem rewrote.
        // Terrain voxelisation and VoxelStreamer both materialise pages without
        // going through it, so a one-shot prime would cache the world as it was
        // at the first tick and never learn about anything that arrived after --
        // which, in a world that comes up empty, is all of it.
        //
        // The version is bumped by page allocation and release, so this scan
        // runs on the frames where the answer can have changed and is skipped
        // on every other one.
        const uint64_t tableVersion = m_svo->getTableVersion();
        if (m_dataReady && tableVersion != m_cachePrimedVersion) {
            m_cachePrimedVersion = tableVersion;
            // Only chunks that HAVE density. invalidateAll() would queue the
            // whole grid, and in a world that comes up empty -- which is the
            // editor's default -- that is every chunk in it, none of which can
            // produce geometry. The bake would then spend its first minutes
            // measuring air, and each of those jobs drags its halo in behind it.
            //
            // The host page table is authoritative here: it is what
            // flushTableToGPU pushes, so it cannot disagree with what the
            // kernels will read.
            const uint32_t* pageTable = m_svo->getHostPageTable();
            uint32_t queued = 0;

            if (pageTable) {
                const uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
                for (uint32_t cy = 0; cy < gridY; ++cy) {
                    for (uint32_t cz = 0; cz < gridZ; ++cz) {
                        for (uint32_t cx = 0; cx < gridX; ++cx) {
                            const size_t macroIdx = (size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx;
                            if (!svo::svoPageIsResident(pageTable[macroIdx])) continue;
                            m_bakePipeline.invalidateChunk((int32_t)cx, (int32_t)cy, (int32_t)cz);
                            ++queued;
                        }
                    }
                }
            }

            // Quiet unless something actually changed: this fires on every page
            // allocation, and a streaming session would otherwise log per frame.
            if (queued > 0) {
                LOG_INFO("[VoxelRenderManager] Geometry cache: {} chunks with density, "
                         "{} dirty after the halo.", queued, m_bakePipeline.stats().dirtyChunks);
            }
        }

        m_bakePipeline.update(frameFenceValue, completedFenceValue);
    }

    void VoxelRenderManager::invalidateCachedChunk(int32_t cx, int32_t cy, int32_t cz) {
        if (!m_cacheEnabled) return;
        m_bakePipeline.invalidateChunk(cx, cy, cz);
    }

    // Read LIVE, not captured at initialize(). The pools and the bake are
    // brought up once and stay up; the variable only chooses which
    // representation DRAWS. That is what makes the A/B a checkbox rather than a
    // restart -- and the comparison is the only verification this path has, so
    // it needs to be one keystroke, not one rebuild.
    //
    // The cost of leaving the cache running while it is not drawn is the bake's
    // own stream, which is idle once the world stops changing.
    bool VoxelRenderManager::isCachedGeometryPreferred() const {
        return m_cacheEnabled && g_voxelCachedGeometry.asBool();
    }

    bool VoxelRenderManager::hasCachedCubes() const {
        if (!isCachedGeometryPreferred()) return false;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (m_shellCmdCount[m_frameSlot][lod] > 0) return true;
        }
        return false;
    }

    core::GeometryCacheMetrics VoxelRenderManager::geometryCacheMetrics() const {
        core::GeometryCacheMetrics m;
        m.available = m_cacheEnabled;
        if (!m_cacheEnabled) return m;

        m.drawingFromCache = isCachedGeometryPreferred();

        const auto& vtx = m_meshCache.allocatorStats();
        m.poolVertices     = m_meshCache.poolVertices();
        m.liveVertices     = vtx.liveVertices;
        m.reservedVertices = vtx.reservedVertices;
        m.freeListVertices = vtx.freeListVertices;
        m.tailVertices     = vtx.tailVertices;
        m.liveBlocks       = vtx.liveBlocks;
        m.failedRequests   = vtx.failedRequests;
        m.vertexBytes      = (uint64_t)m_meshCache.poolVertices() * VoxelMeshCache::kVertexStride;

        const auto& shell = m_meshCache.shellAllocatorStats();
        m.poolShellInstances = m_meshCache.shellPoolInstances();
        m.liveShellInstances = shell.liveVertices;
        m.shellBytes         = (uint64_t)m_meshCache.shellPoolInstances() * VoxelMeshCache::kShellStride;

        m.cachedChunks   = static_cast<uint32_t>(m_meshCache.residentChunks());
        m.deferredBlocks = m_meshCache.deferredBlocks();

        const svo::VoxelBakeStats& bake = m_bakePipeline.stats();
        m.dirtyChunks      = bake.dirtyChunks;
        m.jobsInFlight     = bake.jobsInFlight;
        m.chunksBaked      = bake.chunksBaked;
        m.chunksSuperseded = bake.chunksSuperseded;
        m.allocFailures    = bake.allocFailures;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS && lod < 3; ++lod) {
            m.shellCommands[lod]  = m_shellCmdCount[m_frameSlot][lod];
            m.drawnInstances[lod] = m_meshCache.drawnInstances(lod);
        }
        return m;
    }

    // =======================================================================
    // THE CACHED CUBES DRAW LIST
    //
    // One ExecuteIndirect per LOD over a command per drawn chunk. Per LOD and
    // not one call for everything, because each LOD needs its own world matrix
    // -- getWorldMatrix(lod) folds 2^lod into the scale, and the instance
    // coordinates are in that LOD's grid space. Folding the scale into the
    // instances at bake time would collapse this to a single call; design.md
    // §1.5 defers that because it changes the output convention of every
    // consumer.
    //
    // The commands are packed on the CPU and uploaded, rather than compacted by
    // a kernel from a device-side record table. The record table lives on the
    // HOST -- VoxelMeshCache is host bookkeeping over a shared pool -- so a
    // kernel would need it mirrored to the device first, which is more traffic
    // than the commands themselves. That trade flips the day frustum culling
    // moves onto the GPU, which is what design.md §1.5 has in mind.
    // =======================================================================
    void VoxelRenderManager::buildCachedShellCommands(CUstream stream) {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) m_shellCmdCount[m_frameSlot][lod] = 0;
        if (!m_cacheEnabled) return;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            const std::vector<ShellDrawItem>& items = m_meshCache.shellDrawList(lod);
            if (items.empty()) continue;

            m_shellCmdStaging.clear();
            m_shellCmdStaging.reserve(items.size());

            for (const ShellDrawItem& item : items) {
                if (item.instanceCount == 0) continue;
                if (m_shellCmdStaging.size() >= m_maxShellChunkCommands) {
                    // The grid bounds this, so overflowing means the record
                    // table holds more chunks than the world has -- a leak, not
                    // a scene that got big. Say so once rather than truncating
                    // silently into a partial world.
                    LOG_WARN("[VoxelRenderManager] LOD{} wants more shell commands than the grid has chunks "
                             "({}); truncating.", lod, m_maxShellChunkCommands);
                    break;
                }

                renderer::ShellChunkCommand cmd{};
                cmd.chunkId                = item.firstInstance;  // -> PushConstants::chunkId
                cmd.VertexCountPerInstance = 36;                  // one cube
                cmd.InstanceCount          = item.instanceCount;
                cmd.StartVertexLocation    = 0;
                cmd.StartInstanceLocation  = 0;
                m_shellCmdStaging.push_back(cmd);
            }

            if (m_shellCmdStaging.empty()) continue;

            CUDA_CHECK(cuMemcpyHtoDAsync(m_dShellCmds[m_frameSlot][lod], m_shellCmdStaging.data(),
                                         m_shellCmdStaging.size() * sizeof(renderer::ShellChunkCommand),
                                         stream));
            m_shellCmdCount[m_frameSlot][lod] = static_cast<uint32_t>(m_shellCmdStaging.size());
        }
    }

    void VoxelRenderManager::invalidateCachedChunks(const std::vector<svo::ChunkRef>& chunks) {
        if (!m_cacheEnabled || chunks.empty()) return;
        m_bakePipeline.invalidate(chunks);
    }

    void VoxelRenderManager::invalidateAllCached() {
        if (!m_cacheEnabled) return;
        m_bakePipeline.invalidateAll();
    }

    void VoxelRenderManager::destroy() {
        // Before anything else: the bake owns a stream with work on it that
        // reads the SVO's pages and writes the cache's pools, and drain() is
        // the only thing that makes both safe to tear down.
        if (m_cacheEnabled) {
            m_bakePipeline.destroy();
            m_meshCache.destroy();
            m_cacheEnabled = false;
        }
        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
                if (m_extMemShellCmds[s][i]) { cuDestroyExternalMemory(m_extMemShellCmds[s][i]); m_extMemShellCmds[s][i] = nullptr; }
                m_dShellCmds[s][i] = 0;
                m_dxShellCmds[s][i] = nullptr; // owned by renderTargetManager
                m_shellCmdCount[s][i] = 0;
            }
        }

        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            if (m_extMemTileArgs[s]) { cuDestroyExternalMemory(m_extMemTileArgs[s]); m_extMemTileArgs[s] = nullptr; }
            if (m_extMemTileInst[s]) { cuDestroyExternalMemory(m_extMemTileInst[s]); m_extMemTileInst[s] = nullptr; }
            m_dTileIndirectArgs[s] = 0; m_dTileInstances[s] = 0;

            if (m_scanGraphExec[s]) { cuGraphExecDestroy(m_scanGraphExec[s]); m_scanGraphExec[s] = nullptr; }
            if (m_scanGraph[s]) { cuGraphDestroy(m_scanGraph[s]); m_scanGraph[s] = nullptr; }
        }
        if (m_extMemPatchIndex) { cuDestroyExternalMemory(m_extMemPatchIndex); m_extMemPatchIndex = nullptr; }

        for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
            for (uint32_t s = 0; s < kFrameSlots; ++s) {
                if (m_extMemShellArgs[s][i]) { cuDestroyExternalMemory(m_extMemShellArgs[s][i]); m_extMemShellArgs[s][i] = nullptr; }
                if (m_extMemShellInst[s][i]) { cuDestroyExternalMemory(m_extMemShellInst[s][i]); m_extMemShellInst[s][i] = nullptr; }
                m_dShellIndirectArgs[s][i] = 0; m_dShellInstances[s][i] = 0;
            }

            // [FIX] Clean up the new MC buffers!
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

    // ===========================================================================
    // THE NUKE, RENDER SIDE
    //
    // Everything the command list can read is zeroed, in both frame slots. See
    // the header for why both, and for what one left behind looks like.
    // ===========================================================================
    void VoxelRenderManager::clearAll(CUstream stream) {
        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            // Tiles. InstanceCount only -- IndexCountPerInstance is the patch's
            // 5766 indices and is a property of the mesh topology, not of the
            // scene; zeroing the whole struct would leave a draw that is
            // correctly empty this frame and silently draws nothing forever
            // after, because nothing ever writes that field again.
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
                // Shell cubes. Same reasoning: VertexCountPerInstance is the
                // cube's 36 vertices and stays.
                if (m_dShellIndirectArgs[s][lod]) {
                    CUDA_CHECK(cuMemsetD32Async(
                        m_dShellIndirectArgs[s][lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount),
                        0, 1, stream));
                }
                if (m_dShellInstances[s][lod] && m_maxShellVoxels) {
                    CUDA_CHECK(cuMemsetD8Async(m_dShellInstances[s][lod], 0,
                                               (size_t)m_maxShellVoxels * sizeof(renderer::ShellInstance), stream));
                }
            }
        }

        // MC cells are single-buffered -- they are scratch between two CUDA
        // passes and DX12 never reads them -- so one pass over the LODs is enough.
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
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

        // The shared smooth pool. The counts below are what actually stop it
        // being drawn, but the memory is zeroed too: the pool is NOT
        // double-buffered, so a DrawIndexedInstanced already recorded against
        // last frame's counts reads this memory, and zeroed vertices collapse to
        // a degenerate triangle rather than to whatever the last scene left.
        if (m_dSmoothVertexPool && m_maxSmoothVertices) {
            CUDA_CHECK(cuMemsetD8Async(m_dSmoothVertexPool, 0,
                                       (size_t)m_maxSmoothVertices * kSmoothVertexStride, stream));
        }
        if (m_dSmoothIndexPool && m_maxSmoothVertices) {
            CUDA_CHECK(cuMemsetD8Async(m_dSmoothIndexPool, 0,
                                       (size_t)m_maxSmoothVertices * sizeof(uint32_t), stream));
        }

        // The CPU-side counts the draw pass reads through hasSmoothMesh() and
        // getSmoothMeshIndexCount(). These are the authoritative "draw nothing":
        // the smooth path issues a direct DrawIndexedInstanced from them rather
        // than an ExecuteIndirect, so a stale count here draws stale geometry no
        // matter what is in the buffers.
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_smoothMeshes[lod]     = {};
            m_smoothPoolOffset[lod] = 0;
            m_lodRequestOffset[lod] = 0;
            m_lodRequestCount[lod]  = 0;
        }

        // Derived from a page table that is being emptied in the same wipe.
        // UINT64_MAX rather than a real version so the next refresh cannot match
        // whatever the table happens to bump to.
        m_candidateChunks.clear();
        m_seamColumns.clear();
        m_candidateTableVersion = UINT64_MAX;
        m_chunkRequests.clear();
        m_budgetRequests.clear();
        m_budgetGrants.clear();

        // Nothing has been extracted since the wipe, so the pass that draws
        // voxels stays disabled until the next extractRenderData() says
        // otherwise. Without this the very next frame draws from buffers whose
        // contents are correct (empty) but whose enable flag is a leftover.
        m_dataReady     = false;
        m_wasOverBudget = false;
        m_wasTruncating = false;

        LOG_INFO("[VoxelRenderManager] Render state cleared: indirect args and instance data zeroed "
                 "in {} frame slots, smooth pool ({} vertices) zeroed, candidate cache dropped.",
                 kFrameSlots, m_maxSmoothVertices);
    }

    void VoxelRenderManager::extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config) {
        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
        if (gridX == 0 || gridY == 0 || gridZ == 0) return;

        // Advance the frame slot: write into buffers the GPU is guaranteed not to read
        // (frame N-2 read them; frame N-1 reads the neighboring slot).
        m_frameSlot = (m_frameSlot + 1) % kFrameSlots;

        auto worldConfig = m_svo->getWorldConfig();
        DirectX::XMFLOAT3 camPos = camera.getPosition();
        float camVoxX = (camPos.x - worldConfig.worldMin.x) / worldConfig.getVoxelSizeX();
        float camVoxY = (camPos.y - worldConfig.worldMin.y) / worldConfig.getVoxelSizeY();
        float camVoxZ = (camPos.z - worldConfig.worldMin.z) / worldConfig.getVoxelSizeZ();

        // The cached representation's draw lists, from the SAME camera and the
        // SAME bands the per-frame extraction below uses. Both are resolved
        // here so the two representations answer for the same frame -- reading
        // the camera twice is how a comparison ends up measuring latency.
        if (m_cacheEnabled) {
            m_meshCache.buildDrawLists(camVoxX, camVoxY, camVoxZ, config.lodMinDist, config.lodMaxDist);
            buildCachedShellCommands(stream);
        }

        // =========================================================
        // 1. THE 2.5D TILE PATH IS OFF.
        //
        // The count is zeroed and the extraction is not issued, so the draw call
        // that consumes these args runs with InstanceCount 0 and the whole
        // dedicated terrain renderer costs one memset per frame.
        //
        // ---- WHY IT IS GONE --------------------------------------------------
        //
        // It was a SECOND renderer for a second representation of the ground:
        // its own kernel, its own instance buffer, its own shader reading the
        // canvas at canvas resolution, drawn beside a marching-cubes surface
        // that read the same heightfield through a different parameterisation at
        // a different resolution. The two met along every promoted column, and
        // "the two surfaces have to agree to within nothing at all" is not a
        // property two independent rasterisations of the same field have. The
        // seam machinery below -- m_seamColumns, the LOD0 pin along every
        // boundary -- existed entirely to make the disagreement small enough to
        // live with, and it cost full-resolution meshing around every cave mouth
        // regardless of distance.
        //
        // The terrain is now a leaf in the CSG expression (CSG_OP_PUSH_CANVAS),
        // so it is voxelised and meshed by the same pipeline as everything else.
        // One representation, one renderer, and no seam to close: a chunk of
        // ground and a chunk of sphere are the same kind of thing.
        //
        // The buffers, the SRV and the kernel are all kept rather than deleted.
        // Turning this back on is uncommenting a launch, which is what a change
        // this size should cost while the unified path is being shaken out.
        // =========================================================
        CUdeviceptr tileCountPtr = m_dTileIndirectArgs[m_frameSlot] + offsetof(renderer::DrawIndexedIndirectArgs, InstanceCount);
        CUDA_CHECK(cuMemsetD32Async(tileCountPtr, 0, 1, stream));

        // =========================================================
        // 2. Walk all LODs
        //
        // The two surface representations are mutually exclusive, and that is now
        // enforced here rather than left to the draw call to sort out per cascade.
        //
        // It used to be safe to build both: a chunk's LOD was a pure function of
        // its distance, evaluated identically by the shell extraction and the MC
        // extraction, so cascade n's smooth mesh covered exactly cascade n's shell
        // region and the draw pass could pick one or the other per cascade. The
        // VRAM governor broke that symmetry -- it assigns LODs per chunk, so a
        // chunk coarsened out of band 0 now contributes to band 1's mesh while
        // band 0's shell extraction still emits its cubes. Drawing both put cubes
        // and smooth surface in the same space, z-fighting along every face.
        //
        // Ownership is therefore all-or-nothing: when the mesh is on, no shell
        // instance is extracted for any cascade, so InstanceCount is zero for all
        // of them and there is nothing left to draw on top.
        // =========================================================
        const bool smoothEnabled = isSmoothMeshEnabled();
        const bool wantClassicVoxels = config.buildClassicVoxels && !smoothEnabled;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            uint32_t lodDim = svo::SVO_LOD_DIM[lod];
            float maxDist = config.lodMaxDist[lod];
            float minDist = config.lodMinDist[lod];

            // --- SHARED BOUNDING BOX MATH ---
            // Compute the traversal bounds (used by both the cubes and the MC cells)
            int chunkRadius = static_cast<int>(std::ceil(maxDist / 32.0f));
            // [FIX] floor, not truncation toward zero: for camVox < 0 (camera beyond worldMin)
            // the (int) cast shifted the traversal window by +1 chunk — geometry vanished on that side.
            int centerCX = static_cast<int>(std::floor(camVoxX / 32.0f));
            int centerCY = static_cast<int>(std::floor(camVoxY / 32.0f));
            int centerCZ = static_cast<int>(std::floor(camVoxZ / 32.0f));

            int startX_i = std::max(0, centerCX - chunkRadius);
            int startY_i = std::max(0, centerCY - chunkRadius);
            int startZ_i = std::max(0, centerCZ - chunkRadius);

            int endX_i = std::min(static_cast<int>(gridX) - 1, centerCX + chunkRadius);
            int endY_i = std::min(static_cast<int>(gridY) - 1, centerCY + chunkRadius);
            int endZ_i = std::min(static_cast<int>(gridZ) - 1, centerCZ + chunkRadius);

            if (startX_i > endX_i || startY_i > endY_i || startZ_i > endZ_i) continue;

            uint32_t launchGridX = static_cast<uint32_t>(endX_i - startX_i + 1);
            uint32_t launchGridY = static_cast<uint32_t>(endY_i - startY_i + 1);
            uint32_t launchGridZ = static_cast<uint32_t>(endZ_i - startZ_i + 1);
            
            uint32_t startX = static_cast<uint32_t>(startX_i);
            uint32_t startY = static_cast<uint32_t>(startY_i);
            uint32_t startZ = static_cast<uint32_t>(startZ_i);

            uint32_t blockX = (lodDim < 16) ? lodDim : 16;
            uint32_t blockY = (lodDim < 16) ? lodDim : 16;

            // --- PIPELINE 1: CLASSIC VOXELS (CUBES) ---
            // The counter is reset whether or not anything is extracted into it.
            // Skipping the reset along with the extraction would leave the count
            // from the last frame that did extract, and the indirect draw would
            // happily render that stale instance set over the smooth mesh.
            CUdeviceptr shellCountPtr = m_dShellIndirectArgs[m_frameSlot][lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount);
            CUDA_CHECK(cuMemsetD32Async(shellCountPtr, 0, 1, stream));

            if (wantClassicVoxels) {
                if (lod == 2) {
                    extractRenderDataGraph(lod, camVoxX, camVoxY, camVoxZ, minDist, maxDist, stream);
                } else {
                    m_cuda->launchKernel("shaders/render.ptx|extract_shell_voxels_lod_kernel",
                        launchGridX, launchGridY, launchGridZ,  blockX, blockY, 1,  stream,
                        m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                        gridX, gridY, gridZ, lodDim,
                        camVoxX, camVoxY, camVoxZ, minDist, maxDist,
                        startX, startY, startZ,
                        m_dShellIndirectArgs[m_frameSlot][lod], m_dShellInstances[m_frameSlot][lod], m_maxShellVoxels
                    );
                }
                // [FIX] InstanceCount may have outgrown the buffer capacity (unbounded
                // atomicAdd) — DrawInstanced would render unwritten slots.
                m_cuda->launchKernel("shaders/render.ptx|clamp_count_kernel", 1, 1, 1,  1, 1, 1,  stream,
                    shellCountPtr, m_maxShellVoxels);
            }

        }

        // =========================================================
        // 3. Smooth mesh (Marching Cubes), governed by the VRAM budget
        //
        // Deliberately outside the LOD loop: which LOD a chunk ends up at is a
        // global decision now, not a per-cascade one, so the estimate for every
        // cascade has to be on the table before any of them is dispatched.
        // =========================================================
        extractSmoothMesh(camVoxX, camVoxY, camVoxZ, config, stream);

        m_dataReady = true;
    }

    // ===========================================================================
    // ADAPTIVE SMOOTH-MESH PATH
    // ===========================================================================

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

        // Density a uniform page reads back as, per getVoxelDensityLOD():
        // EMPTY and FALLBACK both sample as air, SOLID as 255, and a resident page
        // as anything at all.
        auto uniformClass = [](uint32_t state) -> int {
            if (state == svo::SVO_PAGE_EMPTY || state == svo::SVO_PAGE_FALLBACK) return 0;
            if (state == svo::SVO_PAGE_SOLID) return 1;
            return -1; // resident page — must always be visited
        };
        auto stateAt = [&](int cx, int cy, int cz) -> uint32_t {
            if (cx < 0 || cy < 0 || cz < 0 || cx >= gridX || cy >= gridY || cz >= gridZ) {
                return svo::SVO_PAGE_EMPTY; // outside the grid samples as air
            }
            return table[(size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx];
        };

        // A uniform chunk only ever contributes cells on its +X/+Y/+Z boundary (see
        // extract_mc_cells_lod_kernel), and those cells straddle the isosurface only
        // if a forward neighbour reads back differently. Everything else is provably
        // silent and is dropped here rather than costing a thread block every frame.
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

        // ===================================================================
        // THE 2.5D <-> 3D SEAM, AS A PER-COLUMN FLAG
        //
        // A column is drawn one way or the other, never both: the tile kernel
        // suppresses its fallback tile the moment the column holds a resident
        // page (see mark_and_compact_2d_tiles_kernel). So the boundary between a
        // promoted column and its un-promoted neighbour is a boundary between
        // two different renderers, and the two have to agree on the surface
        // along it.
        //
        // They cannot agree if the 3D side is meshing at LOD1 or LOD2. The
        // fallback tile is drawn from the canvas at full canvas resolution; a
        // half- or quarter-resolution marching-cubes surface next to it meets it
        // at a different height everywhere except the shared corners, and the
        // gap between them is a crack you can see the sky through. It is worst
        // exactly where it is most noticeable -- a cave mouth is a promoted
        // column surrounded by fallback, and it is a feature the camera goes and
        // looks at.
        //
        // So the promoted columns ON the boundary are pinned to LOD0. Only those:
        // pinning the whole promoted region would put every cave interior at full
        // resolution regardless of distance, which is the VRAM budget the LOD
        // cascade exists to protect.
        // ===================================================================
        const size_t columns = (size_t)gridX * gridZ;
        m_seamColumns.assign(columns, 0u);

        // Pass 1: which columns are promoted at all. SOLID does not count --
        // it is the normal state of everything under a heightfield, and
        // treating it as promotion would flag the entire world.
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

        // Pass 2: a promoted column with an un-promoted 4-neighbour is on the
        // seam. Four-connected rather than eight: a diagonal neighbour shares
        // only a corner, and a corner is where the two surfaces already agree.
        for (int cz = 0; cz < gridZ; ++cz) {
            for (int cx = 0; cx < gridX; ++cx) {
                const size_t here = (size_t)cz * gridX + cx;
                if (!promoted[here]) continue;

                auto promotedAt = [&](int nx, int nz) -> bool {
                    // Outside the grid counts as UN-promoted, so the world's rim
                    // pins too. There is no tile out there to crack against, but
                    // there is nothing to be gained by a low-resolution edge on
                    // the one silhouette that is always against the sky.
                    if (nx < 0 || nz < 0 || nx >= gridX || nz >= gridZ) return false;
                    return promoted[(size_t)nz * gridX + nx] != 0u;
                };

                if (!promotedAt(cx - 1, cz) || !promotedAt(cx + 1, cz) ||
                    !promotedAt(cx, cz - 1) || !promotedAt(cx, cz + 1)) {
                    m_seamColumns[here] = 1u;
                }
            }
        }

        // Trace, not info: streaming voxelisation bumps the table version on every
        // page it allocates, so this can legitimately fire on consecutive frames.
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

        uint32_t perLod[svo::SVO_MAX_LODS] = {0};

        // An explicitly empty region is a caller asking for nothing, and is
        // honoured as such rather than quietly widened to the whole world -- see
        // ChunkRegion. The whole-world case is `region` being unset.
        if (config.region && config.region->empty()) {
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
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

            // Before the distance test, not after: a chunk outside the requested
            // region costs nothing further, and the LOD it would have been
            // assigned is of no interest to anyone.
            if (config.region && !config.region->contains(cx, cy, cz)) continue;

            const float dx = cx * 32.0f + 16.0f - camVoxX;
            const float dy = cy * 32.0f + 16.0f - camVoxY;
            const float dz = cz * 32.0f + 16.0f - camVoxZ;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            // First band that accepts the chunk wins. The bands touch at their
            // edges (lodMaxDist[n] == lodMinDist[n+1]), and the old window-driven
            // kernel meshed a chunk sitting exactly on a seam twice, once per
            // cascade; assigning a single LOD here makes that impossible.
            uint32_t desiredLod = svo::SVO_MAX_LODS;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (dist >= config.lodMinDist[lod] && dist <= config.lodMaxDist[lod]) {
                    desiredLod = lod;
                    break;
                }
            }
            if (desiredLod >= svo::SVO_MAX_LODS) continue;

            // Pinned to LOD0 on the 2.5D/3D seam, whatever the distance band
            // said. A chunk whose column borders an un-promoted one is meeting a
            // fallback tile drawn at canvas resolution, and a half-resolution
            // marching-cubes surface does not meet it -- it leaves a crack along
            // every cave mouth. See refreshCandidateChunks() for why this is a
            // per-column property and why only the boundary is pinned.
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

        // Counting sort into LOD-contiguous ranges: the extraction kernel takes one
        // [offset, count) window per cascade, so the list has to be grouped, and
        // three buckets do not justify a comparison sort.
        uint32_t cursor = 0;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_lodRequestOffset[lod] = cursor;
            m_lodRequestCount[lod]  = perLod[lod];
            cursor += perLod[lod];
        }

        m_chunkRequests.resize(m_requestScratch.size());
        m_budgetRequests.resize(m_budgetScratch.size());

        uint32_t writeCursor[svo::SVO_MAX_LODS];
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) writeCursor[lod] = m_lodRequestOffset[lod];

        for (size_t i = 0; i < m_requestScratch.size(); ++i) {
            const uint32_t lod = m_budgetScratch[i].desiredLod;
            const uint32_t slot = writeCursor[lod]++;
            m_chunkRequests[slot]  = m_requestScratch[i];
            m_budgetRequests[slot] = m_budgetScratch[i];
        }
    }

    bool VoxelRenderManager::applyBudgetGrants() {
        bool changed = false;
        uint32_t perLod[svo::SVO_MAX_LODS] = {0};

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
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_lodRequestOffset[lod] = cursor;
            m_lodRequestCount[lod]  = perLod[lod];
            cursor += perLod[lod];
        }

        m_requestScratch.assign(cursor, svo::McChunkRequest{});

        uint32_t writeCursor[svo::SVO_MAX_LODS];
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) writeCursor[lod] = m_lodRequestOffset[lod];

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
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_smoothMeshes[lod] = {};
            m_smoothPoolOffset[lod] = 0;
        }
        // Mirror of the shell path's gate in extractRenderData: exactly one of the
        // two representations is built, so they can never end up drawn together.
        if (!m_meshBuilder || !config.buildSmoothMesh || !isSmoothMeshEnabled() || m_maxSmoothVertices == 0) return;

        // --- STEP A: what does the scene want, and what would it cost? -------
        buildChunkRequests(camVoxX, camVoxY, camVoxZ, config);
        uint32_t requestCount = static_cast<uint32_t>(m_chunkRequests.size());
        if (requestCount == 0) return;
        if (!ensureRequestCapacity(requestCount)) return;

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkRequests, m_chunkRequests.data(),
                                     (size_t)requestCount * sizeof(svo::McChunkRequest), stream));
        CUDA_CHECK(cuMemsetD32Async(m_dChunkVertices, 0, requestCount, stream));
        CUDA_CHECK(cuMemsetD32Async(m_dChunkActiveCells, 0, requestCount, stream));

        const uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (m_lodRequestCount[lod] == 0) continue;
            const uint32_t lodDim = svo::SVO_LOD_DIM[lod];
            const uint32_t blockDim = (lodDim < 16) ? lodDim : 16; // stays a multiple of the warp width

            m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                m_lodRequestCount[lod], 1, 1,  blockDim, blockDim, 1,  stream,
                m_dChunkRequests, m_lodRequestOffset[lod], m_lodRequestCount[lod],
                m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                gridX, gridY, gridZ, static_cast<int>(lodDim),
                m_dChunkActiveCells, m_dChunkVertices
            );
        }

        cuMemcpyDtoHAsync(m_hostChunkVertices.data(), m_dChunkVertices,
                          (size_t)requestCount * sizeof(uint32_t), stream);
        cuStreamSynchronize(stream);

        // --- STEP B: let the governor decide who pays for what ---------------
        for (uint32_t i = 0; i < requestCount; ++i) {
            m_budgetRequests[i].estimatedVertices = m_hostChunkVertices[i];
        }

        const memory::BudgetReport& report = m_budget.evaluateAndRedistribute(m_budgetRequests, m_budgetGrants);

        if (report.overBudget && !m_wasOverBudget) {
            // The per-cascade split is worth printing: a cascade granted 0 vertices
            // draws nothing at all, and that is the visible symptom of a deficit
            // deep enough to have coarsened an entire band into the next one.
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

        // --- STEP C: extract the cells at the LODs that were granted ---------
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            CUdeviceptr mcCountPtr = m_dMcIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount);
            CUDA_CHECK(cuMemsetD32Async(mcCountPtr, 0, 1, stream));

            if (m_lodRequestCount[lod] == 0) continue;
            const uint32_t lodDim = svo::SVO_LOD_DIM[lod];
            const uint32_t blockDim = (lodDim < 16) ? lodDim : 16;

            m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                m_lodRequestCount[lod], 1, 1,  blockDim, blockDim, 1,  stream,
                m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                gridX, gridY, gridZ, static_cast<int>(lodDim),
                m_dChunkRequests, m_lodRequestOffset[lod], m_lodRequestCount[lod],
                m_dMcIndirectArgs[lod], m_dMcCells[lod], m_maxMcCells
            );

            // [FIX] Clamp before the readback: generateMesh must not read cells
            // beyond the actually written range of the buffer.
            m_cuda->launchKernel("shaders/render.ptx|clamp_count_kernel", 1, 1, 1,  1, 1, 1,  stream,
                mcCountPtr, m_maxMcCells);
        }

        uint32_t cellCounts[svo::SVO_MAX_LODS] = {0};
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            cuMemcpyDtoHAsync(&cellCounts[lod],
                              m_dMcIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount),
                              sizeof(uint32_t), stream);
        }
        cuStreamSynchronize(stream);

        // Exact demand of the cells that were actually written. The governor works
        // from a prediction (a downgrade is modelled as a 4x saving); this is the
        // measurement, and it is what the pool is carved up by.
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            cellCounts[lod] = std::min(cellCounts[lod], m_maxMcCells); // CPU-side safety net
            m_meshBuilder->estimateGeometryAsync(m_dMcCells[lod], cellCounts[lod],
                                                 m_dExactCounts + lod * 2 * sizeof(uint32_t),
                                                 m_svo, lod, stream);
        }

        uint32_t exactCounts[svo::SVO_MAX_LODS * 2] = {0};
        cuMemcpyDtoHAsync(exactCounts, m_dExactCounts, sizeof(exactCounts), stream);
        cuStreamSynchronize(stream);

        // --- STEP D: carve the pool and mesh, nearest cascade first ----------
        //
        // WHY THERE IS NO PER-CHUNK INVALIDATION TO DO
        //
        // The pool is re-carved from zero every frame: poolCursor starts at 0,
        // each cascade is granted a contiguous slice of exactly the vertices it
        // was measured to need, and m_smoothMeshes was reset at the top of this
        // function. A chunk's geometry from last frame is therefore not
        // "invalidated" -- it is never referenced again. Nothing indexes into the
        // pool by chunk, no allocation outlives the frame that made it, and the
        // counts the draw pass reads are whatever generateMesh() returned this
        // frame or zero.
        //
        // That is what makes an orphaned mesh structurally impossible here, and
        // it is why re-meshing a single edited chunk cannot be made cheaper by
        // "only re-meshing that chunk": a frame that extracted one chunk would
        // draw one chunk. Doing it incrementally means giving each chunk a stable
        // sub-allocation in the pool and a free list to go with it -- at which
        // point the invalidation this comment says is unnecessary becomes
        // necessary, along with fragmentation handling and a per-chunk draw
        // instead of three. VoxelRenderExtractionConfig::region exists to scope
        // extraction for measurement and debugging, NOT as a step toward that.
        uint32_t poolCursor = 0;
        bool truncated = false;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (cellCounts[lod] == 0) continue;

            uint32_t required = exactCounts[lod * 2 + 1];
            if (required == 0) continue;

            const uint32_t available = (poolCursor < m_maxSmoothVertices) ? (m_maxSmoothVertices - poolCursor) : 0u;
            if (required > available) {
                // The prediction ran hot -- a downgraded chunk turned out to cost
                // more than a quarter of its finer self. Truncating the far cascade
                // is ugly; overrunning the buffer is not an option at all.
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

    void VoxelRenderManager::buildScanGraph(uint32_t lod) {
        uint32_t lodDim = svo::SVO_LOD_DIM[lod];
        uint32_t maxPages = m_svo->getMaxPages();
        uint32_t maxColumns = maxPages * (lodDim * lodDim);

        // Safety net against silent memory corruption: the scan scratch must fit every recursion level.
        const size_t requiredTemp = compute::algo::exclusiveScanTempBytes(maxColumns);
        if (requiredTemp > m_cubTempStorageBytes) {
            LOG_CRITICAL("[VoxelRenderManager] Scan temp storage too small: need {} bytes, have {} — scan graph disabled!",
                         requiredTemp, m_cubTempStorageBytes);
            return;
        }

        // The pack node bakes pointers to a specific slot's shell buffers,
        // so build a separate graph for every multi-buffering slot.
        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            CUDA_CHECK(cuGraphCreate(&m_scanGraph[s], 0));

            // 1. Memset
            CUDA_MEMSET_NODE_PARAMS memsetParams = {};
            memsetParams.dst = m_dActiveChunkCount;
            memsetParams.value = 0;
            memsetParams.pitch = 0; // Strictly 0 for 1D memory!
            memsetParams.elementSize = sizeof(uint32_t);
            memsetParams.width = 1; memsetParams.height = 1;
            CUgraphNode memsetNode;
            CUDA_CHECK(cuGraphAddMemsetNode(&memsetNode, m_scanGraph[s], nullptr, 0, &memsetParams, m_cuda->getContext()));

            // 2. Chunk search (depends on the memset)
            float dummyF = 0.0f;
            uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();

            m_findChunksNode[s] = m_cuda->addGraphNode(m_scanGraph[s], {memsetNode},
                "shaders/render.ptx|find_active_chunks_kernel",
                (gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8,  8, 8, 8,  0,
                (uint32_t)gridX, (uint32_t)gridY, (uint32_t)gridZ,
                dummyF, dummyF, dummyF, dummyF, dummyF,
                m_svo->getPageTable(), m_dActiveChunkIndices, m_dActiveChunkCount);

            // 3. Marking (directly depends on the search!)
            uint32_t blockDim = (lodDim < 16) ? lodDim : 16;
            CUgraphNode markNode = m_cuda->addGraphNode(m_scanGraph[s], {m_findChunksNode[s]},
                "shaders/render.ptx|mark_shell_voxels_kernel",
                maxPages, 1, 1,  blockDim, blockDim, 1,  0,
                m_dActiveChunkIndices, m_dActiveChunkCount, m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                (uint32_t)gridX, (uint32_t)gridY, (uint32_t)gridZ, (int)lodDim, m_dVoxelMarks);

            // 4. Exclusive scan (for the bitfields)
            CUgraphNode scanNode = compute::algo::buildExclusiveScanGraphRecursive(
                m_cuda, m_scanGraph[s], {markNode},
                m_dVoxelMarks, m_dVoxelOffsets, maxColumns, m_dCubTempStorage);

            // 5. Packing (into slot s buffers).
            // Terminal node of the graph -- nothing depends on it, so the handle is
            // intentionally discarded.
            [[maybe_unused]] CUgraphNode packNode = m_cuda->addGraphNode(m_scanGraph[s], {scanNode},
                "shaders/render.ptx|pack_shell_voxels_kernel",
                (maxColumns + 255) / 256, 1, 1,  256, 1, 1,  0,
                m_dActiveChunkIndices, m_dActiveChunkCount,
                (uint32_t)gridX, (uint32_t)gridY, (uint32_t)gridZ, (int)lodDim,
                m_dVoxelMarks, m_dVoxelOffsets, m_dShellIndirectArgs[s][lod], m_dShellInstances[s][lod], m_maxShellVoxels);

            // 6. Compilation
            CUDA_CHECK(cuGraphInstantiate(&m_scanGraphExec[s], m_scanGraph[s], 0));
        }
    }

    void VoxelRenderManager::extractRenderDataGraph(uint32_t /*lod*/, float camVoxX, float camVoxY, float camVoxZ, float minD, float maxD, CUstream stream) {
        if (!m_scanGraphExec[m_frameSlot]) return; // buildScanGraph refused (see its LOG_CRITICAL)

        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();

        // Update the search node's parameters (pass the camera position and distances)
        m_cuda->updateGraphNode(m_scanGraphExec[m_frameSlot], m_findChunksNode[m_frameSlot],
            "shaders/render.ptx|find_active_chunks_kernel",
            (gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8,  8, 8, 8,  0,
            gridX, gridY, gridZ, camVoxX, camVoxY, camVoxZ, minD, maxD,
            m_svo->getPageTable(), m_dActiveChunkIndices, m_dActiveChunkCount);

        // Launch
        CUDA_CHECK(cuGraphLaunch(m_scanGraphExec[m_frameSlot], stream));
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

} // namespace compute::render