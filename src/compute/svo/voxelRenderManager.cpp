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

    // Which implementation of the Cubes representation draws: the persistent
    // cache, or the per-frame extraction it replaces.
    //
    // A console variable rather than a scene setting, because it selects an
    // IMPLEMENTATION and not a representation: it exists to be toggled against
    // the old path on the same scene without a rebuild, which is the only
    // verification the cache has. It becomes dead the day the per-frame
    // extraction is deleted.
    static core::DebugVariable g_voxelCachedGeometry(
        "r_voxelCachedGeometry", true,
        "Draw Cubes from the persistent geometry cache instead of the per-frame extraction");

    // Which of the two surface representations the frame is built from. It
    // decides what gets EXTRACTED, not merely what gets drawn -- see
    // extractRenderData() for why the two pipelines cannot run side by side.
    //
    // Fed from the authored scene settings rather than from a debug variable:
    // once the choice became something a scene carries, the two were a second
    // source of truth for one decision with nothing reconciling them.
    void VoxelRenderManager::setRenderMode(core::VoxelRenderMode mode, CUstream stream) {
        if (mode == m_renderMode) return;

        LOG_INFO("[VoxelRenderManager] Voxel render mode: {} -> {}",
                 core::kVoxelRenderModeNames[static_cast<uint32_t>(m_renderMode)],
                 core::kVoxelRenderModeNames[static_cast<uint32_t>(mode)]);

        m_renderMode = mode;

        // THE CACHE FOLLOWS THE MODE, because the cache holds one representation
        // and the mode is what says which. Scheduled rather than done here: this
        // is called from inside the sim tick, and a rebuild frees buffers the
        // frame being recorded may still name. updateGeometryCache() picks it up
        // at the next frame boundary.
        if (m_cacheEnabled) m_cacheRebuildPending = true;

        // The representation just switched away from is cleared NOW rather than
        // left to expire. It would expire -- extraction resets both sets of
        // counts -- but only if extraction keeps running, for both frame slots,
        // before either is drawn again. A mode switch guarantees neither, and
        // one frame of the old representation reads as ghost geometry.
        clearInactiveRepresentation(stream);
    }

    void VoxelRenderManager::clearInactiveRepresentation(CUstream /*stream*/) {
        // Only the SmoothMesh half is load-bearing. Leaving Cubes needs nothing:
        // the cached representation is stopped by IndirectVoxelPass simply not
        // issuing its ExecuteIndirect, and the per-chunk command counts it would
        // read are CPU-side and rebuilt every frame. Leaving SmoothMesh does --
        // that path issues a direct DrawIndexedInstanced from these counts, so a
        // stale one draws stale geometry whatever the buffers hold.
        if (isSmoothMeshEnabled()) return;

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_smoothMeshes[lod]     = {};
            m_smoothPoolOffset[lod] = 0;
        }
    }


    bool VoxelRenderManager::initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells, uint32_t maxTotalSmoothVertices,
                                        const core::VoxelMemoryBudget& cacheBudget,
                                        core::VoxelRenderMode initialRenderMode) {
        // Both before the cache comes up at the bottom of this function: they
        // are what it sizes itself from. setVoxelMemoryBudget() clamps, and
        // schedules nothing here because m_cacheEnabled is still false.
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

        // One pool for every LOD instead of a worst case each. The old figure,
        // maxMcCells * 15 PER LOD, reserved 5 triangles for every cell of every
        // cascade at once -- a bill the scene never presents, and the reason
        // raising maxMcCells for the near field was unaffordable. The governor
        // keeps the frame inside this number; see VramBudgetManager.
        //
        // The budget wins over the explicit argument when it is set: the budget
        // is the user's number and the argument is a caller default, surviving
        // for callers with no config file (core::Engine and the tests).
        m_maxSmoothVertices = smoothPoolVertices();
        if (m_maxSmoothVertices == 0) {
            m_maxSmoothVertices = maxTotalSmoothVertices ? maxTotalSmoothVertices : maxMcCells * 15;
        }

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel", // [NEW] Warm up the new kernel
            "shaders/render.ptx|clamp_count_kernel",          // [FIX] Clamp for indirect counters
            "shaders/mc.ptx|mc_estimate_chunk_cost_kernel"    // [NEW] Budget pre-pass
        });

        // --- 1. Tiles, multi-buffered per frame slot -------------------------
        //
        // CUDA writes slot N while the GPU reads slot N-1, so no cross-frame
        // WAR/RAW is possible.
        //
        // Every pool request from here down is checked, because a refusal is a
        // nullptr: `->getSharedHandle()` on one yields null, CUDA declines the
        // import, and the failure travels a long way before anything notices.
        // These buffers are small and fixed-size, so there is no smaller
        // configuration to fall back to -- initialize() fails and says which
        // buffer did it, which the editor already handles. The two POOLS are
        // sized from a user setting and do have somewhere smaller to go; see
        // poolFallbackLadder().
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

        // --- 1.5. The 32x32 patch's index buffer -----------------------------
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

        // --- 2. Shell voxel and MC cell buffers ------------------------------
        renderer::bufferDesc shellArgDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndirectArgs), true, true);

        // No shell instance or shell argument buffers: the Cubes representation
        // lives in VoxelMeshCache's shell pool, and its draw arguments are the
        // per-chunk commands built in buildCachedShellCommands().
        for (uint32_t i = 0; i < svo::SVO_LEGACY_LODS; ++i) {
            // Marching Cubes cells — sized by the independent MC budget.
            renderer::bufferDesc mcCellDesc = renderer::bufferDesc::structured(maxMcCells, sizeof(renderer::ShellInstance), true, true);

            m_dxMcArgs[i] = rtManager->getPersistentBuffer(shellArgDesc, ("McIndirectArgs_LOD" + std::to_string(i)).c_str());
            m_dxMcCells[i] = rtManager->getPersistentBuffer(mcCellDesc, ("McCells_LOD" + std::to_string(i)).c_str());

            if (!required(m_dxMcArgs[i], "McIndirectArgs")) return false;
            if (!required(m_dxMcCells[i], "McCells")) return false;

            m_dMcIndirectArgs[i] = m_cuda->importDx12Buffer(m_dxMcArgs[i]->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemMcArgs[i]);
            m_dMcCells[i] = m_cuda->importDx12Buffer(m_dxMcCells[i]->getSharedHandle(), maxMcCells * sizeof(renderer::ShellInstance), &m_extMemMcCells[i]);
        }

        // --- 2.5. The shared smooth-mesh pool (DX12 + CUDA interop) ----------
        //
        // Allocated once, sub-allocated per frame from the governor's grants.
        // The LODs are laid out near-to-far, so a prediction that runs hot puts
        // the shortfall on the horizon rather than under the camera.
        //
        // Down the same ladder a rebuild uses, and not a bare pair of
        // getPersistentBuffer() calls: dereferencing a refused allocation here
        // is a null dereference during initialise(). The pool is simply not
        // brought up if it cannot be, and the editor comes up with no smooth
        // geometry and a log line naming the figure that was refused.
        {
            const uint32_t wanted = m_maxSmoothVertices;
            m_maxSmoothVertices = 0;

            uint32_t ladder[3] = {};
            uint32_t rungs = 0;
            poolFallbackLadder(m_cacheBudget.smoothPoolMB,
                               core::VoxelMemoryBudget{}.smoothPoolMB, ladder, rungs);

            // The first rung is whatever the caller resolved above -- which may
            // be the explicit maxTotalSmoothVertices argument rather than the
            // budget -- so it is tried verbatim before the MiB figures.
            if (!trySmoothPoolAt(wanted)) {
                for (uint32_t r = 0; r < rungs && m_maxSmoothVertices == 0; ++r) {
                    const uint32_t verts = verticesForSmoothMB(ladder[r]);
                    if (verts == wanted) continue;   // just failed at this size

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

        // After the pool, not before it: the governor's ceiling has to be the
        // capacity actually obtained. Configured from the REQUESTED figure and
        // then fallen back to a smaller pool, it would grant vertices the pool
        // does not have, and extractSmoothMesh() would write past the end of a
        // buffer CUDA is holding.
        configureSmoothBudget();

        // Two uint32 (active cells, vertices) per LEGACY cascade, so the
        // exact-demand pre-pass for each of them can be read back behind a
        // single synchronisation. Only the per-frame path uses this, and that
        // path meshes legacy cascades only -- see m_smoothMeshes.
        CUDA_CHECK(cuMemAlloc(&m_dExactCounts, svo::SVO_LEGACY_LODS * 2 * sizeof(uint32_t)));

        // --- 3. The scan pipeline's scratch is gone with the pipeline --------
        //
        // It was sized for the WHOLE PAGE POOL, because the per-frame pass
        // marked every resident chunk at once. The bake marks one job at a time,
        // so its equivalent scratch lives in VoxelBakePipeline's job slots and
        // is measured in kilobytes rather than megabytes per thousand pages.

        // --- The persistent cache, if it was asked for ------------------------
        //
        // Last, and non-fatal on failure: a machine that cannot share a second
        // pool with CUDA still runs the editor on the per-frame path, and this
        // feature is off by default.
        if (g_voxelCachedGeometry.asBool()) {
            bringUpGeometryCache();
        }

        return true;
    }

    // Exactly one of the two cache pools is non-zero, and this is where that is
    // decided. The bake and the draw both read it off the cache
    // (VoxelMeshCache::poolVertices() and shellPoolInstances()), so this is the
    // single statement of "which representation is worth VRAM right now" and
    // everything downstream is a consequence of it.
    //
    // The sizes come from the config file rather than from constants, because
    // the right number is a property of the CARD.

    /// The per-frame smooth pool's capacity, in vertices. A vertex costs 64
    /// bytes here and not 60: mc.cu emits one 4-byte index per vertex and the
    /// index pool is sized in lockstep, so dividing a budget by 60 would
    /// over-allocate by 7% where the user asked for an exact number.
    uint32_t VoxelRenderManager::verticesForSmoothMB(uint32_t megabytes) {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        constexpr uint64_t perVertex = kSmoothVertexStride + sizeof(uint32_t);
        const uint64_t bytes = (uint64_t)megabytes * kMiB;
        return static_cast<uint32_t>(std::min<uint64_t>(bytes / perVertex, UINT32_MAX));
    }

    uint32_t VoxelRenderManager::smoothPoolVertices() const {
        return verticesForSmoothMB(m_cacheBudget.smoothPoolMB);
    }

    /// Written as a plain out-array rather than a vector, because it is called
    /// from a bring-up path that must not allocate on the way to reporting that
    /// an allocation failed. See the header for the policy it encodes.
    void VoxelRenderManager::poolFallbackLadder(uint32_t wantedMB, uint32_t defaultMB,
                                                uint32_t* outMB, uint32_t& outCount) {
        outCount = 0;
        const uint32_t rungs[3] = { wantedMB, defaultMB, core::kVoxelPoolMinMB };
        for (uint32_t i = 0; i < 3; ++i) {
            if (rungs[i] == 0) continue;

            // Ascending rungs are not fallbacks. A user budget already BELOW the
            // shipped default must not be "fallen back" upward to something
            // larger that is even less likely to fit.
            if (outCount > 0 && rungs[i] >= outMB[outCount - 1]) continue;

            outMB[outCount++] = rungs[i];
        }
        if (outCount == 0) outMB[outCount++] = core::kVoxelPoolMinMB;
    }

    /// Allocates and imports both halves of the pool at exactly @p vertices, or
    /// leaves NOTHING behind: on any failure the DX12 pointers are dropped, the
    /// CUDA imports destroyed and m_maxSmoothVertices zeroed, so the caller may
    /// simply retry at a smaller figure. A half-built pool -- a vertex buffer
    /// with no index buffer, or a buffer with no import -- is the state that
    /// turns a configuration mistake into a crash.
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
        budget.maxTotalIndices   = m_maxSmoothVertices; // mc.cu emits one index per vertex
        budget.vertexStrideBytes = kSmoothVertexStride;
        budget.indexStrideBytes  = sizeof(uint32_t);
        // SVO_LEGACY_LODS - 1, not SVO_MAX_LODS - 1: the governor coarsens a
        // chunk toward the coarsest cascade the PER-FRAME path can draw, and
        // that path has only the legacy per-chunk mips. Handing it 10 would
        // have it "coarsen" a chunk into a cascade with no per-chunk page,
        // which extractSmoothMesh() then meshes out of a null pool.
        m_budget.configure(budget, svo::SVO_LEGACY_LODS - 1);

        LOG_INFO("[VoxelRenderManager] Smooth geometry budget: {} vertices ({:.1f} MiB VB + IB), shared across {} per-frame LODs",
                 m_maxSmoothVertices, budget.totalBytes() / (1024.0 * 1024.0), svo::SVO_LEGACY_LODS);
    }

    // This is the pool a scene is DRAWN from in SmoothMesh mode, not the
    // geometry cache. Whichever is bigger, this is the one that decides whether
    // a large sphere appears: VramBudgetManager coarsens and then culls chunks
    // to stay inside it, so exceeding it looks like a partially meshed object
    // rather than like an error.
    //
    // Same shape as the cache's rebuild -- destroy the CUDA imports, ask for the
    // buffers at the new size, re-import -- but a separate function, because it
    // is a separate pool with a separate lifetime: the cache goes away with
    // r_voxelCachedGeometry and this never does.
    void VoxelRenderManager::rebuildSmoothPool() {
        m_smoothRebuildPending = false;
        if (!m_cuda || !m_rtManager) return;

        const uint32_t wanted = smoothPoolVertices();
        if (wanted == 0 || wanted == m_maxSmoothVertices) return;

        // The counts go first, and BEFORE the attempt rather than after it.
        // These are what the draw pass issues DrawIndexedInstanced from, and
        // from here on they describe ranges in a resource that is about to be
        // retired. extractSmoothMesh() rewrites them later in this tick on the
        // success path -- but on the FAILURE path there is no later, and a count
        // left standing is a draw out of a freed buffer.
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_smoothMeshes[lod]     = {};
            m_smoothPoolOffset[lod] = 0;
        }

        // The CUDA imports over the OLD buffers. getPersistentBuffer() retires
        // the resources against the queue's fence and mints replacements, so
        // these have to go first whatever happens next -- including when the
        // replacement is refused.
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

        // And the governor is told: a ceiling left at the old capacity would
        // have it keep granting vertices into a pool that no longer exists.
        configureSmoothBudget();
    }

    void VoxelRenderManager::cachePoolSizesFor(uint32_t megabytes, uint32_t& vertices) const {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        const uint64_t bytes = (uint64_t)megabytes * kMiB;

        vertices = static_cast<uint32_t>(std::min<uint64_t>(bytes / PingPongMeshCache::kVertexStride,
                                                            UINT32_MAX));
    }

    // meshPoolMB sizes ONE of the ping-pong pair, so the resident set the cache
    // can hold is unchanged from the single-pool store it replaces and the hole
    // and allocFail figures stay comparable to what is recorded in engineConfig.h.
    // The second buffer is the compaction destination and is the price of moving
    // compaction off the critical path; the fallback ladder is what answers a
    // card that refuses the pair.
    PingPongMeshCacheConfig VoxelRenderManager::meshCacheConfigFor(uint32_t megabytes) const {
        PingPongMeshCacheConfig config;
        config.bufferMB = megabytes;

        // One tick's bake budget, not the world: maxMeshingDispatchesPerTick (4)
        // jobs of maxChunksPerJob (32) chunks at the measured 19k-vertex worst
        // case is ~139 MiB, and a frame that overruns coarsens rather than fails
        // -- PingPongMeshCacheStats::scratchRefusals counts it.
        config.scratchMB = 128;
        return config;
    }

    void VoxelRenderManager::cachePoolSizes(uint32_t& vertices) const {
        cachePoolSizesFor(m_cacheBudget.meshPoolMB, vertices);
    }

    bool VoxelRenderManager::bringUpGeometryCache() {
        if (m_cacheEnabled) return true;
        if (!m_cuda || !m_svo || !m_device || !m_rtManager) return false;

        // Down the same ladder the smooth pool uses, and for the same reason: a
        // cache budget the card refuses is a configuration mistake, and the
        // answer to one is a smaller cache with a line in the log rather than a
        // session with no cache at all. The rungs are priced in MiB and
        // converted per mode, because which pool is live follows
        // VoxelRenderMode -- see cachePoolSizes().
        //
        // destroy() BETWEEN RUNGS. VoxelMeshCache::initialize() returns false
        // from four different points and does not unwind what it had already
        // taken; retrying on top of that would leak a CUexternalMemory per rung
        // and import over a pool the previous attempt still holds.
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

        svo::VoxelBakeConfig bakeConfig;   // defaults; see VoxelBakeConfig
        // ...except the queue depth, which is a hardware policy and lives in the
        // engine config beside the pool sizes. It sizes per-slot device scratch,
        // so it has to be in hand HERE rather than pushed in afterwards.
        bakeConfig.maxJobsInFlight = m_cacheBudget.maxInFlightBakes;
        // STORAGE and RESOLUTION handed over separately -- the bake reserves in
        // one and publishes into the other.
        m_resolution.setRunSource(&m_pingPong);
        if (!m_bakePipeline.initialize(m_cuda, m_svo, &m_pingPong, &m_resolution, bakeConfig)) {
            LOG_WARN("[VoxelRenderManager] the bake pipeline refused to start; cache disabled.");
            m_pingPong.destroy();
            return false;
        }

        // One indirect command per drawn UNIT, sized per cascade. A unit at
        // cascade l is a GROUP of 2^l chunks, so the ceiling is that cascade's
        // group count and not the chunk grid -- they differ by 8x per level.
        //
        // That is what makes eleven cascades cheaper than three were. The old
        // sizing gave every cascade the whole grid, on an argument that bounds
        // the SUM by the grid but not each buffer:
        //
        //   editor world, 128x20x128 chunks, DrawIndirectArgs at 16 B, 2 slots
        //     before  3 cascades x 327,680 =   983,040 cmds = 30.0 MiB (mesh)
        //     after  11 cascades, summed   =   374,861 cmds = 11.4 MiB
        //
        // m_maxChunkCommands stays the LOD0 figure, because it is what every
        // packing loop clamps against and cascade 0 is the one that can reach it.
        m_maxChunkCommands = std::max(1u, m_svo->getGridX() * m_svo->getGridY() * m_svo->getGridZ());

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            const size_t units = svo::coarseTableCells(m_svo->getGridX(), m_svo->getGridY(),
                                                       m_svo->getGridZ(), lod);
            m_lodCommandCapacity[lod] = std::max<uint32_t>(
                1u, static_cast<uint32_t>(std::min<size_t>(units, m_maxChunkCommands)));
        }

        // BOTH representations' buffers are built in both modes although only
        // one issues them. They do not depend on either pool's size, and making
        // their lifetime follow the mode would mean re-importing them on every
        // switch for no saving worth the extra state.
        bool ok = true;
        for (uint32_t s = 0; s < kFrameSlots && ok; ++s) {
            for (uint32_t i = 0; i < svo::SVO_MAX_LODS && ok; ++i) {
                const uint32_t capacity = m_lodCommandCapacity[i];

                renderer::bufferDesc cmdDesc = renderer::bufferDesc::structured(
                    capacity, sizeof(renderer::ShellChunkCommand), true, true);
                renderer::bufferDesc meshCmdDesc = renderer::bufferDesc::structured(
                    capacity, sizeof(renderer::DrawIndirectArgs), true, true);

                const std::string name = "ShellChunkCommands_LOD" + std::to_string(i) + "_S" + std::to_string(s);
                m_dxShellCmds[s][i] = m_rtManager->getPersistentBuffer(cmdDesc, name.c_str());
                ok = m_dxShellCmds[s][i] != nullptr;
                if (!ok) break;

                m_dShellCmds[s][i] = m_cuda->importDx12Buffer(
                    m_dxShellCmds[s][i]->getSharedHandle(),
                    (size_t)capacity * sizeof(renderer::ShellChunkCommand),
                    &m_extMemShellCmds[s][i]);
                ok = m_dShellCmds[s][i] != 0;
                if (!ok) break;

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

        // NO SHELL POOL. The ping-pong store holds 60-byte vertices only and
        // Cubes is retired, so nothing ever publishes a shell run and the SRV
        // that bound one is not allocated.

        if (!ok) {
            LOG_WARN("[VoxelRenderManager] the indirect command buffers could not be shared; cache disabled.");
            tearDownGeometryCache();
            return false;
        }

        m_cacheEnabled = true;

        // The cache just built is empty and nothing has been reconciled against
        // the page table. The change queue holds only what has happened SINCE
        // the last drain, so it cannot re-announce the world -- ask SvoManager
        // for the whole thing once, or a rebuilt cache stays empty until
        // something faults a chunk in, i.e. until the user moves.
        m_svo->requestDensityRescan();

        // grantedMB, NOT the budget field: after a fallback rung the two differ,
        // and a bring-up line reporting the figure that was REFUSED is what made
        // an out-of-memory pool look like a working one.
        LOG_INFO("[VoxelRenderManager] Geometry cache ON: {} vertices per buffer at {} MiB{}.",
                 m_pingPong.capacityVertices(), grantedMB,
                 (grantedMB == wantedMB) ? "" : " (the requested budget was refused)");
        return true;
    }

    void VoxelRenderManager::tearDownGeometryCache() {
        // The bake first and synchronously: it holds blocks in flight, and
        // destroy() drains its stream. Freeing the pool underneath a job in
        // flight is the one ordering here that cannot be got wrong twice.
        m_bakePipeline.destroy();
        m_pingPong.destroy();
        m_resolution.clear();

        if (m_shellPoolSrvIdx.isValid() && m_device && m_device->getRegistry()) {
            m_device->getRegistry()->free(m_shellPoolSrvIdx);
        }
        m_shellPoolSrvIdx = rhi::bindlessIndex{};

        // The command buffers survive a rebuild (same name, same desc, so
        // getPersistentBuffer hands the same resource back), but their CUDA
        // imports must not: the next bring-up imports them again, and two live
        // CUexternalMemory objects over one resource leak the first.
        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
                if (m_extMemShellCmds[s][i]) {
                    cuDestroyExternalMemory(m_extMemShellCmds[s][i]);
                    m_extMemShellCmds[s][i] = nullptr;
                }
                m_dShellCmds[s][i]  = 0;
                m_dxShellCmds[s][i] = nullptr;
                m_shellCmdCount[s][i] = 0;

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

    // Resize by RE-ALLOCATING: destroy the pool, build a new one at the new
    // size, and let the bake re-populate it from the page table. No migration,
    // no online compactor, no attempt to preserve blocks across the move.
    //
    // A compactor would have to relocate live blocks while command lists name
    // them, which is the one thing the cache's safety rule forbids -- and the
    // whole cache is derived data that costs a few frames of baking to
    // reproduce, for a control the user touches approximately never.
    //
    // It happens HERE and not where the setting changes because this frees DX12
    // buffers CUDA imported. Doing it inside setRenderMode() -- called from the
    // middle of the sim tick -- or from an ImGui callback would free them while
    // the frame that reads them is being recorded. The top of
    // updateGeometryCache() is the cache's frame boundary and the one place with
    // the fence pair in hand.
    void VoxelRenderManager::rebuildGeometryCache() {
        m_cacheRebuildPending = false;
        if (!m_device || !m_rtManager) return;

        // Only ever a rebuild of a cache that is already up. r_voxelCachedGeometry
        // is deliberately NOT consulted: it selects which representation DRAWS
        // (SESSION_HANDOFF §4a) and the cache runs either way, so tearing down on
        // it here would turn a live A/B toggle into a one-way switch -- nothing
        // would ever schedule the rebuild that brought the pools back.
        if (!m_cacheEnabled) return;

        tearDownGeometryCache();
        bringUpGeometryCache();
    }

    void VoxelRenderManager::setVoxelMemoryBudget(const core::VoxelMemoryBudget& budget) {
        core::VoxelMemoryBudget clamped = budget;
        clamped.meshPoolMB   = std::clamp(clamped.meshPoolMB,   core::kVoxelPoolMinMB, core::kVoxelPoolMaxMB);
        clamped.cubesPoolMB  = std::clamp(clamped.cubesPoolMB,  core::kVoxelPoolMinMB, core::kVoxelPoolMaxMB);
        clamped.smoothPoolMB = std::clamp(clamped.smoothPoolMB, core::kVoxelPoolMinMB, core::kVoxelPoolMaxMB);

        // The same floor EngineConfig::clamp() applies, restated here rather
        // than assumed. initialize() takes a budget straight from its caller --
        // core::Engine and every test construct one without going through the
        // config file at all -- so a floor enforced only on the load path would
        // hold for the editor and not for anything else.
        clamped.smoothPoolMB = std::max(clamped.smoothPoolMB,
                                        core::smoothPoolFloorFor(clamped.meshPoolMB));
        clamped.maxInFlightBakes = std::clamp(clamped.maxInFlightBakes,
                                              core::kBakeInFlightMin, core::kBakeInFlightMax);

        if (clamped == m_cacheBudget) return;

        // The two pools are scheduled SEPARATELY, from the fields that actually
        // moved. Rebuilding both on any change would drop every cached chunk
        // because the user raised the smooth pool, which is a visible several
        // seconds of re-baking for a setting that has nothing to do with it.
        const bool cacheChanged  = clamped.meshPoolMB   != m_cacheBudget.meshPoolMB
                                || clamped.cubesPoolMB  != m_cacheBudget.cubesPoolMB;
        const bool smoothChanged = clamped.smoothPoolMB != m_cacheBudget.smoothPoolMB;
        const bool bakesChanged  = clamped.maxInFlightBakes != m_cacheBudget.maxInFlightBakes;

        m_cacheBudget = clamped;

        // The queue depth is not a pool and must not schedule a rebuild. Nothing
        // about it invalidates a cached block, so routing it through
        // m_cacheRebuildPending would drop every chunk in the pool and re-bake
        // the world because the user asked for the world to be baked FASTER.
        // The pipeline reallocates its own scratch in place, at the cost of one
        // drain, which is why it is here and not in the frame path.
        if (bakesChanged && m_cacheEnabled) {
            m_bakePipeline.setMaxJobsInFlight(m_cacheBudget.maxInFlightBakes);
        }

        // Before initialize() there is nothing to rebuild and the values are
        // simply what the first bring-up will use. This is the startup path: the
        // editor reads the config file and sets it before the renderer is up, so
        // each pool is allocated once, at the right size.
        if (cacheChanged  && m_cacheEnabled)          m_cacheRebuildPending  = true;

        // m_smoothPoolBroughtUp, NOT m_maxSmoothVertices > 0. The capacity is
        // zero both before initialize() has run AND after an allocation was
        // refused, and only the first of those means "there is nothing to
        // rebuild" -- testing the capacity makes a refused pool permanent. See
        // the field.
        if (smoothChanged && m_smoothPoolBroughtUp)   m_smoothRebuildPending = true;
    }

    // ══ COVERAGE OUTRANKS DETAIL ═══════════════════════════════════════════
    //
    // Called before the tick's bakes reserve anything, because room freed after a
    // reservation has already been refused is a hole on screen for a frame.
    //
    // The POLICY is planMeshBudget()'s and has been device-free and tested since
    // long before it had a caller: it drops the FINEST cascade a chunk holds
    // first, stops one short of the coarsest so a demotion can never produce a
    // hole, and only then evicts whole chunks -- invisible ones before visible
    // ones. That ordering is the coarse-to-fine law expressed as an eviction
    // rule; this function only carries it out.
    //
    // The ceiling is deliberately BELOW capacity. A governor that only acts once
    // the buffer is full has already let the promotion refuse something, and what
    // it refuses is whatever the tick happened to be baking.
    void VoxelRenderManager::enforceGeometryBudget(CUstream stream) {
        if (!m_cacheEnabled || !m_pingPong.isReady()) return;
        if (!m_bandsKnown) return;   // no frame has resolved the camera yet

        // The SAME bands the draw lists are built from, so the governor and the
        // draw path cannot disagree about which ring a chunk is in -- a chunk
        // demoted by one and asked to draw by the other is a hole neither owns.
        // One frame stale, because the bake ticks before the draw lists are
        // built: a camera-motion delta, not a discrepancy.
        const uint64_t ceiling =
            (static_cast<uint64_t>(m_pingPong.capacityVertices()) * kBudgetHeadroomPercent) / 100u;

        const memory::MeshBudgetRings rings =
            memory::makeCascadeRings(m_lastLodMaxDist[0], m_lastLodMaxDist[1], ceiling);

        // The same grid the draw lists descend, so "can this chunk draw at
        // cascade l" has one answer rather than two.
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
            m_pingPong.invalidateMesh(dropped.macroIdx, dropped.lod);
            if (dropped.lod < svo::SVO_MAX_LODS) ++m_budgetDropsByLod[dropped.lod];
        }
        if (!m_budgetReleased.empty()) m_pingPong.publishTable(stream);
    }

    void VoxelRenderManager::updateGeometryCache(uint64_t frameFenceValue, uint64_t completedFenceValue) {
        // First, before anything reads the pools. A pending rebuild means the
        // budget or the render mode changed since the last tick; see
        // rebuildGeometryCache() for why they are serviced here and not there.
        // The smooth pool is not the cache and is rebuilt even when the cache is
        // off, hence above the early-out rather than below it.
        if (m_smoothRebuildPending) rebuildSmoothPool();
        if (m_cacheRebuildPending)  rebuildGeometryCache();

        if (!m_cacheEnabled) return;

        if (m_dataReady) primeCacheFromNewDensity();

        // ⚠️ enforceGeometryBudget() IS DELIBERATELY NOT CALLED HERE, AND THE
        // REASON IS MEASURED. It ranks by RULE A visibility, which comes from the
        // PageID readback -- and that readback reports a handful of chunks or
        // none at all on a static camera. With an empty visible set every chunk
        // is invisible, so the first sweep walks the WHOLE cache, the ceiling
        // keeps it walking into the coverage cascades, and the bake immediately
        // re-makes what was just taken.
        //
        // Measured on Big.scene at an 85% ceiling: the drawn set collapsed from
        // [L0:540 L1:306 L2:33] to [L0:5 L1:28 L2:88], the resident set fell from
        // 2,118 chunks to 1,440, and the governor's own take grew every heartbeat
        // instead of settling. That is a self-manufactured backlog, not a budget
        // being enforced.
        //
        // The policy underneath is correct and is exercised by the MeshBudget
        // suite; what is missing is a visible set worth ranking against. Enabling
        // this needs the feedback loop to answer for a static camera, and the
        // bake to stop re-queueing what the governor has just decided not to
        // keep -- neither is in this shift.

        m_bakePipeline.update(frameFenceValue, completedFenceValue);
    }

    // Priming is not invalidation and does not replace it. Edits arrive through
    // RockModifierSystem's chunks-changed callback (invalidateCachedChunks);
    // this covers density that no edit made -- terrain voxelised before the
    // first tick, a scene loaded with rocks in it, a chunk VoxelStreamer just
    // faulted in. In a world that comes up empty, that is all of it.
    //
    // SvoManager hands over exactly the chunks that GAINED density, so there is
    // no scan at all on a normal frame. This used to walk the whole grid on a
    // getTableVersion() mismatch, which was right while the version meant "a
    // page was allocated or freed" and became eight million entries per frame
    // once the pager started bumping it on every arena slot change.
    //
    // The three skips below matter because invalidateChunk() SUPERSEDES a job
    // already carrying the chunk (rule 2): announcing one that is already queued
    // or in flight throws away the bake that was about to finish, so under a
    // full arena a chunk stays perpetually one tick from having geometry.
    void VoxelRenderManager::primeCacheFromNewDensity() {
        const bool resync = m_svo->drainChunksWithNewDensity(m_newDensityScratch);

        // The full scan, for the two cases a delta cannot describe: the world
        // was wiped, or the queue overflowed because nothing drained it while
        // the cache was off. Rare by construction, and it feeds the same filter
        // as the delta rather than a second copy of it.
        if (resync) {
            const uint32_t* pageTable = m_svo->getHostPageTable();
            if (pageTable) {
                const size_t cells = (size_t)m_svo->getGridX() * m_svo->getGridY() * m_svo->getGridZ();
                m_newDensityScratch.reserve(m_newDensityScratch.size() + 1024);
                for (size_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
                    // Only chunks that HAVE density. invalidateAll() would
                    // queue the whole grid -- in a world that comes up empty,
                    // the editor's default, that is every chunk in it, none of
                    // which can produce geometry -- and the bake would spend its
                    // first minutes measuring air, each job dragging its halo in
                    // behind it.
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
            // 1. Already queued. The list carries duplicates by design, and a
            //    chunk faulted in twice before the bake reaches it is the
            //    common case under a full arena.
            if (m_bakePipeline.isChunkQueued(macroIdx)) continue;

            // 2. Already in flight. Same argument, one stage later.
            if (m_bakePipeline.isChunkInFlight(macroIdx)) continue;

            // 3. Already baked. A chunk coming back into a slot has the SAME
            //    density it left with, decoded from its bitstream or regenerated
            //    byte for byte, so its cached geometry is still correct and a
            //    re-bake would produce identical vertices.
            //
            //    Stale is NOT skipped: a stale record is one an edit really did
            //    invalidate, and it is owed a re-bake.
            const auto existing = m_resolution.records().find(macroIdx);
            if (existing != m_resolution.records().end() &&
                (existing->second.state == ChunkMeshState::Resident ||
                 existing->second.state == ChunkMeshState::Baking)) {
                continue;
            }

            // 4. Already baked, and it baked to NOTHING -- which skip 3 cannot
            //    see, because publish() erases the record of a chunk with no
            //    blocks. Without this, every air and every solid chunk is
            //    announced and re-queued on each arena fault-in, each dragging
            //    its seven-neighbour halo in behind it.
            //
            //    This is the skip that decides whether the backlog drains at
            //    all. Measured on the editor's own scene: without it, 45,656
            //    LOD0 bakes over 5,000 frames produced 653 chunks of geometry
            //    and the dirty set sat at ~25,000 indefinitely. The generation
            //    keeps it honest -- an edit bumps it and the entry stops
            //    matching, so a chunk that has become solid rock is re-baked.
            if (m_resolution.isKnownEmptyAt(macroIdx, m_bakePipeline.generationOf(macroIdx))) continue;

            const int32_t cy = (int32_t)(macroIdx / (gridX * gridZ));
            const uint32_t rem = macroIdx % (gridX * gridZ);
            m_bakePipeline.invalidateChunk((int32_t)(rem % gridX), cy, (int32_t)(rem / gridX));
            ++queued;
        }

        // Quiet unless something actually changed: a streaming session announces
        // chunks every frame and almost all of them are filtered above.
        if (queued > 0) {
            LOG_INFO("[VoxelRenderManager] Geometry cache primed: {} newly meshable chunks, "
                     "{} dirty after the halo.", queued, m_bakePipeline.stats().dirtyChunks);
        }
    }

    void VoxelRenderManager::invalidateCachedChunk(int32_t cx, int32_t cy, int32_t cz) {
        if (!m_cacheEnabled) return;
        m_bakePipeline.invalidateChunk(cx, cy, cz);
    }

    /// Read LIVE, not captured at initialize(). The pools and the bake come up
    /// once and stay up; the variable only chooses which representation DRAWS,
    /// which is what makes the A/B a checkbox rather than a restart. The cost of
    /// leaving the cache running while it is not drawn is the bake's own stream,
    /// which is idle once the world stops changing.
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

    // Deliberately the SAME question the draw pass asks, and it has to stay that
    // way. If the cache draws while extractSmoothMesh() also runs, the world is
    // meshed twice and both copies are rasterised into the same depth buffer --
    // coplanar triangles from two independent runs of the same marching-cubes
    // pass, i.e. z-fighting over the entire surface. If neither runs, the world
    // is empty. So the answer is computed once per frame, in extractRenderData(),
    // and both readers take it from here.
    //
    // The mesh pool has to exist as well as the commands: in Cubes mode the
    // cache allocates no vertex pool at all, and its address would be 0.
    bool VoxelRenderManager::hasCachedMesh() const {
        if (!isCachedGeometryPreferred()) return false;
        if (!m_pingPong.activeBuffer()) return false;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (m_meshCmdCount[m_frameSlot][lod] > 0) return true;
        }
        return false;
    }

    // READ PER FRAME, NEVER CACHED AT BRING-UP: compactAndSwap() changes which
    // of the two buffers is active, and a binding held across a swap draws the
    // buffer that is being written.
    D3D12_GPU_VIRTUAL_ADDRESS VoxelRenderManager::getCachedMeshVB() const {
        rhi::gpuBuffer* pool = m_pingPong.activeBuffer();
        return pool ? pool->getGpuAddress() : 0;
    }

    core::GeometryCacheMetrics VoxelRenderManager::geometryCacheMetrics() const {
        core::GeometryCacheMetrics m;
        m.available = m_cacheEnabled;
        if (!m_cacheEnabled) return m;

        m.drawingFromCache = isCachedGeometryPreferred();

        // The size-class vocabulary the panel was written against maps onto the
        // linear store like this: RESERVED is the bump pointer, FREE LIST is the
        // dead weight a compaction will reclaim, and the TAIL is what is left of
        // the active buffer. There is no external fragmentation to report.
        const PingPongMeshCacheStats& vtx = m_pingPong.stats();
        m.poolVertices     = vtx.capacityVertices;
        m.liveVertices     = vtx.liveVertices;
        m.reservedVertices = vtx.activeHead;
        m.freeListVertices = vtx.deadVertices;
        m.tailVertices     = vtx.capacityVertices - vtx.activeHead;
        m.liveBlocks       = vtx.liveMeshes;
        m.failedRequests   = vtx.scratchRefusals + vtx.promoteRefusals;
        m.vertexBytes      = (uint64_t)vtx.capacityVertices * PingPongMeshCache::kVertexStride;

        // Cubes is retired and this store holds none.
        m.poolShellInstances = 0;
        m.liveShellInstances = 0;
        m.shellBytes         = 0;

        m.cachedChunks   = static_cast<uint32_t>(m_resolution.residentChunks());

        // No deferred queue: invalidation is O(1) and the bytes become dead
        // weight until a compaction rather than waiting on a fence.
        m.deferredBlocks = 0;

        m.promotions       = vtx.promotions;
        m.compactions      = vtx.compactions;
        m.swapsDeferred    = vtx.swapsDeferred;
        m.scratchHighWater = vtx.scratchHighWater;
        m.deadFraction     = vtx.deadFraction();
        for (uint32_t lod = 0; lod < reportedCascades(); ++lod) {
            m.refusedByLod[lod] = vtx.promoteRefusalsByLod[lod] + vtx.scratchRefusalsByLod[lod];
        }

        const svo::VoxelBakeStats& bake = m_bakePipeline.stats();
        m.dirtyChunks      = bake.dirtyChunks;
        m.jobsInFlight     = bake.jobsInFlight;
        m.maxJobsInFlight  = m_bakePipeline.config().maxJobsInFlight;
        m.dirtyLodPairs    = bake.dirtyLodPairs;
        m.nearFieldChunks  = bake.nearFieldChunks;
        m.schedulingLod    = bake.schedulingLod;
        m.chunksBaked      = bake.chunksBaked;
        m.chunksSuperseded = bake.chunksSuperseded;
        m.allocFailures    = bake.allocFailures;

        m.drawingCachedMesh = hasCachedMesh();

        // The SMALLER of the two lengths, because neither side is allowed to
        // size the loop on its own: engine_core declares its own cascade count
        // (it cannot see SVO_MAX_LODS) and a build where they disagree should
        // report fewer cascades rather than write past an array.
        const uint32_t reported = reportedCascades();
        for (uint32_t lod = 0; lod < reported; ++lod) {
            m.shellCommands[lod]  = m_shellCmdCount[m_frameSlot][lod];
            m.drawnInstances[lod] = m_resolution.drawnInstances(lod);
            m.meshCommands[lod]   = m_meshCmdCount[m_frameSlot][lod];
            m.drawnVertices[lod]  = m_resolution.drawnVertices(lod);
        }
        return m;
    }

    // One entry per ALLOCATED block, which is why this is a flatten and not a
    // copy: a chunk holds up to SVO_MAX_LODS meshes and as many shells, they are
    // separately sized and separately evictable, and the panel's whole claim is
    // that a rectangle's area is a block's VRAM.
    //
    // Invalid blocks are skipped rather than emitted with zero bytes: a chunk
    // whose LOD0 was evicted has a hole in its `lod` array, and a zero-area cell
    // is a row in the tooltip list that can never be hovered.
    void VoxelRenderManager::geometryCacheBlocks(std::vector<core::GeometryCacheBlock>& out) const {
        out.clear();
        if (!m_cacheEnabled) return;

        // The UI mirrors ChunkMeshState as a plain enum so it can be drawn
        // without a compute header. Pin the correspondence here, where both
        // names are visible -- a reordering of either would otherwise silently
        // paint stale chunks in the "baking" colour.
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
                b.shell      = false;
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

    // One ExecuteIndirect per LOD over a command per drawn chunk. Per LOD and
    // not one call for everything, because each LOD needs its own world matrix
    // -- getWorldMatrix(lod) folds 2^lod into the scale, and the instance
    // coordinates are in that LOD's grid space.
    //
    // The commands are packed on the CPU and uploaded rather than compacted by a
    // kernel from a device-side record table: the record table is HOST
    // bookkeeping, so a kernel would need it mirrored to the device first, which
    // is more traffic than the commands themselves. That trade flips the day
    // frustum culling moves onto the GPU (design.md §1.5).
    void VoxelRenderManager::buildCachedShellCommands(CUstream stream) {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) m_shellCmdCount[m_frameSlot][lod] = 0;
        if (!m_cacheEnabled) return;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            const std::vector<ShellDrawItem>& items = m_resolution.shellDrawList(lod);
            if (items.empty()) continue;

            m_shellCmdStaging.clear();
            m_shellCmdStaging.reserve(items.size());

            for (const ShellDrawItem& item : items) {
                if (item.instanceCount == 0) continue;
                if (m_shellCmdStaging.size() >= m_lodCommandCapacity[lod]) {
                    // The cascade's GROUP count bounds this, not the chunk
                    // grid. Overflowing therefore means the record table holds
                    // more units than the world has at that cascade -- a leak,
                    // not a scene that got big. Say so once rather than
                    // truncating silently into a partial world.
                    LOG_WARN("[VoxelRenderManager] LOD{} wants more shell commands than the cascade has "
                             "groups ({}); truncating.", lod, m_lodCommandCapacity[lod]);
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

    // Structurally simpler than the Cubes equivalent, because a cached mesh
    // block is drawn NON-INDEXED. mc_shell_generate_kernel stopped writing
    // identity indices (voxelMeshCache.h says why), so a block is exactly
    // "vertexCount vertices starting at firstVertex" -- which is what
    // D3D12_DRAW_ARGUMENTS says natively, through the input assembler, with no
    // root constant and no per-chunk binding. One ExecuteIndirect per LOD over
    // one vertex buffer view covering the whole pool.
    //
    // Per LOD for the same reason the Cubes path is: getWorldMatrix(lod) folds
    // 2^lod into the scale and the vertices are in that LOD's grid space.
    void VoxelRenderManager::buildCachedMeshCommands(CUstream stream) {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) m_meshCmdCount[m_frameSlot][lod] = 0;
        if (!m_cacheEnabled) return;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            const std::vector<MeshDrawItem>& items = m_resolution.drawList(lod);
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
        m_bakePipeline.invalidate(chunks);
    }

    void VoxelRenderManager::invalidateAllCached() {
        if (!m_cacheEnabled) return;
        m_bakePipeline.invalidateAll();
    }

    void VoxelRenderManager::destroy() {
        // Before anything else: the bake owns a stream with work on it that
        // reads the SVO's pages and writes the cache's pools, and its drain() is
        // the only thing that makes both safe to tear down. Same teardown the
        // live rebuild uses -- one path, so a resource added to one of them
        // cannot be forgotten by the other.
        tearDownGeometryCache();
        m_cacheRebuildPending = false;

        for (uint32_t s = 0; s < kFrameSlots; ++s) {
            if (m_extMemTileArgs[s]) { cuDestroyExternalMemory(m_extMemTileArgs[s]); m_extMemTileArgs[s] = nullptr; }
            if (m_extMemTileInst[s]) { cuDestroyExternalMemory(m_extMemTileInst[s]); m_extMemTileInst[s] = nullptr; }
            m_dTileIndirectArgs[s] = 0; m_dTileInstances[s] = 0;

        }
        if (m_extMemPatchIndex) { cuDestroyExternalMemory(m_extMemPatchIndex); m_extMemPatchIndex = nullptr; }

        for (uint32_t i = 0; i < svo::SVO_LEGACY_LODS; ++i) {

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

    // Everything the command list can read is zeroed, in both frame slots. See
    // the header for why both, and for what one left behind looks like.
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

            // Shell cubes are no longer extracted into per-frame buffers, so
            // there are none to zero. The CPU-side command counts below are what
            // stops the cached representation being drawn, and the cache itself
            // is emptied by clear() further down -- a wipe that zeroed buffers
            // but left the record table standing would draw freed blocks.
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_shellCmdCount[s][lod] = 0;
                m_meshCmdCount[s][lod]  = 0;
            }
        }

        if (m_cacheEnabled) {
            m_resolution.clear();
            m_pingPong.clear(stream);
            // The next tick re-primes from the page table. SvoManager::clearAll()
            // asks for the same thing from its own side; this covers a cache
            // clear that is NOT accompanied by a world wipe.
        }

        // MC cells are single-buffered -- they are scratch between two CUDA
        // passes and DX12 never reads them -- so one pass over the LODs is enough.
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
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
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

        // The bands the PageID feedback pass asks its question in. Published
        // here unconditionally, and NOT inside the m_cacheEnabled block below
        // where m_meshLodBlend is filled: the feedback pass runs whenever a
        // pager is attached, which is not the same condition, and a pass reading
        // zeroed bands would report every visible chunk as LOD0 and look right
        // doing it.
        //
        // In WORLD units, converted once -- buildDrawLists() thinks in LOD0
        // voxels and a shader thinks in metres, and this is the only seam.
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

        // The cached representation's draw lists, from the SAME camera and the
        // SAME bands the per-frame extraction below uses. Both are resolved
        // here so the two representations answer for the same frame -- reading
        // the camera twice is how a comparison ends up measuring latency.
        if (m_cacheEnabled) {
            // WHICH CASCADES COVER A GROUP. Read from the SvoManager rather
            // than from a flag of our own, so the draw side's idea of what a
            // block covers is by construction the same as the sampler's -- the
            // two disagreeing is one group's geometry drawn over another's.
            render::MeshResolution::CoarseDrawGrid coarseGrid;
            coarseGrid.gridX = m_svo->getGridX();
            coarseGrid.gridY = m_svo->getGridY();
            coarseGrid.gridZ = m_svo->getGridZ();

            // Labelling only -- the descent must not read this, see
            // CoarseDrawGrid::layers. It decides which draws are coloured as a
            // baked layer's and which as live CSG, and nothing else.
            coarseGrid.layers = m_voxelLayers;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                coarseGrid.coarse[lod] = m_svo->samplingFor(lod).coarse;
            }

            m_resolution.buildDrawLists(camVoxX, camVoxY, camVoxZ,
                                       config.lodMinDist, config.lodMaxDist, config.lodBlendVoxels,
                                       coarseGrid);

            // What the governor will rank against on the NEXT tick. Taken from
            // here rather than re-derived, so the two cannot drift apart.
            m_lastCamVox[0] = camVoxX;
            m_lastCamVox[1] = camVoxY;
            m_lastCamVox[2] = camVoxZ;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_lastLodMaxDist[lod] = config.lodMaxDist[lod];
            }
            m_bandsKnown = true;

            buildCachedShellCommands(stream);
            buildCachedMeshCommands(stream);

            // The grouping and the band edges, resolved HERE rather than in the
            // draw pass. The pass runs later against a camera that has not
            // moved, but the cache's lists have already been packed into command
            // buffers by then, so re-deriving the split there would be a second
            // answer that agrees only by luck.
            //
            // Voxels to world units in one place, the same seam as above.
            const float toWorld = worldConfig.getVoxelSizeX();
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                MeshLodBlend blend;
                blend.solidCount   = m_resolution.drawSolidCount(lod);
                blend.fadeOutCount = m_resolution.drawFadeOutCount(lod);
                blend.fadeInCount  = m_resolution.drawFadeInCount(lod);
                blend.halfWidth    = config.lodBlendVoxels * toWorld;

                // The solid group's three sub-runs, for the debug view. Read
                // even when it is off: they cost three loads and keep the pass
                // from having to ask the cache anything of its own.
                blend.proceduralCount = m_resolution.drawProceduralCount(lod);
                blend.layerCount      = m_resolution.drawLayerCount(lod);
                blend.fallbackCount   = m_resolution.drawFallbackCount(lod);

                // This LOD's outer edge, and the outer edge of the LOD one
                // finer -- the SAME boundary its partner group fades across.
                // Both are read from lodMaxDist rather than one from lodMinDist
                // because nothing enforces lodMinDist[n] == lodMaxDist[n-1], and
                // taking both from one array is what makes the two halves of a
                // fade agree even when the bands are set carelessly.
                blend.fadeOutBoundary = config.lodMaxDist[lod] * toWorld;
                blend.fadeInBoundary  = (lod > 0 ? config.lodMaxDist[lod - 1] : 0.0f) * toWorld;

                m_meshLodBlend[lod] = blend;
            }

            // The bake's near field IS the draw's LOD0/LOD1 bands, set from the
            // same table the draw lists were just built from. That identity is
            // the point rather than a convenience: a chunk the renderer is about
            // to ask for at full detail is exactly a chunk the scheduler must
            // put ahead of the distant background. A separately-tuned radius
            // could disagree, and the way it would disagree is chunks drawn at a
            // cascade nothing is baking.
            //
            // One frame behind updateGeometryCache(), which ticked the bake
            // earlier this frame -- a camera-motion delta, not a discrepancy.
            m_bakePipeline.setNearFieldRadius(config.lodMaxDist[1] * toWorld);
        }

        // --- 1. The 2.5D tile path is off ------------------------------------
        //
        // The count is zeroed and the extraction is not issued, so the draw that
        // consumes these args runs with InstanceCount 0 and the whole dedicated
        // terrain renderer costs one memset per frame.
        //
        // It was a SECOND renderer for a second representation of the ground,
        // drawn beside a marching-cubes surface that read the same heightfield
        // through a different parameterisation at a different resolution. The
        // two met along every promoted column, and two independent
        // rasterisations of one field do not agree to within nothing at all. The
        // seam machinery below -- m_seamColumns, the LOD0 pin along every
        // boundary -- existed to make the disagreement small enough to live
        // with, at the cost of full-resolution meshing around every cave mouth
        // regardless of distance.
        //
        // The terrain is now a leaf in the CSG expression (CSG_OP_PUSH_CANVAS),
        // so it is voxelised and meshed by the same pipeline as everything else.
        // The buffers, the SRV and the kernel are kept rather than deleted:
        // turning this back on is uncommenting a launch.
        CUdeviceptr tileCountPtr = m_dTileIndirectArgs[m_frameSlot] + offsetof(renderer::DrawIndexedIndirectArgs, InstanceCount);
        CUDA_CHECK(cuMemsetD32Async(tileCountPtr, 0, 1, stream));

        // --- 2. The Cubes walk is gone ---------------------------------------
        //
        // A loop over the three LODs used to extract shell instances for the
        // whole visible world every frame into double-buffered instance buffers.
        // The representation is now baked per chunk by VoxelBakePipeline into
        // VoxelMeshCache's shell pool, and the draw reads that.
        //
        // The mutual exclusion the old loop enforced went with it: the cache
        // holds the cubes whether or not they are drawn, and IndirectVoxelPass
        // picks one representation per frame, so building both is no longer a
        // bug that anything here has to prevent.

        // --- 3. Smooth mesh (Marching Cubes), governed by the VRAM budget ----
        //
        // Outside the LOD loop deliberately: which LOD a chunk ends up at is a
        // global decision, so every cascade's estimate has to be on the table
        // before any of them is dispatched.
        //
        // It only runs when the cache has nothing to draw. That is the
        // deprecation of the per-frame path for static terrain, and it is a skip
        // rather than a deletion because two cases still need it:
        //
        //   * A cold or disabled cache. hasCachedMesh() is false until the bake
        //     has published something, so a freshly loaded world draws through
        //     here for the frames it takes to fill the pool rather than showing
        //     nothing at all.
        //   * The A/B toggle. r_voxelCachedGeometry off routes back here live,
        //     which is the only runtime comparison this path has ever had.
        //
        // Never BOTH in one frame. Two independent runs of the same marching
        // cubes pass produce coplanar triangles, so drawing both is not a
        // doubled cost with a correct picture; it is z-fighting across every
        // surface in the world.
        if (hasCachedMesh()) {
            // The counts the draw pass reads through hasSmoothMesh() are the
            // authoritative "draw nothing" for the per-frame path, which issues
            // a direct DrawIndexedInstanced from them. The pool's contents are
            // left alone: nothing reads them at count 0, and a memset of a
            // 256 MiB pool per frame is not free.
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_smoothMeshes[lod] = {};
            }
        } else {
            extractSmoothMesh(camVoxX, camVoxY, camVoxZ, config, stream);
        }

        m_dataReady = true;
    }

    // --- The adaptive smooth-mesh path -------------------------------------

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

        // Density a uniform page reads back as, per getVoxelDensityLOD(): EMPTY
        // and FALLBACK both sample as air, SOLID as 255, and a resident page as
        // anything at all.
        //
        // COMPRESSED samples as air too, and used to fall through the bottom of
        // this as "a resident page". It is not one -- it is the state for
        // density that exists and is NOT in the pool. Misclassified, it made a
        // compressed chunk a candidate every frame, and the extraction kernel
        // would take its uniform fast path, read its own density as air and its
        // solid neighbour's as rock, and mesh a chunk-sized box face standing in
        // mid-air at the edge of whatever the arena happened to be holding.
        auto uniformClass = [](uint32_t state) -> int {
            // Every PENDING state classifies as air, for the reason above and
            // for one more: COMPRESSED answers 0 on the device while reading as
            // "has density" on the host, and SVO_PAGE_L2_AVAILABLE is the same
            // shape exactly. Naming the states individually is what let the
            // first one be missed, so the predicate is asked instead.
            if (state == svo::SVO_PAGE_EMPTY || state == svo::SVO_PAGE_FALLBACK ||
                svo::svoPageIsPending(state)) return 0;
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

        // The 2.5D <-> 3D seam, as a per-column flag.
        //
        // A column is drawn one way or the other, never both: the tile kernel
        // suppresses its fallback tile the moment the column holds a resident
        // page. So the boundary between a promoted column and its un-promoted
        // neighbour is a boundary between two different renderers, and the two
        // have to agree on the surface along it.
        //
        // They cannot agree if the 3D side is meshing at LOD1 or LOD2: the
        // fallback tile is drawn from the canvas at full canvas resolution, and
        // a half- or quarter-resolution marching-cubes surface meets it at a
        // different height everywhere except the shared corners. The gap is a
        // crack you can see the sky through, and it is worst at a cave mouth --
        // a promoted column surrounded by fallback, which the camera goes and
        // looks at.
        //
        // So the promoted columns ON the boundary are pinned to LOD0, and only
        // those: pinning the whole promoted region would put every cave interior
        // at full resolution regardless of distance.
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

        uint32_t perLod[svo::SVO_LEGACY_LODS] = {0};

        // An explicitly empty region is a caller asking for nothing, and is
        // honoured as such rather than quietly widened to the whole world -- see
        // ChunkRegion. The whole-world case is `region` being unset.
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

            // Clamped to the coarsest legacy cascade, because this path has no
            // other. extractSmoothMesh() reads per-chunk mip pages off the
            // shared page table, and cascade 3 and deeper exist only as coarse
            // GROUPS with no per-chunk page to read. A chunk whose band is
            // deeper is meshed at the coarsest cascade this path can express,
            // which draws too much detail rather than none.
            //
            // The cached-geometry path has no such clamp and is where the deep
            // cascades actually pay -- see VoxelMeshCache::buildDrawLists().
            desiredLod = std::min(desiredLod, svo::SVO_LEGACY_LODS - 1u);

            // Pinned to LOD0 on the 2.5D/3D seam, whatever the distance band
            // said: a chunk whose column borders an un-promoted one is meeting a
            // fallback tile drawn at canvas resolution. See
            // refreshCandidateChunks() for why this is a per-column property and
            // why only the boundary is pinned.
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

        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            if (m_lodRequestCount[lod] == 0) continue;
            const uint32_t lodDim = svo::getLegacyLodDim(lod);
            const uint32_t blockDim = (lodDim < 16) ? lodDim : 16; // stays a multiple of the warp width

            m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                m_lodRequestCount[lod], 1, 1,  blockDim, blockDim, 1,  stream,
                m_dChunkRequests, m_lodRequestOffset[lod], m_lodRequestCount[lod],
                m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                gridX, gridY, gridZ, static_cast<int>(lodDim),
                m_dChunkActiveCells, m_dChunkVertices,
                // No plug on the per-frame path. It meshes out of the parallel
                // per-chunk mip pools, which are a second VIEW of cascade 0
                // rather than cascades of their own, so a chain here would have
                // the walk ask cascade 0 whether cascade 0 is resident. The path
                // also re-meshes from an already-resident world every frame, so
                // there is no eviction for a plug to cover. Rule 4 lives on the
                // CACHED path.
                (CUdeviceptr)0, 0u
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

            // [FIX] Clamp before the readback: generateMesh must not read cells
            // beyond the actually written range of the buffer.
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

        // Exact demand of the cells that were actually written. The governor works
        // from a prediction (a downgrade is modelled as a 4x saving); this is the
        // measurement, and it is what the pool is carved up by.
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            cellCounts[lod] = std::min(cellCounts[lod], m_maxMcCells); // CPU-side safety net
            m_meshBuilder->estimateGeometryAsync(m_dMcCells[lod], cellCounts[lod],
                                                 m_dExactCounts + lod * 2 * sizeof(uint32_t),
                                                 m_svo, lod, stream);
        }

        uint32_t exactCounts[svo::SVO_LEGACY_LODS * 2] = {0};
        cuMemcpyDtoHAsync(exactCounts, m_dExactCounts, sizeof(exactCounts), stream);
        cuStreamSynchronize(stream);

        // --- STEP D: carve the pool and mesh, nearest cascade first ----------
        //
        // There is no per-chunk invalidation to do. The pool is re-carved from
        // zero every frame: poolCursor starts at 0, each cascade is granted a
        // contiguous slice of exactly the vertices it was measured to need, and
        // m_smoothMeshes was reset at the top of this function. Last frame's
        // geometry is not "invalidated" -- it is never referenced again, which
        // makes an orphaned mesh structurally impossible here.
        //
        // It is also why re-meshing a single edited chunk cannot be made cheaper
        // by "only re-meshing that chunk": a frame that extracted one chunk
        // would draw one chunk. Doing it incrementally means a stable per-chunk
        // sub-allocation and a free list to go with it -- a different design.
        // VoxelRenderExtractionConfig::region exists to scope extraction for
        // measurement and debugging, NOT as a step toward that.
        uint32_t poolCursor = 0;
        bool truncated = false;
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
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


    // ==========================================================================
    // RULE A -- THE FRAME'S VISIBLE SET
    //
    // The relay to the density sink is unchanged. What is new is that the mesh
    // cache gets the same answer, because its eviction hierarchy is built on it.
    //
    // A COARSE ENTRY CARRIES A GROUP INDEX, NOT A MACRO INDEX, and the mesh cache
    // is keyed by macro index. Feeding one straight through would mark an
    // unrelated chunk visible -- the failure svoScout.h records
    // DensityPager::notePageVisibility() making once, holding a region of the
    // world resident because something far away was on screen.
    //
    // The right chunk is the GROUP'S ANCHOR: a coarse cascade draws from the
    // block belonging to its group's anchor chunk (see meshBudget.cpp), so that
    // is the record a coarse pixel is actually keeping alive. Resolving it here
    // is why this lives on the manager and not in the cache -- the grid is here.
    // ==========================================================================
    void VoxelRenderManager::submitPageVisibility(const uint32_t* macroIds, uint32_t count) {
        if (m_onPageVisibility) m_onPageVisibility(macroIds, count);

        if (!m_cacheEnabled) return;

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

} // namespace compute::render
