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

        // THE CACHE FOLLOWS THE MODE, because the cache holds one representation
        // and the mode is what says which. Scheduled rather than done here: this
        // is called from inside the sim tick, and a rebuild frees buffers the
        // frame being recorded may still name. updateGeometryCache() picks it up
        // at the next frame boundary.
        if (m_cacheEnabled) m_cacheRebuildPending = true;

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

    void VoxelRenderManager::clearInactiveRepresentation(CUstream /*stream*/) {
        // Only one half of this is left, and only one half was ever load-bearing
        // in the way the comment above describes.
        //
        // LEAVING CUBES no longer needs anything. The cached representation is
        // not stopped by zeroing a device-side count -- IndirectVoxelPass simply
        // does not issue its ExecuteIndirect when the smooth mesh is on, and the
        // per-chunk command counts it would read are CPU-side and rebuilt every
        // frame. There is no device state that can outlive the switch.
        //
        // LEAVING SMOOTHMESH still does. The smooth path issues a direct
        // DrawIndexedInstanced from these counts rather than an indirect draw,
        // so a stale count here draws stale geometry regardless of what the
        // buffers hold.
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

        // One pool for every LOD instead of a worst case each. The old figure was
        // maxMcCells * 15 PER LOD, which reserved 5 triangles for every cell of every
        // cascade at once — a bill the scene never actually presents, and the reason
        // raising maxMcCells for the near field was unaffordable. The governor keeps
        // the frame inside this number; see VramBudgetManager.
        //
        // THE BUDGET WINS over the explicit argument when it is set, because the
        // budget is the user's number and the argument is a caller default.
        // maxTotalSmoothVertices survives for callers with no config file
        // (core::Engine and the tests), and its old fallback -- maxMcCells * 15,
        // i.e. 60 MiB -- is what a large sphere was running out of.
        m_maxSmoothVertices = smoothPoolVertices();
        if (m_maxSmoothVertices == 0) {
            m_maxSmoothVertices = maxTotalSmoothVertices ? maxTotalSmoothVertices : maxMcCells * 15;
        }

        configureSmoothBudget();

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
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

        // No shell instance or shell argument buffers: the Cubes representation
        // lives in VoxelMeshCache's shell pool, and its draw arguments are the
        // per-chunk commands built in buildCachedShellCommands().
        for (uint32_t i = 0; i < svo::SVO_LEGACY_LODS; ++i) {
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

        // Two uint32 (active cells, vertices) per LEGACY cascade, so the
        // exact-demand pre-pass for each of them can be read back behind a
        // single synchronisation. Only the per-frame path uses this, and that
        // path meshes legacy cascades only -- see m_smoothMeshes.
        CUDA_CHECK(cuMemAlloc(&m_dExactCounts, svo::SVO_LEGACY_LODS * 2 * sizeof(uint32_t)));

        // =========================================================
        // 3. The scan pipeline's scratch is gone with the pipeline.
        //
        // It was sized for the WHOLE PAGE POOL -- maxPages * 32 * 32 columns of
        // marks, the same again of offsets, and a scan temp buffer to match --
        // because the per-frame pass marked every resident chunk at once. The
        // bake marks one job at a time, so its equivalent scratch is
        // maxChunksPerJob columns wide and lives in VoxelBakePipeline's job
        // slots, where it is measured in kilobytes rather than in megabytes per
        // thousand pages.
        // =========================================================

        // --- The persistent cache, if it was asked for ------------------------
        //
        // Last, and non-fatal on failure: the whole point of the flag is that a
        // machine which cannot share a second pool with CUDA still runs the
        // editor on the per-frame path. A false return from here would take the
        // voxel renderer down with it for a feature that is off by default.
        if (g_voxelCachedGeometry.asBool()) {
            bringUpGeometryCache();
        }

        return true;
    }

    // =======================================================================
    // THE POOLS ARE EXCLUSIVE, AND THIS IS WHERE THAT IS DECIDED
    //
    // Exactly one of the two is non-zero. Not a policy spread over the bake and
    // the draw: they both read it off the cache (VoxelMeshCache::poolVertices()
    // and shellPoolInstances()), so this function is the single statement of
    // "which representation is worth VRAM right now" and everything downstream
    // is a consequence of it.
    //
    // Sizes come from the config file rather than from constants, because the
    // right number is a property of the CARD. The old hardcoded pair was 480 MiB
    // of vertices and 32 MiB of instances, always both, which on a small card is
    // a cache that cannot hold a large sphere and on a large one is a cache that
    // needlessly refuses to grow.
    // =======================================================================
    // The per-frame smooth pool's capacity, in vertices. A vertex costs 64 bytes
    // here and not 60: mc.cu emits one 4-byte index per vertex and the index
    // pool is sized in lockstep with the vertex pool, so a budget divided by 60
    // would over-allocate by 7% in a place the user asked for an exact number.
    uint32_t VoxelRenderManager::smoothPoolVertices() const {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        constexpr uint64_t perVertex = kSmoothVertexStride + sizeof(uint32_t);
        const uint64_t bytes = (uint64_t)m_cacheBudget.smoothPoolMB * kMiB;
        return static_cast<uint32_t>(std::min<uint64_t>(bytes / perVertex, UINT32_MAX));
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

    // =======================================================================
    // THE SMOOTH POOL, RE-ALLOCATED
    //
    // ⚠️ THIS IS THE POOL A SCENE IS DRAWN FROM in SmoothMesh mode, not the
    // geometry cache. Whichever is bigger, this is the one that decides whether
    // a large sphere appears: VramBudgetManager coarsens and then culls chunks
    // to stay inside it, so exceeding it looks like a partially meshed object
    // rather than like an error.
    //
    // Same shape as the cache's rebuild and for the same reasons -- destroy the
    // CUDA imports first, ask for the buffers at the new size, re-import -- but
    // it is a separate function because it is a separate pool with a separate
    // lifetime: the cache goes away with r_voxelCachedGeometry and this never
    // does.
    // =======================================================================
    void VoxelRenderManager::rebuildSmoothPool() {
        m_smoothRebuildPending = false;
        if (!m_cuda || !m_rtManager) return;

        const uint32_t wanted = smoothPoolVertices();
        if (wanted == 0 || wanted == m_maxSmoothVertices) return;

        if (m_extMemSmoothVerts) { cuDestroyExternalMemory(m_extMemSmoothVerts); m_extMemSmoothVerts = nullptr; }
        if (m_extMemSmoothInds)  { cuDestroyExternalMemory(m_extMemSmoothInds);  m_extMemSmoothInds  = nullptr; }
        m_dSmoothVertexPool = 0;
        m_dSmoothIndexPool  = 0;

        m_maxSmoothVertices = wanted;

        renderer::bufferDesc vbDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, kSmoothVertexStride, true, true);
        renderer::bufferDesc ibDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, sizeof(uint32_t), true, true);

        // Same names, new descriptions: getPersistentBuffer retires the old
        // resources against the queue's fence and mints replacements.
        m_dxSmoothVertexPool = m_rtManager->getPersistentBuffer(vbDesc, "SmoothMeshVertexPool");
        m_dxSmoothIndexPool  = m_rtManager->getPersistentBuffer(ibDesc, "SmoothMeshIndexPool");

        if (!m_dxSmoothVertexPool || !m_dxSmoothIndexPool) {
            LOG_ERROR("[VoxelRenderManager] The smooth pool could not be re-created at {} MiB; "
                      "the smooth mesh will not draw until the budget is lowered.",
                      m_cacheBudget.smoothPoolMB);
            m_maxSmoothVertices = 0;
            return;
        }

        m_dSmoothVertexPool = m_cuda->importDx12Buffer(m_dxSmoothVertexPool->getSharedHandle(),
                                                       (size_t)m_maxSmoothVertices * kSmoothVertexStride, &m_extMemSmoothVerts);
        m_dSmoothIndexPool  = m_cuda->importDx12Buffer(m_dxSmoothIndexPool->getSharedHandle(),
                                                       (size_t)m_maxSmoothVertices * sizeof(uint32_t), &m_extMemSmoothInds);
        if (!m_dSmoothVertexPool || !m_dSmoothIndexPool) {
            LOG_ERROR("[VoxelRenderManager] CUDA could not import the resized smooth pool.");
            m_maxSmoothVertices = 0;
            return;
        }

        // The counts BEFORE the buffers would be read again. These are what the
        // draw pass issues DrawIndexedInstanced from, and they describe ranges
        // in a resource that no longer exists -- extractSmoothMesh() rewrites
        // them later in this same tick, but a count left standing across the
        // gap is a draw out of a freed buffer.
        for (uint32_t lod = 0; lod < svo::SVO_LEGACY_LODS; ++lod) {
            m_smoothMeshes[lod]     = {};
            m_smoothPoolOffset[lod] = 0;
        }

        configureSmoothBudget();
    }

    void VoxelRenderManager::cachePoolSizes(uint32_t& vertices, uint32_t& shellInstances) const {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        vertices       = 0;
        shellInstances = 0;

        if (m_renderMode == core::VoxelRenderMode::Cubes) {
            const uint64_t bytes = (uint64_t)m_cacheBudget.cubesPoolMB * kMiB;
            shellInstances = static_cast<uint32_t>(std::min<uint64_t>(bytes / VoxelMeshCache::kShellStride, UINT32_MAX));
        } else {
            const uint64_t bytes = (uint64_t)m_cacheBudget.meshPoolMB * kMiB;
            vertices = static_cast<uint32_t>(std::min<uint64_t>(bytes / VoxelMeshCache::kVertexStride, UINT32_MAX));
        }
    }

    bool VoxelRenderManager::bringUpGeometryCache() {
        if (m_cacheEnabled) return true;
        if (!m_cuda || !m_svo || !m_device || !m_rtManager) return false;

        uint32_t poolVertices = 0, poolShells = 0;
        cachePoolSizes(poolVertices, poolShells);

        if (!m_meshCache.initialize(m_cuda, m_rtManager, poolVertices, poolShells)) {
            LOG_WARN("[VoxelRenderManager] r_voxelCachedGeometry is on but the cache pool could not "
                     "be shared with CUDA. Running on the per-frame path.");
            return false;
        }

        svo::VoxelBakeConfig bakeConfig;   // defaults; see VoxelBakeConfig
        // ...except the queue depth, which is a hardware policy and lives in the
        // engine config beside the pool sizes. It sizes per-slot device scratch,
        // so it has to be in hand HERE rather than pushed in afterwards.
        bakeConfig.maxJobsInFlight = m_cacheBudget.maxInFlightBakes;
        if (!m_bakePipeline.initialize(m_cuda, m_svo, &m_meshCache, bakeConfig)) {
            LOG_WARN("[VoxelRenderManager] the bake pipeline refused to start; cache disabled.");
            m_meshCache.destroy();
            return false;
        }

        // ══ ONE INDIRECT COMMAND PER DRAWN UNIT, SIZED PER CASCADE ═════════
        //
        // buildDrawLists() emits at most one command per drawn UNIT per
        // cascade, and a unit at cascade l is a GROUP of 2^l chunks -- so the
        // ceiling is that cascade's group count, not the chunk grid. They
        // differ by 8x per level.
        //
        // ⚠️ AND THAT IS WHAT MAKES ELEVEN CASCADES CHEAPER THAN THREE WAS. The
        // old sizing gave every cascade the whole grid (327,680 commands on the
        // editor's world) on the argument that a chunk is only ever in one
        // cascade's list -- true, and an argument for the SUM being bounded by
        // the grid, not for each buffer being. Three such buffers were 3x the
        // ceiling they needed; eleven would have been 11x. Per-cascade sizing
        // makes the whole chain add up to ~1.15x one grid:
        //
        //   editor world, 128x20x128 chunks, DrawIndirectArgs at 16 B, 2 slots
        //     before  3 cascades x 327,680 =   983,040 cmds = 30.0 MiB (mesh)
        //     after  11 cascades, summed   =   374,861 cmds = 11.4 MiB
        //
        // m_maxChunkCommands stays the LOD0 figure because it is what every
        // packing loop clamps against, and cascade 0 is the one that can
        // actually reach it.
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

        // Only when there IS a shell pool. Reading dxShellPool() unconditionally
        // was safe only while the pool was always allocated; in mesh mode it is
        // null and this is a dereference of it.
        if (m_meshCache.dxShellPool()) {
            m_shellPoolSrvIdx = m_device->getRegistry()->allocate();
            m_device->getRegistry()->createSrvBuffer(m_device->getNativeDevice(),
                m_meshCache.dxShellPool()->getNative(),
                m_meshCache.shellPoolInstances(), sizeof(renderer::ShellInstance), m_shellPoolSrvIdx);
        }

        if (!ok) {
            LOG_WARN("[VoxelRenderManager] the indirect command buffers could not be shared; cache disabled.");
            tearDownGeometryCache();
            return false;
        }

        m_cacheEnabled = true;

        // Nothing has been reconciled against the page table yet, and the cache
        // that was just built is empty. The change queue holds only what has
        // happened SINCE the last drain, so it cannot re-announce the world --
        // ask SvoManager for the whole thing once. Without this a rebuilt cache
        // stays empty until something faults a chunk in, i.e. until the user
        // moves, which is not the same as until they look.
        m_svo->requestDensityRescan();

        LOG_INFO("[VoxelRenderManager] Geometry cache ON, mode {}: {} vertices ({} MiB mesh) / "
                 "{} instances ({} MiB cubes). One pool, never both.",
                 core::kVoxelRenderModeNames[static_cast<uint32_t>(m_renderMode)],
                 poolVertices, poolVertices ? m_cacheBudget.meshPoolMB : 0u,
                 poolShells,   poolShells   ? m_cacheBudget.cubesPoolMB : 0u);
        return true;
    }

    void VoxelRenderManager::tearDownGeometryCache() {
        // The bake first and synchronously: it holds blocks in flight, and
        // destroy() drains its stream. Freeing the pool underneath a job in
        // flight is the one ordering here that cannot be got wrong twice.
        m_bakePipeline.destroy();
        m_meshCache.destroy();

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

    // =======================================================================
    // THE REBUILD
    //
    // Phase 6's answer, and it is the developer's from shift 6: RESIZE BY
    // RE-ALLOCATING. Destroy the pool, build a new one at the new size, and let
    // the bake re-populate it from the page table. No migration, no online
    // compactor, no attempt to preserve blocks across the move.
    //
    // That is not laziness. A compactor would have to relocate live blocks while
    // command lists name them, i.e. the one thing the cache's safety rule
    // forbids -- and the whole cache is derived data that costs a few frames of
    // baking to reproduce. The user pays a visible re-fill for a control they
    // touch approximately never.
    //
    // WHY IT HAPPENS HERE AND NOT WHERE THE SETTING CHANGES. This frees DX12
    // buffers imported by CUDA. Doing it inside setRenderMode() -- which is
    // called from the middle of the sim tick -- or from an ImGui callback would
    // free them while the frame that reads them is being recorded. The top of
    // updateGeometryCache() is the point the editor already treats as the
    // cache's frame boundary and the one place with the fence pair in hand.
    // =======================================================================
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

        // ⚠️ THE QUEUE DEPTH IS NOT A POOL AND MUST NOT SCHEDULE A REBUILD.
        // Nothing about it invalidates a cached block, so routing it through
        // m_cacheRebuildPending would drop every chunk in the pool and re-bake
        // the world because the user asked for the world to be baked FASTER.
        // The pipeline reallocates its own scratch in place; the cost is one
        // drain, which is why it is here and not in the frame path.
        if (bakesChanged && m_cacheEnabled) {
            m_bakePipeline.setMaxJobsInFlight(m_cacheBudget.maxInFlightBakes);
        }

        // Before initialize() there is nothing to rebuild and the values are
        // simply what the first bring-up will use. This is the startup path: the
        // editor reads the config file and sets it before the renderer is up, so
        // each pool is allocated once, at the right size.
        if (cacheChanged  && m_cacheEnabled)         m_cacheRebuildPending  = true;
        if (smoothChanged && m_maxSmoothVertices > 0) m_smoothRebuildPending = true;
    }

    void VoxelRenderManager::updateGeometryCache(uint64_t frameFenceValue, uint64_t completedFenceValue) {
        // FIRST, before anything reads the pools. A pending rebuild means the
        // budget or the render mode changed since the last tick; see
        // rebuildGeometryCache() for why they are serviced here and not there.
        //
        // The smooth pool is not the cache and is rebuilt even when the cache is
        // off -- hence above the early-out rather than below it.
        if (m_smoothRebuildPending) rebuildSmoothPool();
        if (m_cacheRebuildPending)  rebuildGeometryCache();

        if (!m_cacheEnabled) return;

        if (m_dataReady) primeCacheFromNewDensity();

        m_bakePipeline.update(frameFenceValue, completedFenceValue);
    }

    // =======================================================================
    // PRIMING: THE DENSITY NOTHING ANNOUNCED
    //
    // Priming is not invalidation and does not replace it. Edits arrive through
    // RockModifierSystem's chunks-changed callback (invalidateCachedChunks).
    // This covers density that no edit made: terrain voxelised before the first
    // tick, a scene loaded with rocks in it, a chunk VoxelStreamer just asked
    // the pager to fault in. In a world that comes up empty, that is all of it.
    //
    // ══ IT USED TO WALK THE WHOLE GRID, ON A getTableVersion() MISMATCH ══════
    //
    // Which was right while the version meant "a page was allocated or freed" --
    // rare, a few times a second, and a scan that ran on the frames where the
    // answer could have changed. Under the pager the version ALSO moves every
    // time a chunk enters or leaves an arena slot, which is dozens of times per
    // frame, so the condition was true every frame and a 256x128x256 world
    // walked eight million entries to find the forty that mattered.
    //
    // Worse than the cost was what it did with them: every resident chunk was
    // re-invalidated on every pass, and with the halo that turned 2048 resident
    // chunks into 29,000 dirty ones, growing, against a bake managing 64 a
    // frame. The queue never drained and the arena spent the session serving
    // bakes for geometry the cache already held.
    //
    // Shift 15 fixed the second half by skipping chunks whose record was already
    // Resident. This fixes the first: SvoManager now hands over exactly the
    // chunks that GAINED density, an eviction contributes nothing to that list,
    // and there is no scan at all on a normal frame.
    //
    // ⚠️ THE GENERATION BUMP IS WHY THE THREE SKIPS BELOW MATTER. invalidateChunk()
    // supersedes any job already carrying the chunk (rule 2), so announcing a
    // chunk that is already queued or already in flight does not merely waste a
    // lookup -- it throws away the bake that was about to finish and starts
    // again. Under a full arena, where a chunk can be faulted in every few
    // frames, that is a chunk that is perpetually one tick away from having
    // geometry and never gets it.
    // =======================================================================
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
                    // Only chunks that HAVE density. invalidateAll() would queue
                    // the whole grid, and in a world that comes up empty -- the
                    // editor's default -- that is every chunk in it, none of
                    // which can produce geometry. The bake would then spend its
                    // first minutes measuring air, each job dragging its halo
                    // in behind it.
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
            //    density it left with -- decoded from its bitstream, or
            //    regenerated byte for byte, which RegeneratedEditTest asserts
            //    against the whole page. Its cached geometry is therefore still
            //    correct and re-baking it would produce identical vertices.
            //
            //    Stale is NOT skipped: a stale record is one an edit really did
            //    invalidate, and it is owed a re-bake.
            const auto existing = m_meshCache.records().find(macroIdx);
            if (existing != m_meshCache.records().end() &&
                (existing->second.state == ChunkMeshState::Resident ||
                 existing->second.state == ChunkMeshState::Baking)) {
                continue;
            }

            // 4. Already baked, and it baked to NOTHING -- which skip 3 cannot
            //    see, because publish() erases the record of a chunk with no
            //    blocks. Without this, every air and every solid chunk in the
            //    world is announced-and-re-queued on each arena fault-in, each
            //    dragging its seven-neighbour halo in behind it, and the bake
            //    spends its throughput re-measuring air.
            //
            //    ⚠️ THIS IS THE SKIP THAT DECIDES WHETHER THE BACKLOG DRAINS AT
            //    ALL. Measured on the editor's own scene: without it, 45,656
            //    LOD0 bakes over 5,000 frames produced 653 chunks of geometry
            //    and the dirty set sat at ~25,000 indefinitely. The generation
            //    is what keeps it honest -- an edit bumps it and the entry stops
            //    matching, so a chunk that has become solid rock is re-baked.
            if (m_meshCache.isKnownEmptyAt(macroIdx, m_bakePipeline.generationOf(macroIdx))) continue;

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

    // =======================================================================
    // THE ONE PREDICATE THAT DECIDES WHETHER THE PER-FRAME MESHER RUNS
    //
    // Deliberately the SAME question the draw pass asks, and it has to stay
    // that way. If the cache draws while extractSmoothMesh() also runs, the
    // world is meshed twice and both copies are rasterised into the same
    // depth buffer -- coplanar triangles from two independent runs of the same
    // marching-cubes pass, i.e. z-fighting over the entire surface. If neither
    // runs, the world is empty. So the answer is computed once per frame, in
    // extractRenderData(), after the commands are packed and before the
    // extraction is skipped, and both readers take it from here.
    //
    // The mesh pool has to exist as well as the commands. In Cubes mode the
    // cache allocates no vertex pool at all (cachePoolSizes), so the draw lists
    // are empty and the counts are zero -- but a future caller that reached the
    // VB address anyway would get the null pool's address, which is 0.
    // =======================================================================
    bool VoxelRenderManager::hasCachedMesh() const {
        if (!isCachedGeometryPreferred()) return false;
        if (!m_meshCache.dxPool()) return false;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if (m_meshCmdCount[m_frameSlot][lod] > 0) return true;
        }
        return false;
    }

    D3D12_GPU_VIRTUAL_ADDRESS VoxelRenderManager::getCachedMeshVB() const {
        rhi::gpuBuffer* pool = m_meshCache.dxPool();
        return pool ? pool->getGpuAddress() : 0;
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
        const uint32_t reported = std::min<uint32_t>(
            svo::SVO_MAX_LODS, core::GeometryCacheMetrics::kCascades);
        for (uint32_t lod = 0; lod < reported; ++lod) {
            m.shellCommands[lod]  = m_shellCmdCount[m_frameSlot][lod];
            m.drawnInstances[lod] = m_meshCache.drawnInstances(lod);
            m.meshCommands[lod]   = m_meshCmdCount[m_frameSlot][lod];
            m.drawnVertices[lod]  = m_meshCache.drawnVertices(lod);
        }
        return m;
    }

    // =======================================================================
    // THE TREEMAP'S INPUT
    //
    // One entry per ALLOCATED block, which is why this is a flatten and not a
    // copy: a chunk holds up to SVO_MAX_LODS meshes and as many shells, they
    // are separately sized and separately evictable, and the panel's whole
    // claim is that a rectangle's area is a block's VRAM. Emitting a per-chunk
    // total instead would draw a map of something the allocator does not have.
    //
    // Invalid blocks are skipped rather than emitted with zero bytes: a chunk
    // whose LOD0 was evicted has a hole in its `lod` array, and a zero-area
    // cell is a row in the tooltip list that can never be hovered.
    // =======================================================================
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

        const auto& records = m_meshCache.records();
        out.reserve(records.size() * 2);

        for (const auto& [macroIdx, rec] : records) {
            const auto emit = [&](const memory::MeshBlockAlloc& block, uint32_t lod, bool shell) {
                if (!block.valid()) return;
                const uint64_t stride = shell ? VoxelMeshCache::kShellStride : VoxelMeshCache::kVertexStride;

                core::GeometryCacheBlock b;
                b.macroIdx   = macroIdx;
                b.cx         = rec.cx;
                b.cy         = rec.cy;
                b.cz         = rec.cz;
                b.lod        = static_cast<uint8_t>(lod);
                b.shell      = shell;
                b.elements   = block.vertexCount;
                b.capacity   = block.capacity;
                b.bytes      = static_cast<uint64_t>(block.capacity) * stride;
                b.usedBytes  = static_cast<uint64_t>(block.vertexCount) * stride;
                b.state      = static_cast<core::GeometryCacheState>(rec.state);
                b.generation = rec.generation;
                out.push_back(b);
            };

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                emit(rec.lod[lod], lod, false);
                emit(rec.shell[lod], lod, true);
            }
        }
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
                if (m_shellCmdStaging.size() >= m_lodCommandCapacity[lod]) {
                    // The CASCADE'S GROUP COUNT bounds this, not the chunk grid
                    // -- a cascade draws groups, and its buffer is sized for
                    // exactly as many as it has. Overflowing therefore means the
                    // record table holds more units than the world has at that
                    // cascade: a leak, not a scene that got big. Say so once
                    // rather than truncating silently into a partial world.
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

    // =======================================================================
    // THE CACHED MESH DRAW LIST
    //
    // The mesh half of the step-3 draw rewire, and the half that never landed
    // with the Cubes one: until now buildDrawLists() filled m_drawLists every
    // frame and nothing read them, so a SmoothMesh scene paid for a cache it
    // did not draw from and re-meshed the visible world anyway.
    //
    // Structurally simpler than the Cubes equivalent because a cached mesh
    // block is drawn NON-INDEXED. mc_shell_generate_kernel stopped writing
    // identity indices (voxelMeshCache.h says why), so a block is exactly
    // "vertexCount vertices starting at firstVertex" -- which is what
    // D3D12_DRAW_ARGUMENTS says natively, through the input assembler, with no
    // root constant and no per-chunk binding. One ExecuteIndirect per LOD over
    // one vertex buffer view covering the whole pool.
    //
    // Per LOD for the same reason the Cubes path is: getWorldMatrix(lod) folds
    // 2^lod into the scale and the vertices are in that LOD's grid space.
    // =======================================================================
    void VoxelRenderManager::buildCachedMeshCommands(CUstream stream) {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) m_meshCmdCount[m_frameSlot][lod] = 0;
        if (!m_cacheEnabled) return;

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            const std::vector<MeshDrawItem>& items = m_meshCache.drawList(lod);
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
            m_meshCache.clear();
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

        // ══ THE BANDS THE PAGEID FEEDBACK PASS ASKS ITS QUESTION IN ══════════
        //
        // Published here, unconditionally, and NOT inside the `m_cacheEnabled`
        // block below where m_meshLodBlend is filled. The feedback pass runs
        // whenever a pager is attached, which is not the same condition -- and a
        // pass that read zeroed bands would report every visible chunk as LOD0
        // and the histogram would be a single bar that always looked right.
        //
        // In WORLD units, converted once, for the same reason the blend's
        // boundaries are: buildDrawLists() thinks in LOD0 voxels and a shader
        // thinks in metres, and this multiply is the only seam between them.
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
            render::VoxelMeshCache::CoarseDrawGrid coarseGrid;
            coarseGrid.gridX = m_svo->getGridX();
            coarseGrid.gridY = m_svo->getGridY();
            coarseGrid.gridZ = m_svo->getGridZ();

            // ⚠️ LABELLING ONLY. The descent must not read this -- see
            // CoarseDrawGrid::layers. It decides which draws are coloured as a
            // baked layer's and which as live CSG, and nothing else.
            coarseGrid.layers = m_voxelLayers;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                coarseGrid.coarse[lod] = m_svo->samplingFor(lod).coarse;
            }

            m_meshCache.buildDrawLists(camVoxX, camVoxY, camVoxZ,
                                       config.lodMinDist, config.lodMaxDist, config.lodBlendVoxels,
                                       coarseGrid);

            buildCachedShellCommands(stream);
            buildCachedMeshCommands(stream);

            // The grouping and the band edges, resolved HERE rather than in the
            // draw pass. The pass runs later in the frame against a camera that
            // has not moved, but the cache's lists have already been packed into
            // command buffers by then -- so re-deriving the split there would be
            // a second answer to a question that has already been answered, and
            // the two would agree only by luck.
            //
            // Voxels to world units in one place: buildDrawLists() works in LOD0
            // voxels and PSMainMesh works in view depth, and this multiply is
            // the seam between them.
            const float toWorld = worldConfig.getVoxelSizeX();
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                MeshLodBlend blend;
                blend.solidCount   = m_meshCache.drawSolidCount(lod);
                blend.fadeOutCount = m_meshCache.drawFadeOutCount(lod);
                blend.fadeInCount  = m_meshCache.drawFadeInCount(lod);
                blend.halfWidth    = config.lodBlendVoxels * toWorld;

                // The solid group's three sub-runs, for the debug view. Read
                // even when it is off: they cost three loads and keep the pass
                // from having to ask the cache anything of its own.
                blend.proceduralCount = m_meshCache.drawProceduralCount(lod);
                blend.layerCount      = m_meshCache.drawLayerCount(lod);
                blend.fallbackCount   = m_meshCache.drawFallbackCount(lod);

                // This LOD's outer edge, and the outer edge of the LOD one
                // finer -- which is the SAME boundary its partner group is
                // fading across. Reading it from lodMaxDist on both sides rather
                // than from lodMinDist on one is deliberate: the bands are
                // authored as touching pairs and nothing enforces that
                // lodMinDist[n] == lodMaxDist[n-1], so taking both numbers from
                // one array is what makes the two halves of a fade agree even
                // when the bands are set carelessly.
                blend.fadeOutBoundary = config.lodMaxDist[lod] * toWorld;
                blend.fadeInBoundary  = (lod > 0 ? config.lodMaxDist[lod - 1] : 0.0f) * toWorld;

                m_meshLodBlend[lod] = blend;
            }

            // ══ THE BAKE'S NEAR FIELD IS THE DRAW'S LOD0/LOD1 BANDS ═══════════
            //
            // Set from the SAME table the draw lists were just built from, and
            // that identity is the whole point rather than a convenience. The
            // near field is defined as "the chunks the bands want drawn at LOD0
            // or LOD1", so a chunk that the renderer is about to ask for at full
            // detail is exactly a chunk the scheduler puts ahead of the distant
            // LOD2 background. A second, separately-tuned radius could disagree
            // with the bands, and the way it would disagree is the failure this
            // exists to fix: chunks drawn at a cascade nothing is baking.
            //
            // One frame behind updateGeometryCache(), which ticked the bake
            // earlier this frame. That is a camera-motion delta, not a
            // discrepancy -- the radius is a policy, and the tick that reads it
            // reads the eye position of its own frame.
            m_bakePipeline.setNearFieldRadius(config.lodMaxDist[1] * toWorld);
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
        // 2. THE CUBES WALK IS GONE
        //
        // A loop over the three LODs used to extract shell instances for the
        // whole visible world every frame -- a CUDA graph at LOD2, a direct
        // kernel at LOD0/LOD1 -- into double-buffered instance buffers. The
        // Cubes representation is now baked per chunk by VoxelBakePipeline into
        // VoxelMeshCache's shell pool, and the draw reads that.
        //
        // The mutual exclusion the old loop enforced has moved with it. It used
        // to matter here because extraction and drawing were the same decision:
        // if both representations were built, both were drawn, and cubes
        // z-fought the smooth surface along every face. Now the cache holds the
        // cubes whether or not they are drawn, and IndirectVoxelPass picks one
        // representation per frame -- the smooth mesh wins when it is enabled.
        // Building both is no longer a bug, so nothing here has to prevent it.
        // =========================================================

        // =========================================================
        // 3. Smooth mesh (Marching Cubes), governed by the VRAM budget
        //
        // Deliberately outside the LOD loop: which LOD a chunk ends up at is a
        // global decision now, not a per-cascade one, so the estimate for every
        // cascade has to be on the table before any of them is dispatched.
        //
        // ── AND IT ONLY RUNS WHEN THE CACHE HAS NOTHING TO DRAW ──────────────
        //
        // This is the deprecation of the per-frame path for static terrain, and
        // it is a skip rather than a deletion on purpose. The Cubes half of the
        // rewire was sequenced the same way: cache, draw, and only then (commit
        // 6bb31e1, a shift later) delete the extraction it replaced. What the
        // skip buys is the whole point of the cache -- a world that is not
        // changing is meshed once and drawn from memory, instead of being
        // re-meshed from density 60 times a second.
        //
        // What the KEPT code buys is the two cases the cache cannot serve:
        //
        //   * A cold or disabled cache. hasCachedMesh() is false until the bake
        //     has published something, so a freshly loaded world draws through
        //     this path for the frames it takes to fill the pool rather than
        //     showing nothing at all.
        //   * The A/B toggle. r_voxelCachedGeometry off routes back here live,
        //     which is the only runtime comparison this path has ever had --
        //     SESSION_HANDOFF §4a is explicit that it must not be taken away.
        //
        // Never BOTH in one frame. Two independent runs of the same marching
        // cubes pass produce coplanar triangles, so drawing both is not a
        // doubled cost with a correct picture; it is z-fighting across every
        // surface in the world.
        // =========================================================
        if (hasCachedMesh()) {
            // The counts the draw pass reads through hasSmoothMesh() are the
            // authoritative "draw nothing" for the per-frame path -- it issues a
            // direct DrawIndexedInstanced from them, so leaving last frame's
            // values here would draw a stale mesh underneath the cached one.
            // The pool's contents are left alone: nothing reads them at count 0,
            // and a memset of a 256 MiB pool per frame is not free.
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_smoothMeshes[lod] = {};
            }
        } else {
            extractSmoothMesh(camVoxX, camVoxY, camVoxZ, config, stream);
        }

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
        //
        // ⚠️ COMPRESSED SAMPLES AS AIR TOO, and it used to fall through the
        // bottom of this as "a resident page". It is not one -- it is the state
        // for density that exists and is NOT in the pool, and svoSentinelDensity()
        // answers 0 for it exactly as it does for EMPTY.
        //
        // Getting it wrong made a compressed chunk a candidate every frame, and
        // a candidate compressed chunk is a wall: the extraction kernel sees a
        // sentinel, takes its uniform fast path, reads its own density as air and
        // its solid neighbour's as rock, and meshes the boundary between them.
        // A chunk-sized box face, standing in mid-air, at the edge of whatever
        // the arena happens to be holding -- and it moves as the arena churns,
        // which is what makes it read as a mesher bug rather than as a residency
        // one. Classified as air it behaves exactly as EMPTY does, which is what
        // the device already does with it.
        auto uniformClass = [](uint32_t state) -> int {
            // Every PENDING state classifies as air, for the reason above and
            // for one more: what makes COMPRESSED dangerous here is that it
            // answers 0 on the device while reading as "has density" on the
            // host, and SVO_PAGE_L2_AVAILABLE is the same shape exactly. Naming
            // the states individually is what let the first one be missed, so
            // the predicate is asked instead.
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

            // ⚠️ CLAMPED TO THE COARSEST LEGACY CASCADE, BECAUSE THIS PATH HAS
            // NO OTHER. extractSmoothMesh() reads per-chunk mip pages off the
            // shared page table; cascade 3 and deeper exist only as coarse
            // GROUPS and have no per-chunk page to read. A chunk whose band is
            // deeper is therefore meshed at the coarsest cascade this path can
            // express, which is what it did before the chain was deepened and
            // is the direction that draws too much detail rather than none.
            //
            // The cached-geometry path has no such clamp and is where the deep
            // cascades actually pay -- see VoxelMeshCache::buildDrawLists().
            desiredLod = std::min(desiredLod, svo::SVO_LEGACY_LODS - 1u);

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
                // ⚠️ NO PLUG ON THE PER-FRAME PATH. It meshes out of the
                // parallel per-chunk mip pools, which are a second VIEW of
                // cascade 0 rather than cascades of their own, so a chain here
                // would have the walk ask cascade 0 whether cascade 0 is
                // resident -- the same trap the scout paid for in §0.17.5. The
                // path is also re-meshed from scratch every frame out of an
                // already-resident world, so there is no eviction for a plug to
                // cover. Rule 4 lives on the CACHED path.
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

} // namespace compute::render