#include "voxelRenderManager.h"
#include "core/logger.h"
#include <cstddef> 
#include <vector>
#include <cmath>
#include <algorithm>

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/debug/dumpIntermediateBuffers.h"

namespace compute::render {

    bool VoxelRenderManager::initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells) {
        m_cuda = cuda;
        m_svo  = svo;
        m_meshBuilder = meshBuilder;
        m_maxTiles = maxTiles;
        m_maxShellVoxels = maxShellVoxels;
        m_maxMcCells     = maxMcCells;

        // Worst case per MC cell: 5 triangles = 15 vertices. This must be derived from
        // the MC cell budget, NOT from maxShellVoxels — the two are decoupled so the
        // classic-cube capacity can grow without dragging 60-byte vertices along.
        m_maxSmoothVertices = maxMcCells * 15;

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            "shaders/render.ptx|extract_shell_voxels_lod_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel", // [NEW] Warm up the new kernel
            "shaders/render.ptx|clamp_count_kernel"           // [FIX] Clamp for indirect counters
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

            // Buffers for the smooth mesh (DX12 + CUDA interop)
            renderer::bufferDesc vbDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, 60, true, true);
            renderer::bufferDesc ibDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, 4, true, true);
            
            m_dxSmoothVertices[i] = rtManager->getPersistentBuffer(vbDesc, ("SmoothMeshVB_LOD" + std::to_string(i)).c_str());
            m_dxSmoothIndices[i]  = rtManager->getPersistentBuffer(ibDesc, ("SmoothMeshIB_LOD" + std::to_string(i)).c_str());

            m_dSmoothVertices[i] = m_cuda->importDx12Buffer(m_dxSmoothVertices[i]->getSharedHandle(), m_maxSmoothVertices * 60, &m_extMemSmoothVerts[i]);
            m_dSmoothIndices[i]  = m_cuda->importDx12Buffer(m_dxSmoothIndices[i]->getSharedHandle(), m_maxSmoothVertices * 4, &m_extMemSmoothInds[i]);
        }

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

        return true;
    }

    void VoxelRenderManager::destroy() {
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

            if (m_extMemSmoothVerts[i]) { cuDestroyExternalMemory(m_extMemSmoothVerts[i]); m_extMemSmoothVerts[i] = nullptr; }
            if (m_extMemSmoothInds[i])  { cuDestroyExternalMemory(m_extMemSmoothInds[i]);  m_extMemSmoothInds[i] = nullptr; }

            m_dMcIndirectArgs[i] = 0; m_dMcCells[i] = 0;
            m_dSmoothVertices[i] = 0; m_dSmoothIndices[i] = 0;
        }

        m_dPatchIndexBuffer = 0;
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

        // =========================================================
        // 1. Extract the tiles (2.5D landscape)
        // =========================================================
        CUdeviceptr tileCountPtr = m_dTileIndirectArgs[m_frameSlot] + offsetof(renderer::DrawIndexedIndirectArgs, InstanceCount);
        CUDA_CHECK(cuMemsetD32Async(tileCountPtr, 0, 1, stream));
        uint32_t tileGridX = (gridX + 15) / 16;
        uint32_t tileGridZ = (gridZ + 15) / 16;
        m_cuda->launchKernel("shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            tileGridX, tileGridZ, 1,  16, 16, 1,  stream,
            gridX, gridY, gridZ,
            m_svo->getPageTable(), m_dTileIndirectArgs[m_frameSlot], m_dTileInstances[m_frameSlot], m_maxTiles
        );
        m_cuda->launchKernel("shaders/render.ptx|clamp_count_kernel", 1, 1, 1,  1, 1, 1,  stream,
            tileCountPtr, m_maxTiles);

        // =========================================================
        // 2. Walk all LODs
        // =========================================================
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
            if (config.buildClassicVoxels) {
                CUdeviceptr shellCountPtr = m_dShellIndirectArgs[m_frameSlot][lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount);
                CUDA_CHECK(cuMemsetD32Async(shellCountPtr, 0, 1, stream));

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

            // --- PIPELINE 2: SMOOTH MESH (MARCHING CUBES) ---
            if (m_meshBuilder && config.buildSmoothMesh) {
                CUdeviceptr mcCountPtr = m_dMcIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount);
                CUDA_CHECK(cuMemsetD32Async(mcCountPtr, 0, 1, stream));

                // Always use the direct kernel (KISS). It rejects empty chunks in O(1).
                m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                    launchGridX, launchGridY, launchGridZ,  blockX, blockY, 1,  stream, 
                    m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                    gridX, gridY, gridZ, lodDim,
                    camVoxX, camVoxY, camVoxZ, minDist, maxDist,
                    startX, startY, startZ, 
                    m_dMcIndirectArgs[lod], m_dMcCells[lod], m_maxMcCells
                );

                // [FIX] Clamp before the readback: generateMesh must not read cells
                // beyond the actually written range of the buffer.
                m_cuda->launchKernel("shaders/render.ptx|clamp_count_kernel", 1, 1, 1,  1, 1, 1,  stream,
                    mcCountPtr, m_maxMcCells);

                uint32_t mcCellCount = 0;
                cuMemcpyDtoHAsync(&mcCellCount, mcCountPtr, sizeof(uint32_t), stream);
                cuStreamSynchronize(stream);
                mcCellCount = std::min(mcCellCount, m_maxMcCells); // CPU-side safety net

                if (mcCellCount > 0) {
                    m_smoothMeshes[lod] = m_meshBuilder->generateMesh(
                        m_dMcCells[lod], mcCellCount, 
                        m_dSmoothVertices[lod], m_dSmoothIndices[lod], m_maxSmoothVertices,
                        m_svo, lod, stream
                    );
                } else {
                    m_smoothMeshes[lod] = {}; 
                }
            }
        }
        m_dataReady = true;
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