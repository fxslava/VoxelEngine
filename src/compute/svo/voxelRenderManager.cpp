#include "voxelRenderManager.h"
#include "core/logger.h"
#include <cstddef> 
#include <vector>
#include <cmath>
#include <algorithm>

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/debug/dumpIntermediateBuffers.h"

namespace compute::render {

    bool VoxelRenderManager::initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels) {
        m_cuda = cuda;
        m_svo  = svo;
        m_meshBuilder = meshBuilder; 
        m_maxTiles = maxTiles;
        m_maxShellVoxels = maxShellVoxels;
        
        // [FIX] Максимум вершин: 1 воксель = 5 треугольников = 15 вершин!
        m_maxSmoothVertices = maxShellVoxels * 15; 

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            "shaders/render.ptx|extract_shell_voxels_lod_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel" // [NEW] Прогреваем новое ядро
        });

        // =========================================================
        // 1. Инициализация Тайлов (Без изменений)
        // =========================================================
        renderer::bufferDesc tileArgDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndexedIndirectArgs), true, true);
        m_dxTileArgs = rtManager->getPersistentBuffer(tileArgDesc, "TileIndirectArgs");
        
        renderer::bufferDesc tileInstDesc = renderer::bufferDesc::structured(maxTiles, sizeof(renderer::TileInstance), true, true);
        m_dxTileInstances = rtManager->getPersistentBuffer(tileInstDesc, "TileInstances");

        m_tileSrvIdx = device->getRegistry()->allocate();
        device->getRegistry()->createSrvBuffer(device->getNativeDevice(), m_dxTileInstances->getNative(), maxTiles, sizeof(renderer::TileInstance), m_tileSrvIdx);

        m_dTileIndirectArgs = m_cuda->importDx12Buffer(m_dxTileArgs->getSharedHandle(), sizeof(renderer::DrawIndexedIndirectArgs), &m_extMemTileArgs);
        m_dTileInstances    = m_cuda->importDx12Buffer(m_dxTileInstances->getSharedHandle(), maxTiles * sizeof(renderer::TileInstance), &m_extMemTileInst);

        renderer::DrawIndexedIndirectArgs tileArgsInit = { 5766, 0, 0, 0, 0 }; 
        CUDA_CHECK(cuMemcpyHtoD(m_dTileIndirectArgs, &tileArgsInit, sizeof(renderer::DrawIndexedIndirectArgs)));

        // =========================================================
        // 1.5. Генерация Index Buffer для патча 32x32 (Без изменений)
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

        renderer::bufferDesc patchIbDesc = renderer::bufferDesc::structured(patchIndices.size(), sizeof(uint32_t), true, true);
        m_dxPatchIndexBuffer = rtManager->getPersistentBuffer(patchIbDesc, "PatchIndexBuffer");
        m_dPatchIndexBuffer = m_cuda->importDx12Buffer(m_dxPatchIndexBuffer->getSharedHandle(), patchIndices.size() * sizeof(uint32_t), &m_extMemPatchIndex);
        CUDA_CHECK(cuMemcpyHtoD(m_dPatchIndexBuffer, patchIndices.data(), patchIndices.size() * sizeof(uint32_t)));

        m_patchIbView.BufferLocation = m_dxPatchIndexBuffer->getGpuAddress();
        m_patchIbView.SizeInBytes = static_cast<UINT>(patchIndices.size() * sizeof(uint32_t));
        m_patchIbView.Format = DXGI_FORMAT_R32_UINT;

        // =========================================================
        // 2. Инициализация Вокселей-оболочек (Shells) и MC Ячеек
        // =========================================================
        renderer::bufferDesc shellArgDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndirectArgs), true, true);

        for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
            // Классические воксели
            m_dxShellArgs[i] = rtManager->getPersistentBuffer(shellArgDesc, ("ShellIndirectArgs_LOD" + std::to_string(i)).c_str());
            renderer::bufferDesc shellInstDesc = renderer::bufferDesc::structured(maxShellVoxels, sizeof(renderer::ShellInstance), true, true);
            m_dxShellInstances[i] = rtManager->getPersistentBuffer(shellInstDesc, ("ShellInstances_LOD" + std::to_string(i)).c_str());

            m_shellSrvIdx[i] = device->getRegistry()->allocate();
            device->getRegistry()->createSrvBuffer(device->getNativeDevice(), m_dxShellInstances[i]->getNative(), maxShellVoxels, sizeof(renderer::ShellInstance), m_shellSrvIdx[i]);

            m_dShellIndirectArgs[i] = m_cuda->importDx12Buffer(m_dxShellArgs[i]->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemShellArgs[i]);
            m_dShellInstances[i]    = m_cuda->importDx12Buffer(m_dxShellInstances[i]->getSharedHandle(), maxShellVoxels * sizeof(renderer::ShellInstance), &m_extMemShellInst[i]);

            renderer::DrawIndirectArgs shellArgsInit = { 36, 0, 0, 0 };
            CUDA_CHECK(cuMemcpyHtoD(m_dShellIndirectArgs[i], &shellArgsInit, sizeof(renderer::DrawIndirectArgs)));

            // Ячейки Marching Cubes
            m_dxMcArgs[i] = rtManager->getPersistentBuffer(shellArgDesc, ("McIndirectArgs_LOD" + std::to_string(i)).c_str());
            m_dxMcCells[i] = rtManager->getPersistentBuffer(shellInstDesc, ("McCells_LOD" + std::to_string(i)).c_str());

            m_dMcIndirectArgs[i] = m_cuda->importDx12Buffer(m_dxMcArgs[i]->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemMcArgs[i]);
            m_dMcCells[i] = m_cuda->importDx12Buffer(m_dxMcCells[i]->getSharedHandle(), maxShellVoxels * sizeof(renderer::ShellInstance), &m_extMemMcCells[i]);

            // Буферы для сглаженного меша (DX12 + CUDA Interop)
            renderer::bufferDesc vbDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, 60, true, true);
            renderer::bufferDesc ibDesc = renderer::bufferDesc::structured(m_maxSmoothVertices, 4, true, true);
            
            m_dxSmoothVertices[i] = rtManager->getPersistentBuffer(vbDesc, ("SmoothMeshVB_LOD" + std::to_string(i)).c_str());
            m_dxSmoothIndices[i]  = rtManager->getPersistentBuffer(ibDesc, ("SmoothMeshIB_LOD" + std::to_string(i)).c_str());

            m_dSmoothVertices[i] = m_cuda->importDx12Buffer(m_dxSmoothVertices[i]->getSharedHandle(), m_maxSmoothVertices * 60, &m_extMemSmoothVerts[i]);
            m_dSmoothIndices[i]  = m_cuda->importDx12Buffer(m_dxSmoothIndices[i]->getSharedHandle(), m_maxSmoothVertices * 4, &m_extMemSmoothInds[i]);
        }

        // =========================================================
        // 3. Аллокация буферов для Scan Pipeline (Для LOD 2 Кубиков)
        // =========================================================
        uint32_t maxPages = m_svo->getMaxPages();
        size_t maxColumnsWorstCase = (size_t)maxPages * 32 * 32;

        CUDA_CHECK(cuMemAlloc(&m_dActiveChunkIndices, maxPages * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dActiveChunkCount, sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dVoxelMarks, maxColumnsWorstCase * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dVoxelOffsets, maxColumnsWorstCase * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dCubTempStorage, 1024 * 1024)); 

        buildScanGraph(2);

        return true;
    }

    void VoxelRenderManager::destroy() {
        if (m_extMemTileArgs) { cuDestroyExternalMemory(m_extMemTileArgs); m_extMemTileArgs = nullptr; }
        if (m_extMemTileInst) { cuDestroyExternalMemory(m_extMemTileInst); m_extMemTileInst = nullptr; }
        if (m_extMemPatchIndex) { cuDestroyExternalMemory(m_extMemPatchIndex); m_extMemPatchIndex = nullptr; }

        for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
            if (m_extMemShellArgs[i]) { cuDestroyExternalMemory(m_extMemShellArgs[i]); m_extMemShellArgs[i] = nullptr; }
            if (m_extMemShellInst[i]) { cuDestroyExternalMemory(m_extMemShellInst[i]); m_extMemShellInst[i] = nullptr; }
            
            // [FIX] Очищаем новые MC-буферы!
            if (m_extMemMcArgs[i])    { cuDestroyExternalMemory(m_extMemMcArgs[i]); m_extMemMcArgs[i] = nullptr; }
            if (m_extMemMcCells[i])   { cuDestroyExternalMemory(m_extMemMcCells[i]); m_extMemMcCells[i] = nullptr; }

            if (m_extMemSmoothVerts[i]) { cuDestroyExternalMemory(m_extMemSmoothVerts[i]); m_extMemSmoothVerts[i] = nullptr; }
            if (m_extMemSmoothInds[i])  { cuDestroyExternalMemory(m_extMemSmoothInds[i]);  m_extMemSmoothInds[i] = nullptr; }
            
            m_dShellIndirectArgs[i] = 0; m_dShellInstances[i] = 0;
            m_dMcIndirectArgs[i] = 0; m_dMcCells[i] = 0;
            m_dSmoothVertices[i] = 0; m_dSmoothIndices[i] = 0;
        }

        m_dTileIndirectArgs = 0; m_dTileInstances = 0; m_dPatchIndexBuffer = 0;
        
        if (m_scanGraphExec) { cuGraphExecDestroy(m_scanGraphExec); m_scanGraphExec = nullptr; }
        if (m_scanGraph) { cuGraphDestroy(m_scanGraph); m_scanGraph = nullptr; }
    }

    void VoxelRenderManager::extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config) {
        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
        if (gridX == 0 || gridY == 0 || gridZ == 0) return;

        auto worldConfig = m_svo->getWorldConfig();
        DirectX::XMFLOAT3 camPos = camera.getPosition();
        float camVoxX = (camPos.x - worldConfig.worldMin.x) / worldConfig.getVoxelSizeX();
        float camVoxY = (camPos.y - worldConfig.worldMin.y) / worldConfig.getVoxelSizeY();
        float camVoxZ = (camPos.z - worldConfig.worldMin.z) / worldConfig.getVoxelSizeZ();

        // =========================================================
        // 1. Извлекаем тайлы (2.5D Ландшафт)
        // =========================================================
        CUdeviceptr tileCountPtr = m_dTileIndirectArgs + offsetof(renderer::DrawIndexedIndirectArgs, InstanceCount);
        CUDA_CHECK(cuMemsetD32Async(tileCountPtr, 0, 1, stream));
        uint32_t tileGridX = (gridX + 15) / 16;
        uint32_t tileGridZ = (gridZ + 15) / 16;
        m_cuda->launchKernel("shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            tileGridX, tileGridZ, 1,  16, 16, 1,  stream,
            gridX, gridY, gridZ,
            m_svo->getPageTable(), m_dTileIndirectArgs, m_dTileInstances, m_maxTiles
        );

        // =========================================================
        // 2. Обход всех LOD-ов
        // =========================================================
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            uint32_t lodDim = svo::SVO_LOD_DIM[lod];
            float maxDist = config.lodMaxDist[lod];
            float minDist = config.lodMinDist[lod];

            // --- ОБЩАЯ МАТЕМАТИКА BOUNDING BOX ---
            // Вычисляем границы обхода (пригодится и для Кубиков, и для Ячеек MC)
            int chunkRadius = static_cast<int>(std::ceil(maxDist / 32.0f));
            int centerCX = static_cast<int>(camVoxX / 32.0f);
            int centerCY = static_cast<int>(camVoxY / 32.0f);
            int centerCZ = static_cast<int>(camVoxZ / 32.0f);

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

            // --- ПАЙПЛАЙН 1: КЛАССИЧЕСКИЕ ВОКСЕЛИ (КУБИКИ) ---
            if (config.buildClassicVoxels) {
                CUdeviceptr shellCountPtr = m_dShellIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount);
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
                        m_dShellIndirectArgs[lod], m_dShellInstances[lod], m_maxShellVoxels
                    );
                }
            }

            // --- ПАЙПЛАЙН 2: СГЛАЖЕННЫЙ МЕШ (MARCHING CUBES) ---
            if (m_meshBuilder && config.buildSmoothMesh) {
                CUdeviceptr mcCountPtr = m_dMcIndirectArgs[lod] + offsetof(D3D12_DRAW_ARGUMENTS, InstanceCount);
                CUDA_CHECK(cuMemsetD32Async(mcCountPtr, 0, 1, stream));

                // Всегда используем прямое ядро (KISS). Оно отсекает пустые чанки за O(1).
                m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                    launchGridX, launchGridY, launchGridZ,  blockX, blockY, 1,  stream, 
                    m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                    gridX, gridY, gridZ, lodDim,
                    camVoxX, camVoxY, camVoxZ, minDist, maxDist,
                    startX, startY, startZ, 
                    m_dMcIndirectArgs[lod], m_dMcCells[lod], m_maxShellVoxels
                );
                
                uint32_t mcCellCount = 0;
                cuMemcpyDtoHAsync(&mcCellCount, mcCountPtr, sizeof(uint32_t), stream);
                cuStreamSynchronize(stream); 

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

        CUDA_CHECK(cuGraphCreate(&m_scanGraph, 0));

        // 1. Memset
        CUDA_MEMSET_NODE_PARAMS memsetParams = {};
        memsetParams.dst = m_dActiveChunkCount;
        memsetParams.value = 0;
        memsetParams.pitch = 0; // Строго 0 для 1D памяти!
        memsetParams.elementSize = sizeof(uint32_t);
        memsetParams.width = 1; memsetParams.height = 1;
        CUgraphNode memsetNode;
        CUDA_CHECK(cuGraphAddMemsetNode(&memsetNode, m_scanGraph, nullptr, 0, &memsetParams, m_cuda->getContext()));

        // 2. Поиск чанков (Зависит от Memset)
        float dummyF = 0.0f;
        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
        
        m_findChunksNode = m_cuda->addGraphNode(m_scanGraph, {memsetNode},
            "shaders/render.ptx|find_active_chunks_kernel",
            (gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8,  8, 8, 8,  0,
            (uint32_t)gridX, (uint32_t)gridY, (uint32_t)gridZ, 
            dummyF, dummyF, dummyF, dummyF, dummyF, 
            m_svo->getPageTable(), m_dActiveChunkIndices, m_dActiveChunkCount);

        // 3. Разметка (Напрямую зависит от Поиска!)
        uint32_t blockDim = (lodDim < 16) ? lodDim : 16;
        CUgraphNode markNode = m_cuda->addGraphNode(m_scanGraph, {m_findChunksNode},
            "shaders/render.ptx|mark_shell_voxels_kernel",
            maxPages, 1, 1,  blockDim, blockDim, 1,  0,
            m_dActiveChunkIndices, m_dActiveChunkCount, m_svo->getPageTable(), m_svo->getVoxelPool(lod),
            (uint32_t)gridX, (uint32_t)gridY, (uint32_t)gridZ, (int)lodDim, m_dVoxelMarks);

        // 4. Эксклюзивный Scan (Для битфилдов)
        CUgraphNode scanNode = compute::algo::buildExclusiveScanGraphRecursive(
            m_cuda, m_scanGraph, {markNode}, 
            m_dVoxelMarks, m_dVoxelOffsets, maxColumns, m_dCubTempStorage);

        // 5. Упаковка
        CUgraphNode packNode = m_cuda->addGraphNode(m_scanGraph, {scanNode},
            "shaders/render.ptx|pack_shell_voxels_kernel",
            (maxColumns + 255) / 256, 1, 1,  256, 1, 1,  0,
            m_dActiveChunkIndices, m_dActiveChunkCount, 
            (uint32_t)gridX, (uint32_t)gridY, (uint32_t)gridZ, (int)lodDim,
            m_dVoxelMarks, m_dVoxelOffsets, m_dShellIndirectArgs[lod], m_dShellInstances[lod], m_maxShellVoxels);

        // 6. Компиляция
        CUDA_CHECK(cuGraphInstantiate(&m_scanGraphExec, m_scanGraph, 0));
    }

    void VoxelRenderManager::extractRenderDataGraph(uint32_t lod, float camVoxX, float camVoxY, float camVoxZ, float minD, float maxD, CUstream stream) {
        
        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
        
        // Обновляем параметры узла поиска (передаем позицию камеры и дистанции)
        m_cuda->updateGraphNode(m_scanGraphExec, m_findChunksNode,
            "shaders/render.ptx|find_active_chunks_kernel",
            (gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8,  8, 8, 8,  0,
            gridX, gridY, gridZ, camVoxX, camVoxY, camVoxZ, minD, maxD, 
            m_svo->getPageTable(), m_dActiveChunkIndices, m_dActiveChunkCount);

        // Запуск
        CUDA_CHECK(cuGraphLaunch(m_scanGraphExec, stream));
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