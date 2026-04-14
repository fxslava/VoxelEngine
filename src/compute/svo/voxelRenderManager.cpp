#include "voxelRenderManager.h"
#include "core/logger.h"
#include <cstddef> 

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/debug/dumpIntermediateBuffers.h"

namespace compute::render {

    bool VoxelRenderManager::initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels) {
        m_cuda = cuda;
        m_svo  = svo;
        m_maxTiles = maxTiles;
        m_maxShellVoxels = maxShellVoxels;

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            "shaders/render.ptx|extract_shell_voxels_lod_kernel" // Изменили название ядра
        });

        // 1. Создаем Shared-буферы для тайлов (Без изменений)
        renderer::bufferDesc argDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndirectArgs), true, true);
        m_dxTileArgs = rtManager->getPersistentBuffer(argDesc, "TileIndirectArgs");
        
        renderer::bufferDesc tileInstDesc = renderer::bufferDesc::structured(maxTiles, sizeof(renderer::TileInstance), true, true);
        m_dxTileInstances = rtManager->getPersistentBuffer(tileInstDesc, "TileInstances");

        m_dTileIndirectArgs = m_cuda->importDx12Buffer(m_dxTileArgs->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemTileArgs);
        m_dTileInstances    = m_cuda->importDx12Buffer(m_dxTileInstances->getSharedHandle(), maxTiles * sizeof(renderer::TileInstance), &m_extMemTileInst);

        renderer::DrawIndirectArgs tileArgsInit  = { 6, 0, 0, 0 }; 
        CUDA_CHECK(cuMemcpyHtoD(m_dTileIndirectArgs,  &tileArgsInit,  sizeof(renderer::DrawIndirectArgs)));

        // 2. Создаем буферы для Shell-вокселей для КАЖДОГО LOD-а
        for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
            std::string argName = "ShellIndirectArgs_LOD" + std::to_string(i);
            std::string instName = "ShellInstances_LOD" + std::to_string(i);

            m_dxShellArgs[i] = rtManager->getPersistentBuffer(argDesc, argName.c_str());
            
            renderer::bufferDesc shellInstDesc = renderer::bufferDesc::structured(maxShellVoxels, sizeof(renderer::ShellInstance), true, true);
            m_dxShellInstances[i] = rtManager->getPersistentBuffer(shellInstDesc, instName.c_str());

            m_shellSrvIdx[i] = device->getRegistry()->allocate();
            device->getRegistry()->createSrvBuffer(
                device->getNativeDevice(),
                m_dxShellInstances[i]->getNative(),
                maxShellVoxels,
                sizeof(renderer::ShellInstance),
                m_shellSrvIdx[i]
            );

            m_dShellIndirectArgs[i] = m_cuda->importDx12Buffer(m_dxShellArgs[i]->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemShellArgs[i]);
            m_dShellInstances[i]    = m_cuda->importDx12Buffer(m_dxShellInstances[i]->getSharedHandle(), maxShellVoxels * sizeof(renderer::ShellInstance), &m_extMemShellInst[i]);

            renderer::DrawIndirectArgs shellArgsInit = { 36, 0, 0, 0 };
            CUDA_CHECK(cuMemcpyHtoD(m_dShellIndirectArgs[i], &shellArgsInit, sizeof(renderer::DrawIndirectArgs)));
        }

        // --- Аллокация буферов для Scan Pipeline ---
        if (false) {
	        uint32_t maxPages = m_svo->getMaxPages();
	        size_t maxVoxels = (size_t)maxPages * 32 * 32 * 32;

	        CUDA_CHECK(cuMemAlloc(&m_dActiveChunkIndices, maxPages * sizeof(uint32_t)));
	        CUDA_CHECK(cuMemAlloc(&m_dActiveChunkCount, sizeof(uint32_t)));
	        CUDA_CHECK(cuMemAlloc(&m_dVoxelMarks, maxVoxels * sizeof(uint8_t)));
	        CUDA_CHECK(cuMemAlloc(&m_dVoxelOffsets, maxVoxels * sizeof(uint32_t)));
	        CUDA_CHECK(cuMemAlloc(&m_dCubTempStorage, 1024 * 1024)); 

	        // Инициализируем граф для тестирования на LOD 3
	        buildScanGraph(2);
        }

        return true;
    }

    void VoxelRenderManager::destroy() {
        if (m_extMemTileArgs) { cuDestroyExternalMemory(m_extMemTileArgs); m_extMemTileArgs = nullptr; }
        if (m_extMemTileInst) { cuDestroyExternalMemory(m_extMemTileInst); m_extMemTileInst = nullptr; }

        for (uint32_t i = 0; i < svo::SVO_MAX_LODS; ++i) {
            if (m_extMemShellArgs[i]) { cuDestroyExternalMemory(m_extMemShellArgs[i]); m_extMemShellArgs[i] = nullptr; }
            if (m_extMemShellInst[i]) { cuDestroyExternalMemory(m_extMemShellInst[i]); m_extMemShellInst[i] = nullptr; }
            m_dShellIndirectArgs[i] = 0;
            m_dShellInstances[i] = 0;
        }

        m_dTileIndirectArgs = 0;
        m_dTileInstances = 0;
    }

    void VoxelRenderManager::extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config) {
        uint32_t gridX = m_svo->getGridX();
        uint32_t gridY = m_svo->getGridY();
        uint32_t gridZ = m_svo->getGridZ();

        if (gridX == 0 || gridY == 0 || gridZ == 0) return;

        // 1. Вычисляем позицию камеры в воксельном пространстве LOD 0
        auto worldConfig = m_svo->getWorldConfig();
        DirectX::XMFLOAT3 camPos = camera.getPosition();
        float camVoxX = (camPos.x - worldConfig.worldMin.x) / worldConfig.getVoxelSizeX();
        float camVoxY = (camPos.y - worldConfig.worldMin.y) / worldConfig.getVoxelSizeY();
        float camVoxZ = (camPos.z - worldConfig.worldMin.z) / worldConfig.getVoxelSizeZ();

        // 2. Извлекаем тайлы (Оставляем как есть)
        CUdeviceptr tileCountPtr = m_dTileIndirectArgs + offsetof(renderer::DrawIndirectArgs, InstanceCount);
        CUDA_CHECK(cuMemsetD32Async(tileCountPtr, 0, 1, stream));
        uint32_t tileGridX = (gridX + 15) / 16;
        uint32_t tileGridZ = (gridZ + 15) / 16;
        m_cuda->launchKernel("shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            tileGridX, tileGridZ, 1,  16, 16, 1,  stream,
            gridX, gridY, gridZ,
            m_svo->getPageTable(), m_dTileIndirectArgs, m_dTileInstances, m_maxTiles
        );

        // 3. Извлекаем Shell-воксели для КАЖДОГО LOD-а
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            // Очищаем счетчик инстансов для отрисовки (DX12 InstanceCount)
            CUdeviceptr shellCountPtr = m_dShellIndirectArgs[lod] + offsetof(renderer::DrawIndirectArgs, InstanceCount);
            CUDA_CHECK(cuMemsetD32Async(shellCountPtr, 0, 1, stream));

            uint32_t lodDim = svo::SVO_LOD_DIM[lod];
            float maxDist = config.lodMaxDist[lod];
            float minDist = config.lodMinDist[lod];

            // ==========================================
            // ИНТЕГРАЦИЯ CUDA GRAPH ДЛЯ LOD 2
            // ==========================================
            if (lod == 2 && false) {
                extractRenderDataGraph(lod, camVoxX, camVoxY, camVoxZ, minDist, maxDist, stream);
            } 
            // ==========================================
            // КЛАССИЧЕСКИЙ ПАЙПЛАЙН ДЛЯ ОСТАЛЬНЫХ LOD
            // ==========================================
            else {
                // ЛОКАЛИЗАЦИЯ СЕТКИ (Bounding Box)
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

                m_cuda->launchKernel("shaders/render.ptx|extract_shell_voxels_lod_kernel",
                    launchGridX, launchGridY, launchGridZ,  blockX, blockY, 1,  stream, 
                    m_svo->getPageTable(), m_svo->getVoxelPool(lod),
                    gridX, gridY, gridZ, lodDim,
                    camVoxX, camVoxY, camVoxZ,
                    minDist, maxDist,
                    startX, startY, startZ, 
                    m_dShellIndirectArgs[lod], m_dShellInstances[lod], m_maxShellVoxels
                );
            }
        }

        //cuda::dumpRenderInstancesToCSV(this, 2, "voxels_dump", 1000000);

        m_dataReady = true;
    }

    void VoxelRenderManager::buildScanGraph(uint32_t lod) {
        uint32_t lodDim = svo::SVO_LOD_DIM[lod];
        uint32_t maxPages = m_svo->getMaxPages();
        uint32_t maxVoxels = maxPages * (lodDim * lodDim * lodDim);

        CUDA_CHECK(cuGraphCreate(&m_scanGraph, 0));

        // 1. Memset (CudaManager не имеет обертки для Memset, используем сырой API)
        CUDA_MEMSET_NODE_PARAMS memsetParams = {};
        memsetParams.dst = m_dActiveChunkCount;
        memsetParams.value = 0;
        memsetParams.pitch = sizeof(uint32_t);
        memsetParams.elementSize = sizeof(uint32_t);
        memsetParams.width = 1; memsetParams.height = 1;
        CUgraphNode memsetNode;
        CUDA_CHECK(cuGraphAddMemsetNode(&memsetNode, m_scanGraph, nullptr, 0, &memsetParams, m_cuda->getContext()));

        // 2. Поиск чанков (Используем твой addGraphNode)
        float dummyF = 0.0f;
        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
        
        m_findChunksNode = m_cuda->addGraphNode(m_scanGraph, {memsetNode},
            "shaders/render.ptx|find_active_chunks_kernel",
            (gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8,  8, 8, 8,  0,
            gridX, gridY, gridZ, dummyF, dummyF, dummyF, dummyF, dummyF, 
            m_svo->getPageTable(), m_dActiveChunkIndices, m_dActiveChunkCount);

        // Хэндл Условия (CUDA 12.4+)
        CUgraphConditionalHandle condHandle;
        cuGraphConditionalHandleCreate(&condHandle, m_scanGraph, m_cuda->getContext(), 0, 0);

        // 3. Оценщик условия
        CUgraphNode evalNode = m_cuda->addGraphNode(m_scanGraph, {m_findChunksNode},
            "shaders/render.ptx|evaluate_scan_condition_kernel",
            1, 1, 1,  1, 1, 1,  0,
            m_dActiveChunkCount, condHandle);

        // --- ПОДГРАФ ---
        CUgraph bodyGraph;
        CUDA_CHECK(cuGraphCreate(&bodyGraph, 0));

        // 4.1 Разметка
        uint32_t blockDim = (lodDim < 16) ? lodDim : 16;
        CUgraphNode markNode = m_cuda->addGraphNode(bodyGraph, {},
            "shaders/render.ptx|mark_shell_voxels_kernel",
            maxPages, 1, 1,  blockDim, blockDim, 1,  0,
            m_dActiveChunkIndices, m_dActiveChunkCount, m_svo->getPageTable(), m_svo->getVoxelPool(lod),
            gridX, gridY, gridZ, lodDim, m_dVoxelMarks);

        // 4.2 Эксклюзивный Scan (Рекурсия)
        CUgraphNode scanNode = compute::algo::buildExclusiveScanGraphRecursive(
            m_cuda, bodyGraph, {markNode}, 
            m_dVoxelMarks, m_dVoxelOffsets, maxVoxels, m_dCubTempStorage);

        // 4.3 Упаковка
        CUgraphNode packNode = m_cuda->addGraphNode(bodyGraph, {scanNode},
            "shaders/render.ptx|pack_shell_voxels_kernel",
            (maxVoxels + 255) / 256, 1, 1,  256, 1, 1,  0,
            m_dActiveChunkIndices, m_dActiveChunkCount, gridX, gridY, gridZ, lodDim,
            m_dVoxelMarks, m_dVoxelOffsets, m_dShellIndirectArgs[lod], m_dShellInstances[lod], m_maxShellVoxels);

        // 5. Интеграция подграфа через Conditional Node
        CUgraphNodeParams condParams = {};
        condParams.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
        condParams.conditional.handle = condHandle;
        condParams.conditional.type = CU_GRAPH_COND_TYPE_IF; // <-- ИСПРАВЛЕНО НА IF
        condParams.conditional.size = 1;
        condParams.conditional.phGraph_out = &bodyGraph;
        condParams.conditional.ctx = m_cuda->getContext();

        CUgraphNode condNode;
        CUDA_CHECK(cuGraphAddNode(&condNode, m_scanGraph, &evalNode, nullptr, 1, &condParams));

        // 6. Компиляция (Новое API CUDA 13+ с 3 аргументами)
        CUDA_CHECK(cuGraphInstantiate(&m_scanGraphExec, m_scanGraph, 0));
    }

    void VoxelRenderManager::extractRenderDataGraph(uint32_t lod, float camVoxX, float camVoxY, float camVoxZ, float minD, float maxD, CUstream stream) {
        
        uint32_t gridX = m_svo->getGridX(), gridY = m_svo->getGridY(), gridZ = m_svo->getGridZ();
        
        // Используем твой элегантный метод для обновления параметров
        m_cuda->updateGraphNode(m_scanGraphExec, m_findChunksNode,
            "shaders/render.ptx|find_active_chunks_kernel",
            (gridX + 7)/8, (gridY + 7)/8, (gridZ + 7)/8,  8, 8, 8,  0,
            gridX, gridY, gridZ, camVoxX, camVoxY, camVoxZ, minD, maxD, 
            m_svo->getPageTable(), m_dActiveChunkIndices, m_dActiveChunkCount);

        // Огонь!
        CUDA_CHECK(cuGraphLaunch(m_scanGraphExec, stream));
    }

    DirectX::XMMATRIX VoxelRenderManager::getWorldMatrix(uint32_t lod) const {
        if (!m_svo) return DirectX::XMMatrixIdentity();

        auto config = m_svo->getWorldConfig();

        // lod 0: 1<<0 = 1
        // lod 1: 1<<1 = 2
        // lod 2: 1<<2 = 4
        float lodScale = static_cast<float>(1 << lod);

        // Легализуем "хак": используем единый размер вокселя (куб) для всех осей
        float uniformVoxelSize = config.getVoxelSizeX();

        // 1. Скейл (масштабируем целочисленную сетку в метры с учетом LOD)
        DirectX::XMMATRIX scaleMat = DirectX::XMMatrixScaling(
            uniformVoxelSize * lodScale, 
            uniformVoxelSize * lodScale, 
            uniformVoxelSize * lodScale
        );

        // 2. Трансляция (смещаем сетку в мировые координаты)
        // [ИСПРАВЛЕНО]: worldMin НЕ умножается на lodScale!
        DirectX::XMMATRIX transMat = DirectX::XMMatrixTranslation(
            config.worldMin.x, 
            config.worldMin.y, 
            config.worldMin.z
        );

        return scaleMat * transMat;
    }

} // namespace compute::render