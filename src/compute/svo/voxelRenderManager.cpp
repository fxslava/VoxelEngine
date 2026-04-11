#include "voxelRenderManager.h"
#include "core/logger.h"
#include <cstddef> 

namespace compute::render {

    bool VoxelRenderManager::initialize(CudaManager* cuda, svo::SvoManager* svo, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels) {
	    m_cuda = cuda;
	    m_svo  = svo;
	    m_maxTiles = maxTiles;
	    m_maxShellVoxels = maxShellVoxels;

	    m_cuda->warmupCache({
	        "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
	        "shaders/render.ptx|extract_shell_voxels_kernel"
	    });

	    // 1. Создаем Shared-буферы через DX12 (uav = true, isShared = true)
	    renderer::bufferDesc argDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndirectArgs), true, true);
	    m_dxTileArgs  = rtManager->getPersistentBuffer(argDesc, "TileIndirectArgs");
	    m_dxShellArgs = rtManager->getPersistentBuffer(argDesc, "ShellIndirectArgs");

	    renderer::bufferDesc tileInstDesc = renderer::bufferDesc::structured(maxTiles, sizeof(renderer::TileInstance), true, true);
	    m_dxTileInstances = rtManager->getPersistentBuffer(tileInstDesc, "TileInstances");

	    renderer::bufferDesc shellInstDesc = renderer::bufferDesc::structured(maxShellVoxels, sizeof(renderer::ShellInstance), true, true);
	    m_dxShellInstances = rtManager->getPersistentBuffer(shellInstDesc, "ShellInstances");

	    // 2. Импортируем в CUDA (нужно хранить CUexternalMemory, если планируете корректно очищать!)
	    CUexternalMemory extMem; // Опустил для краткости, в идеале сохраните их в вектора класса
	    m_dTileIndirectArgs  = m_cuda->importDx12Buffer(m_dxTileArgs->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &extMem);
	    m_dShellIndirectArgs = m_cuda->importDx12Buffer(m_dxShellArgs->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &extMem);
	    m_dTileInstances     = m_cuda->importDx12Buffer(m_dxTileInstances->getSharedHandle(), maxTiles * sizeof(renderer::TileInstance), &extMem);
	    m_dShellInstances    = m_cuda->importDx12Buffer(m_dxShellInstances->getSharedHandle(), maxShellVoxels * sizeof(renderer::ShellInstance), &extMem);

	    // 3. Инициализируем аргументы (можно через Stager DX12, но раз уж мы в CUDA, сделаем так)
	    renderer::DrawIndirectArgs tileArgsInit  = { 6, 0, 0, 0, 0 }; // Допустим 6 индексов на тайл
	    renderer::DrawIndirectArgs shellArgsInit = { 36, 0, 0, 0, 0 }; // 36 индексов на кубик-воксель
	    
	    CUDA_CHECK(cuMemcpyHtoD(m_dTileIndirectArgs,  &tileArgsInit,  sizeof(renderer::DrawIndirectArgs)));
	    CUDA_CHECK(cuMemcpyHtoD(m_dShellIndirectArgs, &shellArgsInit, sizeof(renderer::DrawIndirectArgs)));

	    return true;
	}

    void VoxelRenderManager::destroy() {
        if (m_dTileIndirectArgs)  { cuMemFree(m_dTileIndirectArgs);  m_dTileIndirectArgs = 0; }
        if (m_dTileInstances)     { cuMemFree(m_dTileInstances);     m_dTileInstances = 0; }
        if (m_dShellIndirectArgs) { cuMemFree(m_dShellIndirectArgs); m_dShellIndirectArgs = 0; }
        if (m_dShellInstances)    { cuMemFree(m_dShellInstances);    m_dShellInstances = 0; }
    }

    void VoxelRenderManager::extractRenderData(CUstream stream) {
        uint32_t gridX = m_svo->getGridX();
        uint32_t gridY = m_svo->getGridY();
        uint32_t gridZ = m_svo->getGridZ();

        if (gridX == 0 || gridY == 0 || gridZ == 0) return;

        // 1. Асинхронно обнуляем счетчики (Offset = 4 байта, так как IndexCountPerInstance занимает 4)
        CUdeviceptr tileCountPtr  = m_dTileIndirectArgs  + offsetof(renderer::DrawIndirectArgs, InstanceCount);
        CUdeviceptr shellCountPtr = m_dShellIndirectArgs + offsetof(renderer::DrawIndirectArgs, InstanceCount);
    
        CUDA_CHECK(cuMemsetD32Async(tileCountPtr, 0, 1, stream));
        CUDA_CHECK(cuMemsetD32Async(shellCountPtr, 0, 1, stream));

        // 2. Извлекаем 2D-тайлы (2D Grid, 16x16 потоков на блок)
        uint32_t tileGridX = (gridX + 15) / 16;
        uint32_t tileGridZ = (gridZ + 15) / 16;
    
        m_cuda->launchKernel("shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            tileGridX, tileGridZ, 1,  16, 16, 1,  stream,
            gridX, gridY, gridZ,
            m_svo->getPageTable(), m_dTileIndirectArgs, m_dTileInstances, m_maxTiles
        );

        // 3. Извлекаем воксели-оболочки (3D Grid)
        // Каждый блок 32x32 обрабатывает ровно ОДИН чанк. Сетка блоков покрывает весь мир SVO.
        m_cuda->launchKernel("shaders/render.ptx|extract_shell_voxels_kernel",
            gridX, gridY, gridZ,  32, 32, 1,  stream,
            m_svo->getPageTable(), m_svo->getVoxelPool(),
            gridX, gridY, gridZ,
            m_dShellIndirectArgs, m_dShellInstances, m_maxShellVoxels
        );
    }

} // namespace compute::render