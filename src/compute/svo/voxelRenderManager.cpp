#include "voxelRenderManager.h"
#include "core/logger.h"
#include <cstddef> 

namespace compute::render {

    bool VoxelRenderManager::initialize(CudaManager* cuda, svo::SvoManager* svo, uint32_t maxTiles, uint32_t maxShellVoxels) {
        m_cuda = cuda;
        m_svo  = svo;
        m_maxTiles = maxTiles;
        m_maxShellVoxels = maxShellVoxels;

        m_cuda->warmupCache({
            "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
            "shaders/render.ptx|extract_shell_voxels_kernel"
        });

        CUDA_CHECK(cuMemAlloc(&m_dTileIndirectArgs, sizeof(renderer::DrawIndirectArgs)));
        CUDA_CHECK(cuMemAlloc(&m_dTileInstances,    maxTiles * sizeof(renderer::TileInstance)));

        CUDA_CHECK(cuMemAlloc(&m_dShellIndirectArgs, sizeof(renderer::DrawIndirectArgs)));
        CUDA_CHECK(cuMemAlloc(&m_dShellInstances,    maxShellVoxels * sizeof(renderer::ShellInstance)));

        renderer::DrawIndirectArgs tileArgsInit  = { 6, 0, 0, 0, 0 };
        renderer::DrawIndirectArgs shellArgsInit = { 36, 0, 0, 0, 0 }; 
    
        CUDA_CHECK(cuMemcpyHtoD(m_dTileIndirectArgs,  &tileArgsInit,  sizeof(renderer::DrawIndirectArgs)));
        CUDA_CHECK(cuMemcpyHtoD(m_dShellIndirectArgs, &shellArgsInit, sizeof(renderer::DrawIndirectArgs)));

        LOG_INFO("VoxelRenderManager initialized. Max Tiles: {}, Max Shell: {}", maxTiles, maxShellVoxels);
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