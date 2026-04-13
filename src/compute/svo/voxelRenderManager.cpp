#include "voxelRenderManager.h"
#include "core/logger.h"
#include <cstddef> 

#include "compute/debug/dumpIntermediateBuffers.h"

namespace compute::render {

    bool VoxelRenderManager::initialize(rhi::graphicsDevice* device,CudaManager* cuda, svo::SvoManager* svo, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels) {
	    m_cuda = cuda;
	    m_svo  = svo;
	    m_maxTiles = maxTiles;
	    m_maxShellVoxels = maxShellVoxels;

	    m_cuda->warmupCache({
	        "shaders/render.ptx|mark_and_compact_2d_tiles_kernel",
	        "shaders/render.ptx|extract_shell_voxels_kernel"
	    });

	    // 1. Создаем Shared-буферы через DX12
	    renderer::bufferDesc argDesc = renderer::bufferDesc::structured(1, sizeof(renderer::DrawIndirectArgs), true, true);
	    m_dxTileArgs  = rtManager->getPersistentBuffer(argDesc, "TileIndirectArgs");
	    m_dxShellArgs = rtManager->getPersistentBuffer(argDesc, "ShellIndirectArgs");

	    renderer::bufferDesc tileInstDesc = renderer::bufferDesc::structured(maxTiles, sizeof(renderer::TileInstance), true, true);
	    m_dxTileInstances = rtManager->getPersistentBuffer(tileInstDesc, "TileInstances");

	    renderer::bufferDesc shellInstDesc = renderer::bufferDesc::structured(maxShellVoxels, sizeof(renderer::ShellInstance), true, true);
	    m_dxShellInstances = rtManager->getPersistentBuffer(shellInstDesc, "ShellInstances");

		m_shellSrvIdx = device->getRegistry()->allocate();
	    device->getRegistry()->createSrvBuffer(
	        device->getNativeDevice(),
	        m_dxShellInstances->getNative(),
	        maxShellVoxels,
	        sizeof(renderer::ShellInstance),
	        m_shellSrvIdx
	    );

	    // 2. Импортируем в CUDA и СОХРАНЯЕМ extMem хэндлы!
	    m_dTileIndirectArgs  = m_cuda->importDx12Buffer(m_dxTileArgs->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemTileArgs);
	    m_dShellIndirectArgs = m_cuda->importDx12Buffer(m_dxShellArgs->getSharedHandle(), sizeof(renderer::DrawIndirectArgs), &m_extMemShellArgs);
	    m_dTileInstances     = m_cuda->importDx12Buffer(m_dxTileInstances->getSharedHandle(), maxTiles * sizeof(renderer::TileInstance), &m_extMemTileInst);
	    m_dShellInstances    = m_cuda->importDx12Buffer(m_dxShellInstances->getSharedHandle(), maxShellVoxels * sizeof(renderer::ShellInstance), &m_extMemShellInst);

	    // 3. Инициализируем аргументы (4 аргумента вместо 5!)
	    renderer::DrawIndirectArgs tileArgsInit  = { 6, 0, 0, 0 };  // 6 вершин на тайл
	    renderer::DrawIndirectArgs shellArgsInit = { 36, 0, 0, 0 }; // 36 вершин на кубик-воксель
	    
	    CUDA_CHECK(cuMemcpyHtoD(m_dTileIndirectArgs,  &tileArgsInit,  sizeof(renderer::DrawIndirectArgs)));
	    CUDA_CHECK(cuMemcpyHtoD(m_dShellIndirectArgs, &shellArgsInit, sizeof(renderer::DrawIndirectArgs)));

	    return true;
	}

	void VoxelRenderManager::destroy() {
	    // ВАЖНО: Освобождаем объекты импорта, а не саму память!
	    // Саму память освободит renderTargetManager на стороне DX12.
	    if (m_extMemTileArgs)  { cuDestroyExternalMemory(m_extMemTileArgs);  m_extMemTileArgs = nullptr; }
	    if (m_extMemTileInst)  { cuDestroyExternalMemory(m_extMemTileInst);  m_extMemTileInst = nullptr; }
	    if (m_extMemShellArgs) { cuDestroyExternalMemory(m_extMemShellArgs); m_extMemShellArgs = nullptr; }
	    if (m_extMemShellInst) { cuDestroyExternalMemory(m_extMemShellInst); m_extMemShellInst = nullptr; }

	    m_dTileIndirectArgs = 0;
	    m_dTileInstances = 0;
	    m_dShellIndirectArgs = 0;
	    m_dShellInstances = 0;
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
            gridX, gridY, gridZ,  16, 16, 1,  stream,
            m_svo->getPageTable(), m_svo->getVoxelPool(),
            gridX, gridY, gridZ,
            m_dShellIndirectArgs, m_dShellInstances, m_maxShellVoxels
        );

        m_dataReady = true;
    }

	DirectX::XMMATRIX VoxelRenderManager::getWorldMatrix() const {
        if (!m_svo) return DirectX::XMMatrixIdentity();

        // Предполагается, что вы уже внедрили SvoWorldConfig в SvoManager, как мы обсуждали
        auto config = m_svo->getWorldConfig();

        // 1. Скейл (масштабируем целочисленную сетку в метры)
        DirectX::XMMATRIX scaleMat = DirectX::XMMatrixScaling(
            config.getVoxelSizeX(), 
            config.getVoxelSizeZ(),//config.getVoxelSizeY(), 
            config.getVoxelSizeZ()
        );

        // 2. Трансляция (смещаем сетку в мировые координаты)
        DirectX::XMMATRIX transMat = DirectX::XMMatrixTranslation(
            config.worldMin.x, 
            config.worldMin.y, 
            config.worldMin.z
        );

        return scaleMat * transMat;
    }

} // namespace compute::render