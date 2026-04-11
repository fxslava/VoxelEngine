#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "renderer/renderContracts.h"
#include "renderer/memory/renderTargetManager.h"
#include <cuda.h>

namespace compute::render {

    class VoxelRenderManager {
    public:
        bool initialize(CudaManager* cuda, svo::SvoManager* svo, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels);
        void destroy();

        // Запускает оценку и сборку инстансов напрямую из SvoManager.
        void extractRenderData(CUstream stream);

        // Геттеры для передачи в DirectX 12 ExecuteIndirect
        CUdeviceptr getTileIndirectArgs() const { return m_dTileIndirectArgs; }
        CUdeviceptr getTileInstanceBuf()  const { return m_dTileInstances; }

        CUdeviceptr getShellIndirectArgs() const { return m_dShellIndirectArgs; }
        CUdeviceptr getShellInstanceBuf()  const { return m_dShellInstances; }

    private:
        CudaManager* m_cuda = nullptr;
        svo::SvoManager* m_svo  = nullptr;

        uint32_t m_maxTiles = 0;
        uint32_t m_maxShellVoxels = 0;

        // GPU Буферы
        CUdeviceptr m_dTileIndirectArgs = 0;
        CUdeviceptr m_dTileInstances    = 0;

        CUdeviceptr m_dShellIndirectArgs = 0;
        CUdeviceptr m_dShellInstances    = 0;

        rhi::gpuBuffer* m_dxTileArgs = nullptr;
		rhi::gpuBuffer* m_dxTileInstances = nullptr;
		rhi::gpuBuffer* m_dxShellArgs = nullptr;
		rhi::gpuBuffer* m_dxShellInstances = nullptr;
    };

} // namespace compute::render