#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "renderer/renderContracts.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/device/graphicsDevice.h"
#include "renderer/memory/renderTargetManager.h"
#include <cuda.h>

#include "scene/camera.h"

namespace compute::render {

    // Структура конфигурации дистанций LOD (в воксельном пространстве LOD 0)
    struct VoxelRenderExtractionConfig {
        float lodMinDist[svo::SVO_MAX_LODS] = { 0.0f, 128.0f,  512.0f };
        float lodMaxDist[svo::SVO_MAX_LODS] = { 128,  512.0f, 1024.0f };
    };

    class VoxelRenderManager {
    public:
        bool initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels);
        void destroy();

        // Обновленная функция экстракции
        void extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config = {});
        void extractRenderDataGraph(uint32_t lod, float camVoxX, float camVoxY, float camVoxZ, float minD, float maxD, CUstream stream);

        CUdeviceptr getTileIndirectArgs() const { return m_dTileIndirectArgs; }
        CUdeviceptr getTileInstanceBuf()  const { return m_dTileInstances; }

        // Геттеры теперь поддерживают выбор LOD, по умолчанию отдают LOD 0
        CUdeviceptr getShellIndirectArgs(uint32_t lod = 0) const { return m_dShellIndirectArgs[lod]; }
        CUdeviceptr getShellInstanceBuf(uint32_t lod = 0)  const { return m_dShellInstances[lod]; }

        rhi::gpuBuffer* getDxShellArgs(uint32_t lod = 0) const { return m_dxShellArgs[lod]; }
        rhi::gpuBuffer* getDxShellInstances(uint32_t lod = 0) const { return m_dxShellInstances[lod]; }

        bool isDataReady() const { return m_dataReady; }

        uint32_t getShellSrvIndex(uint32_t lod = 0) const { return m_shellSrvIdx[lod].index; }

	    DirectX::XMMATRIX getWorldMatrix(uint32_t lod = 0) const;

    private:
        void buildScanGraph(uint32_t lod);

        CudaManager* m_cuda = nullptr;
        svo::SvoManager* m_svo  = nullptr;

        uint32_t m_maxTiles = 0;
        uint32_t m_maxShellVoxels = 0;

        // 2D Тайлы (Один буфер)
        CUdeviceptr m_dTileIndirectArgs = 0;
        CUdeviceptr m_dTileInstances    = 0;
        rhi::gpuBuffer* m_dxTileArgs = nullptr;
        rhi::gpuBuffer* m_dxTileInstances = nullptr;
        CUexternalMemory m_extMemTileArgs = nullptr;
        CUexternalMemory m_extMemTileInst = nullptr;

        // Воксели-оболочки (Массивы по одному на LOD)
        CUdeviceptr m_dShellIndirectArgs[svo::SVO_MAX_LODS] = {0};
        CUdeviceptr m_dShellInstances[svo::SVO_MAX_LODS]    = {0};
        rhi::gpuBuffer* m_dxShellArgs[svo::SVO_MAX_LODS] = {nullptr};
        rhi::gpuBuffer* m_dxShellInstances[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemShellArgs[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemShellInst[svo::SVO_MAX_LODS] = {nullptr};
        rhi::bindlessIndex m_shellSrvIdx[svo::SVO_MAX_LODS];

        CUgraph m_scanGraph = nullptr;
		CUgraphExec m_scanGraphExec = nullptr;
		// Узлы для обновления параметров
		CUgraphNode m_findChunksNode = nullptr;
        CUdeviceptr m_dActiveChunkIndices = 0;
		CUdeviceptr m_dActiveChunkCount = 0;
		CUdeviceptr m_dVoxelMarks = 0;
		CUdeviceptr m_dVoxelOffsets = 0;
		CUdeviceptr m_dCubTempStorage = 0;
		size_t m_cubTempStorageBytes = 0;

        bool m_dataReady = false;
    };

} // namespace compute::render