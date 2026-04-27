#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "renderer/renderContracts.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/device/graphicsDevice.h"
#include "renderer/memory/renderTargetManager.h"
#include "compute/svo/meshBuilder.h" // [NEW] Для RawMeshResult
#include <cuda.h>

#include "scene/camera.h"

namespace compute::render {

    struct VoxelRenderExtractionConfig {
        float lodMinDist[svo::SVO_MAX_LODS] = { 0.0f, 256.0f,  512.0f };
        float lodMaxDist[svo::SVO_MAX_LODS] = { 256,  512.0f, 2048.0f };
        
        // [NEW] Флаги управления геометрией
        bool buildClassicVoxels = false; // Для отрисовки Minecraft-кубиков
        bool buildSmoothMesh    = true; // Для генерации Marching Cubes
    };

    class VoxelRenderManager {
    public:
        bool initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels);
        void destroy();

        void extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config = {});
        void extractRenderDataGraph(uint32_t lod, float camVoxX, float camVoxY, float camVoxZ, float minD, float maxD, CUstream stream);

        CUdeviceptr getTileIndirectArgs() const { return m_dTileIndirectArgs; }
        CUdeviceptr getTileInstanceBuf()  const { return m_dTileInstances; }

        rhi::gpuBuffer* getDxTileArgs() const { return m_dxTileArgs; }
        rhi::gpuBuffer* getDxTileInstance()  const { return m_dxTileInstances; }

        CUdeviceptr getShellIndirectArgs(uint32_t lod = 0) const { return m_dShellIndirectArgs[lod]; }
        CUdeviceptr getShellInstanceBuf(uint32_t lod = 0)  const { return m_dShellInstances[lod]; }

        rhi::gpuBuffer* getDxShellArgs(uint32_t lod = 0) const { return m_dxShellArgs[lod]; }
        rhi::gpuBuffer* getDxShellInstances(uint32_t lod = 0) const { return m_dxShellInstances[lod]; }

        bool isDataReady() const { return m_dataReady; }

        uint32_t getShellSrvIndex(uint32_t lod = 0) const { return m_shellSrvIdx[lod].index; }
        
        // --- НОВЫЕ МЕТОДЫ ДЛЯ ТАЙЛОВ И КАРТЫ ВЫСОТ ---
        uint32_t getTileSrvIndex() const { return m_tileSrvIdx.index; }
        uint32_t getHeightmapSrvIndex() const { return m_svo ? m_svo->getGlobalHeightmapSrv() : 0; }
		float getHeightmapScale() const { return m_svo ? m_svo->getGlobalHeightScale() : 0.0f; }
        const D3D12_INDEX_BUFFER_VIEW* getPatchIndexBufferView() const { return &m_patchIbView; }

        inline svo::SvoWorldConfig getWorldConfig() const { 
            return m_svo ? m_svo->getWorldConfig() : svo::SvoWorldConfig{}; 
        }

        DirectX::XMMATRIX getWorldMatrix(uint32_t lod = 0) const;

        // ── НОВЫЕ МЕТОДЫ ДЛЯ СГЛАЖЕННОГО МЕША (DX12) ─────────────────────────
		bool hasSmoothMesh(uint32_t lod) const { 
		    return lod < svo::SVO_MAX_LODS && m_smoothMeshes[lod].indexCount > 0; 
		}

		// [NEW] Возвращает количество вершин
		uint32_t getSmoothMeshVertexCount(uint32_t lod) const { 
		    return lod < svo::SVO_MAX_LODS ? m_smoothMeshes[lod].vertexCount : 0; 
		}

		uint32_t getSmoothMeshIndexCount(uint32_t lod) const { 
		    return lod < svo::SVO_MAX_LODS ? m_smoothMeshes[lod].indexCount : 0; 
		}

		// Геттеры теперь возвращают правильный DX12 GPU адрес!
	    D3D12_GPU_VIRTUAL_ADDRESS getSmoothMeshVB(uint32_t lod) const { 
	        return m_dxSmoothVertices[lod] ? m_dxSmoothVertices[lod]->getGpuAddress() : 0; 
	    }
	    D3D12_GPU_VIRTUAL_ADDRESS getSmoothMeshIB(uint32_t lod) const { 
	        return m_dxSmoothIndices[lod] ? m_dxSmoothIndices[lod]->getGpuAddress() : 0; 
	    }

    private:
        void buildScanGraph(uint32_t lod);

        CudaManager* m_cuda = nullptr;
        svo::SvoManager* m_svo  = nullptr;

        uint32_t m_maxTiles = 0;
        uint32_t m_maxShellVoxels = 0;

        // 2D Тайлы
        CUdeviceptr m_dTileIndirectArgs = 0;
        CUdeviceptr m_dTileInstances    = 0;
        rhi::gpuBuffer* m_dxTileArgs = nullptr;
        rhi::gpuBuffer* m_dxTileInstances = nullptr;
        CUexternalMemory m_extMemTileArgs = nullptr;
        CUexternalMemory m_extMemTileInst = nullptr;
        rhi::bindlessIndex m_tileSrvIdx; // [NEW] SRV для тайлов

        // [NEW] Индексный буфер для 32x32 патча
        rhi::gpuBuffer* m_dxPatchIndexBuffer = nullptr;
        CUdeviceptr m_dPatchIndexBuffer = 0;
        CUexternalMemory m_extMemPatchIndex = nullptr;
        D3D12_INDEX_BUFFER_VIEW m_patchIbView = {};

        // Воксели-оболочки
        CUdeviceptr m_dShellIndirectArgs[svo::SVO_MAX_LODS] = {0};
        CUdeviceptr m_dShellInstances[svo::SVO_MAX_LODS]    = {0};
        rhi::gpuBuffer* m_dxShellArgs[svo::SVO_MAX_LODS] = {nullptr};
        rhi::gpuBuffer* m_dxShellInstances[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemShellArgs[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemShellInst[svo::SVO_MAX_LODS] = {nullptr};
        rhi::bindlessIndex m_shellSrvIdx[svo::SVO_MAX_LODS];

        CUgraph m_scanGraph = nullptr;
        CUgraphExec m_scanGraphExec = nullptr;
        CUgraphNode m_findChunksNode = nullptr;
        CUdeviceptr m_dActiveChunkIndices = 0;
        CUdeviceptr m_dActiveChunkCount = 0;
        CUdeviceptr m_dVoxelMarks = 0;
        CUdeviceptr m_dVoxelOffsets = 0;
        CUdeviceptr m_dCubTempStorage = 0;

        bool m_dataReady = false;

        svo::MeshBuilder* m_meshBuilder = nullptr; // [NEW] Ссылка на глобальный мешер
        svo::RawMeshResult m_smoothMeshes[svo::SVO_MAX_LODS] = {}; // [NEW] Кэш мешей для отрисовки

        uint32_t m_maxSmoothVertices = 0;

	    // [NEW] Буферы для сглаженного меша (DX12 + CUDA Interop)
	    rhi::gpuBuffer* m_dxSmoothVertices[svo::SVO_MAX_LODS] = {nullptr};
	    rhi::gpuBuffer* m_dxSmoothIndices[svo::SVO_MAX_LODS]  = {nullptr};
	    CUdeviceptr m_dSmoothVertices[svo::SVO_MAX_LODS] = {0};
	    CUdeviceptr m_dSmoothIndices[svo::SVO_MAX_LODS]  = {0};
	    CUexternalMemory m_extMemSmoothVerts[svo::SVO_MAX_LODS] = {nullptr};
	    CUexternalMemory m_extMemSmoothInds[svo::SVO_MAX_LODS]  = {nullptr};

        // В секцию private: добавь новые буферы для MC
        CUdeviceptr m_dMcIndirectArgs[svo::SVO_MAX_LODS] = {0};
        CUdeviceptr m_dMcCells[svo::SVO_MAX_LODS]    = {0};
        rhi::gpuBuffer* m_dxMcArgs[svo::SVO_MAX_LODS] = {nullptr};
        rhi::gpuBuffer* m_dxMcCells[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemMcArgs[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemMcCells[svo::SVO_MAX_LODS] = {nullptr};
        
        // Для графа
        CUgraph m_mcScanGraph = nullptr;
        CUgraphExec m_mcScanGraphExec = nullptr;
        CUgraphNode m_mcFindChunksNode = nullptr;
    };

} // namespace compute::render