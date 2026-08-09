#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "core/renderContracts.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/renderTargetManager.h"
#include "compute/svo/meshBuilder.h" // [NEW] For RawMeshResult
#include <cuda.h>

#include "scene/camera.h"

namespace compute::render {

    struct VoxelRenderExtractionConfig {
        float lodMinDist[svo::SVO_MAX_LODS] = { 0.0f, 256.0f,  512.0f };
        float lodMaxDist[svo::SVO_MAX_LODS] = { 256,  512.0f, 2048.0f };
        
        // [NEW] Geometry control flags
        // Must match the default of r_voxelSmoothMesh (indirectVoxelPass.cpp):
        // the renderer draws classic cubes by default — extract them as well.
        bool buildClassicVoxels = true; // For drawing Minecraft-style cubes
        bool buildSmoothMesh    = true; // For Marching Cubes generation
    };

    class VoxelRenderManager {
    public:
        // maxShellVoxels and maxMcCells are INDEPENDENT budgets:
        //   maxShellVoxels sizes the classic-cube instance buffers only.
        //   maxMcCells sizes the Marching Cubes cell buffer and, through it, the
        //   smooth vertex/index buffers (maxMcCells * 15 vertices).
        // Do not derive one from the other: a shell voxel costs 8 bytes, while an MC
        // cell costs 8 + 15*(60+4) = 968 bytes once its vertices are accounted for.
        bool initialize(rhi::graphicsDevice* device, CudaManager* cuda, svo::SvoManager* svo, svo::MeshBuilder* meshBuilder, renderer::renderTargetManager* rtManager, uint32_t maxTiles, uint32_t maxShellVoxels, uint32_t maxMcCells);
        void destroy();

        void extractRenderData(const core::camera& camera, CUstream stream, const VoxelRenderExtractionConfig& config = {});
        void extractRenderDataGraph(uint32_t lod, float camVoxX, float camVoxY, float camVoxZ, float minD, float maxD, CUstream stream);

        // All getters below return the CURRENT frame slot's buffers (see m_frameSlot):
        // CUDA writes into frame N's slot, DX12 records read commands from that same
        // slot within the same frame; frame N+1 uses the other slot — footprints are isolated.
        CUdeviceptr getTileIndirectArgs() const { return m_dTileIndirectArgs[m_frameSlot]; }
        CUdeviceptr getTileInstanceBuf()  const { return m_dTileInstances[m_frameSlot]; }

        rhi::gpuBuffer* getDxTileArgs() const { return m_dxTileArgs[m_frameSlot]; }
        rhi::gpuBuffer* getDxTileInstance()  const { return m_dxTileInstances[m_frameSlot]; }

        CUdeviceptr getShellIndirectArgs(uint32_t lod = 0) const { return m_dShellIndirectArgs[m_frameSlot][lod]; }
        CUdeviceptr getShellInstanceBuf(uint32_t lod = 0)  const { return m_dShellInstances[m_frameSlot][lod]; }

        rhi::gpuBuffer* getDxShellArgs(uint32_t lod = 0) const { return m_dxShellArgs[m_frameSlot][lod]; }
        rhi::gpuBuffer* getDxShellInstances(uint32_t lod = 0) const { return m_dxShellInstances[m_frameSlot][lod]; }

        bool isDataReady() const { return m_dataReady; }

        uint32_t getShellSrvIndex(uint32_t lod = 0) const { return m_shellSrvIdx[m_frameSlot][lod].index; }

        // --- NEW METHODS FOR TILES AND THE HEIGHTMAP ---
        uint32_t getTileSrvIndex() const { return m_tileSrvIdx[m_frameSlot].index; }
        uint32_t getHeightmapSrvIndex() const { return m_svo ? m_svo->getGlobalHeightmapSrv() : 0; }
		float getHeightmapScale() const { return m_svo ? m_svo->getGlobalHeightScale() : 0.0f; }
        const D3D12_INDEX_BUFFER_VIEW* getPatchIndexBufferView() const { return &m_patchIbView; }

        inline svo::SvoWorldConfig getWorldConfig() const { 
            return m_svo ? m_svo->getWorldConfig() : svo::SvoWorldConfig{}; 
        }

        DirectX::XMMATRIX getWorldMatrix(uint32_t lod = 0) const;

        // ── NEW METHODS FOR THE SMOOTH MESH (DX12) ───────────────────────────
		bool hasSmoothMesh(uint32_t lod) const { 
		    return lod < svo::SVO_MAX_LODS && m_smoothMeshes[lod].indexCount > 0; 
		}

		// [NEW] Returns the vertex count
		uint32_t getSmoothMeshVertexCount(uint32_t lod) const { 
		    return lod < svo::SVO_MAX_LODS ? m_smoothMeshes[lod].vertexCount : 0; 
		}

		uint32_t getSmoothMeshIndexCount(uint32_t lod) const { 
		    return lod < svo::SVO_MAX_LODS ? m_smoothMeshes[lod].indexCount : 0; 
		}

		// The getters now return the correct DX12 GPU address!
	    D3D12_GPU_VIRTUAL_ADDRESS getSmoothMeshVB(uint32_t lod) const { 
	        return m_dxSmoothVertices[lod] ? m_dxSmoothVertices[lod]->getGpuAddress() : 0; 
	    }
	    D3D12_GPU_VIRTUAL_ADDRESS getSmoothMeshIB(uint32_t lod) const { 
	        return m_dxSmoothIndices[lod] ? m_dxSmoothIndices[lod]->getGpuAddress() : 0; 
	    }

    private:
        // Number of CUDA↔DX12 multi-buffering slots (matches the swapchain frameCount).
        static constexpr uint32_t kFrameSlots = 2;

        void buildScanGraph(uint32_t lod);

        CudaManager* m_cuda = nullptr;
        svo::SvoManager* m_svo  = nullptr;

        uint32_t m_maxTiles = 0;
        uint32_t m_maxShellVoxels = 0; // Capacity of the classic-cube instance buffers
        uint32_t m_maxMcCells = 0;     // Capacity of the Marching Cubes cell buffer
        uint32_t m_frameSlot = 0; // Current slot; advanced at the start of extractRenderData()

        // 2D tiles (multi-buffered per frame slot)
        CUdeviceptr m_dTileIndirectArgs[kFrameSlots] = {0};
        CUdeviceptr m_dTileInstances[kFrameSlots]    = {0};
        rhi::gpuBuffer* m_dxTileArgs[kFrameSlots] = {nullptr};
        rhi::gpuBuffer* m_dxTileInstances[kFrameSlots] = {nullptr};
        CUexternalMemory m_extMemTileArgs[kFrameSlots] = {nullptr};
        CUexternalMemory m_extMemTileInst[kFrameSlots] = {nullptr};
        rhi::bindlessIndex m_tileSrvIdx[kFrameSlots]; // [NEW] SRV for the tiles

        // [NEW] Index buffer for the 32x32 patch (static, written once — single instance)
        rhi::gpuBuffer* m_dxPatchIndexBuffer = nullptr;
        CUdeviceptr m_dPatchIndexBuffer = 0;
        CUexternalMemory m_extMemPatchIndex = nullptr;
        D3D12_INDEX_BUFFER_VIEW m_patchIbView = {};

        // Shell voxels (multi-buffered per frame slot)
        CUdeviceptr m_dShellIndirectArgs[kFrameSlots][svo::SVO_MAX_LODS] = {};
        CUdeviceptr m_dShellInstances[kFrameSlots][svo::SVO_MAX_LODS]    = {};
        rhi::gpuBuffer* m_dxShellArgs[kFrameSlots][svo::SVO_MAX_LODS] = {};
        rhi::gpuBuffer* m_dxShellInstances[kFrameSlots][svo::SVO_MAX_LODS] = {};
        CUexternalMemory m_extMemShellArgs[kFrameSlots][svo::SVO_MAX_LODS] = {};
        CUexternalMemory m_extMemShellInst[kFrameSlots][svo::SVO_MAX_LODS] = {};
        rhi::bindlessIndex m_shellSrvIdx[kFrameSlots][svo::SVO_MAX_LODS];

        // The LOD2 scan graph bakes buffer pointers into its nodes → one graph per slot.
        CUgraph m_scanGraph[kFrameSlots] = {nullptr};
        CUgraphExec m_scanGraphExec[kFrameSlots] = {nullptr};
        CUgraphNode m_findChunksNode[kFrameSlots] = {nullptr};
        CUdeviceptr m_dActiveChunkIndices = 0;
        CUdeviceptr m_dActiveChunkCount = 0;
        CUdeviceptr m_dVoxelMarks = 0;
        CUdeviceptr m_dVoxelOffsets = 0;
        CUdeviceptr m_dCubTempStorage = 0;
        size_t m_cubTempStorageBytes = 0;

        bool m_dataReady = false;

        svo::MeshBuilder* m_meshBuilder = nullptr; // [NEW] Reference to the global mesher
        svo::RawMeshResult m_smoothMeshes[svo::SVO_MAX_LODS] = {}; // [NEW] Mesh cache for drawing

        uint32_t m_maxSmoothVertices = 0;

	    // [NEW] Buffers for the smooth mesh (DX12 + CUDA interop)
	    rhi::gpuBuffer* m_dxSmoothVertices[svo::SVO_MAX_LODS] = {nullptr};
	    rhi::gpuBuffer* m_dxSmoothIndices[svo::SVO_MAX_LODS]  = {nullptr};
	    CUdeviceptr m_dSmoothVertices[svo::SVO_MAX_LODS] = {0};
	    CUdeviceptr m_dSmoothIndices[svo::SVO_MAX_LODS]  = {0};
	    CUexternalMemory m_extMemSmoothVerts[svo::SVO_MAX_LODS] = {nullptr};
	    CUexternalMemory m_extMemSmoothInds[svo::SVO_MAX_LODS]  = {nullptr};

        // Additional MC buffers for the private section
        CUdeviceptr m_dMcIndirectArgs[svo::SVO_MAX_LODS] = {0};
        CUdeviceptr m_dMcCells[svo::SVO_MAX_LODS]    = {0};
        rhi::gpuBuffer* m_dxMcArgs[svo::SVO_MAX_LODS] = {nullptr};
        rhi::gpuBuffer* m_dxMcCells[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemMcArgs[svo::SVO_MAX_LODS] = {nullptr};
        CUexternalMemory m_extMemMcCells[svo::SVO_MAX_LODS] = {nullptr};
        
        // For the graph
        CUgraph m_mcScanGraph = nullptr;
        CUgraphExec m_mcScanGraphExec = nullptr;
        CUgraphNode m_mcFindChunksNode = nullptr;
    };

} // namespace compute::render