/**
 * @file svoManager.h
 * @brief Manages the Sparse Voxel Octree (SVO) memory, page tables, and global terrain canvas.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/mcContracts.h"
#include <cuda.h>
#include <cstdint>
#include <DirectXMath.h>
#include <unordered_map>
#include <mutex>
#include <vector>
#include <memory>

#include "rhi/resources/gpuTexture.h"

// Forward declaration to avoid full include if possible
namespace renderer {
    class renderTargetManager;
}

namespace compute::svo {

    class MeshBuilder;

    /** @brief Represents an empty voxel space (Air). */
    static constexpr uint32_t SVO_PAGE_EMPTY    = 0xFFFFFFFF; 
    /** @brief Represents a fully solid voxel space (Underground). */
    static constexpr uint32_t SVO_PAGE_SOLID    = 0xFFFFFFFE; 
    /** @brief Represents an area that defers to the 2.5D heightmap for geometry. */
    static constexpr uint32_t SVO_PAGE_FALLBACK = 0xFFFFFFFD; 

    /** @brief Maximum number of Level of Detail (LOD) cascades. */
    static constexpr uint32_t SVO_MAX_LODS = 3;
    
    /** @brief Dimensions of a macro-chunk page at each LOD level. */
    static constexpr uint32_t SVO_LOD_DIM[SVO_MAX_LODS] = { 32, 16, 8 };
    
    /**
     * @brief Helper function to get the volume of a page in voxels (bytes) for a specific LOD.
     */
    inline constexpr uint32_t getLodPageBytes(uint32_t lod) {
        return SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod] * SVO_LOD_DIM[lod];
    }

    // Legacy constants pointing to LOD 0
    static constexpr uint32_t SVO_PAGE_DIM    = SVO_LOD_DIM[0];
    static constexpr uint32_t SVO_PAGE_VOXELS = getLodPageBytes(0); 
    static constexpr uint32_t SVO_PAGE_BYTES  = getLodPageBytes(0); 

    /**
     * @struct SvoWorldConfig
     * @brief Defines the physical dimensions and resolution of the voxel world.
     */
    struct SvoWorldConfig {
        DirectX::XMFLOAT3 worldMin; ///< Minimum world coordinates (bottom-left-back)
        DirectX::XMFLOAT3 worldMax; ///< Maximum world coordinates (top-right-front)
        uint32_t gridX;             ///< Number of macro-chunks along the X axis
        uint32_t gridY;             ///< Number of macro-chunks along the Y axis
        uint32_t gridZ;             ///< Number of macro-chunks along the Z axis

        float getSizeX() const { return worldMax.x - worldMin.x; }
        float getSizeY() const { return worldMax.y - worldMin.y; }
        float getSizeZ() const { return worldMax.z - worldMin.z; }
        
        float getVoxelSizeX() const { return getSizeX() / (gridX * SVO_PAGE_DIM); }
        float getVoxelSizeY() const { return getSizeY() / (gridY * SVO_PAGE_DIM); }
        float getVoxelSizeZ() const { return getSizeZ() / (gridZ * SVO_PAGE_DIM); }
    };

    /**
     * @struct PageHandle
     * @brief CPU-side handle representing an allocated macro-chunk page.
     */
    struct PageHandle {
        uint32_t    pageIndex = 0; ///< Physical index in the memory pool
        int32_t     cx = 0, cy = 0, cz = 0; ///< Grid coordinates
        bool        isDirty = false; ///< True if the page needs mesh regeneration
    };

    /**
     * @class SvoManager
     * @brief Core manager handling GPU memory allocation for the voxel world.
     */
    class SvoManager {
    public:
        SvoManager();
        ~SvoManager();

        /**
         * @name Lifecycle
         * @{
         */
        
        /**
         * @brief Initializes the SVO memory pools and page tables.
         * @param cuda Pointer to the initialized CudaManager.
         * @param maxPages Maximum number of macro-chunks that can be allocated simultaneously.
         * @param config The physical and logical configuration of the world.
         * @return True if initialization was successful.
         */
        bool initialize(CudaManager* cuda, uint32_t maxPages, const SvoWorldConfig& config);
        
        /**
         * @brief Releases all allocated CPU and GPU memory.
         */
        void destroy();
        
        /** @} */

        /**
         * @name Global Terrain Canvas (Fallback System)
         * @{
         */

        /**
		 * @brief Sets global resources for the landscape.
		 * @param texObject Texture for reading (filtering, particle collisions).
		 * @param surfObject Surface for writing (erosion simulation).
		 * @param srvIdx Index in DX12 for rendering.
		 * @param heightScale Mountain height scale.
		 */
        void setGlobalFallback(CUtexObject texObject, CUsurfObject surfObject, uint32_t srvIdx, float heightScale);
		float getGlobalHeightScale() const { return m_globalHeightScale; }

        /**
         * @brief Initializes the persistent global heightmap canvas.
         * @param rtManager RenderTargetManager to allocate the DX12 texture.
         * @param resolution The resolution of the global canvas (e.g., 8192).
         * @return True if canvas was created and mapped to CUDA successfully.
         */
        bool initGlobalCanvas(renderer::renderTargetManager* rtManager, uint32_t resolution);

        /**
         * @brief Bakes a local heightmap patch into the global terrain canvas.
         * @param localHeightmap The CUDA texture object of the loaded local heightmap.
         * @param localMin Minimum world coordinates of the local patch.
         * @param localMax Maximum world coordinates of the local patch.
         * @param stream The CUDA stream to execute the baking kernel on.
         */
        void bakeHeightmap(CUtexObject localHeightmap, const DirectX::XMFLOAT3& localMin, const DirectX::XMFLOAT3& localMax, CUstream stream);

        /** @return The CUDA texture object of the global canvas for kernel reads. */
        CUtexObject getGlobalHeightmapCuda() const { return m_globalTexture; }
        CUsurfObject getGlobalHeightmapSurface() const { return m_globalSurface; }
        
        /** @return The DX12 SRV index of the global canvas for shaders. */
        uint32_t    getGlobalHeightmapSrv() const { return m_globalSrvIdx; }
        
        /** @} */

        /**
         * @name SVO Page Management
         * @{
         */

        /**
         * @brief Allocates a new macro-chunk page in the GPU pool.
         * @param cx,cy,cz Grid coordinates of the macro-chunk.
         * @return Pointer to the allocated PageHandle, or nullptr if out of memory.
         */
        PageHandle* allocPage(int32_t cx, int32_t cy, int32_t cz);
        
        /**
         * @brief Retrieves an existing page handle if it exists.
         */
        PageHandle* getPage(int32_t cx, int32_t cy, int32_t cz);

        /**
         * @brief Marks a macro-chunk as completely solid (underground).
         */
        void markPageSolid(int32_t cx, int32_t cy, int32_t cz) const;
        
        /**
         * @brief Marks a macro-chunk to fallback to the 2.5D heightmap.
         */
        void markPageFallback(int32_t cx, int32_t cy, int32_t cz) const;

        /** @} */

        /**
         * @name GPU Synchronization
         * @{
         */

        /**
         * @brief Flushes the entire CPU shadow page table to the GPU.
         */
        void flushTableToGPU(CUstream stream);
        
        /**
         * @brief Flushes only the recently modified page table entries to the GPU.
         */
        void flushUpdatesToGPU(CUstream stream);

        /** @} */

        /**
         * @name Getters & Metadata
         * @{
         */

        CUdeviceptr getPageTable() const { return m_devicePageTable; }
        const uint32_t* getHostPageTable() const { return m_hostPageTable; }
        
        /**
         * @brief Retrieves the voxel memory pool for a specific LOD level.
         */
        CUdeviceptr getVoxelPool(uint32_t lod = 0) const { return (lod < SVO_MAX_LODS) ? m_lodPools[lod] : 0; }

        uint32_t getMaxPages() const { return m_maxPages; }
        bool pageExists(int32_t cx, int32_t cy, int32_t cz) const;
        uint32_t pageCount() const;
        
        const SvoWorldConfig& getWorldConfig() const { return m_config; }
        uint32_t getGridX() const { return m_gridX; }
        uint32_t getGridY() const { return m_gridY; }
        uint32_t getGridZ() const { return m_gridZ; }

        /** @} */

        /**
         * @name Mesh Generation (Marching Cubes)
         * @{
         */
        bool initializeMeshBuilder(CudaManager* cuda, uint32_t maxChunks = 256, uint32_t maxVertsPerChunk = 98304, uint32_t maxIndicesPerChunk = 98304);
        bool generateMesh(float voxelSize);
        void relaunched();
        const MeshResult& getMeshResult() const { return m_lastMeshResult; }
        /** @} */

    private:
        struct PageUpdateCmd {
            uint32_t macroIdx;
            uint32_t pageIndex;
        };

        static uint64_t encodeKey(int32_t cx, int32_t cy, int32_t cz) {
            return ((uint64_t)(cx & 0x1FFFFF))
                 | ((uint64_t)(cy & 0x1FFFFF) << 21)
                 | ((uint64_t)(cz & 0x1FFFFF) << 42);
        }

    private:
        CudaManager* m_cuda    = nullptr;
        
        // Parallel pools for different Level of Detail (LOD)
        CUdeviceptr  m_lodPools[SVO_MAX_LODS] = { 0 };
        size_t       m_lodCapacities[SVO_MAX_LODS] = { 0 };
        
        uint32_t     m_nextFreePageIndex = 0; 
        uint32_t     m_maxPages = 128 * 128;

        // Indirection Table
        uint32_t* m_hostPageTable   = nullptr; 
        CUdeviceptr  m_devicePageTable = 0;       
        uint32_t     m_gridX = 0, m_gridY = 0, m_gridZ = 0;
        size_t       m_tableSizeBytes  = 0;

        // Global Canvas Resources
        float m_globalHeightScale = 0.0f;
        rhi::gpuTexture* m_globalHeightmap = nullptr;
        CUexternalMemory m_extMemHeightmap = nullptr;
        CUmipmappedArray m_mipArrayHeightmap = nullptr;
        CUsurfObject     m_globalSurface = 0;
        CUtexObject      m_globalTexture = 0;
        uint32_t         m_globalSrvIdx = 0;

        // Update Queue
        std::vector<PageUpdateCmd> m_updateQueue;
        CUdeviceptr m_deviceUpdateQueue = 0;
        uint32_t    m_maxUpdates = 16384; 

        std::unordered_map<uint64_t, PageHandle> m_pages;
        mutable std::mutex m_mutex;

        // Mesh Generation Components
        std::unique_ptr<MeshBuilder> m_meshBuilder;
        MeshResult                   m_lastMeshResult{};
        SvoWorldConfig               m_config;
    };

} // namespace compute::svo