#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizeContracts.h"
#include <cuda.h>
#include <functional>
#include <cstdint>

namespace compute::svo {
struct VoxelizeOptions {
    float    worldMinX, worldMinY, worldMinZ;
    float    worldMaxX, worldMaxY, worldMaxZ;
    uint32_t heightmapWidth = 1024;
    uint32_t heightmapHeight = 1024;
};

class Voxelizer {
public:
    bool initialize(CudaManager* cuda, SvoManager* svo, uint32_t maxChunks);
    void destroy();

    void voxelizeHeightmap(
        CUtexObject                   heightmapTex,
        const VoxelizeOptions&        opts,
        std::function<void()>         onComplete = nullptr
    );

    struct TerrainSource {
        CUtexObject tex       = 0;
        uint32_t    width     = 0;
        uint32_t    height    = 0;
        float       maxVoxelY = 0.0f;
        bool        valid     = false;
    };

    const TerrainSource& getTerrainSource() const { return m_terrainSource; }

    void invalidateTerrainSource() { m_terrainSource = TerrainSource{}; }

    bool rebuildChunksFromHeightmap(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream);

private:
    void voxelizeHeightmapSync(
        CUtexObject            tex,
        VoxelizeOptions        opts,
        std::function<void()>  onComplete
    );

    CudaManager* m_cuda = nullptr;
    SvoManager* m_svo  = nullptr;

    TerrainSource m_terrainSource;

    CUdeviceptr m_isActiveBuf    = 0;
    CUdeviceptr m_chunkCountBuf  = 0;
    CUdeviceptr m_chunkListBuf   = 0;

    uint32_t    m_maxChunks      = 0;
};

}
