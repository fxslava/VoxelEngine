#pragma once
#include "compute/svo/svoManager.h" // Нужен для доступа к менеджеру
#include "compute/svo/voxelRenderManager.h"
#include <cuda.h>
#include <DirectXMath.h>
#include <string>

namespace cuda {
    void dumpFloatArrayToBMP(CUarray array, uint32_t width, uint32_t height, int numChannels, const std::string& filename);
    void dumpIsActiveToBMPSlices(CUdeviceptr d_buf, uint32_t gridX, uint32_t gridY, uint32_t gridZ, const std::string& prefix);
    
    void dumpChunkToBMPSlices(CUdeviceptr d_chunkDensity, const std::string& prefix);
    
    void dumpVoxelLayerToBMP(const compute::svo::SvoManager* svo, uint32_t voxelY, const std::string& filename, uint32_t lod = 0);

    void dumpRenderInstancesToCSV(
        const compute::render::VoxelRenderManager* renderMgr, 
        const std::string& prefix, 
        uint32_t maxVoxelsToDump = 1000000 // Excel легко потянет миллион строк
    );
}
