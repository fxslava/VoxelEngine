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
    uint32_t heightmapWidth = 1024;          // Heightmap texture size
    uint32_t heightmapHeight = 1024;         // Heightmap texture size
};

// Voxelizer factory: builds SVO pages from a heightmap.
//
// Workflow:
//   1. Analytical kernels (analyze_mark → analyze_compact) determine the list of
//      active chunks. Diagonal gap prevention is folded into analyze_mark itself:
//      it reads the min/max pyramid's gradient channels (result.z/result.w) and
//      classifies steep or complex chunks for full voxelization in O(1), so no
//      separate dilation pass is needed.
//   2. CPU reads chunkCount and allocates PageHandles via SvoManager.
//   3. Uploads the updated chunk list (with density pointers) back to the GPU.
//   4. A single, massively parallel kernel is launched to voxelize all chunks at once.
class Voxelizer {
public:
    bool initialize(CudaManager* cuda, SvoManager* svo, uint32_t maxChunks);
    void destroy();

    // Asynchronous launch — std::thread().detach(), similar to AssetManager.
    // onComplete is called from the worker thread after cuStreamSynchronize.
    void voxelizeHeightmap(
        CUtexObject                   heightmapTex,
        const VoxelizeOptions&        opts,
        std::function<void()>         onComplete = nullptr
    );

private:
    void voxelizeHeightmapSync(
        CUtexObject            tex,
        VoxelizeOptions        opts,
        std::function<void()>  onComplete
    );

    CudaManager* m_cuda = nullptr;
    SvoManager* m_svo  = nullptr;

    // Scratch buffers (allocated once in initialize)
    CUdeviceptr m_isActiveBuf    = 0; // uint8_t[maxChunks], padded to 4-byte boundary
    CUdeviceptr m_chunkCountBuf  = 0; // uint32_t
    CUdeviceptr m_chunkListBuf   = 0; // VoxelizeChunkParams[maxChunks]

    uint32_t    m_maxChunks      = 0;
};

} // namespace compute::svo