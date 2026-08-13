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

    // ------------------------------------------------------------------------
    // What the last voxelizeHeightmap() run built the world from.
    //
    // Recorded so individual chunks can be rebuilt later against exactly the
    // same heightmap and the same voxel-height scale. Re-deriving those numbers
    // at the call site is the obvious alternative and the wrong one: maxVoxelY
    // comes out of the *heightmap's* width rather than the SVO grid (see
    // voxelizeHeightmapSync), so a second copy of that arithmetic drifts from
    // this one the moment either changes, and the symptom is terrain that
    // rebuilds a few voxels higher than it originally generated.
    // ------------------------------------------------------------------------
    struct TerrainSource {
        CUtexObject tex       = 0;
        uint32_t    width     = 0;
        uint32_t    height    = 0;
        float       maxVoxelY = 0.0f;
        bool        valid     = false;
    };

    const TerrainSource& getTerrainSource() const { return m_terrainSource; }

    // Forgets the recorded source, so the world falls back to being EMPTY and
    // per-chunk restores go to air rather than to a surface.
    //
    // Must be called before the CUtexObject above is destroyed. It is a handle
    // to memory the caller owns, this type only borrows it, and a rebuild
    // dispatched against a destroyed texture is a kernel sampling freed memory
    // -- which does not fault, it produces terrain-shaped garbage.
    void invalidateTerrainSource() { m_terrainSource = TerrainSource{}; }

    // ------------------------------------------------------------------------
    // Rebuilds the given chunks' LOD0 density straight from the heightmap,
    // discarding whatever was there.
    //
    // This is the "undo" half of any destructive edit: it restores a chunk to
    // the terrain it would have had if nothing had ever been applied to it, and
    // is what lets a modifier be moved rather than merely stamped. It covers
    // every page state uniformly -- a chunk far above the surface comes back all
    // air, one far below all solid -- because voxelize_chunk_kernel derives both
    // from the sampled height, so no per-state special casing is needed.
    //
    // @param dChunkList Device pointer to RockChunkParams/VoxelizeChunkParams
    //                   with pageIndex already resolved by the caller. Taking
    //                   the caller's buffer rather than reusing m_chunkListBuf
    //                   keeps this safe to call while a voxelizeHeightmap()
    //                   worker thread is still using that scratch.
    // @return false if no terrain source has been recorded yet.
    // ------------------------------------------------------------------------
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

    // Scratch buffers (allocated once in initialize)
    CUdeviceptr m_isActiveBuf    = 0; // uint8_t[maxChunks], padded to 4-byte boundary
    CUdeviceptr m_chunkCountBuf  = 0; // uint32_t
    CUdeviceptr m_chunkListBuf   = 0; // VoxelizeChunkParams[maxChunks]

    uint32_t    m_maxChunks      = 0;
};

} // namespace compute::svo