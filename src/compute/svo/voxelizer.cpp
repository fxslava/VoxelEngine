#include "compute/svo/voxelizer.h"
#include "core/logger.h"

namespace compute::svo {
    bool Voxelizer::initialize(CudaManager* cuda, SvoManager* svo, uint32_t) {
        return cuda && svo;
    }

    void Voxelizer::destroy() { invalidateTerrainSource(); }

    bool Voxelizer::rebuildChunksFromHeightmap(CUdeviceptr, uint32_t, CUstream) {
        return false;
    }

    void Voxelizer::voxelizeHeightmap(
        CUtexObject           tex,
        const VoxelizeOptions& opts,
        std::function<void()>  onComplete)
    {
        // Heightmaps are forbidden engine-wide. This is the last path by which one could
        // still become voxels -- the .r32 import -- and it refuses for the same reason the
        // TerrainCanvas does: a heightfield has no CPU-side bound, so a world holding one
        // cannot be culled against its AST, and the vista's sparse rule stops being exact.
        (void)tex;
        (void)opts;
        LOG_WARN("[Voxelizer] Refused a heightmap: the engine builds terrain from the CSG "
                 "tree alone. See ARCHITECTURE_ROADMAP.md, \"the heightmap purge\".");
        if (onComplete) onComplete();
    }
}
