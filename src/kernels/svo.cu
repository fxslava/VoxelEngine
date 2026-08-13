#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

struct PageUpdateCmd {
    uint32_t macroIdx;
    uint32_t pageIndex;
};

extern "C" __global__ void update_page_table_kernel(
    uint32_t* pageTable,
    const PageUpdateCmd* commands,
    uint32_t count)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    
    pageTable[commands[i].macroIdx] = commands[i].pageIndex;
}

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2;
};

extern "C" __global__ void generate_brick_mip_kernel(
    const ChunkParams* chunkList,
    uint32_t chunkCount,
    const uint8_t* srcPool,
    uint8_t* dstPool,      
    uint32_t dstDim)       
{
    uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    uint32_t pageIndex = chunkList[chunkIdx].pageIndex;

    uint32_t srcDim = dstDim * 2;
    const uint8_t* srcChunk = srcPool + pageIndex * (srcDim * srcDim * srcDim);
    uint8_t* dstChunk = dstPool + pageIndex * (dstDim * dstDim * dstDim);

    for (uint32_t ly = threadIdx.y; ly < dstDim; ly += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < dstDim; lx += blockDim.x) {
            for (uint32_t lz = threadIdx.z; lz < dstDim; lz += blockDim.z) {
                
                uint32_t sum = 0;
                for(int oz = 0; oz < 2; ++oz) {
                    for(int oy = 0; oy < 2; ++oy) {
                        for(int ox = 0; ox < 2; ++ox) {
                            uint32_t sx = lx * 2 + ox;
                            uint32_t sy = ly * 2 + oy;
                            uint32_t sz = lz * 2 + oz;
                            sum += srcChunk[sy * (srcDim * srcDim) + sz * srcDim + sx];
                        }
                    }
                }
                dstChunk[ly * (dstDim * dstDim) + lz * dstDim + lx] = (uint8_t)(sum / 8);
            }
        }
    }
}

// ===========================================================================
// bake_local_to_global_kernel
//
// Stamps a loaded heightmap patch into the global 2D canvas. Two defects fixed
// here, and both were invisible in the only configuration anyone had tested:
//
// 1. THE WORLD ORIGIN WAS MISSING. This read
//
//        worldX = (float)x / canvasRes * globalWorldSizeX;
//
//    which is the world coordinate only if the world starts at (0, 0). The
//    editor's default world is centred -- worldMin is (-2048, ., -2048) over a
//    4096 m span -- so every texel was resolved half a world too far in +X and
//    +Z. A patch authored at the origin baked into the corner, and a patch
//    covering the whole world baked into a quarter of it. It cannot be seen at
//    all in a world whose min is (0, 0), which is why it survived.
//
// 2. THE DISPATCH WAS THE WHOLE CANVAS. The grid was canvasRes^2 whatever was
//    being baked -- 67.1 million threads at an 8192 canvas -- of which every
//    thread outside the patch did two divides and a compare to discover it had
//    nothing to do. The bounds are now the CALLER's, passed as a rect, so a
//    200 m patch costs a 200 m launch. See compute::svo::BakeRect.
//
// The rect is given in canvas texels plus its own world origin and step, the
// same shape terrain_canvas.cu's kernels take, so the texel->world affine has
// one definition on the host (bakeRectToWorld) and both consumers agree.
// ===========================================================================
__global__ void bake_local_to_global_kernel(
    CUsurfObject globalCanvas,
    CUtexObject localMap,
    uint32_t rectX0, uint32_t rectZ0,
    uint32_t rectW,  uint32_t rectH,
    float rectWorldMinX, float rectWorldMinZ,
    float stepX, float stepZ,
    float localMinX, float localMinZ,
    float localMaxX, float localMaxZ,
    uint32_t canvasRes)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rectW || j >= rectH) return;

    uint32_t x = rectX0 + i;
    uint32_t z = rectZ0 + j;
    if (x >= canvasRes || z >= canvasRes) return;

    float worldX = rectWorldMinX + (float)i * stepX;
    float worldZ = rectWorldMinZ + (float)j * stepZ;

    float spanX = localMaxX - localMinX;
    float spanZ = localMaxZ - localMinZ;
    if (!(spanX > 0.0f) || !(spanZ > 0.0f)) return;

    // Still tested per texel even though the dispatch is clipped to the patch:
    // the rect rounds OUTWARD, so its fringe texels have centres outside the
    // authored patch and must not be claimed.
    if (worldX >= localMinX && worldX <= localMaxX &&
        worldZ >= localMinZ && worldZ <= localMaxZ)
    {
        float localU = (worldX - localMinX) / spanX;
        float localV = (worldZ - localMinZ) / spanZ;

        float localH = tex2D<float>(localMap, localU, localV);

        surf2Dwrite(localH, globalCanvas, (int)(x * sizeof(float)), (int)z);
    }
}