#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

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

    if (worldX >= localMinX && worldX <= localMaxX &&
        worldZ >= localMinZ && worldZ <= localMaxZ)
    {
        float localU = (worldX - localMinX) / spanX;
        float localV = (worldZ - localMinZ) / spanZ;

        float localH = tex2D<float>(localMap, localU, localV);

        surf2Dwrite(localH, globalCanvas, (int)(x * sizeof(float)), (int)z);
    }
}

// ---- THE BATCHED RESIDENCY UNPACK ---------------------------------------------------
//
// ONE LAUNCH FOR A WHOLE FRAME'S RESIDENCY GRANTS, replacing one cuMemcpyDtoDAsync per
// granted page. The streamed pagers do not decode anything -- a grant is a 32 KiB copy out
// of the toroidal window into an SVO arena slot -- and issuing those one at a time spends
// the driver's per-launch overhead on every neighbour of every chunk in the batch. At the
// shipping batch size that is up to 64 chunks x 11 neighbours of launch overhead for
// 22 MiB of copying that the hardware finishes in microseconds.
//
// ONE BLOCK PER PAGE, vectorised to uint4. A page is SVO_PAGE_VOXELS (32768 B) = 2048
// uint4, so a 256-thread block moves it in eight coalesced iterations. Both ends are
// 32 KiB-strided allocations out of cuMemAlloc pools, so the 16-byte alignment uint4
// requires is guaranteed by construction rather than assumed.
//
// The pairs are DEVICE POINTERS resolved on the host. Deliberately: the window's addressing
// is toroidal and the arena's is a ledger, and neither is something a kernel should be
// taught to walk -- see ToroidalPageCache::findChunk, which is where a pair comes from.
struct alignas(16) PageCopyPair {
    const uint8_t* src;
    uint8_t*       dst;
};

extern "C" __global__ void copy_pages_batched_kernel(
    const PageCopyPair* pairs,
    uint32_t pairCount,
    uint32_t pageBytes)
{
    const uint32_t i = blockIdx.x;
    if (i >= pairCount) return;

    const uint4* src = reinterpret_cast<const uint4*>(pairs[i].src);
    uint4*       dst = reinterpret_cast<uint4*>(pairs[i].dst);

    const uint32_t vectors = pageBytes >> 4;
    for (uint32_t k = threadIdx.x; k < vectors; k += blockDim.x) dst[k] = src[k];
}
