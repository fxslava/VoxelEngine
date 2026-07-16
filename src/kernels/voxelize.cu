#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2; // Pad to 16 bytes for efficient shared-memory reads
};

// ---------------------------------------------------------------------------
// Kernel 1: analyze_mark_kernel
// Now works EXCLUSIVELY in integer voxel space.
// ---------------------------------------------------------------------------
// 0 = Empty, 1 = Surface (Needs Voxelization), 2 = Solid
extern "C" __global__ void analyze_mark_kernel(
    CUsurfObject minMaxSurf,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    uint32_t minMaxWidth, uint32_t minMaxHeight,
    float maxVoxelY, 
    uint8_t* isActive)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;

    if (cx >= minMaxWidth || cz >= minMaxHeight) {
        isActive[idx] = 0;
        return;
    }

    float4 result = surf2Dread<float4>(minMaxSurf, cx * sizeof(float4), cz);
    
    uint32_t vmin = (uint32_t)(result.x * maxVoxelY); 
    uint32_t vmax = (uint32_t)(result.y * maxVoxelY) + 1;

    uint32_t chunkMinY = cy * 32;
    uint32_t chunkMaxY = chunkMinY + 31;

    // State logic
    if (chunkMinY > vmax) {
        isActive[idx] = 0; // Air
    } else if (chunkMaxY < vmin) {
        isActive[idx] = 2; // Solid (deep underground)
    } else {
        // The chunk intersects the terrain. Decide who renders it.
        if (result.z > 0.5f || result.w > 0.5f) {
            isActive[idx] = 1; // Voxelization (complex terrain, arches, cliffs)
        } else {
            isActive[idx] = 3; // Fallback (smooth terrain, drawn via the heightmap)
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: analyze_compact_kernel
// Now it's just an elementary scatter. (Easily replaced with CUB later.)
// ---------------------------------------------------------------------------
extern "C" __global__ void analyze_compact_kernel(
    uint32_t        gridX, uint32_t gridY, uint32_t gridZ,
    const uint8_t* isActive,
    uint32_t* chunkCount,
    ChunkParams* chunkList,
    uint32_t        maxChunks
)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    uint32_t idx = (cy * gridX * gridZ) + (cz * gridX) + cx;
    if (isActive[idx] == 1) {
        uint32_t slot = atomicAdd(chunkCount, 1u);

        if (slot < maxChunks) {
            ChunkParams p;
            // The explicit cast silences compiler warnings
            p.cx = (uint16_t)cx; 
            p.cy = (uint16_t)cy; 
            p.cz = (uint16_t)cz; 
            p._pad = 0;
            p.pageIndex = 0; 
            chunkList[slot] = p;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: voxelize_chunk_kernel
// Freed from world coordinates. Addressing as straightforward as possible.
// ---------------------------------------------------------------------------
extern "C" __global__ void voxelize_chunk_kernel(
    CUtexObject        heightmap,
    uint32_t           heightmapWidth, 
    uint32_t           heightmapHeight,
    float              maxVoxelY,
    const ChunkParams* chunkList, 
    uint32_t           chunkCount,
    uint8_t* poolLOD0   // ADDED: pass the LOD 0 pool
)
{
    uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    __shared__ ChunkParams s_chunk;

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_chunk = chunkList[chunkIdx];
    }
    __syncthreads();

    uint32_t lx = threadIdx.x;
    uint32_t lz = threadIdx.y;

    uint32_t globalX = s_chunk.cx * 32 + lx;
    uint32_t globalZ = s_chunk.cz * 32 + lz;

    float u = (globalX + 0.5f) / (float)heightmapWidth;
    float v = (globalZ + 0.5f) / (float)heightmapHeight;

    float rawH = tex2DLod<float>(heightmap, u, v, 0.0f);
    float absoluteVoxelY = rawH * maxVoxelY;

    float localH = absoluteVoxelY - (float)(s_chunk.cy * 32);

    if (localH < 0.0f) localH = 0.0f;
    if (localH > 32.0f) localH = 32.0f;

    int   solidTop = (int)localH;
    float frac     = localH - (float)solidTop;

    // ADDED: compute the pointer from pageIndex
    // 32768 is the LOD0 chunk size in bytes (32*32*32)
    uint8_t* outDensityPtr = poolLOD0 + s_chunk.pageIndex * 32768;

    for (uint32_t y = 0; y < 32u; ++y) {
        uint8_t density = 0u;
        if ((int)y < solidTop) {
            density = 255u;
        } else if ((int)y == solidTop && frac > 0.0f) {
            density = (uint8_t)(frac * 255.0f + 0.5f);
        }
        
        outDensityPtr[y * 1024u + lz * 32u + lx] = density;
    }
}
