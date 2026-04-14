#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Константы состояний SVO (должны совпадать с C++)
#define SVO_PAGE_EMPTY    0xFFFFFFFF
#define SVO_PAGE_SOLID    0xFFFFFFFE
#define SVO_PAGE_FALLBACK 0xFFFFFFFD

struct DrawIndirectArgs {
    uint32_t IndexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartIndexLocation;
    int32_t  BaseVertexLocation;
    uint32_t StartInstanceLocation;
};

struct alignas(4) TileInstance { uint32_t packedXZ; };
struct alignas(8) ShellInstance {
    uint16_t x, y, z;
    uint16_t packedNormal;
};

// ===========================================================================
// Kernel 1: mark_and_compact_2d_tiles_kernel
// Читает pageTable. Если в столбце Y есть хотя бы один FALLBACK -> создаем тайл.
// ===========================================================================
extern "C" __global__ void mark_and_compact_2d_tiles_kernel(
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    const uint32_t* pageTable,
    DrawIndirectArgs* tileArgs,
    TileInstance* outTiles,
    uint32_t maxTiles)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cz = blockIdx.y * blockDim.y + threadIdx.y;

    if (cx >= gridX || cz >= gridZ) return;

    bool hasFallback = false;
    for (uint32_t cy = 0; cy < gridY; ++cy) {
        uint32_t state = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];
        if (state == SVO_PAGE_FALLBACK) {
            hasFallback = true;
            break; 
        }
    }

    if (hasFallback) {
        uint32_t slot = atomicAdd(&tileArgs->InstanceCount, 1u);
        if (slot < maxTiles) {
            outTiles[slot].packedXZ = (cx & 0xFFFF) | ((cz & 0xFFFF) << 16);
        }
    }
}

// Вспомогательная функция для проверки соседей
__device__ inline uint8_t getVoxelDensityLOD(
    int gx, int gy, int gz, 
    const uint32_t* pageTable, 
    const uint8_t* lodPool, 
    int gridX, int gridY, int gridZ,
    int lodDim) 
{
    if (gx < 0 || gy < 0 || gz < 0) return 0;
    
    int cx = gx / lodDim; int cy = gy / lodDim; int cz = gz / lodDim;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];
    
    if (pageState == SVO_PAGE_EMPTY) return 0;
    if (pageState == SVO_PAGE_SOLID) return 255;
    if (pageState == SVO_PAGE_FALLBACK) return 0; 

    int lx = gx % lodDim; int ly = gy % lodDim; int lz = gz % lodDim;
    return lodPool[pageState * (lodDim*lodDim*lodDim) + ly * (lodDim*lodDim) + lz * lodDim + lx];
}

// ===========================================================================
// Kernel 2: extract_shell_voxels_lod_kernel
// Grid: 3D (launchGridX, launchGridY, launchGridZ)
// ===========================================================================
extern "C" __global__ void extract_shell_voxels_lod_kernel(
    const uint32_t* pageTable,
    const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    int lodDim,
    float camX, float camY, float camZ, 
    float minDist, float maxDist,       
    uint32_t startX, uint32_t startY, uint32_t startZ, 
    DrawIndirectArgs* shellArgs,
    ShellInstance* outInstances,
    uint32_t maxShellVoxels)
{
    // 1. Shift block index by the start offsets to get absolute chunk coordinates
    uint32_t cx = startX + blockIdx.x;
    uint32_t cy = startY + blockIdx.y;
    uint32_t cz = startZ + blockIdx.z;

    // --- Distance Culling at the chunk level ---
    float chunkCenterX = cx * 32.0f + 16.0f;
    float chunkCenterY = cy * 32.0f + 16.0f;
    float chunkCenterZ = cz * 32.0f + 16.0f;

    float dx = chunkCenterX - camX;
    float dy = chunkCenterY - camY;
    float dz = chunkCenterZ - camZ;
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);

    if (dist < minDist || dist > maxDist) return;
    // --------------------------------------------------

    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];
    if (pageState == SVO_PAGE_EMPTY || pageState == SVO_PAGE_SOLID || pageState == SVO_PAGE_FALLBACK) {
        return; 
    }

    // === [NEW] SHARED MEMORY CACHE ===
    // Max lodDim is 32. 32*32*32 = 32768 bytes (32 KB), safely fits in standard 48 KB shared mem.
    __shared__ uint8_t s_chunk[32768]; 
    
    uint32_t totalVoxels = lodDim * lodDim * lodDim;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t numThreads = blockDim.x * blockDim.y;

    // Cooperative loading: all threads in the block fetch chunk data into shared memory
    for (uint32_t i = tid; i < totalVoxels; i += numThreads) {
        s_chunk[i] = lodPool[pageState * totalVoxels + i];
    }
    __syncthreads(); // Wait for all threads to finish loading
    // ==================================

    // Iterate through the chunk volume
    for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {
            for (int ly = 0; ly < lodDim; ++ly) {
                
                // Read OUR density from super-fast Shared Memory
                uint32_t localIdx = ly * (lodDim * lodDim) + lz * lodDim + lx;
                uint8_t myDensity = s_chunk[localIdx];

                if (myDensity > 127) { 
                    int gx = cx * lodDim + lx;
                    int gy = cy * lodDim + ly;
                    int gz = cz * lodDim + lz;

                    // [NEW] Hybrid Neighbor Checking
                    // If neighbor is inside our chunk -> read from s_chunk.
                    // If neighbor is outside -> fallback to global memory (getVoxelDensityLOD).
                    uint8_t dxp = (lx + 1 < lodDim) ? s_chunk[ly * (lodDim*lodDim) + lz * lodDim + (lx + 1)] : getVoxelDensityLOD(gx+1, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    uint8_t dxm = (lx > 0)          ? s_chunk[ly * (lodDim*lodDim) + lz * lodDim + (lx - 1)] : getVoxelDensityLOD(gx-1, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    
                    uint8_t dyp = (ly + 1 < lodDim) ? s_chunk[(ly + 1) * (lodDim*lodDim) + lz * lodDim + lx] : getVoxelDensityLOD(gx, gy+1, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    uint8_t dym = (ly > 0)          ? s_chunk[(ly - 1) * (lodDim*lodDim) + lz * lodDim + lx] : getVoxelDensityLOD(gx, gy-1, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    
                    uint8_t dzp = (lz + 1 < lodDim) ? s_chunk[ly * (lodDim*lodDim) + (lz + 1) * lodDim + lx] : getVoxelDensityLOD(gx, gy, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    uint8_t dzm = (lz > 0)          ? s_chunk[ly * (lodDim*lodDim) + (lz - 1) * lodDim + lx] : getVoxelDensityLOD(gx, gy, gz-1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

                    bool isShell = (dxp <= 127) || (dxm <= 127) || (dyp <= 127) || (dym <= 127) || (dzp <= 127) || (dzm <= 127);

                    if (isShell) {
                        uint32_t slot = atomicAdd(&shellArgs->InstanceCount, 1u);
                        if (slot < maxShellVoxels) {
                            
                            // Normal packing logic remains the same
                            float nx = (float)dxm - (float)dxp;
                            float ny = (float)dym - (float)dyp;
                            float nz = (float)dzm - (float)dzp;

                            float len = sqrtf(nx*nx + ny*ny + nz*nz);
                            if (len > 0.0001f) {
                                nx /= len; ny /= len; nz /= len;
                            } else {
                                nx = 0.0f; ny = 1.0f; nz = 0.0f; 
                            }

                            nx = nx * 0.5f + 0.5f; ny = ny * 0.5f + 0.5f; nz = nz * 0.5f + 0.5f;

                            uint16_t qx = min((uint16_t)(nx * 31.0f + 0.5f), (uint16_t)31); 
                            uint16_t qy = min((uint16_t)(ny * 63.0f + 0.5f), (uint16_t)63); 
                            uint16_t qz = min((uint16_t)(nz * 31.0f + 0.5f), (uint16_t)31); 

                            outInstances[slot].x = (uint16_t)gx;
                            outInstances[slot].y = (uint16_t)gy;
                            outInstances[slot].z = gridZ * lodDim - (uint16_t)gz;
                            outInstances[slot].packedNormal = (qx << 11) | (qy << 5) | qz; 
                        }
                    }
                }
            }
        }
    }
}