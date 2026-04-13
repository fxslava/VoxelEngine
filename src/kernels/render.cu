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
    uint16_t x;
    uint16_t y;
    uint16_t z;
    uint16_t packedNormal; // Упакованная нормаль (X: 5 бит, Y: 6 бит, Z: 5 бит)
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
__device__ inline uint8_t getVoxelDensity(
    int gx, int gy, int gz, 
    const uint32_t* pageTable, 
    const uint8_t* voxelPool, 
    int gridX, int gridY, int gridZ) 
{
    if (gx < 0 || gy < 0 || gz < 0) return 0;
    
    int cx = gx / 32; int cy = gy / 32; int cz = gz / 32;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];
    
    if (pageState == SVO_PAGE_EMPTY) return 0;
    if (pageState == SVO_PAGE_SOLID) return 255;
    if (pageState == SVO_PAGE_FALLBACK) return 0; 

    int lx = gx % 32; int ly = gy % 32; int lz = gz % 32;
    return voxelPool[pageState * 32768 + ly * 1024 + lz * 32 + lx];
}

// ===========================================================================
// Kernel 2: extract_shell_voxels_kernel
// Сетка запуска: 3D Grid (gridX, gridY, gridZ), Block (например, 16, 16, 1).
// ===========================================================================
extern "C" __global__ void extract_shell_voxels_kernel(
    const uint32_t* pageTable,
    const uint8_t* voxelPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    DrawIndirectArgs* shellArgs,
    ShellInstance* outInstances,
    uint32_t maxShellVoxels)
{
    uint32_t cx = blockIdx.x;
    uint32_t cy = blockIdx.y;
    uint32_t cz = blockIdx.z;

    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];
    if (pageState == SVO_PAGE_EMPTY || pageState == SVO_PAGE_SOLID || pageState == SVO_PAGE_FALLBACK) {
        return; 
    }

    // ВАЖНО: Теперь мы итерируемся по осям X и Z с шагом blockDim
    for (uint32_t lz = threadIdx.y; lz < 32; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < 32; lx += blockDim.x) {
            
            // Ось Y обрабатываем целиком
            for (int ly = 0; ly < 32; ++ly) {
                uint8_t myDensity = voxelPool[pageState * 32768 + ly * 1024 + lz * 32 + lx];

                if (myDensity > 127) { 
                    int gx = cx * 32 + lx;
                    int gy = cy * 32 + ly;
                    int gz = cz * 32 + lz;

                    uint8_t dxp = getVoxelDensity(gx+1, gy, gz, pageTable, voxelPool, gridX, gridY, gridZ);
                    uint8_t dxm = getVoxelDensity(gx-1, gy, gz, pageTable, voxelPool, gridX, gridY, gridZ);
                    uint8_t dyp = getVoxelDensity(gx, gy+1, gz, pageTable, voxelPool, gridX, gridY, gridZ);
                    uint8_t dym = getVoxelDensity(gx, gy-1, gz, pageTable, voxelPool, gridX, gridY, gridZ);
                    uint8_t dzp = getVoxelDensity(gx, gy, gz+1, pageTable, voxelPool, gridX, gridY, gridZ);
                    uint8_t dzm = getVoxelDensity(gx, gy, gz-1, pageTable, voxelPool, gridX, gridY, gridZ);

                    bool isShell = (dxp <= 127) || (dxm <= 127) || (dyp <= 127) || (dym <= 127) || (dzp <= 127) || (dzm <= 127);

                    if (isShell) {
                        uint32_t slot = atomicAdd(&shellArgs->InstanceCount, 1u);
                        if (slot < maxShellVoxels) {
                            
                            float nx = (float)dxm - (float)dxp;
                            float ny = (float)dym - (float)dyp;
                            float nz = (float)dzm - (float)dzp;

                            float len = sqrtf(nx*nx + ny*ny + nz*nz);
                            if (len > 0.0001f) {
                                nx /= len; ny /= len; nz /= len;
                            } else {
                                nx = 0.0f; ny = 1.0f; nz = 0.0f; 
                            }

                            nx = nx * 0.5f + 0.5f;
                            ny = ny * 0.5f + 0.5f;
                            nz = nz * 0.5f + 0.5f;

                            uint16_t qx = (uint16_t)(nx * 31.0f + 0.5f); 
                            uint16_t qy = (uint16_t)(ny * 63.0f + 0.5f); 
                            uint16_t qz = (uint16_t)(nz * 31.0f + 0.5f); 

                            qx = min(qx, (uint16_t)31);
                            qy = min(qy, (uint16_t)63);
                            qz = min(qz, (uint16_t)31);

                            uint16_t packedNormal = (qx << 11) | (qy << 5) | qz;

                            outInstances[slot].x = (uint16_t)gx;
                            outInstances[slot].y = (uint16_t)gy;
                            outInstances[slot].z = gridZ * 32 - (uint16_t)gz;
                            outInstances[slot].packedNormal = packedNormal; 
                        }
                    }
                }
            }
        }
    }
}