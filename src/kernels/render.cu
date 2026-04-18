#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_device_runtime_api.h>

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
    // 1. Смещение индекса блока
    uint32_t cx = startX + blockIdx.x;
    uint32_t cy = startY + blockIdx.y;
    uint32_t cz = startZ + blockIdx.z;

    // --- Куллинг по дистанции ---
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

    // --- Кэширование в Shared Memory ---
    __shared__ uint8_t s_chunk[32768]; 
    
    uint32_t totalVoxels = lodDim * lodDim * lodDim;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t numThreads = blockDim.x * blockDim.y;

    for (uint32_t i = tid; i < totalVoxels; i += numThreads) {
        s_chunk[i] = lodPool[pageState * totalVoxels + i];
    }
    __syncthreads(); 

    // --- Оптимизированный цикл со скользящим окном по оси Y ---
    for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {
            
            int gx = cx * lodDim + lx;
            int gz = cz * lodDim + lz;

            // Соседи по X и Z неизменны для всего столбца Y
            uint8_t dxp_base = (lx + 1 < lodDim);
            uint8_t dxm_base = (lx > 0);
            uint8_t dzp_base = (lz + 1 < lodDim);
            uint8_t dzm_base = (lz > 0);

            // Инициализация нижней границы окна (ly = -1)
            int gy = cy * lodDim - 1;
            uint8_t dym = getVoxelDensityLOD(gx, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
            uint8_t myDensity = s_chunk[lz * lodDim + lx];

            for (int ly = 0; ly < lodDim; ++ly) {
                gy = cy * lodDim + ly;
                
                // Читаем верхнего соседа
                uint8_t dyp = (ly + 1 < lodDim) ? 
                    s_chunk[(ly + 1) * (lodDim*lodDim) + lz * lodDim + lx] : 
                    getVoxelDensityLOD(gx, gy+1, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

                if (myDensity > 127) { 
                    uint8_t dxp = dxp_base ? s_chunk[ly * (lodDim*lodDim) + lz * lodDim + (lx + 1)] : getVoxelDensityLOD(gx+1, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    uint8_t dxm = dxm_base ? s_chunk[ly * (lodDim*lodDim) + lz * lodDim + (lx - 1)] : getVoxelDensityLOD(gx-1, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    
                    uint8_t dzp = dzp_base ? s_chunk[ly * (lodDim*lodDim) + (lz + 1) * lodDim + lx] : getVoxelDensityLOD(gx, gy, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                    uint8_t dzm = dzm_base ? s_chunk[ly * (lodDim*lodDim) + (lz - 1) * lodDim + lx] : getVoxelDensityLOD(gx, gy, gz-1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

                    if ((dxp <= 127) || (dxm <= 127) || (dyp <= 127) || (dym <= 127) || (dzp <= 127) || (dzm <= 127)) {
                        uint32_t slot = atomicAdd(&shellArgs->InstanceCount, 1u);
                        if (slot < maxShellVoxels) {
                            outInstances[slot].x = (uint16_t)gx;
                            outInstances[slot].y = (uint16_t)gy;
                            outInstances[slot].z = (uint16_t)gz;
                            
                            // ЗЕРО-МАТЕМАТИКА: Жестко кодируем нормаль, направленную вверх (0, 1, 0)
                            // Для формата 5-6-5: nx=0.5 -> 15, ny=1.0 -> 63, nz=0.5 -> 15
                            outInstances[slot].packedNormal = (15 << 11) | (63 << 5) | 15; 
                        }
                    }
                }
                
                // Сдвиг окна вверх
                dym = myDensity;
                myDensity = dyp;
            }
        }
    }
}

// 1. Ядро поиска активных макро-чанков
extern "C" __global__ void find_active_chunks_kernel(
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    float camX, float camY, float camZ, float minDist, float maxDist,
    const uint32_t* pageTable, uint32_t* activeChunkIndices, uint32_t* activeChunkCount)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t cz = blockIdx.z * blockDim.z + threadIdx.z;

    if (cx >= gridX || cy >= gridY || cz >= gridZ) return;

    float dx = (cx * 32.0f + 16.0f) - camX;
    float dy = (cy * 32.0f + 16.0f) - camY;
    float dz = (cz * 32.0f + 16.0f) - camZ;
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);

    if (dist >= minDist && dist <= maxDist) {
        uint32_t macroIdx = (cy * gridX * gridZ) + (cz * gridX) + cx;
        uint32_t pageState = pageTable[macroIdx];
        if (pageState != SVO_PAGE_EMPTY && pageState != SVO_PAGE_SOLID && pageState != SVO_PAGE_FALLBACK) {
            uint32_t slot = atomicAdd(activeChunkCount, 1u);
            activeChunkIndices[slot] = macroIdx;
        }
    }
}

extern "C" __global__ void evaluate_scan_condition_kernel(const uint32_t* activeChunkCountPtr, cudaGraphConditionalHandle handle) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        cudaGraphSetConditional(handle, (*activeChunkCountPtr > 0) ? 1 : 0);
    }
}

extern "C" __global__ void mark_shell_voxels_kernel(
    const uint32_t* activeChunkIndices, const uint32_t* activeChunkCountPtr,
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    uint32_t* voxelColumnMarks) 
{
    uint32_t activeChunkCount = *activeChunkCountPtr;
    uint32_t chunkSlot = blockIdx.x;
    uint32_t lx = threadIdx.x;
    uint32_t lz = threadIdx.y;

    if (chunkSlot >= activeChunkCount) {
        if (lx < lodDim && lz < lodDim) {
            voxelColumnMarks[chunkSlot * (lodDim * lodDim) + lz * lodDim + lx] = 0u;
        }
        return;
    }

    uint32_t macroIdx = activeChunkIndices[chunkSlot];
    uint32_t cx = macroIdx % gridX, cz = (macroIdx / gridX) % gridZ, cy = macroIdx / (gridX * gridZ);
    uint32_t markBaseIdx = chunkSlot * (lodDim * lodDim);

    __shared__ uint8_t s_chunk[32768]; 
    uint32_t totalVoxels = lodDim * lodDim * lodDim;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t numThreads = blockDim.x * blockDim.y;

    for (uint32_t i = tid; i < totalVoxels; i += numThreads) {
        s_chunk[i] = lodPool[pageTable[macroIdx] * totalVoxels + i];
    }
    __syncthreads();

    if (lx >= lodDim || lz >= lodDim) return;

    int gx = cx * lodDim + lx;
    int gz = cz * lodDim + lz;

    uint8_t dxp_base = (lx + 1 < lodDim), dxm_base = (lx > 0);
    uint8_t dzp_base = (lz + 1 < lodDim), dzm_base = (lz > 0);

    int gy = cy * lodDim - 1;
    uint8_t dym = getVoxelDensityLOD(gx, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
    uint8_t myDensity = s_chunk[lz * lodDim + lx];

    uint32_t bitfield = 0; 

    for (int ly = 0; ly < lodDim; ++ly) {
        gy = cy * lodDim + ly;
        uint8_t dyp = (ly + 1 < lodDim) ? s_chunk[(ly + 1) * (lodDim*lodDim) + lz * lodDim + lx] : getVoxelDensityLOD(gx, gy+1, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

        if (myDensity > 127) { 
            uint8_t dxp = dxp_base ? s_chunk[ly * (lodDim*lodDim) + lz * lodDim + (lx + 1)] : getVoxelDensityLOD(gx+1, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
            uint8_t dxm = dxm_base ? s_chunk[ly * (lodDim*lodDim) + lz * lodDim + (lx - 1)] : getVoxelDensityLOD(gx-1, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
            uint8_t dzp = dzp_base ? s_chunk[ly * (lodDim*lodDim) + (lz + 1) * lodDim + lx] : getVoxelDensityLOD(gx, gy, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
            uint8_t dzm = dzm_base ? s_chunk[ly * (lodDim*lodDim) + (lz - 1) * lodDim + lx] : getVoxelDensityLOD(gx, gy, gz-1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

            if ((dxp <= 127) || (dxm <= 127) || (dyp <= 127) || (dym <= 127) || (dzp <= 127) || (dzm <= 127)) {
                bitfield |= (1u << ly); 
            }
        }
        dym = myDensity; myDensity = dyp;
    }
    voxelColumnMarks[markBaseIdx + lz * lodDim + lx] = bitfield;
}

extern "C" __global__ void pack_shell_voxels_kernel(
    const uint32_t* activeChunkIndices, const uint32_t* activeChunkCountPtr,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    const uint32_t* voxelColumnMarks, const uint32_t* columnOffsets, 
    DrawIndirectArgs* shellArgs, ShellInstance* outInstances, uint32_t maxShellVoxels)
{
    uint32_t activeChunkCount = *activeChunkCountPtr;
    uint32_t columnsPerChunk = lodDim * lodDim;
    uint32_t totalColumns = activeChunkCount * columnsPerChunk;

    uint32_t globalColumnIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalColumnIdx >= totalColumns) return;

    uint32_t bitfield = voxelColumnMarks[globalColumnIdx];
    if (bitfield != 0) {
        uint32_t baseWriteSlot = columnOffsets[globalColumnIdx];
        uint32_t chunkSlot = globalColumnIdx / columnsPerChunk;
        uint32_t localColIdx = globalColumnIdx % columnsPerChunk;

        uint32_t macroIdx = activeChunkIndices[chunkSlot];
        uint32_t cx = macroIdx % gridX, cz = (macroIdx / gridX) % gridZ, cy = macroIdx / (gridX * gridZ);
        uint32_t lz = localColIdx / lodDim, lx = localColIdx % lodDim;

        uint32_t localOffset = 0;
        while (bitfield != 0) {
            int ly = __ffs(bitfield) - 1; 
            bitfield &= (bitfield - 1); 

            uint32_t writeSlot = baseWriteSlot + localOffset;
            if (writeSlot < maxShellVoxels) {
                outInstances[writeSlot].x = (uint16_t)(cx * lodDim + lx);
                outInstances[writeSlot].y = (uint16_t)(cy * lodDim + ly);
                outInstances[writeSlot].z = (uint16_t)(cz * lodDim + lz);
                
                // В будущем: чтение нормалей из памяти или передача базовой заглушки
                outInstances[writeSlot].packedNormal = (15 << 11) | (63 << 5) | 15; 
            }
            localOffset++;
        }
        atomicMax(&shellArgs->InstanceCount, baseWriteSlot + localOffset);
    }
}