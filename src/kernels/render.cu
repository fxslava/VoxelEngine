#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_device_runtime_api.h>

// Константы состояний SVO (должны совпадать с C++)
#define SVO_PAGE_EMPTY    0xFFFFFFFF
#define SVO_PAGE_SOLID    0xFFFFFFFE
#define SVO_PAGE_FALLBACK 0xFFFFFFFD

// 16 байт - Для классического DrawInstanced (Воксели)
struct DrawIndirectArgs {
    uint32_t VertexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartVertexLocation;
    uint32_t StartInstanceLocation;
};

// 20 байт - Для DrawIndexedInstanced (Тайлы патчей)
struct DrawIndexedIndirectArgs {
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
// Kernel 1: mark_and_compact_2d_tiles_kernel (FALLBACK TILES)
// ===========================================================================
extern "C" __global__ void mark_and_compact_2d_tiles_kernel(
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    const uint32_t* pageTable,
    DrawIndexedIndirectArgs* tileArgs, // ИСПОЛЬЗУЕТ 20-БАЙТНУЮ СТРУКТУРУ!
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
    const uint32_t* pageTable, const uint8_t* lodPool, 
    int gridX, int gridY, int gridZ, int lodDim) 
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
// Kernel 2: extract_shell_voxels_lod_kernel (CLASSIC SHELLS)
// ===========================================================================
extern "C" __global__ void extract_shell_voxels_lod_kernel(
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    float camX, float camY, float camZ, float minDist, float maxDist,       
    uint32_t startX, uint32_t startY, uint32_t startZ, 
    DrawIndirectArgs* shellArgs, // ИСПОЛЬЗУЕТ 16-БАЙТНУЮ СТРУКТУРУ!
    ShellInstance* outInstances, uint32_t maxShellVoxels)
{
    uint32_t cx = startX + blockIdx.x;
    uint32_t cy = startY + blockIdx.y;
    uint32_t cz = startZ + blockIdx.z;

    float chunkCenterX = cx * 32.0f + 16.0f;
    float chunkCenterY = cy * 32.0f + 16.0f;
    float chunkCenterZ = cz * 32.0f + 16.0f;

    float dx = chunkCenterX - camX, dy = chunkCenterY - camY, dz = chunkCenterZ - camZ;
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);

    if (dist < minDist || dist > maxDist) return;

    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];
    if (pageState == SVO_PAGE_EMPTY || pageState == SVO_PAGE_SOLID || pageState == SVO_PAGE_FALLBACK) return; 

    __shared__ uint8_t s_chunk[32768]; 
    uint32_t totalVoxels = lodDim * lodDim * lodDim;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t numThreads = blockDim.x * blockDim.y;

    for (uint32_t i = tid; i < totalVoxels; i += numThreads) {
        s_chunk[i] = lodPool[pageState * totalVoxels + i];
    }
    __syncthreads(); 

    for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {
            
            int gx = cx * lodDim + lx, gz = cz * lodDim + lz;

            uint8_t dxp_base = (lx + 1 < lodDim), dxm_base = (lx > 0);
            uint8_t dzp_base = (lz + 1 < lodDim), dzm_base = (lz > 0);

            int gy = cy * lodDim - 1;
            uint8_t dym = getVoxelDensityLOD(gx, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
            uint8_t myDensity = s_chunk[lz * lodDim + lx];

            for (int ly = 0; ly < lodDim; ++ly) {
                gy = cy * lodDim + ly;
                uint8_t dyp = (ly + 1 < lodDim) ? s_chunk[(ly + 1) * (lodDim*lodDim) + lz * lodDim + lx] : getVoxelDensityLOD(gx, gy+1, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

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
                            outInstances[slot].packedNormal = (15 << 11) | (63 << 5) | 15; 
                        }
                    }
                }
                dym = myDensity; myDensity = dyp;
            }
        }
    }
}

// ===========================================================================
// Kernel: clamp_count_kernel
// InstanceCount растет atomicAdd'ом без ограничения, а записи инстансов
// отбрасываются при slot >= max. Без клампа DrawInstanced читает
// незаписанные слоты буфера — камерозависимые "срезы" и мусорные воксели.
// Запускается 1 потоком сразу после extraction-ядра на том же стриме.
// ===========================================================================
extern "C" __global__ void clamp_count_kernel(uint32_t* count, uint32_t maxCount) {
    if (*count > maxCount) *count = maxCount;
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
        if (lx < lodDim && lz < lodDim) voxelColumnMarks[chunkSlot * (lodDim * lodDim) + lz * lodDim + lx] = 0u;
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
    DrawIndirectArgs* shellArgs, // ИСПОЛЬЗУЕТ 16-БАЙТНУЮ СТРУКТУРУ!
    ShellInstance* outInstances, uint32_t maxShellVoxels)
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
                
                outInstances[writeSlot].packedNormal = (15 << 11) | (63 << 5) | 15; 
            }
            localOffset++;
        }
        // Кламп к вместимости буфера: записи выше maxShellVoxels отброшены,
        // и InstanceCount не имеет права указывать за пределы записанного.
        atomicMax(&shellArgs->InstanceCount, min(baseWriteSlot + localOffset, maxShellVoxels));
    }
}

// ===========================================================================
// Kernel: extract_mc_cells_lod_kernel (Прямое извлечение ячеек для MeshBuilder)
// ===========================================================================
extern "C" __global__ void extract_mc_cells_lod_kernel(
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    float camX, float camY, float camZ, float minDist, float maxDist,       
    uint32_t startX, uint32_t startY, uint32_t startZ, 
    DrawIndirectArgs* mcArgs, 
    ShellInstance* outCells, uint32_t maxCells)
{
    uint32_t cx = startX + blockIdx.x;
    uint32_t cy = startY + blockIdx.y;
    uint32_t cz = startZ + blockIdx.z;

    float chunkCenterX = cx * 32.0f + 16.0f;
    float chunkCenterY = cy * 32.0f + 16.0f;
    float chunkCenterZ = cz * 32.0f + 16.0f;

    float dx = chunkCenterX - camX, dy = chunkCenterY - camY, dz = chunkCenterZ - camZ;
    float dist = sqrtf(dx*dx + dy*dy + dz*dz);

    if (dist < minDist || dist > maxDist) return;

    // Быстрая отбраковка пустых/полных макро-чанков
    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];

    bool isUniformChunk = (pageState == SVO_PAGE_EMPTY || pageState == SVO_PAGE_SOLID || pageState == SVO_PAGE_FALLBACK);

    // [FIX] Добавлены циклы Grid-Stride для обработки всех 32x32 колонок
    // даже если блок потоков ограничен размером 16x16!
    for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {
            
            for (int ly = 0; ly < lodDim; ++ly) {

                // Мы вычисляем только те ячейки, которые лежат на границе (+X, +Y, +Z) с соседним чанком.
                if (isUniformChunk && (lx != lodDim - 1) && (ly != lodDim - 1) && (lz != lodDim - 1)) {
                    continue; 
                }

                int gx = cx * lodDim + lx;
                int gy = cy * lodDim + ly;
                int gz = cz * lodDim + lz;

                // Получаем 8 углов ячейки (Стандарт Paul Bourke)
                uint8_t d0 = getVoxelDensityLOD(gx,   gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d1 = getVoxelDensityLOD(gx+1, gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d2 = getVoxelDensityLOD(gx+1, gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d3 = getVoxelDensityLOD(gx,   gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d4 = getVoxelDensityLOD(gx,   gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d5 = getVoxelDensityLOD(gx+1, gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d6 = getVoxelDensityLOD(gx+1, gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d7 = getVoxelDensityLOD(gx,   gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

                bool hasSolid = (d0>127)||(d1>127)||(d2>127)||(d3>127)||(d4>127)||(d5>127)||(d6>127)||(d7>127);
                bool hasEmpty = (d0<=127)||(d1<=127)||(d2<=127)||(d3<=127)||(d4<=127)||(d5<=127)||(d6<=127)||(d7<=127);

                if (hasSolid && hasEmpty) {
                    uint32_t slot = atomicAdd(&mcArgs->InstanceCount, 1u);
                    if (slot < maxCells) {
                        outCells[slot].x = (uint16_t)gx;
                        outCells[slot].y = (uint16_t)gy;
                        outCells[slot].z = (uint16_t)gz;
                    }
                }
            }
        }
    }
}

// ===========================================================================
// Kernel: mark_mc_cells_kernel (Для Graph-пайплайна LOD 2)
// ===========================================================================
extern "C" __global__ void mark_mc_cells_kernel(
    const uint32_t* activeChunkIndices, const uint32_t* activeChunkCountPtr,
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    uint32_t* cellColumnMarks) 
{
    uint32_t activeChunkCount = *activeChunkCountPtr;
    uint32_t chunkSlot = blockIdx.x;

    if (chunkSlot >= activeChunkCount) {
        // [FIX] Также исправлена очистка массива через цикл
        for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
            for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {
                cellColumnMarks[chunkSlot * (lodDim * lodDim) + lz * lodDim + lx] = 0u;
            }
        }
        return;
    }

    uint32_t macroIdx = activeChunkIndices[chunkSlot];
    uint32_t cx = macroIdx % gridX, cz = (macroIdx / gridX) % gridZ, cy = macroIdx / (gridX * gridZ);
    uint32_t markBaseIdx = chunkSlot * (lodDim * lodDim);

    // [FIX] Добавлены циклы Grid-Stride
    for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {

            int gx = cx * lodDim + lx;
            int gz = cz * lodDim + lz;
            uint32_t bitfield = 0; 

            for (int ly = 0; ly < lodDim; ++ly) {
                int gy = cy * lodDim + ly;

                uint8_t d0 = getVoxelDensityLOD(gx,   gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d1 = getVoxelDensityLOD(gx+1, gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d2 = getVoxelDensityLOD(gx+1, gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d3 = getVoxelDensityLOD(gx,   gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d4 = getVoxelDensityLOD(gx,   gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d5 = getVoxelDensityLOD(gx+1, gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d6 = getVoxelDensityLOD(gx+1, gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);
                uint8_t d7 = getVoxelDensityLOD(gx,   gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim);

                bool hasSolid = (d0>127)||(d1>127)||(d2>127)||(d3>127)||(d4>127)||(d5>127)||(d6>127)||(d7>127);
                bool hasEmpty = (d0<=127)||(d1<=127)||(d2<=127)||(d3<=127)||(d4<=127)||(d5<=127)||(d6<=127)||(d7<=127);

                if (hasSolid && hasEmpty) bitfield |= (1u << ly); 
            }
            cellColumnMarks[markBaseIdx + lz * lodDim + lx] = bitfield;
        }
    }
}