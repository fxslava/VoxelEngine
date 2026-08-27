#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_device_runtime_api.h>

#include "svo_page_state.cuh"
#include "svo_sampler.cuh"

struct DrawIndirectArgs {
    uint32_t VertexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartVertexLocation;
    uint32_t StartInstanceLocation;
};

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

static_assert(sizeof(ShellInstance) == 8,
    "ShellInstance layout mismatch - must match src/renderer/renderContracts.h");
static_assert(alignof(ShellInstance) == 8,
    "ShellInstance alignment mismatch - must match src/renderer/renderContracts.h");

struct alignas(8) McLodSampling {
    const uint32_t* pageTable;
    const uint8_t*  pool;
    const SvoParentCascade* parents;
    uint32_t gridX, gridY, gridZ;
    uint32_t dim;
    uint32_t parentCount;
};
static_assert(sizeof(McLodSampling) == 48,
    "McLodSampling layout mismatch - must match compute/svo/mcContracts.h");

struct alignas(8) McBatchChunk {
    unsigned long long writeVertices;
    uint32_t writeCapacity;
    uint32_t cellBase;
    uint32_t cellCapacity;
    uint16_t cx, cy, cz, lod;
};
static_assert(sizeof(McBatchChunk) == 32,
    "McBatchChunk layout mismatch - must match compute/svo/mcContracts.h");

struct alignas(8) McChunkRequest {
    uint16_t cx, cy, cz;
    uint16_t lod;
};
static_assert(sizeof(McChunkRequest) == 8,
    "McChunkRequest layout mismatch - must match compute/svo/mcContracts.h");

extern "C" __global__ void mark_and_compact_2d_tiles_kernel(
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    const uint32_t* pageTable,
    DrawIndexedIndirectArgs* tileArgs,
    TileInstance* outTiles,
    uint32_t maxTiles)
{
    uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cz = blockIdx.y * blockDim.y + threadIdx.y;

    if (cx >= gridX || cz >= gridZ) return;

    bool hasFallback = false;
    bool isPromoted  = false;

    for (uint32_t cy = 0; cy < gridY; ++cy) {
        uint32_t state = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];

        if (state == SVO_PAGE_FALLBACK) {
            hasFallback = true;
        } else if (svoPageIsResident(state) || svoPageIsPending(state)) {
            isPromoted = true;
            break;
        }
    }

    if (hasFallback && !isPromoted) {
        uint32_t slot = atomicAdd(&tileArgs->InstanceCount, 1u);
        if (slot < maxTiles) {
            outTiles[slot].packedXZ = (cx & 0xFFFF) | ((cz & 0xFFFF) << 16);
        }
    }
}

extern "C" __global__ void extract_shell_voxels_lod_kernel(
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    float camX, float camY, float camZ, float minDist, float maxDist,
    uint32_t startX, uint32_t startY, uint32_t startZ,
    DrawIndirectArgs* shellArgs,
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

    if (svoPageIsSentinel(pageState)) return;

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

extern "C" __global__ void clamp_count_kernel(uint32_t* count, uint32_t maxCount) {
    if (*count > maxCount) *count = maxCount;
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

    const uint32_t pageState = pageTable[macroIdx];
    if (!svoPageIsResident(pageState)) {
        if (lx < lodDim && lz < lodDim) voxelColumnMarks[markBaseIdx + lz * lodDim + lx] = 0u;
        return;
    }

    __shared__ uint8_t s_chunk[32768];
    uint32_t totalVoxels = lodDim * lodDim * lodDim;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t numThreads = blockDim.x * blockDim.y;

    for (uint32_t i = tid; i < totalVoxels; i += numThreads) {
        s_chunk[i] = lodPool[pageState * totalVoxels + i];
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

extern "C" __global__ void count_shell_voxels_kernel(
    const uint32_t* voxelColumnMarks, uint32_t columnsPerChunk,
    uint32_t* outCounts, uint32_t outOffset)
{
    __shared__ uint32_t s_total;
    if (threadIdx.x == 0) s_total = 0;
    __syncthreads();

    const uint32_t base = blockIdx.x * columnsPerChunk;

    uint32_t local = 0;
    for (uint32_t i = threadIdx.x; i < columnsPerChunk; i += blockDim.x) {
        local += (uint32_t)__popc(voxelColumnMarks[base + i]);
    }
    atomicAdd(&s_total, local);
    __syncthreads();

    if (threadIdx.x == 0) outCounts[outOffset + blockIdx.x] = s_total;
}

extern "C" __global__ void pack_shell_voxels_kernel(
    const uint32_t* activeChunkIndices, const uint32_t* activeChunkCountPtr,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    const uint32_t* voxelColumnMarks, const uint32_t* columnOffsets,
    DrawIndirectArgs* shellArgs,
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

        atomicMax(&shellArgs->InstanceCount, min(baseWriteSlot + localOffset, maxShellVoxels));
    }
}

extern "C" __global__ void extract_mc_cells_lod_kernel(
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    const McChunkRequest* requests, uint32_t requestOffset, uint32_t requestCount,
    DrawIndirectArgs* mcArgs,
    ShellInstance* outCells, uint32_t maxCells,
    const SvoParentCascade* parents, uint32_t parentCount)
{
    if (blockIdx.x >= requestCount) return;

    const McChunkRequest req = requests[requestOffset + blockIdx.x];
    uint32_t cx = req.cx;
    uint32_t cy = req.cy;
    uint32_t cz = req.cz;

    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];

    bool isUniformChunk = svoPageIsSentinel(pageState)
                       && !svoChunkHasPlug(cx, cy, cz, pageTable, gridX, gridY, gridZ,
                                           (uint32_t)lodDim, parents, parentCount);

    for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {
            for (int ly = 0; ly < lodDim; ++ly) {
                if (isUniformChunk && (lx != lodDim - 1) && (ly != lodDim - 1) && (lz != lodDim - 1)) {
                    continue;
                }

                int gx = cx * lodDim + lx;
                int gy = cy * lodDim + ly;
                int gz = cz * lodDim + lz;

                uint8_t d0 = getVoxelDensityPlugged(gx,   gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
                uint8_t d1 = getVoxelDensityPlugged(gx+1, gy,   gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
                uint8_t d2 = getVoxelDensityPlugged(gx+1, gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
                uint8_t d3 = getVoxelDensityPlugged(gx,   gy+1, gz,   pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
                uint8_t d4 = getVoxelDensityPlugged(gx,   gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
                uint8_t d5 = getVoxelDensityPlugged(gx+1, gy,   gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
                uint8_t d6 = getVoxelDensityPlugged(gx+1, gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);
                uint8_t d7 = getVoxelDensityPlugged(gx,   gy+1, gz+1, pageTable, lodPool, gridX, gridY, gridZ, lodDim, parents, parentCount);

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

// The batched twin of extract_mc_cells_lod_kernel: one block per chunk, every chunk in the
// batch in ONE launch, and every cascade in it -- the sampling comes from a table indexed by
// the chunk's own LOD rather than from kernel arguments. Each block appends into its own
// half-open slice of the shared arena, so the blocks never contend beyond their own shared
// counter and nothing serialises them.
extern "C" __global__ void extract_mc_cells_batched_kernel(
    const McBatchChunk* __restrict__ chunks, uint32_t chunkCount,
    const McLodSampling* __restrict__ samplings,
    ShellInstance* __restrict__ outCells,
    uint32_t* __restrict__ outCellCounts)
{
    if (blockIdx.x >= chunkCount) return;

    __shared__ uint32_t sCount;

    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid == 0) sCount = 0;
    __syncthreads();

    const McBatchChunk chunk = chunks[blockIdx.x];
    const McLodSampling s    = samplings[chunk.lod];

    const uint32_t cx = chunk.cx, cy = chunk.cy, cz = chunk.cz;
    const int lodDim  = (int)s.dim;

    const uint32_t pageState = s.pageTable[((size_t)cy * s.gridX * s.gridZ) + ((size_t)cz * s.gridX) + cx];

    const bool isUniformChunk = svoPageIsSentinel(pageState)
                             && !svoChunkHasPlug(cx, cy, cz, s.pageTable, s.gridX, s.gridY, s.gridZ,
                                                 s.dim, s.parents, s.parentCount);

    for (uint32_t lz = threadIdx.y; lz < (uint32_t)lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < (uint32_t)lodDim; lx += blockDim.x) {
            for (int ly = 0; ly < lodDim; ++ly) {
                if (isUniformChunk && (lx != (uint32_t)lodDim - 1) && (ly != lodDim - 1) && (lz != (uint32_t)lodDim - 1)) {
                    continue;
                }

                int gx = cx * lodDim + lx;
                int gy = cy * lodDim + ly;
                int gz = cz * lodDim + lz;

                uint8_t d0 = getVoxelDensityPlugged(gx,   gy,   gz,   s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);
                uint8_t d1 = getVoxelDensityPlugged(gx+1, gy,   gz,   s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);
                uint8_t d2 = getVoxelDensityPlugged(gx+1, gy+1, gz,   s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);
                uint8_t d3 = getVoxelDensityPlugged(gx,   gy+1, gz,   s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);
                uint8_t d4 = getVoxelDensityPlugged(gx,   gy,   gz+1, s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);
                uint8_t d5 = getVoxelDensityPlugged(gx+1, gy,   gz+1, s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);
                uint8_t d6 = getVoxelDensityPlugged(gx+1, gy+1, gz+1, s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);
                uint8_t d7 = getVoxelDensityPlugged(gx,   gy+1, gz+1, s.pageTable, s.pool, s.gridX, s.gridY, s.gridZ, lodDim, s.parents, s.parentCount);

                bool hasSolid = (d0>127)||(d1>127)||(d2>127)||(d3>127)||(d4>127)||(d5>127)||(d6>127)||(d7>127);
                bool hasEmpty = (d0<=127)||(d1<=127)||(d2<=127)||(d3<=127)||(d4<=127)||(d5<=127)||(d6<=127)||(d7<=127);

                if (hasSolid && hasEmpty) {
                    uint32_t slot = atomicAdd(&sCount, 1u);
                    if (slot < chunk.cellCapacity) {
                        outCells[chunk.cellBase + slot].x = (uint16_t)gx;
                        outCells[chunk.cellBase + slot].y = (uint16_t)gy;
                        outCells[chunk.cellBase + slot].z = (uint16_t)gz;
                    }
                }
            }
        }
    }

    __syncthreads();

    // Clamped, because the count is what the count/scan/generate will read back as the
    // slice's length -- a chunk that overflowed its estimate must report the slice, not
    // the overflow, or the next chunk's cells get meshed as this one's.
    if (tid == 0) outCellCounts[blockIdx.x] = min(sCount, chunk.cellCapacity);
}

extern "C" __global__ void mark_mc_cells_kernel(
    const uint32_t* activeChunkIndices, const uint32_t* activeChunkCountPtr,
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    uint32_t* cellColumnMarks)
{
    uint32_t activeChunkCount = *activeChunkCountPtr;
    uint32_t chunkSlot = blockIdx.x;

    if (chunkSlot >= activeChunkCount) {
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
