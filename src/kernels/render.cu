#include <cfloat>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_device_runtime_api.h>

// The sentinels used to be copied here. They are not any more: this file tests
// them in four places, and a copy is how a fourth state gets handled in the
// sampler and missed in the culler.
#include "svo_page_state.cuh"

// 16 bytes - for classic DrawInstanced (voxels)
struct DrawIndirectArgs {
    uint32_t VertexCountPerInstance;
    uint32_t InstanceCount;
    uint32_t StartVertexLocation;
    uint32_t StartInstanceLocation;
};

// 20 bytes - for DrawIndexedInstanced (landscape patch tiles)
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
// Must stay byte-for-byte identical to renderer::ShellInstance in
// src/renderer/renderContracts.h, which the DX12 side reads this buffer through.
static_assert(sizeof(ShellInstance) == 8,
    "ShellInstance layout mismatch - must match src/renderer/renderContracts.h");
static_assert(alignof(ShellInstance) == 8,
    "ShellInstance alignment mismatch - must match src/renderer/renderContracts.h");

// One macro-chunk asking for smooth geometry this frame, at a specific LOD.
// Mirror of compute::svo::McChunkRequest in compute/svo/mcContracts.h.
struct alignas(8) McChunkRequest {
    uint16_t cx, cy, cz;
    uint16_t lod;
};
static_assert(sizeof(McChunkRequest) == 8,
    "McChunkRequest layout mismatch - must match compute/svo/mcContracts.h");

// ===========================================================================
// Kernel 1: mark_and_compact_2d_tiles_kernel (FALLBACK TILES)
//
// TILE SUPPRESSION -- why the loop cannot break early any more.
//
// This used to stop at the first FALLBACK it found in a column and emit a tile.
// That is correct only while the world is PURELY 2.5D, and it is exactly wrong
// the moment a column is promoted to real voxels: a cave mouth is a column that
// has both a FALLBACK chunk (the ground either side of it) and a resident page
// (the cave itself). Emitting the tile there draws the 2.5D ground surface AND
// the 3D mesh over the same square metres -- two surfaces a few centimetres
// apart, which reads as z-fighting along every cave mouth and every overhang,
// i.e. along precisely the features the hybrid world exists to allow.
//
// So a column is 2.5D or it is 3D, never both. The whole column has to be
// scanned to know which, because the resident page may sit anywhere in it and
// the FALLBACK may come first.
//
// SOLID DOES NOT COUNT AS PROMOTION, and this is the trap in the obvious
// implementation. SOLID means "fully underground", which is the normal state of
// every chunk beneath a heightfield -- suppressing on it would suppress every
// tile in the world. Only a RESIDENT page (a real index, not one of the three
// sentinels) means voxels the 3D path will actually mesh.
// ===========================================================================
extern "C" __global__ void mark_and_compact_2d_tiles_kernel(
    uint32_t gridX, uint32_t gridY, uint32_t gridZ,
    const uint32_t* pageTable,
    DrawIndexedIndirectArgs* tileArgs, // USES THE 20-BYTE STRUCT!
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
        } else if (svoPageIsResident(state) || state == SVO_PAGE_COMPRESSED) {
            // The 3D mesher owns this column from here on. COMPRESSED counts:
            // the chunk HAS density, it is merely not resident this instant, and
            // treating it as absent would hand the column back to the heightmap
            // and draw the 2.5D surface straight through the 3D geometry.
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

// Helper for checking the neighbors
__device__ inline uint8_t getVoxelDensityLOD(
    int gx, int gy, int gz, 
    const uint32_t* pageTable, const uint8_t* lodPool, 
    int gridX, int gridY, int gridZ, int lodDim) 
{
    if (gx < 0 || gy < 0 || gz < 0) return 0;
    
    int cx = gx / lodDim; int cy = gy / lodDim; int cz = gz / lodDim;
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];

    // One test for every sentinel; see svo_page_state.cuh.
    if (svoPageIsSentinel(pageState)) return svoSentinelDensity(pageState);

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
    DrawIndirectArgs* shellArgs, // USES THE 16-BYTE STRUCT!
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
    // Every sentinel, COMPRESSED included: there is nothing in the pool to read.
    // A compressed chunk's cubes come from its cached ShellInstance block, not
    // from here (design.md R2).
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

// ===========================================================================
// Kernel: clamp_count_kernel
// InstanceCount grows via unbounded atomicAdd while instance writes are
// dropped when slot >= max. Without the clamp, DrawInstanced reads
// unwritten buffer slots — camera-dependent "slices" and garbage voxels.
// Launched with 1 thread right after the extraction kernel on the same stream.
// ===========================================================================
extern "C" __global__ void clamp_count_kernel(uint32_t* count, uint32_t maxCount) {
    if (*count > maxCount) *count = maxCount;
}

// 1. Active macro-chunk search kernel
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
        // Only chunks whose density is actually in the pool. A COMPRESSED chunk
        // is deliberately NOT active here: this list drives a pass that reads
        // the pool directly, and there is nothing there to read yet.
        if (svoPageIsResident(pageState)) {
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

    // ===================================================================
    // THE CHUNK MUST HAVE A PAGE BEFORE ITS PAGE IS INDEXED.
    //
    // The shared-memory load below multiplies pageTable[macroIdx] by the
    // page stride. For a SENTINEL -- EMPTY, SOLID, FALLBACK or COMPRESSED
    // -- that product is an enormous offset and the read is illegal.
    //
    // This kernel used to be unreachable with a non-resident chunk because
    // its only caller was the per-frame graph, where find_active_chunks_kernel
    // had already filtered the list with svoPageIsResident(). The bake calls
    // it with the JOB's chunks instead, and a job legitimately contains
    // chunks with no density: the halo pulls in neighbours that were never
    // authored, and an empty world's priming pass queues the whole grid.
    //
    // A chunk with no page has no solid voxels and therefore no exposed
    // faces, so zero marks is the correct answer and not merely a safe one.
    // Written rather than skipped: the marks buffer is scratch reused across
    // jobs, and leaving a previous job's bitfields would pack cubes for a
    // chunk that has none.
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

// ===========================================================================
// Kernel: count_shell_voxels_kernel
//
// The number of set bits across one chunk's column bitfields -- exactly how
// many ShellInstances pack_shell_voxels_kernel will write for it.
//
// WHY THIS EXISTS AT ALL. The per-frame path never needed a count: it packed
// into one big shared buffer and let an unbounded atomicAdd sort it out. The
// CACHED path has to allocate a block of the right size BEFORE packing, and
// the host cannot know the size without asking the device. So the bake's
// measure -> allocate -> write chain gets a measure step for cubes too,
// mirroring what mc_estimate_chunk_cost_kernel does for the mesh.
//
// Deriving it on the host from the scan instead (offsets[last] + popc(last))
// would cost two readbacks of different arrays and one more chance to read the
// wrong element. One block per (chunk, LOD) pair, summing into outCounts[at].
// ===========================================================================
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
    DrawIndirectArgs* shellArgs, // USES THE 16-BYTE STRUCT!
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
        // Clamp to the buffer capacity: writes above maxShellVoxels were dropped,
        // and InstanceCount must not point past what was actually written.
        atomicMax(&shellArgs->InstanceCount, min(baseWriteSlot + localOffset, maxShellVoxels));
    }
}

// ===========================================================================
// Kernel: extract_mc_cells_lod_kernel (direct cell extraction for MeshBuilder)
// ===========================================================================
// Request-driven rather than window-driven: the host hands over the exact list of
// macro-chunks to mesh at this LOD, so a chunk's LOD is a decision the VRAM
// governor can override (see VramBudgetManager) instead of a fixed function of
// distance evaluated here. One block per request, so no block is spent on a
// chunk outside the bands, and none is spent twice on a chunk that happens to sit
// exactly on a band boundary.
extern "C" __global__ void extract_mc_cells_lod_kernel(
    const uint32_t* pageTable, const uint8_t* lodPool,
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, int lodDim,
    const McChunkRequest* requests, uint32_t requestOffset, uint32_t requestCount,
    DrawIndirectArgs* mcArgs,
    ShellInstance* outCells, uint32_t maxCells)
{
    if (blockIdx.x >= requestCount) return;

    const McChunkRequest req = requests[requestOffset + blockIdx.x];
    uint32_t cx = req.cx;
    uint32_t cy = req.cy;
    uint32_t cz = req.cz;

    // Fast rejection of empty/solid macro-chunks
    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];

    bool isUniformChunk = svoPageIsSentinel(pageState);

    // [FIX] Grid-stride loops added to process all 32x32 columns
    // even when the thread block is limited to 16x16!
    for (uint32_t lz = threadIdx.y; lz < lodDim; lz += blockDim.y) {
        for (uint32_t lx = threadIdx.x; lx < lodDim; lx += blockDim.x) {
            
            for (int ly = 0; ly < lodDim; ++ly) {

                // We only evaluate the cells lying on the (+X, +Y, +Z) boundary with the neighboring chunk.
                if (isUniformChunk && (lx != lodDim - 1) && (ly != lodDim - 1) && (lz != lodDim - 1)) {
                    continue; 
                }

                int gx = cx * lodDim + lx;
                int gy = cy * lodDim + ly;
                int gz = cz * lodDim + lz;

                // Fetch the cell's 8 corners (Paul Bourke standard)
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
// Kernel: mark_mc_cells_kernel (for the LOD 2 graph pipeline)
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
        // [FIX] Array clearing fixed to use a loop as well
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

    // [FIX] Grid-stride loops added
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