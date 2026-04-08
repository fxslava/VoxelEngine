#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Voxel BFS Compressor / Decompressor kernel.
// Порт VoxelCompressor.compute (Unity HLSL) на CUDA Driver API.
//
// Алгоритм: волновой BFS от поверхностных сидов (face voxels чанков).
// Каждая волна кодирует топологическую маску + значение (8 бит) в vinaigrette.
// После encode — деинтерливинг по [chunk][layer] для codec-дружелюбного хранения.
//
// Параметры через __constant__ memory (cuModuleGetGlobal + cuMemcpyHtoD):
//   vc_TotalVol, vc_SafePaddedVol, vc_GridSizeX, vc_PackedVolSize, vc_SolidThreshold
//
// Параметры через kernel args (меняются каждую итерацию):
//   currentLayerIndex
// ---------------------------------------------------------------------------

#define CHUNK_SIZE   32u
#define CHUNK_VOL    (32u * 32u * 32u)
#define SCAN_GROUP_SIZE 1024

// Зеркало VcInstanceData — не тянем C++ заголовок в .cu
struct InstanceData { float x, y, z, layer; };

// ---------------------------------------------------------------------------
// Константы, устанавливаемые один раз через cuModuleGetGlobal
// ---------------------------------------------------------------------------
__constant__ uint32_t vc_TotalVol;
__constant__ uint32_t vc_SafePaddedVol;
__constant__ uint32_t vc_GridSizeX;
__constant__ uint32_t vc_PackedVolSize;
__constant__ uint32_t vc_SolidThreshold;

// ---------------------------------------------------------------------------
// Вспомогательные функции (зеркало HLSL)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t GetLocal1D(uint32_t x, uint32_t y, uint32_t z) {
    return x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE;
}

__device__ __forceinline__ void GetLocal3D(uint32_t idx, uint32_t& ox, uint32_t& oy, uint32_t& oz) {
    ox = idx % CHUNK_SIZE;
    oy = (idx / CHUNK_SIZE) % CHUNK_SIZE;
    oz = idx / (CHUNK_SIZE * CHUNK_SIZE);
}

__device__ __forceinline__ bool IsValid(int x, int y, int z) {
    return x >= 0 && y >= 0 && z >= 0
        && (uint32_t)x < CHUNK_SIZE
        && (uint32_t)y < CHUNK_SIZE
        && (uint32_t)z < CHUNK_SIZE;
}

__device__ __forceinline__ void GetGlobal3D(uint32_t idx, uint32_t& gx, uint32_t& gy, uint32_t& gz) {
    uint32_t cIdx = idx / CHUNK_VOL;
    uint32_t lIdx = idx % CHUNK_VOL;
    uint32_t cx   = cIdx % vc_GridSizeX;
    uint32_t cz   = cIdx / vc_GridSizeX;
    uint32_t lx, ly, lz;
    GetLocal3D(lIdx, lx, ly, lz);
    gx = cx * CHUNK_SIZE + lx;
    gy = ly;
    gz = cz * CHUNK_SIZE + lz;
}

// 6 направлений: +Y,-Y,-X,+X,+Z,-Z
__device__ __constant__ int3 DIRS[6] = {
    {0,1,0}, {0,-1,0}, {-1,0,0}, {1,0,0}, {0,0,1}, {0,0,-1}
};

__device__ int3 GetFaceVoxelCoord(uint32_t faceID, uint32_t localX, uint32_t localY) {
    int M = (int)CHUNK_SIZE - 1;
    if (faceID == 0) return {0,        (int)localX, (int)localY};
    if (faceID == 1) return {M,        (int)localX, (int)localY};
    if (faceID == 2) return (localX >= 30) ? int3{-1,-1,-1} : int3{(int)localX+1, 0, (int)localY};
    if (faceID == 3) return (localX >= 30) ? int3{-1,-1,-1} : int3{(int)localX+1, M, (int)localY};
    if (faceID == 4) return (localX >= 30 || localY >= 30) ? int3{-1,-1,-1} : int3{(int)localX+1, (int)localY+1, 0};
    if (faceID == 5) return (localX >= 30 || localY >= 30) ? int3{-1,-1,-1} : int3{(int)localX+1, (int)localY+1, M};
    return {-1,-1,-1};
}

// =========================================================
// CLEAR
// =========================================================

extern "C" __global__ void ClearEncoderBuffers(
    uint32_t*       topologyMasks,
    uint32_t*       packedValues,
    uint32_t*       layerChildCounts,
    int32_t*        visitedGrid,
    const uint32_t* originalGrid,
    int32_t*        debugLayerGrid,  // may be nullptr
    int             enableDebugLayers)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < vc_PackedVolSize) {
        topologyMasks[idx] = 0;
        packedValues[idx]  = 0;
    }

    if (idx < vc_SafePaddedVol) {
        layerChildCounts[idx] = 0;
    }

    if (idx < vc_TotalVol) {
        uint32_t wordIdx    = idx / 4;
        uint32_t bitOffset  = (idx % 4) * 8;
        uint32_t voxelValue = (originalGrid[wordIdx] >> bitOffset) & 0xFF;
        visitedGrid[idx]    = (voxelValue > vc_SolidThreshold) ? 1 : 0;

        if (enableDebugLayers && debugLayerGrid)
            debugLayerGrid[idx] = -1;
    }
}

extern "C" __global__ void ClearShadowBuffers(
    uint32_t* chunkLayerCounts,
    uint32_t* writeCounters,
    uint32_t* packedMetadata,
    uint32_t* cleanTopologyMasks,
    uint32_t* cleanPackedValues,
    uint32_t* cleanSeedCoords)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < vc_PackedVolSize) {
        cleanTopologyMasks[idx] = 0;
        cleanPackedValues[idx]  = 0;
    }

    if (idx < vc_SafePaddedVol) {
        packedMetadata[idx]  = 0xFFFFFFFFu;
        cleanSeedCoords[idx] = 0xFFFFFFFFu;
    }

    // 256 * 150 = 38400
    if (idx < 38400u) {
        chunkLayerCounts[idx] = 0;
        writeCounters[idx]    = 0;
    }
}

// =========================================================
// COUNTERS INIT
// =========================================================

extern "C" __global__ void SetInitCounters(uint32_t* counters) {
    counters[0] = vc_TotalVol;
    counters[6] = (vc_TotalVol + 1023u) / 1024u;
}

// =========================================================
// SETUP INDIRECT ARGS (counters bookkeeping)
// Dispatch: (1,1,1)
// Записывает в IndirectArgsBuffer для совместимости, но CPU dispatch size
// берётся из Counters[0] и [6] через cuMemcpyDtoH после этого ядра.
// =========================================================

extern "C" __global__ void SetupIndirectArgs(
    uint32_t* counters,
    uint32_t* indirectArgsBuffer)
{
    uint32_t qSize     = counters[1];
    counters[0]        = qSize;
    counters[1]        = 0;
    uint32_t groups64  = (qSize + 63u) / 64u;
    uint32_t groups1024 = (qSize + 1023u) / 1024u;

    indirectArgsBuffer[0] = groups64;  indirectArgsBuffer[1] = 1; indirectArgsBuffer[2] = 1;
    indirectArgsBuffer[3] = groups1024; indirectArgsBuffer[4] = 1; indirectArgsBuffer[5] = 1;

    counters[6] = groups1024;
}

extern "C" __global__ void SetupCleanPayloadArgs(
    uint32_t* counters,
    uint32_t* indirectArgsBuffer)
{
    uint32_t totalClean  = counters[7];
    uint32_t deltaBlocks = (totalClean + 31u) / 32u;
    indirectArgsBuffer[6] = deltaBlocks;
    indirectArgsBuffer[7] = 1;
    indirectArgsBuffer[8] = 1;
}

extern "C" __global__ void UpdateDrawArgs(
    const uint32_t* counters,
    uint32_t*       drawArgsBuffer)
{
    drawArgsBuffer[1] = counters[2];
}

// =========================================================
// INIT PHASE — FACE SEEDS (Pass1 + Pass3)
// =========================================================

// Находит корни компонент связности на каждой грани чанка.
// Dispatch: (6 * numChunks, 1, 1), blockDim = (1024, 1, 1)
extern "C" __global__ void Init_Pass1_Faces(
    uint32_t*       layerChildCounts,
    const int32_t*  visitedGrid)
{
    __shared__ uint32_t gs_Labels[1024];
    __shared__ uint32_t gs_Changed;

    uint32_t faceID  = blockIdx.x % 6;
    uint32_t chunkID = blockIdx.x / 6;

    uint32_t localX = threadIdx.x % 32u;
    uint32_t localY = threadIdx.x / 32u;
    int3 p3D = GetFaceVoxelCoord(faceID, localX, localY);
    bool isValid = (p3D.x >= 0);

    uint32_t isSolid    = 0;
    uint32_t physicalIdx = 0;
    if (isValid) {
        uint32_t local1D = (uint32_t)p3D.x + (uint32_t)p3D.y * CHUNK_SIZE + (uint32_t)p3D.z * CHUNK_SIZE * CHUNK_SIZE;
        physicalIdx = chunkID * CHUNK_VOL + local1D;
        isSolid = (uint32_t)visitedGrid[physicalIdx];
    }

    gs_Labels[threadIdx.x] = (isValid && isSolid == 1) ? threadIdx.x : 0xFFFFFFFFu;

    while (true) {
        __syncthreads();
        if (threadIdx.x == 0) gs_Changed = 0;
        __syncthreads();

        if (isValid && isSolid == 1) {
            uint32_t myLabel  = gs_Labels[threadIdx.x];
            uint32_t minLabel = myLabel;

            if (localX > 0)  minLabel = min(minLabel, gs_Labels[threadIdx.x - 1]);
            if (localX < 31) minLabel = min(minLabel, gs_Labels[threadIdx.x + 1]);
            if (localY > 0)  minLabel = min(minLabel, gs_Labels[threadIdx.x - 32]);
            if (localY < 31) minLabel = min(minLabel, gs_Labels[threadIdx.x + 32]);

            if (minLabel < myLabel) {
                atomicMin(&gs_Labels[threadIdx.x], minLabel);
                atomicOr(&gs_Changed, 1u);
            }
        }
        __syncthreads();
        if (gs_Changed == 0) break;
    }

    uint32_t isRoot = 0;
    if (isValid && isSolid == 1 && gs_Labels[threadIdx.x] == threadIdx.x) {
        isRoot = 1;
    }

    uint32_t linearThreadID = blockIdx.x * 1024u + threadIdx.x;
    layerChildCounts[linearThreadID] = isRoot;
}

// =========================================================
// SCAN (PREFIX SUM)
// =========================================================

// Dispatch: (groups1024, 1, 1), blockDim = (1024, 1, 1)
extern "C" __global__ void Scan_Local(
    uint32_t*       layerLocalOffsets,
    uint32_t*       groupSums,
    uint32_t*       layerChildCounts,
    const uint32_t* counters)
{
    __shared__ uint32_t gs_WaveSums[32]; // SCAN_GROUP_SIZE / WARP_SIZE = 1024/32

    uint32_t idx   = blockIdx.x * SCAN_GROUP_SIZE + threadIdx.x;
    uint32_t count = (idx < counters[0]) ? layerChildCounts[idx] : 0u;

    const uint32_t WARP_SIZE = 32u;
    uint32_t lane  = threadIdx.x % WARP_SIZE;
    uint32_t warp  = threadIdx.x / WARP_SIZE;

    // Inclusive warp prefix scan через shfl_up
    uint32_t val = count;
    #pragma unroll
    for (int off = 1; off < (int)WARP_SIZE; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= (uint32_t)off) val += n;
    }
    uint32_t waveTotal  = __shfl_sync(0xFFFFFFFFu, val, WARP_SIZE - 1);
    uint32_t wavePrefix = val - count; // inclusive → exclusive

    if (lane == WARP_SIZE - 1) gs_WaveSums[warp] = waveTotal;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t sum = 0;
        uint32_t waveCount = SCAN_GROUP_SIZE / WARP_SIZE;
        for (uint32_t i = 0; i < waveCount; i++) {
            uint32_t w   = gs_WaveSums[i];
            gs_WaveSums[i] = sum;
            sum += w;
        }
    }
    __syncthreads();

    uint32_t localOffset = wavePrefix + gs_WaveSums[warp];
    if (idx < counters[0]) layerLocalOffsets[idx] = localOffset;
    if (threadIdx.x == SCAN_GROUP_SIZE - 1)
        groupSums[blockIdx.x] = localOffset + count;
}

// Dispatch: (1, 1, 1), blockDim = (1, 1, 1)
extern "C" __global__ void Scan_Global(
    uint32_t* groupSums,
    uint32_t* layerTotalSum,
    uint32_t* nextLayerQueue,
    uint32_t* nextPackedQueue,
    uint32_t* counters)
{
    uint32_t numGroups = counters[6];
    uint32_t sum       = 0;
    for (uint32_t i = 0; i < numGroups; i++) {
        uint32_t val   = groupSums[i];
        groupSums[i]   = sum;
        sum           += val;
    }

    uint32_t totalSpawned = sum;
    uint32_t pad = (32u - (totalSpawned % 32u)) % 32u;
    layerTotalSum[0] = totalSpawned + pad;

    for (uint32_t p = 0; p < pad; p++) {
        nextLayerQueue[totalSpawned + p]  = 0xFFFFFFFFu;
        nextPackedQueue[totalSpawned + p] = totalSpawned + p;
    }

    counters[1]  = totalSpawned + pad;
    counters[5]  = counters[2];
    counters[2] += totalSpawned + pad;
    counters[7]  = totalSpawned;
}

// =========================================================
// INIT PHASE — EMIT FACE SEEDS
// Dispatch: (6 * numChunks, 1, 1), blockDim = (1024, 1, 1)
// =========================================================
extern "C" __global__ void Init_Pass3_EmitFaces(
    const uint32_t*  layerChildCounts,
    const uint32_t*  layerLocalOffsets,
    const uint32_t*  groupSums,
    const uint32_t*  originalGrid,
    int32_t*         visitedGrid,
    uint32_t*        nextLayerQueue,
    uint32_t*        nextPackedQueue,
    uint32_t*        seedCoords,
    uint32_t*        packedMetadata,
    uint32_t*        packedValues,
    uint32_t*        chunkLayerCounts,
    uint32_t*        counters)
{
    uint32_t faceID  = blockIdx.x % 6u;
    uint32_t chunkID = blockIdx.x / 6u;
    uint32_t linearThreadID = blockIdx.x * 1024u + threadIdx.x;

    if (layerChildCounts[linearThreadID] == 0) return;

    uint32_t localX = threadIdx.x % 32u;
    uint32_t localY = threadIdx.x / 32u;
    int3 p3D = GetFaceVoxelCoord(faceID, localX, localY);
    uint32_t local1D = (uint32_t)p3D.x + (uint32_t)p3D.y * CHUNK_SIZE + (uint32_t)p3D.z * CHUNK_SIZE * CHUNK_SIZE;
    uint32_t physicalIdx = chunkID * CHUNK_VOL + local1D;

    uint32_t localOffset    = layerLocalOffsets[linearThreadID]
                              + groupSums[linearThreadID / SCAN_GROUP_SIZE];
    uint32_t targetPackedIdx = counters[5] + localOffset;

    nextLayerQueue[targetPackedIdx]  = physicalIdx;
    seedCoords[targetPackedIdx]      = physicalIdx;
    nextPackedQueue[targetPackedIdx] = targetPackedIdx;
    packedMetadata[targetPackedIdx]  = physicalIdx | (0u << 24);
    atomicAdd(&chunkLayerCounts[chunkID * 150u + 0u], 1u);

    uint32_t wordIdx   = physicalIdx / 4;
    uint32_t bitOffset = (physicalIdx % 4) * 8;
    uint32_t val       = (originalGrid[wordIdx] >> bitOffset) & 0xFF;
    atomicOr(&packedValues[targetPackedIdx / 4], val << ((targetPackedIdx % 4) * 8));

    // Padding последнего блока до кратного 32
    if (localOffset == counters[7] - 1) {
        uint32_t pad = (32u - (counters[7] % 32u)) % 32u;
        for (uint32_t j = 1; j <= pad; j++) {
            uint32_t padIdx = targetPackedIdx + j;
            seedCoords[padIdx] = 0xFFFFFFFFu;
            atomicOr(&packedValues[padIdx / 4], (val & 0xFF) << ((padIdx % 4) * 8));
            packedMetadata[padIdx] = 0xFFFFFFFFu;
        }
    }

    visitedGrid[physicalIdx] = 2;
}

extern "C" __global__ void SaveSeedCount(uint32_t* counters) {
    counters[3] = counters[2];
}

// =========================================================
// ENCODE — PASS 1 (MASKING)
// Dispatch: (groups64, 1, 1), blockDim = (64, 1, 1)
// =========================================================
extern "C" __global__ void Encode_Pass1_Masking(
    uint32_t*       topologyMasks,
    uint32_t*       layerChildCounts,
    uint32_t*       chunkLayerCounts,
    const uint32_t* currentLayerQueue,
    const uint32_t* currentPackedQueue,
    const int32_t*  visitedGrid,
    const uint32_t* counters,
    uint32_t        currentLayerIndex)
{
    uint32_t qIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (qIdx >= counters[0]) return;

    uint32_t myIdx = currentLayerQueue[qIdx];
    if (myIdx == 0xFFFFFFFFu) { layerChildCounts[qIdx] = 0; return; }

    uint32_t chunkBase = (myIdx / CHUNK_VOL) * CHUNK_VOL;
    uint32_t lx, ly, lz;
    GetLocal3D(myIdx % CHUNK_VOL, lx, ly, lz);

    uint32_t topologyMask = 0;
    for (int i = 0; i < 6; i++) {
        int3 d  = DIRS[i];
        int nx = (int)lx + d.x;
        int ny = (int)ly + d.y;
        int nz = (int)lz + d.z;
        if (!IsValid(nx, ny, nz)) continue;
        uint32_t nIdx = chunkBase + GetLocal1D((uint32_t)nx, (uint32_t)ny, (uint32_t)nz);
        if (visitedGrid[nIdx] == 1) {
            bool amIMaster = true;
            for (int j = 0; j < 6; j++) {
                int3 d2  = DIRS[j];
                int nnx = nx + d2.x;
                int nny = ny + d2.y;
                int nnz = nz + d2.z;
                if (!IsValid(nnx, nny, nnz)) continue;
                uint32_t nnIdx = chunkBase + GetLocal1D((uint32_t)nnx, (uint32_t)nny, (uint32_t)nnz);
                if (visitedGrid[nnIdx] == 2 && nnIdx < myIdx) { amIMaster = false; break; }
            }
            if (amIMaster) topologyMask |= (1u << i);
        }
    }

    if (topologyMask != 0) {
        uint32_t myPackedIdx = currentPackedQueue[qIdx];
        atomicOr(&topologyMasks[myPackedIdx / 4], topologyMask << ((myPackedIdx % 4) * 8));
    }

    uint32_t count = (uint32_t)__popc(topologyMask);
    layerChildCounts[qIdx] = count;

    if (count > 0) {
        uint32_t chunkID   = myIdx / CHUNK_VOL;
        uint32_t matrixIdx = chunkID * 150u + currentLayerIndex;
        atomicAdd(&chunkLayerCounts[matrixIdx], count);
    }
}

// =========================================================
// ENCODE — PASS 3 (EMIT)
// Dispatch: (groups64, 1, 1), blockDim = (64, 1, 1)
// =========================================================
extern "C" __global__ void Encode_Pass3_Emit(
    const uint32_t* topologyMasks,
    const uint32_t* layerLocalOffsets,
    const uint32_t* groupSums,
    const uint32_t* originalGrid,
    const uint32_t* currentLayerQueue,
    const uint32_t* currentPackedQueue,
    uint32_t*       nextLayerQueue,
    uint32_t*       nextPackedQueue,
    uint32_t*       packedValues,
    uint32_t*       packedMetadata,
    int32_t*        visitedGrid,
    int32_t*        debugLayerGrid,   // may be nullptr
    const uint32_t* counters,
    uint32_t        currentLayerIndex,
    int             enableDebugLayers)
{
    uint32_t qIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (qIdx >= counters[0]) return;

    uint32_t myIdx = currentLayerQueue[qIdx];
    if (myIdx == 0xFFFFFFFFu) return;

    uint32_t myPackedIdx  = currentPackedQueue[qIdx];
    uint32_t topologyMask = (topologyMasks[myPackedIdx / 4] >> ((myPackedIdx % 4) * 8)) & 0x3Fu;
    if (topologyMask == 0) return;

    uint32_t chunkBase   = (myIdx / CHUNK_VOL) * CHUNK_VOL;
    uint32_t lx, ly, lz;
    GetLocal3D(myIdx % CHUNK_VOL, lx, ly, lz);

    uint32_t localOffset  = layerLocalOffsets[qIdx] + groupSums[qIdx / SCAN_GROUP_SIZE];
    uint32_t basePackedIdx = counters[5];
    uint32_t localCounter  = 0;

    for (int i = 0; i < 6; i++) {
        if ((topologyMask & (1u << i)) == 0) continue;
        int3 d = DIRS[i];
        uint32_t nIdx = chunkBase + GetLocal1D((uint32_t)((int)lx + d.x),
                                               (uint32_t)((int)ly + d.y),
                                               (uint32_t)((int)lz + d.z));
        uint32_t targetQIdx     = localOffset + localCounter;
        uint32_t targetPackedIdx = basePackedIdx + localOffset + localCounter;

        nextLayerQueue[targetQIdx]  = nIdx;
        nextPackedQueue[targetQIdx] = targetPackedIdx;
        packedMetadata[targetPackedIdx] = nIdx | (currentLayerIndex << 24);

        uint32_t val = (originalGrid[nIdx / 4] >> ((nIdx % 4) * 8)) & 0xFF;
        atomicOr(&packedValues[targetPackedIdx / 4], val << ((targetPackedIdx % 4) * 8));

        // Padding последнего блока
        if (localOffset + localCounter == counters[7] - 1) {
            uint32_t pad = (32u - (counters[7] % 32u)) % 32u;
            for (uint32_t j = 1; j <= pad; j++) {
                uint32_t padIdx = targetPackedIdx + j;
                atomicOr(&packedValues[padIdx / 4], (val & 0xFF) << ((padIdx % 4) * 8));
                packedMetadata[padIdx] = 0xFFFFFFFFu;
            }
        }

        visitedGrid[nIdx] = 2;
        if (enableDebugLayers && debugLayerGrid)
            debugLayerGrid[nIdx] = (int32_t)(currentLayerIndex + 1);
        localCounter++;
    }
}

// =========================================================
// DECODE — CLEAR + INIT
// =========================================================

extern "C" __global__ void ClearDecodedGrid(
    uint32_t* decodedGrid,
    int32_t*  debugLayerGrid,  // may be nullptr
    int       enableDebugLayers)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vc_PackedVolSize) decodedGrid[idx] = 0;
    if (enableDebugLayers && debugLayerGrid && idx < vc_TotalVol)
        debugLayerGrid[idx] = -1;
}

extern "C" __global__ void InitDecoder(
    uint32_t*       decodedGrid,
    uint32_t*       nextLayerQueue,
    uint32_t*       nextPackedQueue,
    InstanceData*   instanceBuffer,
    const uint32_t* seedCoords,
    const uint32_t* packedValues,
    const uint32_t* counters)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= counters[3]) return;

    uint32_t seedGridIdx = seedCoords[idx];
    if (seedGridIdx == 0xFFFFFFFFu) {
        nextLayerQueue[idx]  = 0xFFFFFFFFu;
        nextPackedQueue[idx] = idx;
        InstanceData dummy; dummy.x = 0.f; dummy.y = -10000.f; dummy.z = 0.f; dummy.layer = -1.f;
        instanceBuffer[idx] = dummy;
        return;
    }

    uint32_t val = (packedValues[idx / 4] >> ((idx % 4) * 8)) & 0xFF;
    atomicOr(&decodedGrid[seedGridIdx / 4], (val & 0xFF) << ((seedGridIdx % 4) * 8));

    nextLayerQueue[idx]  = seedGridIdx;
    nextPackedQueue[idx] = idx;

    uint32_t gx, gy, gz;
    GetGlobal3D(seedGridIdx, gx, gy, gz);
    InstanceData inst;
    inst.x     = (float)gx;
    inst.y     = (float)gy;
    inst.z     = (float)gz;
    inst.layer = (float)val;
    instanceBuffer[idx] = inst;
}

// =========================================================
// DECODE — PASS 1 (COUNT)
// Dispatch: (groups64, 1, 1), blockDim = (64, 1, 1)
// =========================================================
extern "C" __global__ void Decode_Pass1_Count(
    uint32_t*       layerChildCounts,
    const uint32_t* currentLayerQueue,
    const uint32_t* currentPackedQueue,
    const uint32_t* topologyMasks,
    const uint32_t* counters)
{
    uint32_t qIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (qIdx >= counters[0]) return;

    uint32_t myIdx = currentLayerQueue[qIdx];
    if (myIdx == 0xFFFFFFFFu) { layerChildCounts[qIdx] = 0; return; }

    uint32_t myPackedIdx  = currentPackedQueue[qIdx];
    uint32_t topologyMask = (topologyMasks[myPackedIdx / 4] >> ((myPackedIdx % 4) * 8)) & 0x3Fu;
    layerChildCounts[qIdx] = (uint32_t)__popc(topologyMask);
}

// =========================================================
// DECODE — PASS 3 (EMIT)
// Dispatch: (groups64, 1, 1), blockDim = (64, 1, 1)
// =========================================================
extern "C" __global__ void Decode_Pass3_Emit(
    uint32_t*       decodedGrid,
    uint32_t*       nextLayerQueue,
    uint32_t*       nextPackedQueue,
    InstanceData*   instanceBuffer,
    const uint32_t* currentLayerQueue,
    const uint32_t* currentPackedQueue,
    const uint32_t* topologyMasks,
    const uint32_t* packedValues,
    const uint32_t* layerLocalOffsets,
    const uint32_t* groupSums,
    const uint32_t* counters,
    uint32_t        currentLayerIndex)
{
    uint32_t qIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (qIdx >= counters[0]) return;

    uint32_t myIdx = currentLayerQueue[qIdx];
    if (myIdx == 0xFFFFFFFFu) return;

    uint32_t myPackedIdx  = currentPackedQueue[qIdx];
    uint32_t topologyMask = (topologyMasks[myPackedIdx / 4] >> ((myPackedIdx % 4) * 8)) & 0x3Fu;
    if (topologyMask == 0) return;

    uint32_t chunkBase    = (myIdx / CHUNK_VOL) * CHUNK_VOL;
    uint32_t lx, ly, lz;
    GetLocal3D(myIdx % CHUNK_VOL, lx, ly, lz);

    uint32_t localOffset  = layerLocalOffsets[qIdx] + groupSums[qIdx / SCAN_GROUP_SIZE];
    uint32_t basePackedIdx = counters[5];
    uint32_t localCounter  = 0;

    for (int i = 0; i < 6; i++) {
        if ((topologyMask & (1u << i)) == 0) continue;
        int3 d = DIRS[i];
        uint32_t childGridIdx = chunkBase + GetLocal1D((uint32_t)((int)lx + d.x),
                                                       (uint32_t)((int)ly + d.y),
                                                       (uint32_t)((int)lz + d.z));
        uint32_t targetPackedIdx = basePackedIdx + localOffset + localCounter;

        uint32_t val = (packedValues[targetPackedIdx / 4] >> ((targetPackedIdx % 4) * 8)) & 0xFF;
        atomicOr(&decodedGrid[childGridIdx / 4], (val & 0xFF) << ((childGridIdx % 4) * 8));

        nextLayerQueue[localOffset + localCounter]  = childGridIdx;
        nextPackedQueue[localOffset + localCounter] = targetPackedIdx;

        uint32_t gx, gy, gz;
        GetGlobal3D(childGridIdx, gx, gy, gz);
        InstanceData inst;
        inst.x     = (float)gx;
        inst.y     = (float)gy;
        inst.z     = (float)gz;
        inst.layer = (float)val;
        instanceBuffer[targetPackedIdx] = inst;
        localCounter++;
    }
}

// =========================================================
// VERIFY
// Dispatch: (groups64, 1, 1), blockDim = (64, 1, 1), count = TotalVol
// =========================================================
extern "C" __global__ void Verify(
    const uint32_t* originalGrid,
    const uint32_t* decodedGrid,
    uint32_t*       counters)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vc_TotalVol) return;

    uint32_t oWordIdx   = idx / 4;
    uint32_t oBitOffset = (idx % 4) * 8;
    uint32_t oVal = (originalGrid[oWordIdx] >> oBitOffset) & 0xFF;
    uint32_t dVal = (decodedGrid[oWordIdx]  >> oBitOffset) & 0xFF;
    if (oVal != dVal) atomicAdd(&counters[4], 1u);
}

// =========================================================
// DEINTERLEAVE (ENCODE → CLEAN)
// =========================================================

// Dispatch: (1, 1, 1), blockDim = (1, 1, 1)
extern "C" __global__ void CalculateStructuredOffsets(
    const uint32_t* chunkLayerCounts,
    uint32_t*       baseOffsets,
    uint32_t*       counters)
{
    uint32_t globalOffset = 0;
    for (uint32_t c = 0; c < 256u; c++) {
        uint32_t chunkSum = 0;
        for (uint32_t l = 0; l < 150u; l++) {
            uint32_t matrixIdx     = c * 150u + l;
            uint32_t count         = chunkLayerCounts[matrixIdx];
            baseOffsets[matrixIdx] = globalOffset + chunkSum;
            chunkSum              += count;
        }
        uint32_t paddedChunkSum  = (chunkSum + 31u) & ~31u;
        globalOffset            += paddedChunkSum;
    }
    counters[7] = globalOffset; // итоговый clean-размер для codec
}

// Dispatch: dispatch1D(safePaddedVol, 64)
extern "C" __global__ void DeinterleaveData(
    const uint32_t* packedMetadata,
    const uint32_t* baseOffsets,
    uint32_t*       writeCounters,
    const uint32_t* topologyMasks,
    const uint32_t* packedValues,
    uint32_t*       cleanTopologyMasks,
    uint32_t*       cleanPackedValues,
    uint32_t*       cleanSeedCoords,
    const uint32_t* counters)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= counters[2]) return;

    uint32_t packedData = packedMetadata[idx];
    if (packedData == 0xFFFFFFFFu) return;

    uint32_t layerID     = packedData >> 24;
    uint32_t physicalIdx = packedData & 0xFFFFFFu;
    uint32_t chunkID     = physicalIdx / CHUNK_VOL;
    uint32_t local1D     = physicalIdx % CHUNK_VOL;

    uint32_t matrixIdx = chunkID * 150u + layerID;
    uint32_t localOffset;
    localOffset = atomicAdd(&writeCounters[matrixIdx], 1u);

    uint32_t destAddress = baseOffsets[matrixIdx] + localOffset;

    if (layerID == 0) {
        cleanSeedCoords[destAddress] = local1D;
    }

    uint32_t wordIdx   = idx / 4;
    uint32_t bitOffset = (idx % 4) * 8;
    uint32_t maskVal   = (topologyMasks[wordIdx] >> bitOffset) & 0xFF;
    uint32_t colorVal  = (packedValues[wordIdx]  >> bitOffset) & 0xFF;

    uint32_t destWordIdx   = destAddress / 4;
    uint32_t destBitOffset = (destAddress % 4) * 8;

    atomicOr(&cleanTopologyMasks[destWordIdx], maskVal  << destBitOffset);
    atomicOr(&cleanPackedValues[destWordIdx],  colorVal << destBitOffset);
}

// =========================================================
// SYMMETRIC RE-INTERLEAVE (DECODE ← CLEAN)
// =========================================================

// Dispatch: (1, 1, 1), blockDim = (1, 1, 1)
extern "C" __global__ void CalculateReinterleaveOffsets(
    const uint32_t* chunkLayerCounts,
    uint32_t*       reinterleaveOffsets,
    uint32_t*       counters)
{
    uint32_t globalOffset = 0;
    for (uint32_t l = 0; l < 150u; l++) {
        uint32_t layerSum = 0;
        for (uint32_t c = 0; c < 256u; c++) {
            uint32_t matrixIdx           = c * 150u + l;
            uint32_t count               = chunkLayerCounts[matrixIdx];
            reinterleaveOffsets[matrixIdx] = globalOffset + layerSum;
            layerSum                    += count;
        }
        uint32_t pad  = (32u - (layerSum % 32u)) % 32u;
        globalOffset += layerSum + pad;
        if (l == 0) counters[3] = layerSum;
    }
    counters[2] = globalOffset; // восстанавливаем vinaigrette-размер
}

// Dispatch: (256 * 150, 1, 1) = (38400, 1, 1), blockDim = (64, 1, 1)
extern "C" __global__ void SymmetricInterleaveData(
    const uint32_t* chunkLayerCounts,
    const uint32_t* baseOffsets,
    const uint32_t* reinterleaveOffsets,
    const uint32_t* cleanTopologyMasks,
    const uint32_t* cleanPackedValues,
    const uint32_t* cleanSeedCoords,
    uint32_t*       topologyMasks,
    uint32_t*       packedValues,
    uint32_t*       seedCoords)
{
    uint32_t matrixIdx = blockIdx.x;
    uint32_t count     = chunkLayerCounts[matrixIdx];
    if (count == 0) return;

    uint32_t cleanBase  = baseOffsets[matrixIdx];
    uint32_t globalBase = reinterleaveOffsets[matrixIdx];

    for (uint32_t i = threadIdx.x; i < count; i += 64u) {
        uint32_t cAddr  = cleanBase  + i;
        uint32_t gAddr  = globalBase + i;

        uint32_t cWord = cAddr / 4; uint32_t cBit = (cAddr % 4) * 8;
        uint32_t gWord = gAddr / 4; uint32_t gBit = (gAddr % 4) * 8;

        uint32_t maskVal  = (cleanTopologyMasks[cWord] >> cBit) & 0xFF;
        uint32_t colorVal = (cleanPackedValues[cWord]  >> cBit) & 0xFF;

        atomicOr(&topologyMasks[gWord], maskVal  << gBit);
        atomicOr(&packedValues[gWord],  colorVal << gBit);

        uint32_t layerID = matrixIdx % 150u;
        if (layerID == 0) {
            uint32_t chunkID     = matrixIdx / 150u;
            uint32_t local1D     = cleanSeedCoords[cAddr];
            uint32_t physicalIdx = chunkID * CHUNK_VOL + local1D;
            seedCoords[gAddr]    = physicalIdx;
        }
    }
}
