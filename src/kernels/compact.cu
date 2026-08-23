#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define SCAN_BLOCK_SIZE 1024

extern "C" __global__ void build_alive_mask_kernel(
    const float4* positions_front,
    unsigned int* aliveMask,
    unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    aliveMask[i] = (positions_front[i].w > 0.0f) ? 1u : 0u;
}

extern "C" __global__ void block_exclusive_scan_kernel(
    const unsigned int* input,
    unsigned int* output,
    unsigned int* blockSums,
    unsigned int        count)
{
    __shared__ unsigned int buf[2][SCAN_BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * SCAN_BLOCK_SIZE + tid;

    buf[0][tid] = (gid < count) ? input[gid] : 0u;
    __syncthreads();

    int src = 0;
    for (unsigned int offset = 1; offset < SCAN_BLOCK_SIZE; offset *= 2) {
        int dst = 1 - src;
        if (tid >= offset)
            buf[dst][tid] = buf[src][tid] + buf[src][tid - offset];
        else
            buf[dst][tid] = buf[src][tid];

        __syncthreads();
        src = dst;
    }

    unsigned int inclusive = buf[src][tid];

    if (tid == SCAN_BLOCK_SIZE - 1 && blockSums != nullptr) {
        blockSums[blockIdx.x] = inclusive;
    }

    unsigned int exclusive = (tid > 0) ? buf[src][tid - 1] : 0u;

    if (gid < count) {
        output[gid] = exclusive;
    }
}

extern "C" __global__ void block_exclusive_scan_popc_kernel(
    const unsigned int* input_bitfields, unsigned int* output, unsigned int* blockSums, unsigned int count)
{
    __shared__ unsigned int buf[2][SCAN_BLOCK_SIZE];
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * SCAN_BLOCK_SIZE + tid;

    buf[0][tid] = (gid < count) ? __popc(input_bitfields[gid]) : 0u;
    __syncthreads();

    int src = 0;
    for (unsigned int offset = 1; offset < SCAN_BLOCK_SIZE; offset *= 2) {
        int dst = 1 - src;
        if (tid >= offset) buf[dst][tid] = buf[src][tid] + buf[src][tid - offset];
        else buf[dst][tid] = buf[src][tid];
        __syncthreads();
        src = dst;
    }

    unsigned int inclusive = buf[src][tid];
    if (tid == SCAN_BLOCK_SIZE - 1 && blockSums != nullptr) blockSums[blockIdx.x] = inclusive;

    unsigned int exclusive = (tid > 0) ? buf[src][tid - 1] : 0u;
    if (gid < count) output[gid] = exclusive;
}

extern "C" __global__ void propagate_block_sums_kernel(
    const unsigned int* scannedBlockSums,
    unsigned int* data,
    unsigned int        count)
{
    unsigned int gid = blockIdx.x * SCAN_BLOCK_SIZE + threadIdx.x;
    if (gid >= count) return;

    data[gid] += scannedBlockSums[blockIdx.x];
}

extern "C" __global__ void write_compacted_count_kernel(
    const unsigned int* prefixSums,
    const unsigned int* aliveMask,
    unsigned int* compactedCount,
    unsigned int        count)
{
    *compactedCount = prefixSums[count - 1] + aliveMask[count - 1];
}

extern "C" __global__ void scatter_alive_kernel(
    const float4* positions_front,
    const float4* velocities_front,
    float4* positions_back,
    float4* velocities_back,
    const unsigned int* aliveMask,
    const unsigned int* prefixSums,
    unsigned int  count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || aliveMask[i] == 0u) return;

    unsigned int dst = prefixSums[i];
    positions_back[dst]  = positions_front[i];
    velocities_back[dst] = velocities_front[i];
}

// ---------------------------------------------------------------------------
// Unconditional geometry compaction.
//
// One CUDA block per surviving mesh block. The destination offsets are not
// passed in from the host: they are the exclusive prefix sum of the same
// vertex counts this kernel copies, so the geometry and the indirection table
// that points at it cannot disagree about where anything went.
// ---------------------------------------------------------------------------
extern "C" __global__ void compact_mesh_blocks_kernel(
    unsigned int*       __restrict__ dst,
    const unsigned int* __restrict__ src,
    const unsigned int* __restrict__ srcFirst,
    const unsigned int* __restrict__ dstFirst,
    const unsigned int* __restrict__ counts,
    unsigned int blockCount,
    unsigned int wordsPerVertex)
{
    const unsigned int b = blockIdx.x;
    if (b >= blockCount) return;

    const unsigned int n = counts[b];
    if (n == 0u) return;

    const size_t s     = (size_t)srcFirst[b] * (size_t)wordsPerVertex;
    const size_t d     = (size_t)dstFirst[b] * (size_t)wordsPerVertex;
    const size_t words = (size_t)n * (size_t)wordsPerVertex;

    for (size_t i = threadIdx.x; i < words; i += blockDim.x) {
        dst[d + i] = src[s + i];
    }
}

// The indirection table, rebuilt from the same prefix sums. A MeshSlice is two
// uint32s -- firstVertex then vertexCount -- and the stride is written twice,
// here and in the shader that reads it.
extern "C" __global__ void write_mesh_slices_kernel(
    unsigned int*       __restrict__ table,
    const unsigned int* __restrict__ handles,
    const unsigned int* __restrict__ dstFirst,
    const unsigned int* __restrict__ counts,
    unsigned int blockCount)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blockCount) return;

    const unsigned int handle = handles[i];
    table[handle * 2u + 0u] = dstFirst[i];
    table[handle * 2u + 1u] = counts[i];
}
