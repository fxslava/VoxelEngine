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
