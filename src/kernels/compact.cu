#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define SCAN_BLOCK_SIZE 1024

// ===========================================================================
// 1. build_alive_mask - Writes 1 if the particle is alive (life > 0)
// ===========================================================================
extern "C" __global__ void build_alive_mask_kernel(
    const float4* positions_front,
    unsigned int* aliveMask,
    unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    
    // W channel typically stores particle life/timer
    aliveMask[i] = (positions_front[i].w > 0.0f) ? 1u : 0u;
}

// ===========================================================================
// 2. block_exclusive_scan - Hillis-Steele inclusive scan in shared memory,
//    then converted to exclusive scan. Block sum is written to blockSums.
//    input and output can point to the same buffer (in-place).
//    blockSums == NULL (0) on the last level.
// ===========================================================================
extern "C" __global__ void block_exclusive_scan_kernel(
    const unsigned int* input,
    unsigned int* output,
    unsigned int* blockSums,
    unsigned int        count)
{
    __shared__ unsigned int buf[2][SCAN_BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * SCAN_BLOCK_SIZE + tid;

    // Load into shared memory (padding with zeros out of bounds)
    buf[0][tid] = (gid < count) ? input[gid] : 0u;
    __syncthreads();

    // Hillis-Steele inclusive scan (O(N log N) work, O(log N) steps)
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

    // buf[src] now contains the inclusive scan result
    unsigned int inclusive = buf[src][tid];

    // Write the total sum of this block to blockSums
    if (tid == SCAN_BLOCK_SIZE - 1 && blockSums != nullptr) {
        blockSums[blockIdx.x] = inclusive;
    }

    // Convert inclusive -> exclusive (shift right by 1, first element is 0)
    unsigned int exclusive = (tid > 0) ? buf[src][tid - 1] : 0u;

    if (gid < count) {
        output[gid] = exclusive;
    }
}

// ===========================================================================
// ===========================================================================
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

// ===========================================================================
// 3. propagate_block_sums - Adds the scanned block sum 
//    to each element of the corresponding block in the data array.
// ===========================================================================
extern "C" __global__ void propagate_block_sums_kernel(
    const unsigned int* scannedBlockSums,
    unsigned int* data,
    unsigned int        count)
{
    unsigned int gid = blockIdx.x * SCAN_BLOCK_SIZE + threadIdx.x;
    if (gid >= count) return;
    
    data[gid] += scannedBlockSums[blockIdx.x];
}

// ===========================================================================
// 4. write_compacted_count - Single-threaded kernel to compute 
//    the final number of alive particles.
// ===========================================================================
extern "C" __global__ void write_compacted_count_kernel(
    const unsigned int* prefixSums,
    const unsigned int* aliveMask,
    unsigned int* compactedCount,
    unsigned int        count)
{
    // Total count = exclusive sum of the last element + whether the last element itself is alive
    *compactedCount = prefixSums[count - 1] + aliveMask[count - 1];
}

// ===========================================================================
// 5. scatter_alive - Copies alive particles from front to back buffers
//    using the exclusive scan indices (dense packing).
// ===========================================================================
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