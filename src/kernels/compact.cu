#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define SCAN_BLOCK_SIZE 1024

// ═══════════════════════════════════════════════════════════════════
// 1. build_alive_mask — записывает 1 если частица жива (life > 0)
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void build_alive_mask_kernel(
    float4* positions_front,
    unsigned int* aliveMask,
    unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    aliveMask[i] = (positions_front[i].w > 0.0f) ? 1u : 0u;
}

// ═══════════════════════════════════════════════════════════════════
// 2. block_exclusive_scan — Hillis-Steele inclusive scan в shared,
//    затем конвертация в exclusive. Блочная сумма пишется в blockSums.
//    input и output могут указывать на один буфер (in-place).
//    blockSums == NULL (0) на последнем уровне.
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void block_exclusive_scan_kernel(
    unsigned int* input,
    unsigned int* output,
    unsigned int* blockSums,
    unsigned int count)
{
    __shared__ unsigned int buf[2][SCAN_BLOCK_SIZE];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * SCAN_BLOCK_SIZE + tid;

    // Загрузка (padding нулями за границей)
    buf[0][tid] = (gid < count) ? input[gid] : 0;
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

    // buf[src] = inclusive scan
    unsigned int inclusive = buf[src][tid];

    // Блочная сумма — значение последнего элемента inclusive scan
    if (tid == SCAN_BLOCK_SIZE - 1 && blockSums)
        blockSums[blockIdx.x] = inclusive;

    // Конвертация inclusive → exclusive (сдвиг вправо на 1, первый = 0)
    unsigned int exclusive = (tid > 0) ? buf[src][tid - 1] : 0;

    if (gid < count)
        output[gid] = exclusive;
}

// ═══════════════════════════════════════════════════════════════════
// 3. propagate_block_sums — добавляет отсканированную блочную сумму
//    к каждому элементу массива data.
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void propagate_block_sums_kernel(
    unsigned int* scannedBlockSums,
    unsigned int* data,
    unsigned int count)
{
    unsigned int gid = blockIdx.x * SCAN_BLOCK_SIZE + threadIdx.x;
    if (gid >= count) return;
    data[gid] += scannedBlockSums[blockIdx.x];
}

// ═══════════════════════════════════════════════════════════════════
// 4. write_compacted_count — однопоточное ядро, вычисляет итоговое
//    число живых: prefixSums[N-1] + aliveMask[N-1]
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void write_compacted_count_kernel(
    unsigned int* prefixSums,
    unsigned int* aliveMask,
    unsigned int* compactedCount,
    unsigned int count)
{
    *compactedCount = prefixSums[count - 1] + aliveMask[count - 1];
}

// ═══════════════════════════════════════════════════════════════════
// 5. scatter_alive — копирует живые частицы из front в back
//    по индексам из prefixSums (плотный массив).
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ void scatter_alive_kernel(
    float4* positions_front,
    float4* velocities_front,
    float4* positions_back,
    float4* velocities_back,
    unsigned int* aliveMask,
    unsigned int* prefixSums,
    unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || aliveMask[i] == 0) return;

    unsigned int dst = prefixSums[i];
    positions_back[dst]  = positions_front[i];
    velocities_back[dst] = velocities_front[i];
}
