#pragma once
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute::algo {

    inline size_t alignUp(size_t v, size_t a = 256) {
        return (v + a - 1) & ~(a - 1);
    }

    // Универсальная эксклюзивная префиксная сумма (Exclusive Scan).
    // Поддерживает in-place сканирование (d_in == d_out) и массивы до 1024^3 элементов.
    inline void exclusiveScan(
        CudaManager* cuda, 
        CUstream stream,
        CUdeviceptr d_in, 
        CUdeviceptr d_out, 
        uint32_t count,
        CUdeviceptr d_tempBuf) // Временный буфер (нужно ~ (count / 256) байт)
    {
        if (count == 0) return;

        constexpr uint32_t BLOCK_SIZE = 1024;
        uint32_t numBlocksL0 = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        uint32_t numBlocksL1 = (numBlocksL0 + BLOCK_SIZE - 1) / BLOCK_SIZE;

        // Раскладка временного буфера
        CUdeviceptr blockSumsL0 = d_tempBuf;
        CUdeviceptr blockSumsL1 = d_tempBuf + alignUp(numBlocksL0 * sizeof(uint32_t), 256);
        CUdeviceptr nullPtr     = 0;

        // 1. Scan Level 0
        cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_kernel",
            numBlocksL0, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
            d_in, d_out, blockSumsL0, count);

        if (numBlocksL0 > 1) {
            // 2. Scan Level 1
            cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_kernel",
                numBlocksL1, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                blockSumsL0, blockSumsL0, blockSumsL1, numBlocksL0);

            if (numBlocksL1 > 1) {
                // 3. Scan Level 2
                cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_kernel",
                    1, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                    blockSumsL1, blockSumsL1, nullPtr, numBlocksL1);

                // 4. Propagate Level 1
                cuda->launchKernel("shaders/compact.ptx|propagate_block_sums_kernel",
                    numBlocksL1, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                    blockSumsL1, blockSumsL0, numBlocksL0);
            }

            // 5. Propagate Level 0
            cuda->launchKernel("shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocksL0, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                blockSumsL0, d_out, count);
        }
    }
}