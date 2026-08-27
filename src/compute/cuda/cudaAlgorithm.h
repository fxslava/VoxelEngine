#pragma once
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute::algo {
    inline size_t alignUp(size_t v, size_t a = 256) {
        return (v + a - 1) & ~(a - 1);
    }

    inline size_t exclusiveScanTempBytes(uint32_t count) {
        constexpr uint32_t BLOCK_SIZE = 1024;
        size_t total = 0;
        while (count > BLOCK_SIZE) {
            uint32_t numBlocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
            total += alignUp(numBlocks * sizeof(uint32_t), 256);
            count = numBlocks;
        }
        return total;
    }

    // How many kernels exclusiveScan will actually issue. The scan is the one step of the
    // mesh pipeline whose launch count is not obvious from the call site, so anything
    // reporting launches has to ask rather than assume.
    inline uint64_t exclusiveScanLaunchCount(uint32_t count) {
        if (count == 0) return 0;

        constexpr uint32_t BLOCK_SIZE = 1024;
        const uint32_t numBlocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (numBlocks <= 1) return 1;

        return 2 + exclusiveScanLaunchCount(numBlocks);
    }

    inline void exclusiveScanRecursive(
        CudaManager* cuda,
        CUstream stream,
        CUdeviceptr d_in,
        CUdeviceptr d_out,
        uint32_t count,
        CUdeviceptr d_tempBuf)
    {
        if (count == 0) return;

        constexpr uint32_t BLOCK_SIZE = 1024;
        uint32_t numBlocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;

        CUdeviceptr d_blockSums = (numBlocks > 1) ? d_tempBuf : 0;

        cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_kernel",
            numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
            d_in, d_out, d_blockSums, count);

        if (numBlocks > 1) {
            size_t sumsBytes = alignUp(numBlocks * sizeof(uint32_t), 256);
            CUdeviceptr d_nextTempBuf = d_tempBuf + sumsBytes;

            exclusiveScanRecursive(cuda, stream, d_blockSums, d_blockSums, numBlocks, d_nextTempBuf);

            cuda->launchKernel("shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                d_blockSums, d_out, count);
        }
    }

    inline void exclusiveScan(
        CudaManager* cuda,
        CUstream stream,
        CUdeviceptr d_in,
        CUdeviceptr d_out,
        uint32_t count,
        CUdeviceptr d_tempBuf)
    {
        exclusiveScanRecursive(cuda, stream, d_in, d_out, count, d_tempBuf);
    }

    inline void exclusiveScanPopc(
        CudaManager* cuda,
        CUstream stream,
        CUdeviceptr d_in,
        CUdeviceptr d_out,
        uint32_t count,
        CUdeviceptr d_tempBuf)
    {
        if (count == 0) return;

        constexpr uint32_t BLOCK_SIZE = 1024;
        uint32_t numBlocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUdeviceptr d_blockSums = (numBlocks > 1) ? d_tempBuf : 0;

        cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_popc_kernel",
            numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
            d_in, d_out, d_blockSums, count);

        if (numBlocks > 1) {
            size_t sumsBytes = alignUp(numBlocks * sizeof(uint32_t), 256);
            exclusiveScanRecursive(cuda, stream, d_blockSums, d_blockSums, numBlocks, d_tempBuf + sumsBytes);

            cuda->launchKernel("shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                d_blockSums, d_out, count);
        }
    }

	inline CUgraphNode buildExclusiveScanGraphRecursive(
        CudaManager* cuda, CUgraph graph,
        const std::vector<CUgraphNode>& dependencies,
        CUdeviceptr d_in, CUdeviceptr d_out, uint32_t count, CUdeviceptr d_tempBuf,
        bool isFirstLevel = true)
    {
        if (count == 0) return dependencies.empty() ? nullptr : dependencies[0];

        constexpr uint32_t BLOCK_SIZE = 1024;
        uint32_t numBlocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUdeviceptr d_blockSums = (numBlocks > 1) ? d_tempBuf : 0;

        const auto scanKernel = isFirstLevel ?
            compute::KernelID("shaders/compact.ptx|block_exclusive_scan_popc_kernel") :
            compute::KernelID("shaders/compact.ptx|block_exclusive_scan_kernel");

        CUgraphNode scanNode = cuda->addGraphNode(graph, dependencies,
            scanKernel,
            numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  0,
            d_in, d_out, d_blockSums, count);

        if (numBlocks > 1) {
            size_t sumsBytes = alignUp(numBlocks * sizeof(uint32_t), 256);
            CUdeviceptr d_nextTempBuf = d_tempBuf + sumsBytes;

            CUgraphNode recursiveNode = buildExclusiveScanGraphRecursive(
                cuda, graph, {scanNode},
                d_blockSums, d_blockSums, numBlocks, d_nextTempBuf, false);

            CUgraphNode propNode = cuda->addGraphNode(graph, {recursiveNode},
                "shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  0,
                d_blockSums, d_out, count);

            return propNode;
        }

        return scanNode;
    }

}
