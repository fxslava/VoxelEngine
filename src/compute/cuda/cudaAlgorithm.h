#pragma once
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute::algo {

    inline size_t alignUp(size_t v, size_t a = 256) {
        return (v + a - 1) & ~(a - 1);
    }

    // Exact temp-storage requirement for exclusiveScan / buildExclusiveScanGraphRecursive:
    // one aligned block-sums array per recursion level. Must mirror their BLOCK_SIZE/recursion.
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

    // Recursive implementation of exclusive scan to support arbitrary depth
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

        // If there is more than one block, we need to store block sums.
        // If there is only one block, we don't need the sums array (pass 0).
        CUdeviceptr d_blockSums = (numBlocks > 1) ? d_tempBuf : 0;

        // 1. Local scan on the current level
        cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_kernel",
            numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
            d_in, d_out, d_blockSums, count);

        // If we have more than one block, the block sums must also be scanned
        if (numBlocks > 1) {
            // Offset the temporary memory pointer for the next recursion level
            size_t sumsBytes = alignUp(numBlocks * sizeof(uint32_t), 256);
            CUdeviceptr d_nextTempBuf = d_tempBuf + sumsBytes;

            // 2. Recursive call for blockSums array (in-place scan)
            exclusiveScanRecursive(cuda, stream, d_blockSums, d_blockSums, numBlocks, d_nextTempBuf);

            // 3. Propagate the scanned sums back to the elements of the current level
            cuda->launchKernel("shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                d_blockSums, d_out, count);
        }
    }

    // Universal exclusive prefix sum.
    // Supports in-place (d_in == d_out) and ANY number of elements.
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

    // Same, but the FIRST level treats each input word as a BITFIELD and scans
    // its population count. The graph builder has had this since the shell scan
    // was written (see its isFirstLevel flag); this is the stream-launched twin,
    // for callers that are not building a graph.
    //
    // Only the first level popcounts. Deeper levels scan block SUMS, which are
    // ordinary numbers -- popcounting those would silently produce offsets that
    // are far too small, and the symptom is shell instances overwriting each
    // other rather than a crash.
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
        bool isFirstLevel = true) // [NEW] Flag to distinguish data type
    {
        if (count == 0) return dependencies.empty() ? nullptr : dependencies[0];

        constexpr uint32_t BLOCK_SIZE = 1024;
        uint32_t numBlocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUdeviceptr d_blockSums = (numBlocks > 1) ? d_tempBuf : 0;

        // 1. Select kernel depending on the recursion level
        // On the first level, d_in points to BITFIELD. We need to count set bits (__popc).
        // On subsequent levels, d_in points to regular numbers (sums).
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

            // 2. Recursive graph construction (Force isFirstLevel = false)
            CUgraphNode recursiveNode = buildExclusiveScanGraphRecursive(
                cuda, graph, {scanNode}, 
                d_blockSums, d_blockSums, numBlocks, d_nextTempBuf, false);

            // 3. Sum propagation node
            CUgraphNode propNode = cuda->addGraphNode(graph, {recursiveNode},
                "shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  0,
                d_blockSums, d_out, count);
            
            return propNode;
        }

        return scanNode; 
    }

} // namespace compute::algo