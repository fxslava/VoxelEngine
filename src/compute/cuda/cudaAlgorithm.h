#pragma once
#include "compute/cudaManager.h"
#include <cuda.h>

namespace compute::algo {

    inline size_t alignUp(size_t v, size_t a = 256) {
        return (v + a - 1) & ~(a - 1);
    }

    // Рекурсивная реализация эксклюзивного сканирования для поддержки любой глубины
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

        // Если блок не один, нам нужно сохранить суммы блоков.
        // Если блок всего один, нам не нужен массив сумм (передаем 0).
        CUdeviceptr d_blockSums = (numBlocks > 1) ? d_tempBuf : 0;

        // 1. Локальное сканирование на текущем уровне
        cuda->launchKernel("shaders/compact.ptx|block_exclusive_scan_kernel",
            numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
            d_in, d_out, d_blockSums, count);

        // Если у нас больше одного блока, суммы блоков тоже нужно отсканировать
        if (numBlocks > 1) {
            // Сдвигаем указатель временной памяти для следующего уровня вложенности
            size_t sumsBytes = alignUp(numBlocks * sizeof(uint32_t), 256);
            CUdeviceptr d_nextTempBuf = d_tempBuf + sumsBytes;

            // 2. Рекурсивный вызов для массива blockSums (in-place сканирование)
            exclusiveScanRecursive(cuda, stream, d_blockSums, d_blockSums, numBlocks, d_nextTempBuf);

            // 3. Распространение отсканированных сумм обратно на элементы текущего уровня
            cuda->launchKernel("shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  stream,
                d_blockSums, d_out, count);
        }
    }

    // Универсальная эксклюзивная префиксная сумма.
    // Поддерживает in-place (d_in == d_out) и ЛЮБОЕ количество элементов.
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

	inline CUgraphNode buildExclusiveScanGraphRecursive(
        CudaManager* cuda, CUgraph graph, 
        const std::vector<CUgraphNode>& dependencies,
        CUdeviceptr d_in, CUdeviceptr d_out, uint32_t count, CUdeviceptr d_tempBuf,
        bool isFirstLevel = true) // [NEW] Флаг
    {
        if (count == 0) return dependencies.empty() ? nullptr : dependencies[0];

        constexpr uint32_t BLOCK_SIZE = 1024;
        uint32_t numBlocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUdeviceptr d_blockSums = (numBlocks > 1) ? d_tempBuf : 0;

        // 1. Выбираем ядро в зависимости от уровня
        // На первом уровне d_in указывает на BITFIELD. Нам нужно посчитать единицы (__popc).
        // На остальных уровнях d_in указывает на обычные числа (суммы).
        const auto scanKernel = isFirstLevel ? 
            compute::KernelID("shaders/compact.ptx|block_exclusive_scan_popc_kernel") : 
            compute::KernelID("shaders/compact.ptx|block_exclusive_scan_kernel");

        const CUgraphNode* depsPtr = dependencies.empty() ? nullptr : dependencies.data();

        CUgraphNode scanNode = cuda->addGraphNode(graph, dependencies,
            scanKernel,
            numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  0,
            d_in, d_out, d_blockSums, count);

        if (numBlocks > 1) {
            size_t sumsBytes = alignUp(numBlocks * sizeof(uint32_t), 256);
            CUdeviceptr d_nextTempBuf = d_tempBuf + sumsBytes;

            // 2. Рекурсивная сборка (Обязательно isFirstLevel = false)
            CUgraphNode recursiveNode = buildExclusiveScanGraphRecursive(
                cuda, graph, {scanNode}, 
                d_blockSums, d_blockSums, numBlocks, d_nextTempBuf, false);

            // 3. Узел распространения сумм
            CUgraphNode propNode = cuda->addGraphNode(graph, {recursiveNode},
                "shaders/compact.ptx|propagate_block_sums_kernel",
                numBlocks, 1, 1,  BLOCK_SIZE, 1, 1,  0,
                d_blockSums, d_out, count);
            
            return propNode;
        }

        return scanNode; 
    }

} // namespace compute::algo