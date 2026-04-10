#include "compute/svo/voxelizer.h"
#include "compute/cuda/minmaxBuilder.h"
#include "compute/cuda/pyramidBuilder.h"
#include "compute/graph/nodes/VoxelizationNode.h"
#include "compute/debug/dumpIntermediateBuffers.h"
#include "core/dxHelper.h"
#include <iostream>
#include <thread>
#include <vector>
#include <fstream>
#include <memory>
#include <cuda.h>
#include <cmath>

namespace compute::svo {
	// ---------------------------------------------------------------------------
	// Внутренняя структура для обмена ChunkParams между GPU и CPU.
	// Дублирует ChunkParams из voxelize.cu — без зависимости от .cu файла.
	// Должна совпадать с VoxelizeChunkParams побайтово.
	// ---------------------------------------------------------------------------
	static_assert(sizeof(VoxelizeChunkParams) == 64,
	    "VoxelizeChunkParams layout mismatch — check voxelizeContracts.h");

	bool Voxelizer::initialize(CudaManager* cuda, SvoManager* svo, uint32_t maxChunks) {
	    m_cuda      = cuda;
	    m_svo       = svo;
	    m_maxChunks = maxChunks;

	    // Load voxelize module
	    m_module = cuda->loadFatbin("shaders/voxelize.ptx");
	    if (!m_module) {
	        std::cerr << "[Voxelizer] Failed to load voxelize.ptx\n";
	        return false;
	    }

	    // Load minmax module
	    m_minmaxModule = cuda->loadFatbin("shaders/minmax.ptx");
	    if (!m_minmaxModule) {
	        std::cerr << "[Voxelizer] Failed to load minmax.ptx\n";
	        return false;
	    }

		m_pyramidModule = cuda->loadFatbin("shaders/pyramid.ptx");
	    if (!m_pyramidModule) {
	        std::cerr << "[Voxelizer] Failed to load pyramid.ptx\n";
	        return false;
	    }

	    m_analyzeMarkKernel    = cuda->getKernel(m_module, "analyze_mark_kernel");
	    m_analyzeExpandKernel  = cuda->getKernel(m_module, "analyze_expand_diagonal_kernel");
	    m_analyzeCompactKernel = cuda->getKernel(m_module, "analyze_compact_kernel");
	    m_voxelizeKernel       = cuda->getKernel(m_module, "voxelize_chunk_kernel");

	    if (!m_analyzeMarkKernel || !m_analyzeExpandKernel ||
	        !m_analyzeCompactKernel || !m_voxelizeKernel)
	    {
	        std::cerr << "[Voxelizer] Failed to find one or more kernels in voxelize.ptx\n";
	        return false;
	    }

	    // Scratch buffers: isActive выровнен до кратного 4 (для atomicOr в expand)
	    size_t isActiveSize = ((size_t)maxChunks + 3u) & ~3u;
	    cuMemAlloc(&m_isActiveBuf,   isActiveSize);
	    cuMemAlloc(&m_chunkCountBuf, sizeof(uint32_t));
	    cuMemAlloc(&m_chunkListBuf,  (size_t)maxChunks * sizeof(VoxelizeChunkParams));

	    return true;
	}

	void Voxelizer::destroy() {
	    if (m_isActiveBuf)   { cuMemFree(m_isActiveBuf);   m_isActiveBuf   = 0; }
	    if (m_chunkCountBuf) { cuMemFree(m_chunkCountBuf); m_chunkCountBuf = 0; }
	    if (m_chunkListBuf)  { cuMemFree(m_chunkListBuf);  m_chunkListBuf  = 0; }
	    m_module = nullptr;
	    m_minmaxModule = nullptr;
	}

	void Voxelizer::voxelizeHeightmap(
	    CUtexObject           tex,
	    const VoxelizeOptions& opts,
	    std::function<void()>  onComplete)
	{
	    //std::thread([this, tex, opts, cb = std::move(onComplete)]() {
	        voxelizeHeightmapSync(tex, opts, onComplete);
	    //}).detach();
	}

	void Voxelizer::voxelizeHeightmapSync(
	    CUtexObject            tex,
	    VoxelizeOptions        opts,
	    std::function<void()>  onComplete)
	{
	    // Worker thread: нужно явно установить CUDA-контекст
	    cuCtxSetCurrent(m_cuda->getContext());
	    CUstream stream = m_cuda->getAsyncStream();

	    // -----------------------------------------------------------------------
	    // 0. Build conservative min/max mipmap pyramid from heightmap
	    // -----------------------------------------------------------------------
	    //auto mipmapResult = cuda::buildMinMaxMipmap(tex, opts.heightmapWidth - 1, opts.heightmapHeight - 1, m_minmaxModule, stream);
		auto mipmapResult = cuda::buildPyramid(tex, opts.heightmapWidth - 1, opts.heightmapHeight - 1, m_pyramidModule, stream, cuda::PyramidType::MinMaxHeight);

		if (mipmapResult.arrays.size() > 5) {
	        cuda::dumpMinMaxToBMP(mipmapResult.arrays[5], mipmapResult.widths[5], mipmapResult.heights[5], "mip5_compressed.bmp");
	    }

	    // -----------------------------------------------------------------------
	    // 1. Calculate 3D chunk grid based on voxel size
	    // -----------------------------------------------------------------------
	    float chunkWorldSize = 32.0f * (opts.worldMaxX - opts.worldMinX) / opts.heightmapWidth;

	    int32_t cx_min = static_cast<int32_t>(floor((opts.worldMinX) / chunkWorldSize));
	    int32_t cy_min = static_cast<int32_t>(floor((opts.worldMinY) / chunkWorldSize));
	    int32_t cz_min = static_cast<int32_t>(floor((opts.worldMinZ) / chunkWorldSize));
	    int32_t cx_max = static_cast<int32_t>(ceil((opts.worldMaxX) / chunkWorldSize));
	    int32_t cy_max = static_cast<int32_t>(ceil((opts.worldMaxY) / chunkWorldSize));
	    int32_t cz_max = static_cast<int32_t>(ceil((opts.worldMaxZ) / chunkWorldSize));

	    uint32_t gridX = cx_max - cx_min;
	    uint32_t gridY = cy_max - cy_min;
	    uint32_t gridZ = cz_max - cz_min;

	    uint32_t totalChunks = gridX * gridY * gridZ;

	    // Safety check
	    if (totalChunks > m_maxChunks) {
	        std::cerr << "[Voxelizer] OOM! totalChunks " << totalChunks
	                  << " exceeds maxChunks " << m_maxChunks << ". Aborting voxelization.\n";
	        if (onComplete) onComplete();
	        return; // ПРЕРЫВАЕМ РАБОТУ, ИНАЧЕ БУДЕТ КРАШ GPU
	    }

	    // -----------------------------------------------------------------------
	    // 2. Analyze phase — 3D analyze_mark_kernel
	    // -----------------------------------------------------------------------
	    size_t isActiveSizeBytes = ((size_t)totalChunks + 3u) & ~3u;
	    cuMemsetD8(m_isActiveBuf, 0, isActiveSizeBytes);
	    cuMemsetD32(m_chunkCountBuf, 0, 1);

	    DirectX::XMINT3 block3d(8, 8, 8);  // 64 threads per block
	    DirectX::XMINT3 grid3d(
	        (gridX + block3d.x - 1) / block3d.x,
	        (gridY + block3d.y - 1) / block3d.y,
	        (gridZ + block3d.z - 1) / block3d.z
	    );

	    // --- Вычисляем нужный уровень мипмапы на CPU с проверкой границ! ---
	    if (mipmapResult.numLevels == 0) {
	        std::cerr << "[Voxelizer] MinMax mipmap has 0 levels, aborting voxelization.\n";
	        if (onComplete) onComplete();
	        return;
	    }

	    // Select appropriate mipmap level (clamped to valid range)
	    uint32_t mipLevel = std::max(0u, std::min(5u, mipmapResult.numLevels - 1u));

	    if (mipLevel >= mipmapResult.surfaces.size()) {
	        std::cerr << "[Voxelizer] Mipmap level " << mipLevel << " out of range ["
	                  << 0 << ", " << mipmapResult.surfaces.size() << "), using level 0.\n";
	        mipLevel = 0;
	    }

	    // Берем выбранную текстуру
	    CUsurfObject selectedMinMaxSurface = mipmapResult.surfaces[mipLevel];
	    uint32_t minMaxWidth = mipmapResult.widths[mipLevel];
	    uint32_t minMaxHeight = mipmapResult.heights[mipLevel];
	    std::cout << "[Voxelizer] Using mipmap level " << mipLevel << " (dimensions: "
	              << mipmapResult.widths[mipLevel] << "x" << mipmapResult.heights[mipLevel] << ")\n";

	    // --- analyze_mark_kernel with mipmap ---
	    {
	        void* args[] = {
	            &selectedMinMaxSurface, // Передаем только одну текстуру!
	            &opts.worldMinY,
	            &opts.worldMaxY,
	            &chunkWorldSize,
	            &minMaxWidth, &minMaxHeight,
	            &gridX, &gridY, &gridZ,
	            &cx_min, &cy_min, &cz_min,
	            &cx_max, &cy_max, &cz_max,
	            &m_isActiveBuf
	        };
	        cuLaunchKernel(m_analyzeMarkKernel,
	            grid3d.x, grid3d.y, grid3d.z,
	            block3d.x, block3d.y, block3d.z,
	            0, stream, args, nullptr);
	    }
		cuStreamSynchronize(stream);

	    // --- analyze_expand_diagonal_kernel (3D version) ---
	    {
	        void* args[] = {
	            &gridX, &gridY, &gridZ,
	            &m_isActiveBuf
	        };
	        
	        // Запускаем с той же 3D сеткой потоков, что и mark_kernel
	        cuLaunchKernel(m_analyzeExpandKernel,
	            grid3d.x, grid3d.y, grid3d.z,
	            block3d.x, block3d.y, block3d.z,
	            0, stream, args, nullptr);
	    }
		cuStreamSynchronize(stream);

	    // --- analyze_compact_kernel (3D version) ---
	    {
	        void* args[] = {
	            &gridX, &gridY, &gridZ,
	            &opts.worldMinX, &opts.worldMinY, &opts.worldMinZ,
	            &chunkWorldSize,
	            &opts.worldMaxY,  // heightmapMaxY (used as reference height)
	            &opts.heightmapWidth, &opts.heightmapHeight,
	            &cx_min, &cy_min, &cz_min,
	            &m_isActiveBuf,
	            &m_chunkCountBuf,
	            &m_chunkListBuf,
	            &m_maxChunks
	        };
	        cuLaunchKernel(m_analyzeCompactKernel,
	            grid3d.x, grid3d.y, grid3d.z,
	            block3d.x, block3d.y, block3d.z,
	            0, stream, args, nullptr);
	    }

	    CUresult res = cuStreamSynchronize(stream);
	    if (res != CUDA_SUCCESS) {
	        std::cerr << "[Debug] Failed to copy m_isActiveBuf. Error: " << res << "\n";
	        mipmapResult.cleanup();
	        return;
	    }
	    mipmapResult.cleanup();

	    cuda::dumpIsActiveToBMPSlices(m_isActiveBuf, gridX, gridY, gridZ, "slice");

	    // -----------------------------------------------------------------------
	    // 2. CPU читает chunkCount и список чанков
	    // -----------------------------------------------------------------------
	    uint32_t chunkCount = 0;
	    cuMemcpyDtoH(&chunkCount, m_chunkCountBuf, sizeof(uint32_t));

	    if (chunkCount == 0) {
	        if (onComplete) onComplete();
	        return;
	    }

	    if (chunkCount > m_maxChunks) {
	        std::cerr << "[Voxelizer] chunkCount " << chunkCount
	                  << " exceeds maxChunks " << m_maxChunks << "\n";
	        chunkCount = m_maxChunks;
	    }

	    std::vector<VoxelizeChunkParams> chunks(chunkCount);
	    cuMemcpyDtoH(chunks.data(), m_chunkListBuf,
	                 chunkCount * sizeof(VoxelizeChunkParams));

	    // -----------------------------------------------------------------------
	    // 3. Выделяем PageHandle для каждого чанка и заполняем outDensity
	    // -----------------------------------------------------------------------
	    for (auto& p : chunks) {
	        PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
	        if (!page)
	            page = m_svo->allocPage(p.cx, p.cy, p.cz);

	        if (page)
	            p.outDensity = page->gpuData;
	        else
	            p.outDensity = 0; // OOM — пропускаем, ядро запишет в nullptr (безопасно пропустить)
	    }

	    // -----------------------------------------------------------------------
	    // 4. Динамически строим CUgraph: N нод вокселизации + EmptyBarrier
	    // -----------------------------------------------------------------------
	    buildAndLaunchGraph(chunks, tex);

	    // -----------------------------------------------------------------------
	    // 5. Помечаем страницы как dirty
	    // -----------------------------------------------------------------------
	    for (auto& p : chunks) {
	        PageHandle* page = m_svo->getPage(p.cx, p.cy, p.cz);
	        if (page) page->isDirty = true;
	    }

	    if (onComplete) onComplete();
	}

	void Voxelizer::buildAndLaunchGraph(
	    const std::vector<VoxelizeChunkParams>& chunks,
	    CUtexObject                              tex)
	{
	    CUstream stream = m_cuda->getAsyncStream();

	    CUgraph graph = nullptr;
	    cuGraphCreate(&graph, 0);

	    // Создаём по одной ноде на чанк — все параллельны (нет зависимостей друг от друга)
	    std::vector<CUgraphNode>               allVoxelNodes;
	    std::vector<compute::VoxelizationNode> nodes(chunks.size());
	    allVoxelNodes.reserve(chunks.size());

	    // initialize без loadFatbin — ядро уже загружено в Voxelizer
	    // Передаём kernel напрямую через VoxelizationNode::setKernelDirect
	    for (size_t i = 0; i < chunks.size(); ++i) {
	        auto& chunk = chunks[i];
	        if (!chunk.outDensity) continue; // OOM — пропускаем

	        nodes[i].setKernelDirect(m_voxelizeKernel);
	        nodes[i].setHeightmapTexture(tex);

	        CUgraphNode node = nodes[i].buildStandaloneNode(graph, {}, chunk);
	        if (node) allVoxelNodes.push_back(node);
	    }

	    // EmptyBarrier — точка синхронизации для будущих графов компрессии.
	    // Упирается во все ноды вокселизации.
	    CUgraphNode barrierNode = nullptr;
	    if (!allVoxelNodes.empty()) {
	        cuGraphAddEmptyNode(&barrierNode, graph,
	            allVoxelNodes.data(), allVoxelNodes.size());
	    }

	    CUgraphExec execGraph = nullptr;
	    CUresult res = cuGraphInstantiate(&execGraph, graph, 0);
	    if (res != CUDA_SUCCESS) {
	        const char* errName = nullptr;
	        cuGetErrorName(res, &errName);
	        std::cerr << "[Voxelizer] cuGraphInstantiate failed: "
	                  << (errName ? errName : "unknown") << "\n";
	    } else {
	        cuGraphLaunch(execGraph, stream);
	        cuStreamSynchronize(stream);
	        cuGraphExecDestroy(execGraph);
	    }

	    cuGraphDestroy(graph);
	}

} // namespace compute::svo
