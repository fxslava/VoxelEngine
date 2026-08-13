/**
 * @file cudaManager.h
 * @brief Manages the CUDA driver API context, streams, and interoperability with DirectX 12.
 */

#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include <initializer_list>
#include <cuda.h>
#include <dxgiformat.h>
#include <windows.h>
#include "compute/cudaHelper.h" 

namespace compute {
    struct KernelID;
}

/**
 * @class CudaManager
 * @brief Core manager for CUDA operations, handling context lifecycle, kernel caching, and DX12 interop.
 * * This class abstracts the low-level CUDA Driver API. It provides mechanisms to load fatbin modules,
 * cache resolved kernels, synchronize streams, and map DirectX 12 resources (Buffers, Textures, Surfaces)
 * directly into CUDA memory space for zero-copy GPU compute operations.
 */
class CudaManager {
private:
    CUdevice currentDevice = -1;
    CUcontext context = nullptr;
    CUstream mainStream = nullptr;
    CUstream asyncStream = nullptr;

    std::unordered_map<std::string, CUmodule> m_modules;
    std::unordered_map<uint64_t, CUfunction>  m_kernels;

    /// Highest dynamic shared-memory opt-in already granted per kernel, so the
    /// attribute is raised once rather than on every launch.
    std::unordered_map<CUfunction, uint32_t> m_dynamicSmemOptIn;

    /**
     * @brief Resolves a kernel function from cache or loads the module if necessary.
     * @param id The KernelID containing the module path and kernel name.
     * @return CUfunction handle, or nullptr if resolution fails.
     */
    CUfunction resolveKernel(compute::KernelID id);

    /**
     * @brief Grants a kernel the dynamic shared memory it asked for, opting in past
     *        the 48 KB default when necessary.
     * @param kernel The resolved function about to be launched.
     * @param bytes The requested dynamic shared memory size.
     * @return true if the launch may proceed; false if the device cannot satisfy the
     *         request, in which case the caller must not launch.
     */
    bool prepareDynamicSmem(CUfunction kernel, uint32_t bytes);

public:
    /**
     * @name Core Lifecycle
     * @{
     */

    /**
     * @brief Initializes the CUDA driver API, locates a compatible GPU, and creates contexts/streams.
     * @return true if initialization was successful and a CUDA-capable GPU was found; false otherwise.
     */
    bool initialize();

    /**
     * @brief Releases all CUDA resources, unloads modules, and destroys the context.
     * @note This should be called during engine shutdown before the GPU device is destroyed.
     */
    void destroy();

    /**
     * @brief Checks if the CUDA context is active and available.
     * @return true if the context exists and is ready for commands.
     */
    bool isAvailable() const;

    /** @} */


    /**
     * @name Context & Stream Access
     * @{
     */

    /** @return The primary CUDA context associated with the current device. */
    CUcontext getContext() const;
    
    /** @return The main asynchronous execution stream for compute tasks. */
    CUstream getMainStream() const;
    
    /** @return A secondary stream for overlapping data transfers or background compute. */
    CUstream getAsyncStream() const;

    /** @} */


    /**
     * @name Module & Kernel Management
     * @{
     */

    /**
     * @brief Loads a compiled CUDA fatbin/ptx module from disk.
     * @param filepath The relative or absolute path to the module.
     * @return CUmodule handle, or nullptr if the file is invalid or not found.
     */
    CUmodule loadFatbin(const std::string& filepath);

    /**
     * @brief Retrieves a specific kernel function from a loaded module.
     * @param module The loaded CUDA module.
     * @param kernelName The exact entry-point name of the __global__ function.
     * @return CUfunction handle, or nullptr if the kernel name is missing.
     */
    CUfunction getKernel(CUmodule module, const std::string& kernelName);

    /**
     * @brief Pre-loads a kernel into the cache to prevent pipeline stalls (stuttering) during the first execution.
     * @param id The identifier of the kernel to warm up.
     */
    void warmupCache(compute::KernelID id);

    /**
     * @brief Pre-loads multiple kernels into the cache in a single call.
     * @param ids A list of kernel identifiers.
     */
    void warmupCache(std::initializer_list<compute::KernelID> ids);

    /** @} */


    /**
     * @name DirectX 12 Interoperability
     * @{
     */

    /**
     * @brief Imports a DirectX 12 shared buffer into CUDA memory space.
     * @param sharedHandle The Windows HANDLE exported by the DX12 resource.
     * @param size The exact allocation size of the buffer in bytes.
     * @param[out] outExtMem Pointer to store the created external memory handle (must be destroyed manually later).
     * @return A native CUDA device pointer ready to be passed to kernels. Returns 0 on failure.
     */
    CUdeviceptr importDx12Buffer(HANDLE sharedHandle, size_t size, CUexternalMemory* outExtMem);

    /**
     * @brief Imports a DirectX 12 shared texture as a read-only CUDA Texture Object.
     * @param sharedHandle The Windows HANDLE exported by the DX12 texture.
     * @param allocSize The physical allocation size of the texture.
     * @param width The width of the texture in pixels.
     * @param height The height of the texture in pixels.
     * @param mipLevels The number of mipmap levels present in the texture.
     * @param format The DXGI_FORMAT of the texture.
     * @param[out] outExtMem Pointer to store the created external memory handle.
     * @param[out] outMipArray Pointer to store the mapped mipmapped array.
     * @return A CUtexObject ready for tex2D/tex2DLod sampling in kernels. Returns 0 on failure.
     */
    CUtexObject importDx12Texture(HANDLE sharedHandle, size_t allocSize, uint32_t width, uint32_t height, uint16_t mipLevels, DXGI_FORMAT format, CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray);

    /**
     * @brief Imports a DirectX 12 shared texture as a read/write CUDA Surface Object.
     * @param sharedHandle The Windows HANDLE exported by the DX12 texture.
     * @param allocSize The physical allocation size of the texture.
     * @param width The width of the texture in pixels.
     * @param height The height of the texture in pixels.
     * @param format The DXGI_FORMAT of the texture.
     * @param[out] outExtMem Pointer to store the created external memory handle.
     * @param[out] outMipArray Pointer to store the mapped mipmapped array.
     * @return A CUsurfObject ready for surf2Dwrite / surf2Dread operations. Returns 0 on failure.
     */
    CUsurfObject importDx12Surface(HANDLE sharedHandle, size_t allocSize, uint32_t width, uint32_t height, DXGI_FORMAT format, CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray);

    bool importDx12TextureAndSurface(
        HANDLE sharedHandle, 
        size_t allocSize, 
        uint32_t width, uint32_t height, uint16_t mipLevels, DXGI_FORMAT format, 
        CUexternalMemory* outExtMem, 
        CUmipmappedArray* outMipArray,
        CUtexObject* outTexObject,
        CUsurfObject* outSurfObject
    );

    /**
     * @brief Imports a DirectX 12 shared fence for cross-API execution synchronization.
     * @param sharedHandle The Windows HANDLE exported by the DX12 ID3D12Fence.
     * @return A CUexternalSemaphore object used to wait or signal from CUDA streams.
     */
    CUexternalSemaphore importDx12Fence(HANDLE sharedHandle);

    /** @} */


    /**
     * @name Universal Kernel Execution
     * @{
     */

    /**
     * @brief Dispatches a raw CUDA function directly to the GPU.
     * @tparam Args Variadic template for kernel arguments.
     * @param kernel The loaded CUfunction.
     * @param gridX,gridY,gridZ The dimensions of the grid in blocks.
     * @param blockX,blockY,blockZ The dimensions of each block in threads.
     * @param stream The execution stream.
     * @param args The arguments to pass to the kernel.
     */
    template<typename... Args>
    inline void launchKernel(CUfunction kernel, 
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ, 
                             uint32_t blockX, uint32_t blockY, uint32_t blockZ, 
                             CUstream stream, 
                             Args... args) 
    {
        void* kernel_args[] = { (void*)&args... };
        CUDA_CHECK(cuLaunchKernel(kernel, gridX, gridY, gridZ, blockX, blockY, blockZ, 0, stream, kernel_args, nullptr));
    }

    /**
     * @brief Dispatches a kernel using its KernelID. Automatically handles JIT/cache loading.
     * @tparam Args Variadic template for kernel arguments.
     * @param id The KernelID containing the module and entry point.
     * @param gridX,gridY,gridZ The dimensions of the grid in blocks.
     * @param blockX,blockY,blockZ The dimensions of each block in threads.
     * @param stream The execution stream.
     * @param args The arguments to pass to the kernel.
     */
    template<typename... Args>
    inline void launchKernel(compute::KernelID id, 
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ, 
                             uint32_t blockX, uint32_t blockY, uint32_t blockZ, 
                             CUstream stream, 
                             Args... args) 
    {
        CUfunction kernel = resolveKernel(id);
        if (!kernel) return;

        void* kernel_args[] = { (void*)&args... };
        CUDA_CHECK(cuLaunchKernel(kernel, gridX, gridY, gridZ, blockX, blockY, blockZ, 0, stream, kernel_args, nullptr));
    }

    /**
     * @brief Dispatches a raw CUDA function that needs dynamic shared memory.
     * @tparam Args Variadic template for kernel arguments.
     * @param kernel The loaded CUfunction.
     * @param gridX,gridY,gridZ The dimensions of the grid in blocks.
     * @param blockX,blockY,blockZ The dimensions of each block in threads.
     * @param stream The execution stream.
     * @param smem The dynamic shared memory request; sizes above 48 KB are opted into
     *             automatically, and the launch is skipped if the device cannot serve them.
     * @param args The arguments to pass to the kernel.
     */
    template<typename... Args>
    inline void launchKernel(CUfunction kernel,
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                             uint32_t blockX, uint32_t blockY, uint32_t blockZ,
                             CUstream stream,
                             compute::DynamicSharedMem smem,
                             Args... args)
    {
        if (!kernel || !prepareDynamicSmem(kernel, smem.bytes)) return;

        void* kernel_args[] = { (void*)&args... };
        CUDA_CHECK(cuLaunchKernel(kernel, gridX, gridY, gridZ, blockX, blockY, blockZ, smem.bytes, stream, kernel_args, nullptr));
    }

    /**
     * @brief Dispatches a kernel that needs dynamic shared memory, by KernelID.
     * @tparam Args Variadic template for kernel arguments.
     * @param id The KernelID containing the module and entry point.
     * @param gridX,gridY,gridZ The dimensions of the grid in blocks.
     * @param blockX,blockY,blockZ The dimensions of each block in threads.
     * @param stream The execution stream.
     * @param smem The dynamic shared memory request; sizes above 48 KB are opted into
     *             automatically, and the launch is skipped if the device cannot serve them.
     * @param args The arguments to pass to the kernel.
     */
    template<typename... Args>
    inline void launchKernel(compute::KernelID id,
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                             uint32_t blockX, uint32_t blockY, uint32_t blockZ,
                             CUstream stream,
                             compute::DynamicSharedMem smem,
                             Args... args)
    {
        CUfunction kernel = resolveKernel(id);
        if (!kernel || !prepareDynamicSmem(kernel, smem.bytes)) return;

        void* kernel_args[] = { (void*)&args... };
        CUDA_CHECK(cuLaunchKernel(kernel, gridX, gridY, gridZ, blockX, blockY, blockZ, smem.bytes, stream, kernel_args, nullptr));
    }

    /**
     * @brief Largest dynamic shared memory a single block may request on this device.
     * @return The opt-in ceiling in bytes, or 0 if no device is initialized.
     * @note Callers sizing a kernel's shared memory from a runtime parameter should
     *       check against this rather than assuming the 48 KB default limit.
     */
    uint32_t getMaxDynamicSmemBytes() const;

    /** @} */


    /**
     * @name CUDA Graph Node Management
     * @{
     */

    /**
     * @brief Creates and adds a kernel execution node to a CUDA Graph.
     * @tparam Args Variadic template for kernel arguments.
     * @param graph The target CUgraph.
     * @param deps A list of dependencies (nodes that must complete before this one starts).
     * @param id The KernelID for the node to execute.
     * @param gridX,gridY,gridZ Grid dimensions.
     * @param blockX,blockY,blockZ Block dimensions.
     * @param sharedMemBytes The dynamic shared memory size in bytes.
     * @param args The arguments to pass to the kernel.
     * @return The created CUgraphNode.
     */
    template<typename... Args>
    CUgraphNode addGraphNode(CUgraph graph, const std::vector<CUgraphNode>& deps,
                             compute::KernelID id,
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                             uint32_t blockX, uint32_t blockY, uint32_t blockZ,
                             uint32_t sharedMemBytes,
                             Args... args)
    {
        CUfunction kernel = resolveKernel(id);
        if (!kernel) return nullptr;

        void* kernel_args[] = { (void*)&args... };
        CUDA_KERNEL_NODE_PARAMS p = {};
        p.func           = kernel;
        p.gridDimX       = gridX;  p.gridDimY  = gridY;  p.gridDimZ  = gridZ;
        p.blockDimX      = blockX; p.blockDimY = blockY; p.blockDimZ = blockZ;
        p.sharedMemBytes = sharedMemBytes;
        p.kernelParams   = kernel_args;

        CUgraphNode node = nullptr;
        CUDA_CHECK(cuGraphAddKernelNode(&node, graph, deps.data(), deps.size(), &p));
        return node;
    }

    /**
     * @brief Updates the execution parameters of an existing graph node without full graph recreation.
     * @tparam Args Variadic template for kernel arguments.
     * @param exec The executable graph instance (CUgraphExec).
     * @param node The node to update.
     * @param id The KernelID (must match the original function).
     * @param gridX,gridY,gridZ New grid dimensions.
     * @param blockX,blockY,blockZ New block dimensions.
     * @param sharedMemBytes New dynamic shared memory size.
     * @param args The updated arguments.
     */
    template<typename... Args>
    void updateGraphNode(CUgraphExec exec, CUgraphNode node,
                         compute::KernelID id,
                         uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                         uint32_t blockX, uint32_t blockY, uint32_t blockZ,
                         uint32_t sharedMemBytes,
                         Args... args)
    {
        CUfunction kernel = resolveKernel(id);
        if (!kernel) return;

        void* kernel_args[] = { (void*)&args... };
        CUDA_KERNEL_NODE_PARAMS p = {};
        p.func           = kernel;
        p.gridDimX       = gridX;  p.gridDimY  = gridY;  p.gridDimZ  = gridZ;
        p.blockDimX      = blockX; p.blockDimY = blockY; p.blockDimZ = blockZ;
        p.sharedMemBytes = sharedMemBytes;
        p.kernelParams   = kernel_args;

        CUDA_CHECK(cuGraphExecKernelNodeSetParams(exec, node, &p));
    }

    /** @} */
};