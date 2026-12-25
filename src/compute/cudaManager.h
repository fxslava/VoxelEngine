

#pragma once

#include <string>
#include <mutex>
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

class CudaManager {
private:
    CUdevice currentDevice = -1;
    CUcontext context = nullptr;
    CUstream mainStream = nullptr;
    CUstream asyncStream = nullptr;

    // Private authoring and render streams may resolve kernels concurrently.
    std::recursive_mutex m_kernelMutex;
    std::unordered_map<std::string, CUmodule> m_modules;
    std::unordered_map<uint64_t, CUfunction>  m_kernels;

    std::unordered_map<CUfunction, uint32_t> m_dynamicSmemOptIn;

    CUfunction resolveKernel(compute::KernelID id);

    bool prepareDynamicSmem(CUfunction kernel, uint32_t bytes);

public:
    bool initialize();

    void destroy();

    bool isAvailable() const;

    CUcontext getContext() const;

    CUstream getMainStream() const;

    CUstream getAsyncStream() const;

    CUmodule loadFatbin(const std::string& filepath);

    CUfunction getKernel(CUmodule module, const std::string& kernelName);

    void warmupCache(compute::KernelID id);

    void warmupCache(std::initializer_list<compute::KernelID> ids);

    CUdeviceptr importDx12Buffer(HANDLE sharedHandle, size_t size, CUexternalMemory* outExtMem);

    CUtexObject importDx12Texture(HANDLE sharedHandle, size_t allocSize, uint32_t width, uint32_t height, uint16_t mipLevels, DXGI_FORMAT format, CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray);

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

    CUexternalSemaphore importDx12Fence(HANDLE sharedHandle);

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

    uint32_t getMaxDynamicSmemBytes() const;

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

};
