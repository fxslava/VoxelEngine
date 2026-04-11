#pragma once
#include <string>
#include <unordered_map>
#include <cuda.h>
#include <dxgiformat.h>
#include <windows.h>
#include "compute/cudaHelper.h" // Для макроса CUDA_CHECK в шаблоне

class CudaManager {
private:
    CUdevice currentDevice = -1;
    CUcontext context = nullptr;
    CUstream mainStream = nullptr;
    CUstream asyncStream = nullptr;

    // Кэш загруженных модулей
    std::unordered_map<std::string, CUmodule> m_modules;
    std::unordered_map<uint64_t, CUfunction>  m_kernels;

    CUfunction resolveKernel(compute::KernelID id);

public:
    bool initialize();
    void destroy();

    bool isAvailable() const { return context != nullptr; }

    // Загружает модуль или возвращает его из кэша
    CUmodule loadFatbin(const std::string& filepath);
    CUfunction getKernel(CUmodule module, const std::string& kernelName);

    // ====================================================================
    // Универсальный лаунчер ядер: убивает весь бойлерплейт с void* args[]
    // ====================================================================
    template<typename... Args>
    inline void launchKernel(CUfunction kernel, 
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ, 
                             uint32_t blockX, uint32_t blockY, uint32_t blockZ, 
                             CUstream stream, 
                             Args... args) 
    {
        // Берем адреса всех переданных аргументов и пакуем их в массив указателей
        void* kernel_args[] = { (void*)&args... };
        
        CUDA_CHECK(cuLaunchKernel(
            kernel, 
            gridX, gridY, gridZ, 
            blockX, blockY, blockZ, 
            0, stream, kernel_args, nullptr
        ));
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
        
        CUDA_CHECK(cuLaunchKernel(
            kernel, 
            gridX, gridY, gridZ, 
            blockX, blockY, blockZ, 
            0, stream, kernel_args, nullptr
        ));
    }

    // ====================================================================
    // Шаблоны для элегантного построения и обновления CUDA-графов
    // ====================================================================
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

    CUcontext getContext() const { return context; }
    CUstream getMainStream() const { return mainStream; }
    CUstream getAsyncStream() const { return asyncStream; }

    CUdeviceptr importDx12Buffer(HANDLE sharedHandle, size_t size, CUexternalMemory* outExtMem);
    CUtexObject importDx12Texture(HANDLE sharedHandle, size_t allocSize, uint32_t width, uint32_t height, uint16_t mipLevels, DXGI_FORMAT format, CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray);
    CUexternalSemaphore importDx12Fence(HANDLE sharedHandle);

    void warmupCache(compute::KernelID id) {
        resolveKernel(id);
    }

    void warmupCache(std::initializer_list<compute::KernelID> ids) {
        for (auto id : ids) {
            resolveKernel(id);
        }
    }
};