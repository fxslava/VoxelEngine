#pragma once
#include <string>
#include <cuda.h>
#include <windows.h>


class CudaManager {
private:
    CUdevice currentDevice = -1;
    CUcontext context = nullptr;
    CUstream mainStream = nullptr;

public:
    bool initialize();
    void destroy();
    
    bool isAvailable() const { return context != nullptr; }

    CUmodule loadFatbin(const std::string& filepath);
    CUfunction getKernel(CUmodule module, const std::string& kernelName);

    CUcontext getContext() const { return context; }
    CUstream getMainStream() const { return mainStream; }

    CUdeviceptr importDx12Buffer(HANDLE sharedHandle, size_t size, CUexternalMemory* outExtMem);
    CUexternalSemaphore importDx12Fence(HANDLE sharedHandle);
};