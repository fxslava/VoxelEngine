#pragma once
#include <string>
#include <cuda.h>
#include <dxgiformat.h>
#include <windows.h>


class CudaManager {
private:
    CUdevice currentDevice = -1;
    CUcontext context = nullptr;
    CUstream mainStream = nullptr;
    CUstream asyncStream = nullptr;

public:
    bool initialize();
    void destroy();

    bool isAvailable() const { return context != nullptr; }

    CUmodule loadFatbin(const std::string& filepath);
    CUfunction getKernel(CUmodule module, const std::string& kernelName);

    CUcontext getContext() const { return context; }
    CUstream getMainStream() const { return mainStream; }
    CUstream getAsyncStream() const { return asyncStream; }

    CUdeviceptr importDx12Buffer(HANDLE sharedHandle, size_t size, CUexternalMemory* outExtMem);
    CUtexObject importDx12Texture(HANDLE sharedHandle, size_t allocSize, uint32_t width, uint32_t height, uint16_t mipLevels, DXGI_FORMAT format, CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray);
    CUexternalSemaphore importDx12Fence(HANDLE sharedHandle);
};
