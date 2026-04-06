#include "compute/cudaManager.h"
#include <iostream>

#include "core/dxHelper.h"

static bool SafeCuInit() {
    __try {
        return cuInit(0) == CUDA_SUCCESS;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool CudaManager::initialize() {
    if (!SafeCuInit()) {
        std::cerr << "[CUDA] Initialization failed. nvcuda.dll not found or unsupported GPU.\n";
        return false;
    }

    int deviceCount = 0;
    cuDeviceGetCount(&deviceCount);
    if (deviceCount == 0) {
        std::cerr << "[CUDA] No CUDA-capable devices found.\n";
        return false;
    }

    cuDeviceGet(&currentDevice, 0); 

#if CUDA_VERSION >= 13000
    CUctxCreateParams ctxParams = {};
    ctxParams.execAffinityParams = nullptr;
    ctxParams.numExecAffinityParams = 0;
    
    if (cuCtxCreate(&context, &ctxParams, 0, currentDevice) != CUDA_SUCCESS) {
#else
    if (cuCtxCreate(&context, 0, currentDevice) != CUDA_SUCCESS) {
#endif
        std::cerr << "[CUDA] Failed to create context.\n";
        return false;
    }

    cuStreamCreate(&mainStream, CU_STREAM_NON_BLOCKING);

    std::cout << "[CUDA] Driver API fully loaded via Official Toolkit (Delay Load)!\n";
    return true;
}

void CudaManager::destroy() {
    if (mainStream) {
        cuStreamDestroy(mainStream);
        mainStream = nullptr;
    }
    if (context) {
        cuCtxDestroy(context);
        context = nullptr;
    }
}

CUmodule CudaManager::loadFatbin(const std::string& filepath) {
    if (!context) return nullptr;
    
    CUmodule module = nullptr;
    CUresult res = cuModuleLoad(&module, core::getAssetFullPath(filepath).c_str());
    if (res != CUDA_SUCCESS) {
        std::cerr << "[CUDA] Failed to load module: " << filepath << " (Error: " << res << ")\n";
        return nullptr;
    }
    return module;
}

CUfunction CudaManager::getKernel(CUmodule module, const std::string& kernelName) {
    if (!module) return nullptr;

    CUfunction kernel = nullptr;
    CUresult res = cuModuleGetFunction(&kernel, module, kernelName.c_str());
    if (res != CUDA_SUCCESS) {
        std::cerr << "[CUDA] Failed to find kernel: " << kernelName << " (Error: " << res << ")\n";
        return nullptr;
    }
    return kernel;
}

CUdeviceptr CudaManager::importDx12Buffer(HANDLE sharedHandle, size_t size, CUexternalMemory* outExtMem) {
    if (!context || !sharedHandle) return 0;

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC extMemHandleDesc = {};
    extMemHandleDesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
    extMemHandleDesc.handle.win32.handle = sharedHandle;
    extMemHandleDesc.size = size;
    extMemHandleDesc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED; 

    if (cuImportExternalMemory(outExtMem, &extMemHandleDesc) != CUDA_SUCCESS) {
        std::cerr << "[CUDA] Failed to import DX12 shared handle.\n";
        return 0;
    }

    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bufferDesc = {};
    bufferDesc.offset = 0;
    bufferDesc.size = size;

    CUdeviceptr d_ptr = 0;
    if (cuExternalMemoryGetMappedBuffer(&d_ptr, *outExtMem, &bufferDesc) != CUDA_SUCCESS) {
        std::cerr << "[CUDA] Failed to map DX12 buffer.\n";
        cuDestroyExternalMemory(*outExtMem);
        *outExtMem = nullptr;
        return 0;
    }

    return d_ptr;
}

CUexternalSemaphore CudaManager::importDx12Fence(HANDLE sharedHandle) {
    if (!context || !sharedHandle) return nullptr;

    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC extSemDesc = {};
    extSemDesc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE;
    extSemDesc.handle.win32.handle = sharedHandle;
    extSemDesc.flags = 0;

    CUexternalSemaphore extSem = nullptr;
    if (cuImportExternalSemaphore(&extSem, &extSemDesc) != CUDA_SUCCESS) {
        std::cerr << "[CUDA] Failed to import DX12 Fence.\n";
        return nullptr;
    }

    return extSem;
}