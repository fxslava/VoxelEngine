#include "compute/cudaManager.h"
#include "core/logger.h"
#include "rhi/dxHelper.h"
#include <fstream>
#include <sstream>

namespace core {
    inline bool getCudaFormatFromDxgi(DXGI_FORMAT format, CUarray_format& outCuFormat, unsigned int& outNumChannels) {
        switch (format) {
            case DXGI_FORMAT_R32_FLOAT:
                outCuFormat = CU_AD_FORMAT_FLOAT;
                outNumChannels = 1;
                return true;
            case DXGI_FORMAT_R32G32_FLOAT:
                outCuFormat = CU_AD_FORMAT_FLOAT;
                outNumChannels = 2;
                return true;
            case DXGI_FORMAT_R32G32B32A32_FLOAT:
                outCuFormat = CU_AD_FORMAT_FLOAT;
                outNumChannels = 4;
                return true;
            case DXGI_FORMAT_R16G16_FLOAT:
                outCuFormat = CU_AD_FORMAT_HALF;
                outNumChannels = 2;
                return true;
            case DXGI_FORMAT_R16G16B16A16_FLOAT:
                outCuFormat = CU_AD_FORMAT_HALF;
                outNumChannels = 4;
                return true;
            case DXGI_FORMAT_R8_UNORM:
                outCuFormat = CU_AD_FORMAT_UNSIGNED_INT8;
                outNumChannels = 1;
                return true;

            case DXGI_FORMAT_R8G8_UNORM:
                outCuFormat = CU_AD_FORMAT_UNSIGNED_INT8;
                outNumChannels = 2;
                return true;
            case DXGI_FORMAT_R8G8B8A8_UNORM:
            case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
                outCuFormat = CU_AD_FORMAT_UNSIGNED_INT8;
                outNumChannels = 4;
                return true;
            default:
                std::cerr << "[dxHelper] Unsupported DXGI_FORMAT for CUDA interop: " << format << "\n";
                return false;
        }
    }
}

static bool SafeCuInit() {
    __try {
        return cuInit(0) == CUDA_SUCCESS;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool CudaManager::initialize() {
    if (!SafeCuInit()) {
        LOG_WARN("CUDA Initialization failed. nvcuda.dll not found or unsupported GPU.");
        return false;
    }

    int deviceCount = 0;
    CUDA_CHECK(cuDeviceGetCount(&deviceCount));
    if (deviceCount == 0) {
        LOG_ERROR("No CUDA-capable devices found.");
        return false;
    }

    CUDA_CHECK(cuDeviceGet(&currentDevice, 0));

#if CUDA_VERSION >= 13000
    CUctxCreateParams ctxParams = {};
    ctxParams.execAffinityParams = nullptr;
    ctxParams.numExecAffinityParams = 0;

    if (cuCtxCreate(&context, &ctxParams, 0, currentDevice) != CUDA_SUCCESS) {
#else
    if (cuCtxCreate(&context, 0, currentDevice) != CUDA_SUCCESS) {
#endif
        LOG_ERROR("Failed to create CUDA context.");
        return false;
    }

    CUDA_CHECK(cuStreamCreate(&mainStream, CU_STREAM_NON_BLOCKING));
    CUDA_CHECK(cuStreamCreate(&asyncStream, CU_STREAM_NON_BLOCKING));

    LOG_INFO("CUDA Driver API fully loaded via Official Toolkit.");
    return true;
}

void CudaManager::destroy() {
    for (auto& [filepath, module] : m_modules) {
        cuModuleUnload(module);
    }
    m_modules.clear();
    m_kernels.clear();

    m_dynamicSmemOptIn.clear();

    if (asyncStream) {
        cuStreamDestroy(asyncStream);
        asyncStream = nullptr;
    }
    if (mainStream) {
        cuStreamDestroy(mainStream);
        mainStream = nullptr;
    }
    if (context) {
        cuCtxDestroy(context);
        context = nullptr;
    }

    LOG_INFO("CUDA Manager resources destroyed.");
}

bool CudaManager::isAvailable() const {
    return context != nullptr;
}

CUcontext CudaManager::getContext() const { return context; }
CUstream CudaManager::getMainStream() const { return mainStream; }
CUstream CudaManager::getAsyncStream() const { return asyncStream; }

CUfunction CudaManager::resolveKernel(compute::KernelID id) {
    std::lock_guard lock(m_kernelMutex);
    auto it = m_kernels.find(id.hash);
    if (it != m_kernels.end()) {
        return it->second;
    }

    std::string fullPath(id.fullPath);
    size_t delimiterPos = fullPath.find('|');

    if (delimiterPos == std::string::npos) {
        LOG_ERROR("Invalid KernelID format: '{}'. Expected 'module.ptx|kernel_name'", fullPath);
        return nullptr;
    }

    std::string modulePath = fullPath.substr(0, delimiterPos);
    std::string kernelName = fullPath.substr(delimiterPos + 1);

    CUmodule module = loadFatbin(modulePath);
    if (!module) return nullptr;

    CUfunction kernel = nullptr;
    CUresult res = cuModuleGetFunction(&kernel, module, kernelName.c_str());
    if (res != CUDA_SUCCESS) {
        const char* errName;
        cuGetErrorName(res, &errName);
        LOG_ERROR("Failed to find kernel '{}' in module '{}' (Error: {})", kernelName, modulePath, (errName ? errName : "Unknown"));
        return nullptr;
    }

    m_kernels[id.hash] = kernel;
    LOG_INFO("Lazy-loaded and cached kernel: {}", fullPath);

    return kernel;
}

uint32_t CudaManager::getMaxDynamicSmemBytes() const {
    if (currentDevice < 0) return 0;

    int maxOptin = 0;
    if (cuDeviceGetAttribute(&maxOptin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, currentDevice) != CUDA_SUCCESS) {
        return compute::kDefaultDynamicSmemLimit;
    }
    return static_cast<uint32_t>(maxOptin);
}

bool CudaManager::prepareDynamicSmem(CUfunction kernel, uint32_t bytes) {
    std::lock_guard lock(m_kernelMutex);
    if (bytes <= compute::kDefaultDynamicSmemLimit) return true;

    auto it = m_dynamicSmemOptIn.find(kernel);
    if (it != m_dynamicSmemOptIn.end() && it->second >= bytes) return true;

    const uint32_t maxOptin = getMaxDynamicSmemBytes();
    if (bytes > maxOptin) {
        LOG_ERROR("Kernel requested {} bytes of dynamic shared memory, device ceiling is {}. Launch skipped.",
                  bytes, maxOptin);
        return false;
    }

    CUresult res = cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(bytes));
    if (res != CUDA_SUCCESS) {
        const char* errName = nullptr;
        cuGetErrorName(res, &errName);
        LOG_ERROR("Failed to opt into {} bytes of dynamic shared memory (Error: {}). Launch skipped.",
                  bytes, (errName ? errName : "Unknown"));
        return false;
    }

    m_dynamicSmemOptIn[kernel] = bytes;
    LOG_INFO("Dynamic shared memory opt-in granted: {} bytes (device ceiling {})", bytes, maxOptin);
    return true;
}

CUmodule CudaManager::loadFatbin(const std::string& filepath) {
    std::lock_guard lock(m_kernelMutex);
    if (!context) return nullptr;

    auto it = m_modules.find(filepath);
    if (it != m_modules.end()) {
        return it->second;
    }

    std::string fullPath = core::getAssetFullPath(filepath);

    std::ifstream file(fullPath);
    if (!file.is_open()) {
        LOG_ERROR("Failed to open PTX file: {}", fullPath);
        return nullptr;
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string ptxData = buffer.str();

#if defined(_DEBUG) || !defined(NDEBUG)

    ptxData += "\n// CACHE BUSTER: " + std::to_string(std::rand()) + "\n";
#endif

    CUmodule module = nullptr;
    CUresult res;

    std::vector<CUjit_option> options;
    std::vector<void*> values;

    char errorLogBuffer[8192] = {0};

    options.push_back(CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES);
    values.push_back((void*)sizeof(errorLogBuffer));

    options.push_back(CU_JIT_ERROR_LOG_BUFFER);
    values.push_back((void*)errorLogBuffer);

#if defined(_DEBUG) || !defined(NDEBUG)

    char infoLogBuffer[8192] = {0};

    options.push_back(CU_JIT_GENERATE_DEBUG_INFO);
    values.push_back((void*)1);

    options.push_back(CU_JIT_GENERATE_LINE_INFO);
    values.push_back((void*)1);

    options.push_back(CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES);
    values.push_back((void*)sizeof(infoLogBuffer));

    options.push_back(CU_JIT_INFO_LOG_BUFFER);
    values.push_back((void*)infoLogBuffer);
#endif

    res = cuModuleLoadDataEx(&module, ptxData.c_str(), static_cast<unsigned int>(options.size()), options.data(), values.data());

    if (res != CUDA_SUCCESS) {
        const char* errName;
        cuGetErrorName(res, &errName);
        LOG_ERROR("Failed to JIT compile module: {} (Error: {})", filepath, (errName ? errName : "Unknown"));
        LOG_ERROR("JIT Error Log: \n{}", errorLogBuffer);
        return nullptr;
    }

#if defined(_DEBUG) || !defined(NDEBUG)
    LOG_INFO("JIT Info Log for {}: \n{}", filepath, infoLogBuffer);
#endif

    m_modules[filepath] = module;
    LOG_INFO("Loaded and JIT-compiled CUDA module: {}", filepath);

    return module;
}

CUfunction CudaManager::getKernel(CUmodule module, const std::string& kernelName) {
    if (!module) return nullptr;

    CUfunction kernel = nullptr;
    CUresult res = cuModuleGetFunction(&kernel, module, kernelName.c_str());
    if (res != CUDA_SUCCESS) {
        const char* errName;
        cuGetErrorName(res, &errName);
        LOG_ERROR("Failed to find kernel: {} (Error: {})", kernelName, (errName ? errName : "Unknown"));
        return nullptr;
    }
    return kernel;
}

void CudaManager::warmupCache(compute::KernelID id) {
    resolveKernel(id);
}

void CudaManager::warmupCache(std::initializer_list<compute::KernelID> ids) {
    for (auto id : ids) {
        resolveKernel(id);
    }
}

CUdeviceptr CudaManager::importDx12Buffer(HANDLE sharedHandle, size_t size, CUexternalMemory* outExtMem) {
    if (!context || !sharedHandle) return 0;

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC extMemHandleDesc = {};
    extMemHandleDesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
    extMemHandleDesc.handle.win32.handle = sharedHandle;
    extMemHandleDesc.size = size;
    extMemHandleDesc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;

    if (cuImportExternalMemory(outExtMem, &extMemHandleDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to import DX12 shared handle for buffer.");
        return 0;
    }

    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bufferDesc = {};
    bufferDesc.offset = 0;
    bufferDesc.size = size;

    CUdeviceptr d_ptr = 0;
    if (cuExternalMemoryGetMappedBuffer(&d_ptr, *outExtMem, &bufferDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to map DX12 buffer to CUDA memory.");
        cuDestroyExternalMemory(*outExtMem);
        *outExtMem = nullptr;
        return 0;
    }

    return d_ptr;
}

CUtexObject CudaManager::importDx12Texture(HANDLE sharedHandle, size_t allocSize, uint32_t width, uint32_t height, uint16_t mipLevels, DXGI_FORMAT format, CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray) {
    if (!context || !sharedHandle) return 0;

    CUarray_format cuFormat;
    unsigned int numChannels;
    if (!core::getCudaFormatFromDxgi(format, cuFormat, numChannels)) {
        LOG_ERROR("Unsupported DXGI_FORMAT ({}) for CUDA texture import.", (uint32_t)format);
        return 0;
    }

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC extMemHandleDesc = {};
    extMemHandleDesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
    extMemHandleDesc.handle.win32.handle = sharedHandle;
    extMemHandleDesc.size = allocSize;
    extMemHandleDesc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;

    if (cuImportExternalMemory(outExtMem, &extMemHandleDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to import DX12 shared handle for texture.");
        return 0;
    }

    CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC mipDesc = {};
    mipDesc.offset = 0;
    mipDesc.arrayDesc.Width = width;
    mipDesc.arrayDesc.Height = height;
    mipDesc.arrayDesc.Depth = 0;
    mipDesc.arrayDesc.Format = cuFormat;
    mipDesc.arrayDesc.NumChannels = numChannels;
    mipDesc.arrayDesc.Flags = CUDA_ARRAY3D_SURFACE_LDST;
    mipDesc.numLevels = mipLevels;

    if (cuExternalMemoryGetMappedMipmappedArray(outMipArray, *outExtMem, &mipDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to map DX12 texture to CUmipmappedArray.");
        cuDestroyExternalMemory(*outExtMem);
        *outExtMem = nullptr;
        return 0;
    }

    CUDA_RESOURCE_DESC resDesc = {};
    resDesc.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    resDesc.res.mipmap.hMipmappedArray = *outMipArray;

    CUDA_TEXTURE_DESC texDesc = {};
    texDesc.filterMode = CU_TR_FILTER_MODE_LINEAR;
    texDesc.mipmapFilterMode = CU_TR_FILTER_MODE_LINEAR;
    texDesc.maxMipmapLevelClamp = float(mipLevels - 1);
    texDesc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
    texDesc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;

    if (format == DXGI_FORMAT_R8G8B8A8_UNORM || format == DXGI_FORMAT_R8_UNORM) {
        texDesc.flags |= CU_TRSF_READ_AS_INTEGER;
    }
    texDesc.flags |= CU_TRSF_NORMALIZED_COORDINATES;

    CUtexObject texObject = 0;
    if (cuTexObjectCreate(&texObject, &resDesc, &texDesc, nullptr) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to create CUtexObject.");
    }

    return texObject;
}

CUsurfObject CudaManager::importDx12Surface(HANDLE sharedHandle, size_t allocSize, uint32_t width, uint32_t height, DXGI_FORMAT format, CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray) {
    if (!context || !sharedHandle) return 0;

    CUarray_format cuFormat;
    unsigned int numChannels;
    if (!core::getCudaFormatFromDxgi(format, cuFormat, numChannels)) {
        LOG_ERROR("Unsupported DXGI_FORMAT ({}) for CUDA surface import.", (uint32_t)format);
        return 0;
    }

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC extMemHandleDesc = {};
    extMemHandleDesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
    extMemHandleDesc.handle.win32.handle = sharedHandle;
    extMemHandleDesc.size = allocSize;
    extMemHandleDesc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;

    if (cuImportExternalMemory(outExtMem, &extMemHandleDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to import DX12 shared handle for surface.");
        return 0;
    }

    CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC mipDesc = {};
    mipDesc.offset = 0;
    mipDesc.arrayDesc.Width = width;
    mipDesc.arrayDesc.Height = height;
    mipDesc.arrayDesc.Depth = 0;
    mipDesc.arrayDesc.Format = cuFormat;
    mipDesc.arrayDesc.NumChannels = numChannels;
    mipDesc.arrayDesc.Flags = CUDA_ARRAY3D_SURFACE_LDST;
    mipDesc.numLevels = 1;

    if (cuExternalMemoryGetMappedMipmappedArray(outMipArray, *outExtMem, &mipDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to map DX12 resource to CUmipmappedArray for surface.");
        cuDestroyExternalMemory(*outExtMem);
        *outExtMem = nullptr;
        return 0;
    }

    CUarray level0Array;
    if (cuMipmappedArrayGetLevel(&level0Array, *outMipArray, 0) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to extract level 0 CUarray from mipmapped array.");
        return 0;
    }

    CUDA_RESOURCE_DESC resDesc = {};
    resDesc.resType = CU_RESOURCE_TYPE_ARRAY;
    resDesc.res.array.hArray = level0Array;

    CUsurfObject surfObject = 0;
    if (cuSurfObjectCreate(&surfObject, &resDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to create CUsurfObject.");
    }

    return surfObject;
}

bool CudaManager::importDx12TextureAndSurface(
    HANDLE sharedHandle, size_t allocSize,
    uint32_t width, uint32_t height, uint16_t mipLevels, DXGI_FORMAT format,
    CUexternalMemory* outExtMem, CUmipmappedArray* outMipArray,
    CUtexObject* outTexObject, CUsurfObject* outSurfObject)
{
    if (!context || !sharedHandle) return false;

    CUarray_format cuFormat;
    unsigned int numChannels;
    if (!core::getCudaFormatFromDxgi(format, cuFormat, numChannels)) {
        LOG_ERROR("Unsupported DXGI_FORMAT ({}) for CUDA import.", (uint32_t)format);
        return false;
    }

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC extMemHandleDesc = {};
    extMemHandleDesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
    extMemHandleDesc.handle.win32.handle = sharedHandle;
    extMemHandleDesc.size = allocSize;
    extMemHandleDesc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;

    if (cuImportExternalMemory(outExtMem, &extMemHandleDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to import DX12 shared handle.");
        return false;
    }

    CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC mipDesc = {};
    mipDesc.offset = 0;
    mipDesc.arrayDesc.Width = width;
    mipDesc.arrayDesc.Height = height;
    mipDesc.arrayDesc.Depth = 0;
    mipDesc.arrayDesc.Format = cuFormat;
    mipDesc.arrayDesc.NumChannels = numChannels;
    mipDesc.arrayDesc.Flags = CUDA_ARRAY3D_SURFACE_LDST;
    mipDesc.numLevels = mipLevels;

    if (cuExternalMemoryGetMappedMipmappedArray(outMipArray, *outExtMem, &mipDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to map DX12 texture to CUmipmappedArray.");
        cuDestroyExternalMemory(*outExtMem);
        *outExtMem = nullptr;
        return false;
    }

    CUDA_RESOURCE_DESC texResDesc = {};
    texResDesc.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    texResDesc.res.mipmap.hMipmappedArray = *outMipArray;

    CUDA_TEXTURE_DESC texDesc = {};
    texDesc.filterMode = CU_TR_FILTER_MODE_LINEAR;
    texDesc.mipmapFilterMode = CU_TR_FILTER_MODE_LINEAR;
    texDesc.maxMipmapLevelClamp = float(mipLevels - 1);
    texDesc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
    texDesc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;

    if (format == DXGI_FORMAT_R8G8B8A8_UNORM || format == DXGI_FORMAT_R8_UNORM) {
        texDesc.flags |= CU_TRSF_READ_AS_INTEGER;
    }
    texDesc.flags |= CU_TRSF_NORMALIZED_COORDINATES;

    if (cuTexObjectCreate(outTexObject, &texResDesc, &texDesc, nullptr) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to create CUtexObject.");
        return false;
    }

    CUarray level0Array;
    if (cuMipmappedArrayGetLevel(&level0Array, *outMipArray, 0) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to extract level 0 CUarray for surface.");
        return false;
    }

    CUDA_RESOURCE_DESC surfResDesc = {};
    surfResDesc.resType = CU_RESOURCE_TYPE_ARRAY;
    surfResDesc.res.array.hArray = level0Array;

    if (cuSurfObjectCreate(outSurfObject, &surfResDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to create CUsurfObject.");
        return false;
    }

    return true;
}

CUexternalSemaphore CudaManager::importDx12Fence(HANDLE sharedHandle) {
    if (!context || !sharedHandle) return nullptr;

    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC extSemDesc = {};
    extSemDesc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE;
    extSemDesc.handle.win32.handle = sharedHandle;
    extSemDesc.flags = 0;

    CUexternalSemaphore extSem = nullptr;
    if (cuImportExternalSemaphore(&extSem, &extSemDesc) != CUDA_SUCCESS) {
        LOG_ERROR("Failed to import DX12 Fence.");
        return nullptr;
    }

    return extSem;
}
