#pragma once
#include <cuda.h>
#include "core/logger.h"

namespace compute {

    constexpr uint64_t hashString(const char* str, uint64_t hash = 14695981039346656037ull) {
        return *str ? hashString(str + 1, (hash ^ static_cast<uint64_t>(*str)) * 1099511628211ull) : hash;
    }

    struct KernelID {
        uint64_t hash;
        const char* fullPath;

        template <size_t N>
        constexpr KernelID(const char (&str)[N])
            : hash(hashString(str)), fullPath(str) {}
    };

    /**
     * @brief Dynamic shared memory request for a kernel launch.
     *
     * A distinct type rather than a bare uint32_t because CudaManager::launchKernel
     * is variadic: a plain integer parameter sitting next to the argument pack
     * cannot be told apart from a kernel's own first argument. The explicit
     * constructor means an integer never converts to this by accident, so the
     * zero-shared-memory overload stays selected for every existing call site.
     */
    struct DynamicSharedMem {
        uint32_t bytes;
        explicit constexpr DynamicSharedMem(uint32_t b) : bytes(b) {}
    };

    /**
     * @brief Largest dynamic allocation the driver grants without an explicit opt-in.
     *
     * Above this a kernel must raise CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
     * before it is launched, or the launch fails with CUDA_ERROR_INVALID_VALUE.
     */
    constexpr uint32_t kDefaultDynamicSmemLimit = 48u * 1024u;

    inline void checkCudaError(CUresult err, const char* file, int line, const char* call) {
        if (err != CUDA_SUCCESS) {
            const char* errName = nullptr;
            const char* errStr = nullptr;
            cuGetErrorName(err, &errName);
            cuGetErrorString(err, &errStr);
            
            LOG_ERROR("CUDA Driver API Error [{}] {} at {}:{} -> {}", 
                      (errName ? errName : "Unknown"), 
                      (errStr ? errStr : "No description"), 
                      file, line, call);

            //throw std::runtime_error("CUDA Critical Error");
        }
    }

} // namespace compute

#define CUDA_CHECK(call) compute::checkCudaError((call), __FILE__, __LINE__, #call)