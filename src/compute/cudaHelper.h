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
            
            // throw std::runtime_error("CUDA Critical Error");
        }
    }

} // namespace compute

#define CUDA_CHECK(call) compute::checkCudaError((call), __FILE__, __LINE__, #call)