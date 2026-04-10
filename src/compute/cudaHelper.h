#pragma once
#include <cuda.h>
#include "core/logger.h"

namespace compute {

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