#pragma once
#include <cstdint>

namespace renderer {
    
    struct bufferDesc {
        uint32_t numElements = 0;
        uint32_t elementStride = 0;
        bool isUAV = true;
        bool isShared = false;

        bool operator==(const bufferDesc& other) const {
            return numElements == other.numElements &&
                   elementStride == other.elementStride &&
                   isUAV == other.isUAV &&
                   isShared == other.isShared;
        }

        static bufferDesc structured(uint32_t numElements, uint32_t stride, bool uav = true, bool isShared = false) {
            bufferDesc desc;
            desc.numElements = numElements;
            desc.elementStride = stride;
            desc.isUAV = uav;
            desc.isShared = isShared; // [NEW]
            return desc;
        }
    };
}