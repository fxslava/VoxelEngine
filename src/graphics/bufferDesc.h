#pragma once
#include <cstdint>

namespace graphics {
    
    struct bufferDesc {
        uint32_t numElements = 0;
        uint32_t elementStride = 0;
        bool isUAV = true;

        bool operator==(const bufferDesc& other) const {
            return numElements == other.numElements &&
                   elementStride == other.elementStride &&
                   isUAV == other.isUAV;
        }

        static bufferDesc structured(uint32_t elements, uint32_t stride, bool uav = true) {
            bufferDesc desc;
            desc.numElements = elements;
            desc.elementStride = stride;
            desc.isUAV = uav;
            return desc;
        }
    };
}