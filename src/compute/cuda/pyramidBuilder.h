#pragma once

#include <cuda.h>
#include <vector>
#include <cstdint>

namespace cuda {

    struct PyramidResult {
        std::vector<CUsurfObject> surfaces;
        std::vector<CUarray>      arrays;
        CUmipmappedArray          mipmappedArray;
        uint32_t                  numLevels;
        std::vector<uint32_t>     widths;
        std::vector<uint32_t>     heights;

        void cleanup() {
            for (auto surf : surfaces) {
                if (surf) cuSurfObjectDestroy(surf);
            }
            if (mipmappedArray) {
                cuMipmappedArrayDestroy(mipmappedArray);
                mipmappedArray = nullptr;
            }
            surfaces.clear();
            arrays.clear();
            widths.clear();
            heights.clear();
            numLevels = 0;
        }
    };

    enum class PyramidType {
        MinMaxHeight,
        Complexity
    };

    PyramidResult buildPyramid(
        CUtexObject sourceMap,
        uint32_t    mapWidth,
        uint32_t    mapHeight,
        CUmodule    module,
        CUstream    stream,
        PyramidType type
    );

}