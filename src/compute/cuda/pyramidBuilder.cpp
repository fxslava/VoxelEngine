#include "pyramidBuilder.h"
#include <cmath>
#include <iostream>
#include <DirectXMath.h>

namespace cuda {

    PyramidResult buildPyramid(
        CUtexObject sourceMap,
        uint32_t    mapWidth,
        uint32_t    mapHeight,
        CUmodule    module,
        CUstream    stream,
        PyramidType type,
        float       scale
    ) {
        PyramidResult result;

        // 1. Настройка параметров в зависимости от типа пирамиды
        int numChannels = 1;
        const char* fillKernelName = nullptr;
        const char* buildKernelName = nullptr;

        if (type == PyramidType::MinMaxHeight) {
            numChannels = 2;
            fillKernelName = "fillLevel0_MinMax";
            buildKernelName = "buildMip_MinMax";
        } else if (type == PyramidType::Complexity) {
            numChannels = 1;
            fillKernelName = "fillLevel0_Complexity";
            buildKernelName = "buildMip_Complexity";
        } else if (type == PyramidType::Curvature) {
            numChannels = 2;
            fillKernelName = "fillLevel0_Curvature";
            buildKernelName = "buildMip_Curvature";
        } else if (type == PyramidType::CombinedHeightCurvature) {
            numChannels = 4; // <--- 4 канала для float4
            fillKernelName = "fillLevel0_Combined";
            buildKernelName = "buildMip_Combined";
        }

        uint32_t maxDim = (mapWidth > mapHeight) ? mapWidth : mapHeight;
        uint32_t numLevels = (uint32_t)ceil(log2f((float)maxDim)) + 1;
        result.numLevels = numLevels;

        CUfunction fillLevel0Kernel = nullptr;
        CUfunction buildMipKernel = nullptr;

        cuModuleGetFunction(&fillLevel0Kernel, module, fillKernelName);
        cuModuleGetFunction(&buildMipKernel, module, buildKernelName);

        if (!fillLevel0Kernel || !buildMipKernel) {
            std::cerr << "[PyramidBuilder] Kernels not found for selected PyramidType!\n";
            return result;
        }

        // 2. Аллокация памяти (обобщенная)
        CUDA_ARRAY3D_DESCRIPTOR desc = {};
        desc.Width = mapWidth;
        desc.Height = mapHeight;
        desc.Format = CU_AD_FORMAT_FLOAT;
        desc.NumChannels = numChannels; // Динамическое количество каналов
        desc.Flags = CUDA_ARRAY3D_SURFACE_LDST;

        CUmipmappedArray mipmappedArray = nullptr;
        cuMipmappedArrayCreate(&mipmappedArray, &desc, numLevels);
        result.mipmappedArray = mipmappedArray;

        for (uint32_t level = 0; level < numLevels; level++) {
            uint32_t w = std::max(1u, mapWidth >> level);
            uint32_t h = std::max(1u, mapHeight >> level);

            CUarray levelArray = nullptr;
            cuMipmappedArrayGetLevel(&levelArray, mipmappedArray, level);

            CUsurfObject surf;
            CUDA_RESOURCE_DESC resDesc = {};
            resDesc.resType = CU_RESOURCE_TYPE_ARRAY;
            resDesc.res.array.hArray = levelArray;
            cuSurfObjectCreate(&surf, &resDesc);

            result.arrays.push_back(levelArray);
            result.surfaces.push_back(surf);
            result.widths.push_back(w);
            result.heights.push_back(h);
        }

        // 3. Запуск заполнения Level 0
        {
            uint32_t w = result.widths[0];
            uint32_t h = result.heights[0];
            DirectX::XMINT2 blockDim(16, 16);
            DirectX::XMINT2 gridDim((w + 15) / 16, (h + 15) / 16);

            // Передаем &scale в конец массива аргументов
            void* args[] = { &sourceMap, &w, &h, &result.surfaces[0], &scale };
            cuLaunchKernel(fillLevel0Kernel, gridDim.x, gridDim.y, 1, blockDim.x, blockDim.y, 1, 0, stream, args, nullptr);
        }

        // 4. Запуск генерации Mip Levels
        for (uint32_t level = 0; level < numLevels - 1; level++) {
            uint32_t srcW = result.widths[level];
            uint32_t srcH = result.heights[level];
            uint32_t dstW = result.widths[level + 1];
            uint32_t dstH = result.heights[level + 1];

            DirectX::XMINT2 blockDim(16, 16);
            DirectX::XMINT2 gridDim((dstW + 15) / 16, (dstH + 15) / 16);

            void* args[] = { &result.surfaces[level], &srcW, &srcH, &result.surfaces[level + 1], &dstW, &dstH };
            cuLaunchKernel(buildMipKernel, gridDim.x, gridDim.y, 1, blockDim.x, blockDim.y, 1, 0, stream, args, nullptr);
        }

        cuStreamSynchronize(stream);
        return result;
    }

}  // namespace cuda