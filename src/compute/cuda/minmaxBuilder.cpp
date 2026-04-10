#include "minmaxBuilder.h"
#include <cuda.h>
#include <cmath>
#include <DirectXMath.h>

#include <algorithm>
#include <iostream>
#include <vector>
#include <fstream>

#include "compute/debug/dumpIntermediateBuffers.h"

namespace cuda {
	MinMaxMipmapResult buildMinMaxMipmap(
	    CUtexObject sourceHeightmap,
	    uint32_t    heightmapWidth,
	    uint32_t    heightmapHeight,
	    CUmodule    module,
	    CUstream    stream
	) {
	    MinMaxMipmapResult result;

	    // Calculate number of mip levels
	    uint32_t maxDim = (heightmapWidth > heightmapHeight) ? heightmapWidth : heightmapHeight;
	    uint32_t numLevels = (uint32_t)ceil(log2f((float)maxDim)) + 1;
	    result.numLevels = numLevels;

	    // Get kernel functions from module (SOLID: separate concerns)
	    CUfunction fillLevel0Kernel = nullptr;
	    CUfunction buildMipKernel = nullptr;

	    cuModuleGetFunction(&fillLevel0Kernel, module, "fillMinMaxLevel0Kernel");
	    cuModuleGetFunction(&buildMipKernel, module, "buildMipLevelKernel");

	    if (!fillLevel0Kernel || !buildMipKernel) {
	        // Kernels not found - return empty result
	        return result;
	    }

	    // Step 1: Allocate single mipmapped array with proper alignment
	    std::vector<CUarray>      deviceArrays;
	    std::vector<CUsurfObject> surfaces;

	    // Create mipmapped array using CUDA_ARRAY3D_DESCRIPTOR for proper alignment
	    CUDA_ARRAY3D_DESCRIPTOR desc = {};
	    desc.Width = heightmapWidth;
	    desc.Height = heightmapHeight;
	    desc.Depth = 0;  // 2D array
	    desc.Format = CU_AD_FORMAT_FLOAT;
	    desc.NumChannels = 2;
	    desc.Flags = CUDA_ARRAY3D_SURFACE_LDST;

	    CUmipmappedArray mipmappedArray = nullptr;
	    CUresult res = cuMipmappedArrayCreate(&mipmappedArray, &desc, numLevels);
	    if (res != CUDA_SUCCESS) {
	        const char* errName = nullptr;
	        cuGetErrorName(res, &errName);
	        std::cerr << "[MinMaxBuilder] cuMipmappedArrayCreate failed: "
	                  << (errName ? errName : "unknown") << "\n";
	        return result;
	    }

	    result.mipmappedArray = mipmappedArray;

	    // Extract individual level arrays and create surfaces
	    for (uint32_t level = 0; level < numLevels; level++) {
	        uint32_t w = (heightmapWidth >> level);
	        uint32_t h = (heightmapHeight >> level);
	        w = (w > 0) ? w : 1;
	        h = (h > 0) ? h : 1;

	        // Get array for this mipmap level (CUDA handles alignment automatically)
	        CUarray levelArray = nullptr;
	        res = cuMipmappedArrayGetLevel(&levelArray, mipmappedArray, level);
	        if (res != CUDA_SUCCESS) {
	            const char* errName = nullptr;
	            cuGetErrorName(res, &errName);
	            std::cerr << "[MinMaxBuilder] cuMipmappedArrayGetLevel failed at level " << level
	                      << ": " << (errName ? errName : "unknown") << "\n";
	            return result;
	        }

	        // Create surface object from level array
	        CUsurfObject surf;
	        CUDA_RESOURCE_DESC resDesc = {};
	        resDesc.resType = CU_RESOURCE_TYPE_ARRAY;
	        resDesc.res.array.hArray = levelArray;
	        res = cuSurfObjectCreate(&surf, &resDesc);
	        if (res != CUDA_SUCCESS) {
	            const char* errName = nullptr;
	            cuGetErrorName(res, &errName);
	            std::cerr << "[MinMaxBuilder] cuSurfObjectCreate failed at level " << level
	                      << ": " << (errName ? errName : "unknown") << "\n";
	            return result;
	        }

	        deviceArrays.push_back(levelArray);
	        surfaces.push_back(surf);
	        result.widths.push_back(w);
	        result.heights.push_back(h);
	    }

	    // Step 2: Fill level 0 from heightmap texture
	    {
	        uint32_t w = result.widths[0];
	        uint32_t h = result.heights[0];
	        DirectX::XMINT2 blockDim(16, 16);
	        DirectX::XMINT2 gridDim((w + 15) / 16, (h + 15) / 16);

	        // Prepare kernel arguments
	        void* args[] = {
	            &sourceHeightmap,
	            &w,
	            &h,
	            &surfaces[0]
	        };

	        // Launch kernel using CUDA Driver API
	        cuLaunchKernel(fillLevel0Kernel,
	            gridDim.x, gridDim.y, 1,
	            blockDim.x, blockDim.y, 1,
	            0,
	            stream,                      
	            args,
	            nullptr);

	        cuStreamSynchronize(stream);
	    }

	    // Step 3: Build remaining mip levels with conservative expansion
	    for (uint32_t level = 0; level < numLevels - 1; level++) {
	        uint32_t srcW = result.widths[level];
	        uint32_t srcH = result.heights[level];
	        uint32_t dstW = result.widths[level + 1];
	        uint32_t dstH = result.heights[level + 1];

	        DirectX::XMINT2 blockDim(16, 16);
	        DirectX::XMINT2 gridDim((dstW + 15) / 16, (dstH + 15) / 16);

	        // Prepare kernel arguments
	        void* args[] = {
	            &surfaces[level],
	            &srcW,
	            &srcH,
	            &surfaces[level + 1],
	            &dstW,
	            &dstH
	        };

	        // Launch kernel using CUDA Driver API
	        cuLaunchKernel(buildMipKernel,
	            gridDim.x, gridDim.y, 1,
	            blockDim.x, blockDim.y, 1,
	            0,
	            stream,
	            args,
	            nullptr);

	        cuStreamSynchronize(stream);
	    }


	    result.arrays = std::move(deviceArrays);
		result.surfaces = std::move(surfaces);

		/*if (result.arrays.size() > 5) {
	        cuda::dumpMinMaxToBMP(result.arrays[5], result.widths[5], result.heights[5], "mip5_compressed.bmp");
	    }*/

	    return result;
	}

}  // namespace cuda
