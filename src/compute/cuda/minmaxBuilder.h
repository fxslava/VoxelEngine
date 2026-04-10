#pragma once

#include <cuda.h>
#include <vector>
#include <cstdint>

namespace cuda {

/**
 * Result of building a conservative min/max mipmap pyramid.
 *
 * Contains a hierarchy of texture objects (level 0 to numLevels-1) where:
 * - Each texel contains (minHeight, maxHeight) as float2
 * - Level k has dimensions (width >> k) × (height >> k)
 * - Each mip level conservatively expands: parent = min/max of 4 children
 *
 * Cleanup is automatic in destructor via SOLID principle.
 */
struct MinMaxMipmapResult {
    std::vector<CUsurfObject> surfaces;      // Texture objects (one per mip level)
    std::vector<CUarray>     arrays;         // Individual level arrays extracted from mipmappedArray
    CUmipmappedArray         mipmappedArray; // Master mipmapped array with proper alignment
    uint32_t                 numLevels;      // Total number of mip levels
    std::vector<uint32_t>    widths;         // Width of each mip level
    std::vector<uint32_t>    heights;        // Height of each mip level

    // Cleanup: destroys all texture objects and mipmapped array
    void cleanup() {
        for (auto surf : surfaces) {
	        if (surf) {
	            cuSurfObjectDestroy(surf);
	        }
	    }
        // Destroy mipmapped array (also frees all individual level arrays)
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

/**
 * Build a conservative min/max mipmap pyramid from a heightmap texture.
 *
 * Creates multiple mip levels where geometry in any region is guaranteed to be
 * captured in the conservative height bounds (minHeight, maxHeight).
 *
 * @param sourceHeightmap   Input CUDA texture object containing height values [0, 1]
 * @param heightmapWidth    Width of input heightmap in pixels
 * @param heightmapHeight   Height of input heightmap in pixels
 * @param module            CUDA module containing minmax kernels (loaded from minmax.cu)
 * @return MinMaxMipmapResult with texture objects ready for kernel sampling
 *
 * CUDA Driver API compliant - uses CUtexObject for modern texture handling.
 */
MinMaxMipmapResult buildMinMaxMipmap(
    CUtexObject sourceHeightmap,
    uint32_t    heightmapWidth,
    uint32_t    heightmapHeight,
    CUmodule    module,
    CUstream    stream
);

}  // namespace cuda
