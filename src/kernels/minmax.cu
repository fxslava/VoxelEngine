#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// ---------------------------------------------------------------------------
// minmax.cu: Conservative min/max mipmap pyramid kernels
// Pure GPU code for building height range pyramids
// ---------------------------------------------------------------------------

/**
 * fillMinMaxLevel0Kernel: Initialize base level of min/max mipmap.
 * Reads heightmap texture, writes (h, h) to output surface.
 * Each thread handles one texel: minHeight = maxHeight = sampled height.
 */
extern "C" __global__ void fillMinMaxLevel0Kernel(
    cudaTextureObject_t heightmapTex,  // Input: heightmap texture
    uint32_t            width,          // Width of heightmap
    uint32_t            height,         // Height of heightmap
    CUsurfObject        outSurface      // Output: surface for level 0
)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    // Sample heightmap at (x, y) with normalized coordinates [0, 1]
    float u = (x + 0.5f) / (float)width;
    float v = (y + 0.5f) / (float)height;
    float h = tex2D<float>(heightmapTex, u, v);

    // Write (minHeight, maxHeight) as float2
    // For level 0: min = max = sampled height
    surf2Dwrite(make_float2(h, h), outSurface, x * sizeof(float2), y);
}

/**
 * buildMipLevelKernel: Build mipmap level from previous level.
 * Reads 2×2 from source, writes conservative 1 to destination.
 * Conservative expansion:
 *   - parent minY = min(4 children minY)
 *   - parent maxY = max(4 children maxY)
 * This guarantees all geometry in a 2×2 region is captured in parent.
 */
extern "C" __global__ void buildMipLevelKernel(
    CUsurfObject srcSurface,   // Input: source mip level
    uint32_t     srcWidth,     // Width of source level
    uint32_t     srcHeight,    // Height of source level
    CUsurfObject dstSurface,   // Output: destination mip level
    uint32_t     dstWidth,     // Width of destination level (srcWidth >> 1)
    uint32_t     dstHeight     // Height of destination level (srcHeight >> 1)
)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstWidth || y >= dstHeight) return;

    // Read 2×2 texels from source level (with clamping at edges)
    uint32_t src_x0 = x * 2;
    uint32_t src_y0 = y * 2;
    uint32_t src_x1 = (src_x0 + 1 < srcWidth) ? src_x0 + 1 : src_x0;
    uint32_t src_y1 = (src_y0 + 1 < srcHeight) ? src_y0 + 1 : src_y0;

    float2 p00 = surf2Dread<float2>(srcSurface, src_x0 * sizeof(float2), src_y0);
    float2 p10 = surf2Dread<float2>(srcSurface, src_x1 * sizeof(float2), src_y0);
    float2 p01 = surf2Dread<float2>(srcSurface, src_x0 * sizeof(float2), src_y1);
    float2 p11 = surf2Dread<float2>(srcSurface, src_x1 * sizeof(float2), src_y1);

    // Conservative min/max expansion
    float minY = fminf(fminf(p00.x, p10.x), fminf(p01.x, p11.x));
    float maxY = fmaxf(fmaxf(p00.y, p10.y), fmaxf(p01.y, p11.y));

    // Write result to destination
    surf2Dwrite(make_float2(minY, maxY), dstSurface, x * sizeof(float2), y);
}
