#include "density_csg.cuh"

#include <cstdint>

extern "C" __global__ void composite_layer_kernel(
    uint8_t*       dstPool,
    uint32_t       dstPageIndex,
    const uint8_t* srcPage,
    uint32_t       dim,
    uint32_t       blendMode,
    float          blendRadius,
    float          band)
{
    const uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lz = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= dim || lz >= dim) return;

    const size_t pageVoxels = (size_t)dim * dim * dim;
    uint8_t* dst = dstPool + (size_t)dstPageIndex * pageVoxels;

    for (uint32_t ly = 0; ly < dim; ++ly) {
        const size_t idx = (size_t)ly * dim * dim + (size_t)lz * dim + lx;

        const uint8_t layerDensity = srcPage[idx];

        const float dWorld = densityDequantise(layerDensity, band);

        dst[idx] = densityCsgCombine(dst[idx], dWorld, blendMode, blendRadius, band);
    }
}
