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

// Density is XZY. The sampler uses the exact owned lattice at this LOD.
// The neighboring page owns its low face, including when a tile spans many
// vertical cells. Only the authored bottom clips the tile.
extern "C" __global__ void terrain_layer_kernel(
    uint8_t* dst, const uint8_t* src, uint32_t kind, uint32_t op,
    float bottom, int32_t cy, float originY, float step)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768u) return;
    uint8_t b;
    if (kind == 0) {
        const float h = reinterpret_cast<const float*>(src)[i & 1023u];
        const float y = originY + float(cy * 32 + int(i >> 10)) * step;
        if (__float_as_uint(h) == 0xff7fffffu || y < bottom) return;
        b = densityQuantise(y - h, 2.f * step);
    } else {
        if (!src[i + 32768u]) return;
        b = src[i];
    }
    const uint8_t a = dst[i];
    if (op == 0) dst[i] = a > b ? a : b;
    else if (op == 1) {
        const uint8_t cut = b >= 254 ? 0 : 254 - b;
        dst[i] = a < cut ? a : cut;
    } else if (op == 2) dst[i] = a < b ? a : b;
    else dst[i] = b;
}
