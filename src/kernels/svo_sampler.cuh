// svo_sampler.cuh
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// SVO state constants (must match the C++ side)
#define SVO_PAGE_EMPTY    0xFFFFFFFF
#define SVO_PAGE_SOLID    0xFFFFFFFE
#define SVO_PAGE_FALLBACK 0xFFFFFFFD

/**
 * @brief Universal function to fetch a voxel's density from global coordinates.
 */
__device__ __forceinline__ uint8_t getVoxelDensityLOD(
    int gx, int gy, int gz, 
    const uint32_t* pageTable, // __restrict__ removed
    const uint8_t* lodPool,    // __restrict__ removed
    uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t lodDim) 
{
    // Guard against leaving the global grid (negative coordinates)
    if (gx < 0 || gy < 0 || gz < 0) return 0;
    
    uint32_t cx = (uint32_t)gx / lodDim; 
    uint32_t cy = (uint32_t)gy / lodDim; 
    uint32_t cz = (uint32_t)gz / lodDim;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    // FORCED 64-bit math (size_t) to prevent overflow in Release!
    size_t macroIdx = (size_t)cy * gridX * gridZ + (size_t)cz * gridX + cx;
    uint32_t pageState = pageTable[macroIdx];
    
    if (pageState == SVO_PAGE_EMPTY) return 0;
    if (pageState == SVO_PAGE_SOLID) return 255;
    if (pageState == SVO_PAGE_FALLBACK) return 0;

    uint32_t lx = (uint32_t)gx % lodDim; 
    uint32_t ly = (uint32_t)gy % lodDim; 
    uint32_t lz = (uint32_t)gz % lodDim;
    
    // Strict pool offset computation via 64-bit types
    size_t voxelOffset = (size_t)pageState * (lodDim * lodDim * lodDim) + 
                         (size_t)ly * (lodDim * lodDim) + 
                         (size_t)lz * lodDim + lx;
                         
    return lodPool[voxelOffset];
}