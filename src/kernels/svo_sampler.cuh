// svo_sampler.cuh
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// The sentinels and svoPageIsResident() live here so render.cu and mc.cu share
// exactly one definition of them. They must also match the C++ side in
// svoManager.h, which static_asserts against these values.
#include "svo_page_state.cuh"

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

    // One test covering every sentinel, so a state added later cannot fall
    // through and be multiplied by the page stride. See svo_page_state.cuh.
    if (svoPageIsSentinel(pageState)) return svoSentinelDensity(pageState);

    uint32_t lx = (uint32_t)gx % lodDim;
    uint32_t ly = (uint32_t)gy % lodDim; 
    uint32_t lz = (uint32_t)gz % lodDim;
    
    // Strict pool offset computation via 64-bit types
    size_t voxelOffset = (size_t)pageState * (lodDim * lodDim * lodDim) + 
                         (size_t)ly * (lodDim * lodDim) + 
                         (size_t)lz * lodDim + lx;
                         
    return lodPool[voxelOffset];
}