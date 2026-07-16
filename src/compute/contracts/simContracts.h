#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute {

    // What goes to DirectX 12 for rendering
    struct RenderParticle {
        float x, y, z;
        float life; // Can be used for color/transparency
    };

    struct RenderPayload {
        CUdeviceptr renderBuffer; // Buffer imported from DX12 (array of RenderParticle)
        CUdeviceptr renderCount;  // Counter for DX12 (ExecuteIndirect argument)
        uint32_t maxRenderParticles;
        uint32_t decimationFactor; // 1 = draw all, 2 = half, 10 = every tenth
        // Camera position for LOD will be added here later
    };

    // A slice in the global particle pool.
    // SoA with ping-pong buffers: front = frame%2, back = 1-frame%2.
    // Compaction scratch buffers live here as well — no CPU free list for particles:
    // free slots are always [compactedCount..count), known on the GPU.
    struct ParticleSlice {
        CUdeviceptr positions[2];    // float4[count]: (x, y, z, life), ping-pong
        CUdeviceptr velocities[2];   // float4[count]: (x, y, z, mass), ping-pong
        CUdeviceptr aliveMask;       // uint32_t[count], scratch: 1=alive, 0=dead
        CUdeviceptr prefixSums;      // uint32_t[count], scratch: exclusive scan aliveMask
        CUdeviceptr compactedCount;  // uint32_t* on device: prefix[N-1] + mask[N-1]
        CUdeviceptr cubTemp;         // CUB temp storage (requested at alloc)
        size_t      cubTempBytes;
        uint32_t    count;           // maxParticles in the slice
        uint32_t    frame;           // frame counter (front = frame%2)
    };

    // External world data (passed to collision, force, and erosion nodes)
    struct EnvironmentPayload {
        CUtexObject  heightmap     = 0; // read-only sampling
        CUsurfObject heightmapSurf = 0; // read/write for erosion
        float heightmapScaleX = 1.0f;
        float heightmapScaleZ = 1.0f;
        float heightmapMaxY   = 1.0f;
        // Room for SDF or SVO in the future
    };

    // Everything handed to the graph at initialize():
    // particle slice + environment + optional terrain array (owns the CUarray)
    struct SimDataBundle {
        ParticleSlice      particles{};
        EnvironmentPayload env{};
        CUarray            heightmapArray = nullptr; // optional, for erosion
    };

}
