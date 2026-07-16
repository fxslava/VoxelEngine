#include <cuda_runtime.h>
#include <math_constants.h>

extern "C" __global__ void thermal_erosion_kernel(
    cudaSurfaceObject_t heightmapSurf,
    unsigned int mapWidth, 
    unsigned int mapHeight,
    float dt, 
    float talusThreshold, // Slope angle threshold for sliding (e.g. 0.005f)
    float thermalRate)    // Sliding speed (e.g. 2.0f)
{
    // We use a 2D thread grid here!
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= mapWidth || y >= mapHeight) return;

    float h;
    surf2Dread(&h, heightmapSurf, x * sizeof(float), y);

    // Read the neighbors (guarded against boundary overruns)
    float hL, hR, hD, hU;
    surf2Dread(&hL, heightmapSurf, max((int)x - 1, 0) * sizeof(float), y);
    surf2Dread(&hR, heightmapSurf, min((int)x + 1, (int)mapWidth - 1) * sizeof(float), y);
    surf2Dread(&hD, heightmapSurf, x * sizeof(float), max((int)y - 1, 0));
    surf2Dread(&hU, heightmapSurf, x * sizeof(float), min((int)y + 1, (int)mapHeight - 1));

    float flow = 0.0f;
    float maxFlowRate = 0.1f; // Stability limiter (prevents height inversion)

    // Lambda for exchanging material between neighbors
    // If the neighbor is much higher — material slides toward us (+)
    // If the neighbor is much lower — material slides away from us (-)
    auto processNeighbor = [&](float n_h) {
        float diff = n_h - h;
        if (diff > talusThreshold) {
            flow += min((diff - talusThreshold) * thermalRate * dt, maxFlowRate);
        } else if (diff < -talusThreshold) {
            flow += max((diff + talusThreshold) * thermalRate * dt, -maxFlowRate);
        }
    };

    processNeighbor(hL);
    processNeighbor(hR);
    processNeighbor(hD);
    processNeighbor(hU);

    // Apply the changes
    h += flow;

    // Write back into the surface
    surf2Dwrite(h, heightmapSurf, x * sizeof(float), y);
}