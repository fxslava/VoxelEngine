#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace test_utils {

// ===========================================================================
// TOPOLOGY GENERATORS FOR TESTS AND BENCHMARKS (WITH ANTI-ALIASING)
// ===========================================================================

// 1. 2.5D landscape generation (6-connected manifold with rock volume estimation)
inline void generateHeightmapChunk(int offsetX, int offsetY, std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int seedZ = -1;

    // Lambda computing the exact float height
    auto getHeightFloat = [&](int px, int py) -> float {
        float gx = offsetX * 32.0f + px;
        float gy = offsetY * 32.0f + py;

        return std::sin(gx * 0.1f) * 4.0f + 
               std::cos(gy * 0.1f) * 4.0f + 
               std::sin((gx + gy) * 0.05f) * 3.0f + 
               16.0f;
    };

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            float h_curr = getHeightFloat(x, y);
            int z_curr = std::clamp(static_cast<int>(h_curr), 1, 30);
            
            // Find the minimum height among the 4 direct neighbors for seam continuity
            float h_min = h_curr;
            h_min = std::min(h_min, getHeightFloat(x - 1, y));
            h_min = std::min(h_min, getHeightFloat(x + 1, y));
            h_min = std::min(h_min, getHeightFloat(x, y - 1));
            h_min = std::min(h_min, getHeightFloat(x, y + 1));

            int z_min = std::clamp(static_cast<int>(h_min), 1, 30);

            // Build the column exactly from z_min to z_curr
            for (int z = z_min; z <= z_curr; ++z) {
                int idx = z + x * 32 + y * 1024;
                
                // Estimate how deep the voxel center is submerged in rock relative to h_curr.
                // Gives smooth gradation at the surface and 255 deep inside the seam.
                float submersion = h_curr - static_cast<float>(z) + 0.5f; 
                int d = std::clamp(static_cast<int>(submersion * 255.0f), 1, 255);
                
                densities[idx] = static_cast<uint8_t>(d);
            }

            // Pin the topology root
            if (x == 16 && y == 16) {
                seedZ = z_curr;
            }
        }
    }

    int seedIdx = seedZ + 16 * 32 + 16 * 1024;
    out_seeds.push_back(static_cast<uint16_t>(seedIdx));
}

// 2. Hollow 3D shell generation (sphere + floating island, material-aware)
inline void generateComplexTopologyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int centerX = 16, centerY = 16, centerZ = 16;
    float radius = 12.0f;

    for (int z = 0; z < 32; ++z) {
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                float dist = std::sqrt(std::pow(x - centerX, 2) + std::pow(y - centerY, 2) + std::pow(z - centerZ, 2));
                int idx = z + x * 32 + y * 1024;
                
                // Compute the submersion relative to the sphere surface
                float submersion = radius - dist;
                
                // Voxelize strictly the SHELL, 2 voxels thick.
                // Everything deeper than submersion > 1.5f stays empty air (0).
                if (submersion >= -0.5f && submersion <= 1.5f) {
                    // Estimate of the material volume in the voxel (boundary anti-aliasing)
                    float fraction = 0.5f + submersion;
                    int d = std::clamp(static_cast<int>(fraction * 255.0f), 1, 255);
                    densities[idx] = static_cast<uint8_t>(d);
                }
                
                // The "floating island" (kept as a small patch of dense rock)
                if (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 2 && z <= 4) {
                    densities[idx] = 128;
                }
            }
        }
    }
    
    // Seeds must lie strictly on existing rock!
    // Since the sphere's center is now hollow, take a guaranteed point on the shell (z = 16 + 12 = 28)
    int seed1 = 28 + 16 * 32 + 16 * 1024; 
    int seed2 = 3 + 3 * 32 + 3 * 1024;    // Inside the island
    
    // Seed activation safety net
    if (densities[seed1] == 0) densities[seed1] = 127;
    if (densities[seed2] == 0) densities[seed2] = 128;

    out_seeds.push_back(static_cast<uint16_t>(seed1));
    out_seeds.push_back(static_cast<uint16_t>(seed2));
}

// 3. Solid cube generation
inline void generateSolidChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 255); 
    out_seeds.push_back(16 + 16 * 32 + 16 * 1024); 
}

// 4. Emptiness (air) generation
inline void generateEmptyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0); 
}

} // namespace test_utils