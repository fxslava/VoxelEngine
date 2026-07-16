#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <iostream>
#include <string>
#include "cpu_voxel_codec_common.h"

namespace compute::cpu {

class CpuVoxelDecoder {
    static constexpr int VOXELS_PER_CHUNK = 32768;

    static inline int countr_zero(uint32_t val) {
#if defined(__GNUC__) || defined(__clang__)
        return __builtin_ctz(val);
#elif defined(_MSC_VER)
        unsigned long index;
        _BitScanForward(&index, val);
        return index;
#else
        int z = 0;
        while ((val & (1u << z)) == 0) z++;
        return z;
#endif
    }

public:
    static void decompressBatch(
        const std::vector<uint8_t>& bitstream,
        uint32_t expectedChunkCount,
        std::vector<uint8_t>& outDensities) 
    {
        if (bitstream.size() < sizeof(VoxelBitstreamHeader)) {
            throw std::runtime_error("Bitstream too small!");
        }

        const VoxelBitstreamHeader* header = reinterpret_cast<const VoxelBitstreamHeader*>(bitstream.data());
        
        // --- DEBUG LOG ---
        std::cout << "[DECODER] Bitstream Size: " << bitstream.size() << " bytes\n";
        std::cout << "[DECODER] Header Reports: " << header->totalSizeBytes << " bytes, " 
                  << header->chunkCount << " chunks\n";

        if (header->chunkCount != expectedChunkCount) {
            throw std::runtime_error("Chunk count mismatch!");
        }

        outDensities.assign(expectedChunkCount * VOXELS_PER_CHUNK, 0);

        const VoxelChunkTOCEntry* toc = reinterpret_cast<const VoxelChunkTOCEntry*>(bitstream.data() + sizeof(VoxelBitstreamHeader));

        const int TILE_X[4] = {0, 16, 0, 16};
        const int TILE_Y[4] = {0, 0, 16, 16};

        for (uint32_t c = 0; c < expectedChunkCount; ++c) {
            uint32_t wave_in[32][32] = {0};
            uint32_t wave_out[32][32] = {0};

            // Get the base pointer to the chunk's data, in bytes
            const uint8_t* chunk_data_bytes = bitstream.data() + toc[c].dataOffset;
            
            // 1. Seeds come first (2 bytes each)
            const uint16_t* seeds = reinterpret_cast<const uint16_t*>(chunk_data_bytes);
            
            // 2. Masks follow immediately after the seeds
            const uint8_t* masks = chunk_data_bytes + (toc[c].seedCount * sizeof(uint16_t));
            
            // 3. Densities follow immediately after the masks
            const uint8_t* payload_densities = masks + toc[c].totalElements;
            
            std::cout << "[DECODER] Chunk " << c << " -> Seeds: " << toc[c].seedCount 
                      << ", Payloads: " << toc[c].totalElements << "\n";

            if (toc[c].totalElements == 0) {
                std::cout << "[WARNING] Chunk " << c << " is empty (0 payloads). Skipping wave propagation.\n";
                continue; 
            }

            uint32_t payload_idx = 0;

            // --- 1. SEED LOADING ---
            for (int i = 0; i < toc[c].seedCount; ++i) {
                uint16_t s = seeds[i];
                int sz = s % 32;
                int sx = (s / 32) % 32;
                int sy = s / 1024;
                wave_in[sy][sx] |= (1u << sz);
            }

            // --- 2. RECONSTRUCTION ---
            int active_wave = 1;
            int chunk_base_idx = c * VOXELS_PER_CHUNK;

            while (active_wave > 0) {
                for (int tid = 0; tid < 256; ++tid) {
                    int tx = tid % 16;
                    int ty = tid / 16;
                    
                    for (int t = 0; t < 4; ++t) {
                        int cx = tx + TILE_X[t];
                        int cy = ty + TILE_Y[t];
                        uint32_t w = wave_in[cy][cx];
                        
                        while (w > 0) {
                            int z = countr_zero(w);
                            w &= ~(1u << z);

                            if (payload_idx >= toc[c].totalElements) {
                                throw std::runtime_error("Payload out of bounds!");
                            }

                            // Read from the split arrays
                            uint8_t child_mask = masks[payload_idx];
                            uint8_t density = payload_densities[payload_idx];
                            payload_idx++;

                            outDensities[chunk_base_idx + z + cx * 32 + cy * 1024] = density;

                            if ((child_mask & (1 << 0)) && cx < 31) wave_out[cy][cx + 1] |= (1u << z);
                            if ((child_mask & (1 << 1)) && cx > 0)  wave_out[cy][cx - 1] |= (1u << z);
                            if ((child_mask & (1 << 2)) && cy < 31) wave_out[cy + 1][cx] |= (1u << z);
                            if ((child_mask & (1 << 3)) && cy > 0)  wave_out[cy - 1][cx] |= (1u << z);
                            if ((child_mask & (1 << 4)) && z < 31)  wave_out[cy][cx] |= (1u << (z + 1));
                            if ((child_mask & (1 << 5)) && z > 0)   wave_out[cy][cx] |= (1u << (z - 1));
                        }
                    }
                }

                active_wave = 0;
                for (int cy = 0; cy < 32; ++cy) {
                    for (int cx = 0; cx < 32; ++cx) {
                        wave_in[cy][cx] = wave_out[cy][cx];
                        wave_out[cy][cx] = 0;
                        if (wave_in[cy][cx] > 0) active_wave = 1;
                    }
                }
            }
        }
    }
};

} // namespace compute::cpu