#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <iostream>
#include <cstring> // For std::memcpy
#include "cpu_voxel_codec_common.h"

namespace compute::cpu {

// A struct equivalent to CUDA's uint4, with strict 16-byte alignment
struct alignas(16) Uint4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};

class CpuVoxelTranscoder {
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
    static void transcodeBatch(
        const std::vector<uint8_t>& inBitstream,
        uint32_t expectedChunkCount,
        std::vector<uint8_t>& outCompactedBitstream) 
    {
        if (inBitstream.size() < sizeof(VoxelBitstreamHeader)) {
            throw std::runtime_error("Input bitstream too small!");
        }

        const VoxelBitstreamHeader* header = reinterpret_cast<const VoxelBitstreamHeader*>(inBitstream.data());
        
        std::cout << "[TRANSCODER] Input Bitstream Size: " << inBitstream.size() << " bytes\n";
        std::cout << "[TRANSCODER] Compacting " << expectedChunkCount << " chunks to aligned 128-bit layout...\n";

        if (header->chunkCount != expectedChunkCount) {
            throw std::runtime_error("Chunk count mismatch in header!");
        }

        const VoxelChunkTOCEntry* toc = reinterpret_cast<const VoxelChunkTOCEntry*>(inBitstream.data() + sizeof(VoxelBitstreamHeader));

        const int TILE_X[4] = {0, 16, 0, 16};
        const int TILE_Y[4] = {0, 0, 16, 16};

        // Temporary structures holding each chunk's prepared intermediate data
        std::vector<std::vector<Uint4>> all_tile_masks(expectedChunkCount);
        std::vector<std::vector<uint16_t>> all_tile_offsets(expectedChunkCount);
        std::vector<std::vector<uint8_t>> all_packed_densities(expectedChunkCount);
        std::vector<size_t> chunk_aligned_sizes(expectedChunkCount, 0);

        size_t total_data_bytes = 0;

        // --- 1. DECODE AND GATHER EACH CHUNK'S DATA ---
        for (uint32_t c = 0; c < expectedChunkCount; ++c) {
            uint32_t wave_in[32][32] = {0};
            uint32_t wave_out[32][32] = {0};
            uint32_t final_mask[32][32] = {0};
            
            std::vector<uint8_t> staging_densities(VOXELS_PER_CHUNK, 0);

            const uint8_t* chunk_data_bytes = inBitstream.data() + toc[c].dataOffset;
            const uint16_t* seeds = reinterpret_cast<const uint16_t*>(chunk_data_bytes);
            const uint8_t* masks = chunk_data_bytes + (toc[c].seedCount * sizeof(uint16_t));
            const uint8_t* payload_densities = masks + toc[c].payloadCount;

            if (toc[c].payloadCount == 0) {
                // Empty chunk: 256 empty masks and offsets, 0 densities
                all_tile_masks[c].assign(256, Uint4{0, 0, 0, 0});
                all_tile_offsets[c].assign(256, 0);
                chunk_aligned_sizes[c] = 4608; // (4096 + 512 + 0) aligned to 16 bytes
                total_data_bytes += 4608;
                continue; 
            }

            uint32_t payload_idx = 0;

            // Seed injection
            for (int i = 0; i < toc[c].seedCount; ++i) {
                uint16_t s = seeds[i];
                int sz = s % 32;
                int sx = (s / 32) % 32;
                int sy = s / 1024;
                wave_in[sy][sx] |= (1u << sz);
                final_mask[sy][sx] |= (1u << sz);
            }

            // CA wave loop
            int active_wave = 1;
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

                            if (payload_idx >= toc[c].payloadCount) {
                                throw std::runtime_error("Payload out of bounds during transcode!");
                            }

                            uint8_t child_mask = masks[payload_idx];
                            uint8_t density = payload_densities[payload_idx];
                            payload_idx++;

                            staging_densities[z + cx * 32 + cy * 1024] = density;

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
                        uint32_t next_w = wave_out[cy][cx];
                        wave_in[cy][cx] = next_w;
                        wave_out[cy][cx] = 0;
                        
                        if (next_w > 0) {
                            final_mask[cy][cx] |= next_w;
                            active_wave = 1;
                        }
                    }
                }
            }

            // Assembly into the 128-bit tile structures
            std::vector<Uint4> chunk_masks(256);
            std::vector<uint16_t> chunk_offsets(256);
            std::vector<uint8_t> chunk_packed_densities;
            chunk_packed_densities.reserve(VOXELS_PER_CHUNK);

            uint32_t current_tile_base_offset = 0;

            for (int ty = 0; ty < 16; ++ty) {
                for (int tx = 0; tx < 16; ++tx) {
                    int tile_idx = ty * 16 + tx;

                    int cx0 = tx * 2 + 0; int cx1 = tx * 2 + 1;
                    int cy0 = ty * 2 + 0; int cy1 = ty * 2 + 1;

                    uint32_t m0 = final_mask[cy0][cx0]; uint32_t m1 = final_mask[cy0][cx1];
                    uint32_t m2 = final_mask[cy1][cx0]; uint32_t m3 = final_mask[cy1][cx1];

                    chunk_masks[tile_idx] = Uint4{m0, m1, m2, m3};
                    chunk_offsets[tile_idx] = static_cast<uint16_t>(current_tile_base_offset);

                    uint32_t masks_arr[4] = {m0, m1, m2, m3};
                    int cx_arr[4]         = {cx0, cx1, cx0, cx1};
                    int cy_arr[4]         = {cy0, cy0, cy1, cy1};

                    for (int col = 0; col < 4; ++col) {
                        uint32_t mask_copy = masks_arr[col];
                        int staging_base_idx = cy_arr[col] * 1024 + cx_arr[col] * 32;

                        while (mask_copy > 0) {
                            int z = countr_zero(mask_copy);
                            mask_copy &= ~(1u << z);
                            chunk_packed_densities.push_back(staging_densities[staging_base_idx + z]);
                            current_tile_base_offset++;
                        }
                    }
                }
            }

            all_tile_masks[c] = std::move(chunk_masks);
            all_tile_offsets[c] = std::move(chunk_offsets);
            all_packed_densities[c] = std::move(chunk_packed_densities);

            // 4096 (masks) + 512 (offsets) + densities. Align the section size to 16 bytes
            size_t raw_size = 4608 + all_packed_densities[c].size();
            chunk_aligned_sizes[c] = (raw_size + 15) & ~15;
            total_data_bytes += chunk_aligned_sizes[c];
        }

        // --- 2. OFFSET COMPUTATION AND DENSE BITSTREAM ALLOCATION ---
        size_t headerSize = kVoxelBitstreamHeaderSize;
        size_t tocSize = expectedChunkCount * 20; // Each TOC entry is exactly 20 bytes
        // The data section must start at a 16-byte-aligned address
        size_t dataSectionStart = (headerSize + tocSize + 15) & ~15;

        size_t total_bitstream_bytes = dataSectionStart + total_data_bytes;
        outCompactedBitstream.assign(total_bitstream_bytes, 0);

        // --- 3. HEADER AND TOC WRITING ---
        uint32_t* out_header = reinterpret_cast<uint32_t*>(outCompactedBitstream.data());
        out_header[0] = expectedChunkCount;
        out_header[1] = static_cast<uint32_t>(total_bitstream_bytes);
        out_header[2] = makeVoxelStreamTag(VOXEL_FORMAT_UINT4_TILE);
        out_header[3] = 0;

        // The occupancy word, dense -- the transcoder is handed a contiguous
        // run. This reference is compared BYTE FOR BYTE against the GPU packer,
        // so a field the kernel writes and this does not is a diff at that
        // field's offset and nowhere else, which is how this file found out the
        // header had grown.
        const uint64_t occupancy = denseVoxelOccupancy(expectedChunkCount);
        out_header[4] = static_cast<uint32_t>(occupancy & 0xFFFFFFFFull);
        out_header[5] = static_cast<uint32_t>(occupancy >> 32);

        uint8_t* toc_base = outCompactedBitstream.data() + headerSize;
        uint8_t* data_base = outCompactedBitstream.data() + dataSectionStart;

        size_t current_global_offset = 0;

        for (uint32_t c = 0; c < expectedChunkCount; ++c) {
            uint32_t* toc_ptr = reinterpret_cast<uint32_t*>(toc_base + c * 20);
            toc_ptr[0] = c; // chunkIdx
            toc_ptr[1] = 0;
            toc_ptr[2] = 0;
            toc_ptr[3] = static_cast<uint32_t>(dataSectionStart + current_global_offset);
            toc_ptr[4] = static_cast<uint32_t>(all_packed_densities[c].size()); // density_count

            // --- 4. CHUNK DATA WRITING WITH PERFECT ALIGNMENT ---
            uint8_t* dest_chunk_ptr = data_base + current_global_offset;

            // Write the 256 masks (4096 bytes)
            std::memcpy(dest_chunk_ptr, all_tile_masks[c].data(), 4096);
            
            // Write the 256 offsets (512 bytes)
            std::memcpy(dest_chunk_ptr + 4096, all_tile_offsets[c].data(), 512);

            // Write the contiguous densities
            if (!all_packed_densities[c].empty()) {
                std::memcpy(dest_chunk_ptr + 4608, all_packed_densities[c].data(), all_packed_densities[c].size());
            }

            // Advance to the next aligned slot
            current_global_offset += chunk_aligned_sizes[c];
        }

        std::cout << "[TRANSCODER] Complete! Compacted bitstream size: " << outCompactedBitstream.size() << " bytes.\n";
    }
};

} // namespace compute::cpu