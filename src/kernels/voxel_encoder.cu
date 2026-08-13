#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

// Wire-format constants shared with the host. CudaPTX.cmake puts <repo>/src on
// nvcc's include path, so the packers below tag their output with exactly the
// value the engine and the CPU references validate against.
#include "compute/cuda/voxelCodec.h"

// ===========================================================================
// CCL SEED FINDER (Fixed 32 Iterations Gather Segmentation)
// ===========================================================================
extern "C" __global__ void find_ca_seeds_ccl_fixed_kernel(
    const uint8_t* in_densities,
    uint16_t* out_temp_seeds,        // Output seed buffer (stride seed_capacity)
    unsigned int* out_seed_counts,   // Seeds actually written per chunk (never > seed_capacity)
    unsigned int* out_overflow,      // Per chunk: how many roots did NOT fit. 0 = complete.
    unsigned int seed_capacity,      // Elements reserved per chunk in out_temp_seeds
    unsigned int chunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    // Uniform across the block, so it is safe ahead of the barriers below.
    if (chunkIdx >= chunkCount) return;

    // Dynamic shared memory of exactly 64 KB (32768 uint16_t elements)
    // Holds the current minimum segment labels
    extern __shared__ uint16_t smem_labels_flat[]; 
    
    __shared__ unsigned int smem_seed_count;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};
    
    int tx = tid % 16;
    int ty = tid / 16;
    
    if (tid == 0) smem_seed_count = 0;
    
    int chunk_base_1d = chunkIdx * 32768;
    
    // --- 1. LOAD GEOMETRY AND INITIAL LABELS ---
    uint32_t reg_geometry[4] = {0};
    
    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        uint32_t geom = 0;
        int base_idx = chunk_base_1d + cy * 1024 + cx * 32;
        
        for (int z = 0; z < 32; ++z) {
            int flat_idx = cy * 1024 + cx * 32 + z;
            if (in_densities[base_idx + z] > 0) {
                geom |= (1u << z);
                // The starting label is the voxel's own 1D index
                smem_labels_flat[flat_idx] = (uint16_t)flat_idx;
            } else {
                // Mark empty air as 0xFFFF
                smem_labels_flat[flat_idx] = 0xFFFF; 
            }
        }
        reg_geometry[t] = geom;
    }
    __syncthreads();
    
    // --- 2. FIXED 32-ITERATION CCL LOOP (GATHER) ---
    #pragma unroll 4
    for (int iter = 0; iter < 32; ++iter) {
        int my_changed = 0;
        
        for (int t = 0; t < 4; ++t) {
            uint32_t geom = reg_geometry[t];
            if (!geom) continue; // Skip completely empty verticals
            
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            uint32_t g_copy = geom;
            while (g_copy > 0) {
                int z = __ffs(g_copy) - 1;
                g_copy &= ~(1u << z);
                
                int flat_idx = cy * 1024 + cx * 32 + z;
                uint16_t curr_label = smem_labels_flat[flat_idx];
                uint16_t min_label = curr_label;
                
                // Check the Z neighbors (above and below)
                if (z > 0  && (geom & (1u << (z - 1)))) min_label = min(min_label, smem_labels_flat[flat_idx - 1]);
                if (z < 31 && (geom & (1u << (z + 1)))) min_label = min(min_label, smem_labels_flat[flat_idx + 1]);
                
                // Check the X neighbors (addressing stride 32). Trick: if the label != 0xFFFF, a neighbor exists there!
                if (cx > 0) {
                    uint16_t n_label = smem_labels_flat[flat_idx - 32];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }
                if (cx < 31) {
                    uint16_t n_label = smem_labels_flat[flat_idx + 32];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }
                
                // Check the Y neighbors (addressing stride 1024)
                if (cy > 0) {
                    uint16_t n_label = smem_labels_flat[flat_idx - 1024];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }
                if (cy < 31) {
                    uint16_t n_label = smem_labels_flat[flat_idx + 1024];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }
                
                // Update our voxel if a smaller label was found
                if (min_label < curr_label) {
                    smem_labels_flat[flat_idx] = min_label;
                    my_changed = 1;
                }
            }
        }
        __syncthreads();
        
        // Free optimization: if the whole wave converged before 32 iterations — exit
        if (__syncthreads_count(my_changed) == 0) {
            break; 
        }
    }
    
    // --- 3. SEED EXTRACTION (segment roots) ---
    unsigned int seed_out_base = chunkIdx * seed_capacity;

    for (int t = 0; t < 4; ++t) {
        uint32_t geom = reg_geometry[t];
        if (!geom) continue;
        
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        
        uint32_t g_copy = geom;
        while (g_copy > 0) {
            int z = __ffs(g_copy) - 1;
            g_copy &= ~(1u << z);
            
            uint16_t my_1d_id = (uint16_t)(z + cx * 32 + cy * 1024);
            
            // If my label still equals my ID after all iterations — I am a segment root!
            if (smem_labels_flat[my_1d_id] == my_1d_id) {
                unsigned int s_idx = atomicAdd(&smem_seed_count, 1);
                if (s_idx < seed_capacity) {
                    out_temp_seeds[seed_out_base + s_idx] = my_1d_id;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        // smem_seed_count counts every root found, including the ones the store
        // above dropped. Publishing it raw made the encoder read past the seeds
        // that actually exist, so publish the written count and surface the
        // shortfall separately -- dropping seeds under-seeds the CA, which loses
        // geometry, and that must never be silent.
        unsigned int found = smem_seed_count;
        out_seed_counts[chunkIdx] = (found < seed_capacity) ? found : seed_capacity;
        out_overflow[chunkIdx]    = (found > seed_capacity) ? (found - seed_capacity) : 0u;
    }
}

// ===========================================================================
// SEED COMPACTION: strided finder output -> packed encoder input
//
// The finder writes each chunk's roots at a fixed stride so its blocks stay
// independent; the encoder reads them from a densely packed array addressed by
// an exclusive scan of the counts. This kernel is the bridge between the two.
// Grid(chunkCount), Block(256)
// ===========================================================================
extern "C" __global__ void compact_seeds_kernel(
    const uint16_t* in_strided_seeds,
    const unsigned int* in_seed_counts,
    const unsigned int* in_seed_offsets,
    uint16_t* out_packed_seeds,
    unsigned int seed_capacity,
    unsigned int chunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    unsigned int count = in_seed_counts[chunkIdx];
    unsigned int src_base = chunkIdx * seed_capacity;
    unsigned int dst_base = in_seed_offsets[chunkIdx];

    for (unsigned int i = threadIdx.x; i < count; i += blockDim.x) {
        out_packed_seeds[dst_base + i] = in_strided_seeds[src_base + i];
    }
}

// ===========================================================================
// PTX INTRINSICS
// ===========================================================================

// Executes logic: (A & ~B & C) in 1 clock cycle. LUT = 0x20
__device__ __forceinline__ uint32_t ptx_and_not_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0x20;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

// Helper: checks 4 bytes from uint32_t and sets bits with z_base shift (Vectorization)
__device__ __forceinline__ uint32_t eval_4b(uint32_t val, int z_base) {
    uint32_t mask = 0;
    if (val) { // Fast skip of empty sectors (air)
        if (val & 0x000000FF) mask |= (1u << (z_base + 0));
        if (val & 0x0000FF00) mask |= (1u << (z_base + 1));
        if (val & 0x00FF0000) mask |= (1u << (z_base + 2));
        if (val & 0xFF000000) mask |= (1u << (z_base + 3));
    }
    return mask;
}

// ===========================================================================
// COMPRESSION MEGAKERNEL (Tiled 256 + Halo Padding + Branchless + No BFE/BFI)
// Grid: Grid(chunkCount), Block(256)
// ===========================================================================
extern "C" __global__ void mega_cellular_encoder_kernel_256(
    const uint8_t* in_densities,      
    const uint16_t* in_seeds,            
    const unsigned int* in_seed_counts, 
    const unsigned int* in_seed_offsets,
    uint16_t* out_temp_payloads,
    unsigned int* out_payload_counts,
    unsigned int payload_capacity,   // Elements reserved per chunk in out_temp_payloads
    unsigned int* out_overflow,      // Per chunk: payloads that did NOT fit. 0 = complete.
    unsigned int chunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (chunkIdx >= chunkCount) return;

    
    int tx = tid % 16; 
    int ty = tid / 16; 
    int lane_id = tid % 32;
    int warp_id = tid / 32;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};

    // --- SHARED MEMORY (35x35 matrices with +2 border left/top and +1 right/bottom) ---
    __shared__ uint32_t smem_geometry[35][35];
    __shared__ uint32_t smem_visited[35][35];
    __shared__ uint32_t smem_wave_in[35][35];  
    
    __shared__ uint32_t smem_warp_sums[32]; 
    __shared__ uint32_t smem_chunk_head; 
    __shared__ uint32_t smem_block_payload_count;

    // --- 0. SAFE 1D INITIALIZATION ---
    for (int i = tid; i < 1225; i += 256) {
        ((uint32_t*)smem_geometry)[i] = 0;
        ((uint32_t*)smem_visited)[i] = 0;
        ((uint32_t*)smem_wave_in)[i] = 0;
    }
    if (tid < 32) smem_warp_sums[tid] = 0;
    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    // --- 1. SEED INJECTION WITH CENTERING (+2) ---
    int my_seed_count = in_seed_counts[chunkIdx];
    int seed_base = in_seed_offsets[chunkIdx];

    // Two different strides that used to share one variable: the density input is
    // always one byte per voxel, while the payload staging buffer now carries
    // headroom past 32768 so an unexpected overshoot is caught instead of
    // scribbling into the next chunk's slot.
    unsigned int density_base = chunkIdx * 32768u;
    unsigned int payload_base = chunkIdx * payload_capacity;

    for (int i = tid; i < my_seed_count; i += 256) {
        uint16_t s = in_seeds[seed_base + i];
        int sz = s % 32;          
        int sx = (s / 32) % 32 + 2; 
        int sy = s / 1024 + 2;      
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
        atomicOr(&smem_visited[sy][sx], (1u << sz));
    }
    __syncthreads();

    // --- 2. LOADING ---
    uint32_t reg_geometry[4] = {0};
    uint32_t reg_visited[4] = {0};
    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0}; 
    
    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        uint32_t my_geometry = 0;
        
        unsigned int base_idx = density_base + cy * 1024 + cx * 32;
        for (int z = 0; z < 32; ++z) {
            if (in_densities[base_idx + z] > 0) {
                my_geometry |= (1u << z);
            }
        }
        
        int sx = cx + 2;
        int sy = cy + 2;

        smem_geometry[sy][sx] = my_geometry;
        uint32_t my_w = smem_wave_in[sy][sx] & my_geometry;
        uint32_t my_v = smem_visited[sy][sx] & my_geometry;
        
        smem_wave_in[sy][sx] = my_w; 
        smem_visited[sy][sx] = my_v;
        
        reg_geometry[t] = my_geometry;
        reg_wave_in[t] = my_w;
        reg_visited[t] = my_v;
    }
    __syncthreads();

    // --- 3. CELLULAR AUTOMATA LOOP ---
    int active_wave = 1; 
    constexpr int NUM_WARPS = 256 / 32; 

    while (active_wave > 0) 
    {
        // === PASS 1: Instant Prefix Sum ===
        int my_payload_count = 0;
        for (int t = 0; t < 4; ++t) {
            my_payload_count += __popc(reg_wave_in[t]); 
        }

        int warp_sum = my_payload_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
            if (lane_id >= offset) warp_sum += n;
        }
        int my_warp_offset = warp_sum - my_payload_count;

        if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
        __syncthreads();

        if (warp_id == 0) {
            int warp_base = (lane_id < NUM_WARPS) ? smem_warp_sums[lane_id] : 0;
            int w_sum = warp_base;
            
            #pragma unroll
            for (int offset = 1; offset < NUM_WARPS; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < NUM_WARPS) {
                smem_warp_sums[lane_id] = w_sum - warp_base; 
                if (lane_id == NUM_WARPS - 1) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        int read_warp_offset = smem_warp_sums[warp_id]; 
        unsigned int write_ptr = payload_base + smem_chunk_head + read_warp_offset + my_warp_offset;

        // === PASS 2: SENDER + GATHER (ABSOLUTELY BRANCHLESS) ===
        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t]; 
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            int sx = cx + 2;
            int sy = cy + 2;
            
            uint32_t my_v = reg_geometry[t] & ~reg_visited[t];

            // --- 1. GATHER LOGIC (Grid update) ---
            uint32_t w_L = smem_wave_in[sy][sx - 1];
            uint32_t w_R = smem_wave_in[sy][sx + 1];
            uint32_t w_U = smem_wave_in[sy - 1][sx];
            uint32_t w_D = smem_wave_in[sy + 1][sx];

            // Gather all neighboring sparks into one mask (we already need this variable)
            uint32_t z_neighbors = w_L | w_R | w_U | w_D;
            
            // Attention: priority logic is required for the Z axis, because Z-neighbors 
            // are passed via registers, not via SMEM
            uint32_t m4 = ptx_and_not_and(w, z_neighbors >> 1, my_v >> 1);
            uint32_t m5 = ptx_and_not_and(w, (z_neighbors << 1) | (w << 2), my_v << 1);

            if (m4) reg_z_out[t] |= (m4 << 1); 
            if (m5) reg_z_out[t] |= (m5 >> 1);

            // --- 2. SENDER LOGIC ---
            if (w > 0) {
                uint32_t v0 = smem_geometry[sy][sx + 1] & ~smem_visited[sy][sx + 1];
                uint32_t v1 = smem_geometry[sy][sx - 1] & ~smem_visited[sy][sx - 1];
                uint32_t v2 = smem_geometry[sy + 1][sx] & ~smem_visited[sy + 1][sx];
                uint32_t v3 = smem_geometry[sy - 1][sx] & ~smem_visited[sy - 1][sx];

                uint32_t m0 = w & v0;
                uint32_t m1 = ptx_and_not_and(w, smem_wave_in[sy][sx - 2], v1);
                uint32_t m2 = ptx_and_not_and(w, smem_wave_in[sy + 1][sx - 1] | smem_wave_in[sy + 1][sx + 1], v2);
                uint32_t m3 = ptx_and_not_and(w, smem_wave_in[sy - 1][sx - 1] | smem_wave_in[sy - 1][sx + 1] | smem_wave_in[sy - 2][sx], v3);

                uint32_t wave_copy = w;
                while (wave_copy > 0) {
                    uint32_t z = __ffs(wave_copy) - 1;
                    wave_copy &= ~(1u << z); 
                    
                    // [CLEAN] One shift for the check mask
                    uint32_t mask_z = 1u << z;
                    
                    // [CLEAN] No ptx_bfe! The compiler will fold this into ISETP/LOP3
                    uint32_t child_mask = 
                        ( (m0 & mask_z) ? 1 : 0 ) |
                        ( (m1 & mask_z) ? 2 : 0 ) |
                        ( (m2 & mask_z) ? 4 : 0 ) |
                        ( (m3 & mask_z) ? 8 : 0 ) |
                        ( (m4 & mask_z) ? 16 : 0) |
                        ( (m5 & mask_z) ? 32 : 0);

                    if (write_ptr < payload_base + payload_capacity) {
                        uint32_t d = in_densities[density_base + cy * 1024 + cx * 32 + z];
                        // [CLEAN] No ptx_bfi! Simple OR with density shift
                        uint16_t payload = (uint16_t)(child_mask | (d << 6));
                        out_temp_payloads[write_ptr++] = payload;
                    }
                }
            }

            // --- 3. WAVE UPDATE IN REGISTERS ---
            // YOUR OPTIMIZATION: Just take all neighbors and apply to valid geometry
            uint32_t next_w = (z_neighbors & my_v) | reg_z_out[t];

            reg_z_out[t] = 0; 
            reg_wave_in[t] = next_w;          
            reg_visited[t] |= next_w;
        }

        __syncthreads(); 

        // === PASS 3: PUBLISH TO SMEM (WITH CENTERING +2) ===
        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            smem_wave_in[cy + 2][cx + 2] = reg_wave_in[t];
            smem_visited[cy + 2][cx + 2] = reg_visited[t]; 
            
            if (reg_wave_in[t] > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads(); 

        active_wave = __syncthreads_count(my_active > 0);
    }

    if (tid == 0) {
        // The arbitration guarantees one payload per solid voxel, so this can only
        // exceed the capacity if that invariant is ever broken. Clamp rather than
        // publish a count the buffer does not back, and report the shortfall.
        unsigned int produced = smem_chunk_head;
        out_payload_counts[chunkIdx] = (produced < payload_capacity) ? produced : payload_capacity;
        out_overflow[chunkIdx]       = (produced > payload_capacity) ? (produced - payload_capacity) : 0u;
    }
}

// ===========================================================================
// HELPER: Calculate the total size of each chunk
// ===========================================================================
extern "C" __global__ void compute_chunk_sizes_kernel(
    const unsigned int* in_seed_counts,
    const unsigned int* in_payload_counts,
    unsigned int* out_chunk_sizes,
    unsigned int chunkCount)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < chunkCount) {
        out_chunk_sizes[i] = in_seed_counts[i] + in_payload_counts[i];
    } else if (i == chunkCount) {
        out_chunk_sizes[i] = 0; 
    }
}

// ===========================================================================
// OPTIMIZED PACKER (O(1) per block) - UPDATED FOR SPLIT WRITES
// ===========================================================================
extern "C" __global__ void pack_bitstream_kernel_optimized(
    uint8_t* out_bitstream,
    const uint16_t* in_seeds,
    const unsigned int* in_seed_counts,
    const unsigned int* in_seed_offsets,
    const uint16_t* in_temp_payloads,
    const unsigned int* in_payload_counts,
    const unsigned int* in_global_offsets,
    unsigned int payload_capacity,   // Must match the encoder kernel's stride
    unsigned int chunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (chunkIdx >= chunkCount) return;

    uint32_t s_count = in_seed_counts[chunkIdx];
    uint32_t p_count = in_payload_counts[chunkIdx];
    
    uint32_t global_offset = in_global_offsets[chunkIdx];

    size_t headerSize = 16; 
    size_t tocSize = chunkCount * 20; 

    if (chunkIdx == 0 && tid == 0) {
        uint32_t* header = (uint32_t*)out_bitstream;
        header[0] = chunkCount;

        uint32_t total_elements = in_global_offsets[chunkCount];
        // The final size in bytes stays the same (total_elements * 2 bytes)
        header[1] = (uint32_t)(headerSize + tocSize + (total_elements * sizeof(uint16_t)));

        // reserved[0..1]. Previously left untouched, which shipped whatever was
        // in the device allocation to anyone reading the stream.
        header[2] = compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_CA);
        header[3] = 0;
    }

    if (tid == 0) {
        uint32_t* toc_ptr = (uint32_t*)(out_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx; 
        toc_ptr[1] = 0;        
        toc_ptr[2] = 0;        
        
        uint32_t data_words_start = (headerSize + tocSize) / 2;
        toc_ptr[3] = (data_words_start + global_offset) * 2; // Offset in bytes
        
        uint16_t* toc_counts = (uint16_t*)(&toc_ptr[4]);
        toc_counts[0] = s_count;
        toc_counts[1] = p_count;
    }

    __syncthreads(); 

    // Base address of the current chunk's data, in bytes
    uint8_t* chunk_base = out_bitstream + headerSize + tocSize + (global_offset * 2);
    
    // Lay out pointers to the 3 contiguous sections
    uint16_t* final_seeds    = (uint16_t*)chunk_base;
    uint8_t* final_masks    = chunk_base + (s_count * 2);
    uint8_t* final_densities = final_masks + p_count;
    
    uint32_t s_offset = in_seed_offsets[chunkIdx];
    for (int i = tid; i < s_count; i += blockDim.x) {
        final_seeds[i] = in_seeds[s_offset + i];
    }
    
    // Read from the temporary 16-bit buffer and distribute into the 8-bit arrays
    uint32_t p_src_base = chunkIdx * payload_capacity;
    for (uint32_t i = tid; i < p_count; i += blockDim.x) {
        uint16_t temp_payload = in_temp_payloads[p_src_base + i];
        final_masks[i]     = (uint8_t)(temp_payload & 0x3F);
        final_densities[i] = (uint8_t)(temp_payload >> 6);
    }
}

// ===========================================================================
// DECOMPRESSION MEGAKERNEL (GPU Decoder - Scatter + Optimized Reduction)
// ===========================================================================
extern "C" __global__ void mega_cellular_decoder_kernel_256(
    const uint8_t* in_bitstream,
    uint8_t* out_densities,
    unsigned int expectedChunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x; 
    
    int tx = tid % 16; 
    int ty = tid / 16; 
    int lane_id = tid % 32;
    int warp_id = tid / 32;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};

    // SMEM with padding of 33 to guard against bank conflicts
    __shared__ uint32_t smem_wave_in[32][33];  
    __shared__ uint32_t smem_wave_out[32][33]; 
    __shared__ uint32_t smem_warp_sums[32]; 
    __shared__ uint32_t smem_chunk_head; 
    __shared__ uint32_t smem_block_payload_count;

    for (int t = 0; t < 4; ++t) {
        smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_wave_out[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
    }
    if (tid < 32) smem_warp_sums[tid] = 0;
    __syncthreads();

    const uint32_t* header = (const uint32_t*)in_bitstream;
    uint32_t chunkCount = header[0];
    if (chunkIdx >= chunkCount || chunkIdx >= expectedChunkCount) return;

    const uint32_t* toc = (const uint32_t*)(in_bitstream + 16 + chunkIdx * 20);
    uint32_t data_offset_bytes = toc[3];
    uint32_t counts = toc[4]; 
    uint32_t seed_count = counts & 0xFFFF;       
    uint32_t payload_count = counts >> 16;       

    if (seed_count == 0 && payload_count == 0) return;

    // Keep the split pointers to the contiguous arrays from our first rework
    const uint8_t* chunk_base = in_bitstream + data_offset_bytes;
    const uint16_t* seeds     = (const uint16_t*)chunk_base;
    const uint8_t* masks      = chunk_base + (seed_count * 2);
    const uint8_t* densities  = masks + payload_count;

    // --- 1. SEED LOADING ---
    for (int i = tid; i < seed_count; i += 256) {
        uint16_t s = seeds[i];
        int sz = s % 32;          
        int sx = (s / 32) % 32;   
        int sy = s / 1024;        
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
    }

    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0};
    for (int t = 0; t < 4; ++t) {
        reg_wave_in[t] = smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]];
    }

    int active_wave = 1;
    int chunk_base_1d = chunkIdx * 32768;

    // --- 2. MAIN RECONSTRUCTION LOOP ---
    while (active_wave > 0) 
    {
        // === PASS 1: Optimized prefix sum ===
        int my_payload_count = 0;
        for (int t = 0; t < 4; ++t) {
            my_payload_count += __popc(reg_wave_in[t]);
        }

        int warp_sum = my_payload_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
            if (lane_id >= offset) warp_sum += n;
        }
        int my_warp_offset = warp_sum - my_payload_count;

        if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
        __syncthreads();

        // REDUCTION OPTIMIZATION: read from SMEM once into the warp_base register
        if (warp_id == 0) {
            int warp_base = (lane_id < 8) ? smem_warp_sums[lane_id] : 0;
            int w_sum = warp_base;
            
            #pragma unroll
            for (int offset = 1; offset < 8; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < 8) {
                smem_warp_sums[lane_id] = w_sum - warp_base; // Fast register-based computation
                if (lane_id == 7) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        unsigned int read_warp_offset = smem_warp_sums[warp_id];
        unsigned int read_ptr = smem_chunk_head + read_warp_offset + my_warp_offset;

        // === PASS 2: SCATTER (L1-efficient distribution via atomics) ===
        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t];

            if (w > 0) {
                int cx = tx + TILE_X[t];
                int cy = ty + TILE_Y[t];

                while (w > 0) {
                    uint32_t z = __ffs(w) - 1;
                    w &= ~(1u << z);

                    // A well-formed stream can never run the cursor past the count the
                    // TOC declares, because the decoder walks the same wave the encoder
                    // did. A truncated or corrupt one can, so stop reading rather than
                    // running off the end of the mapping. With no mask there are no
                    // children, the wave dies, and the loop terminates on its own.
                    if (read_ptr < payload_count) {
                        // Read from the new split arrays
                        uint8_t child_mask = masks[read_ptr];
                        uint8_t density    = densities[read_ptr];

                        out_densities[chunk_base_1d + cy * 1024 + cx * 32 + z] = density;

                        // Local atomics straight into SMEM
                        if ((child_mask & (1 << 0)) && cx < 31) atomicOr(&smem_wave_out[cy][cx + 1], 1u << z);
                        if ((child_mask & (1 << 1)) && cx > 0)  atomicOr(&smem_wave_out[cy][cx - 1], 1u << z);
                        if ((child_mask & (1 << 2)) && cy < 31) atomicOr(&smem_wave_out[cy + 1][cx], 1u << z);
                        if ((child_mask & (1 << 3)) && cy > 0)  atomicOr(&smem_wave_out[cy - 1][cx], 1u << z);

                        if ((child_mask & (1 << 4)) && z < 31)  reg_z_out[t] |= (1u << (z + 1));
                        if ((child_mask & (1 << 5)) && z > 0)   reg_z_out[t] |= (1u << (z - 1));
                    }
                    read_ptr++;
                }
            }
        }
        __syncthreads();

        // === PASS 3: WAVE UPDATE ===
        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            uint32_t next_w = smem_wave_out[cy][cx] | reg_z_out[t];
            
            reg_z_out[t] = 0;
            reg_wave_in[t] = next_w;          
            
            smem_wave_in[cy][cx] = next_w;
            smem_wave_out[cy][cx] = 0; // Clear the cell for the next step
            
            if (next_w > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();

        active_wave = __syncthreads_count(my_active > 0);
    }
}

// ===========================================================================
// 1. STAGING TRANSCODER: CA -> Staging Buffers + Density Counts
// ===========================================================================
extern "C" __global__ void transcode_ca_to_staging_uint4_kernel(
    const uint8_t* in_bitstream,
    uint8_t* staging_densities_global,  // stride: 32768 bytes
    uint4* staging_tile_masks,          // stride: 256 elements (4096 bytes)
    uint16_t* staging_tile_offsets,     // stride: 256 elements (512 bytes)
    uint32_t* out_chunk_density_counts, // Density count per chunk
    unsigned int expectedChunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x; 
    int lane_id = tid % 32;
    int warp_id = tid / 32;
    int tx = tid % 16; 
    int ty = tid / 16; 

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};

    __shared__ uint32_t smem_wave_in[32][33];  
    __shared__ uint32_t smem_wave_out[32][33]; 
    __shared__ uint32_t smem_final_mask[32][33]; 
    __shared__ uint32_t smem_warp_sums[8]; 
    __shared__ uint32_t smem_chunk_head; 
    __shared__ uint32_t smem_block_payload_count;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_wave_out[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_final_mask[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
    }
    if (tid < 8) smem_warp_sums[tid] = 0;
    __syncthreads();

    const uint32_t* header = (const uint32_t*)in_bitstream;
    uint32_t chunkCount = header[0];
    if (chunkIdx >= chunkCount || chunkIdx >= expectedChunkCount) return;

    const uint32_t* toc = (const uint32_t*)(in_bitstream + 16 + chunkIdx * 20);
    uint32_t data_offset_bytes = toc[3];
    uint32_t counts = toc[4]; 
    uint32_t seed_count = counts & 0xFFFF;       
    uint32_t payload_count = counts >> 16;       

    if (seed_count == 0 && payload_count == 0) {
        if (tid == 0) out_chunk_density_counts[chunkIdx] = 0;
        // Fill the staging with zeros for an empty chunk
        staging_tile_masks[chunkIdx * 256 + tid] = make_uint4(0, 0, 0, 0);
        staging_tile_offsets[chunkIdx * 256 + tid] = 0;
        return;
    }

    const uint8_t* chunk_base_ptr = in_bitstream + data_offset_bytes;
    const uint16_t* seeds     = (const uint16_t*)chunk_base_ptr;
    const uint8_t* masks      = chunk_base_ptr + (seed_count * 2);
    const uint8_t* densities  = masks + payload_count;

    uint8_t* my_staging_densities = staging_densities_global + (chunkIdx * 32768);

    for (int i = tid; i < seed_count; i += 256) {
        uint16_t s = seeds[i];
        int sz = s % 32;          
        int sx = (s / 32) % 32;   
        int sy = s / 1024;        
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
        atomicOr(&smem_final_mask[sy][sx], (1u << sz)); 
    }

    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0};
    #pragma unroll
    for (int t = 0; t < 4; ++t) reg_wave_in[t] = smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]];

    int active_wave = 1;

    // --- CA WAVE LOOP ---
    while (active_wave > 0) {
        int my_payload_count = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) my_payload_count += __popc(reg_wave_in[t]);

        int warp_sum = my_payload_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
            if (lane_id >= offset) warp_sum += n;
        }
        int my_warp_offset = warp_sum - my_payload_count;

        if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
        __syncthreads();

        if (warp_id == 0) {
            int warp_base = (lane_id < 8) ? smem_warp_sums[lane_id] : 0;
            int w_sum = warp_base;
            #pragma unroll
            for (int offset = 1; offset < 8; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < 8) {
                smem_warp_sums[lane_id] = w_sum - warp_base; 
                if (lane_id == 7) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        unsigned int read_ptr = smem_chunk_head + smem_warp_sums[warp_id] + my_warp_offset;

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t];
            if (w > 0) {
                int cx = tx + TILE_X[t];
                int cy = ty + TILE_Y[t];
                while (w > 0) {
                    uint32_t z = __ffs(w) - 1;
                    w &= ~(1u << z);

                    // Same guard as the decoder: never read past the declared count.
                    if (read_ptr < payload_count) {
                        uint8_t child_mask = masks[read_ptr];
                        uint8_t density    = densities[read_ptr];

                        my_staging_densities[cy * 1024 + cx * 32 + z] = density;

                        if ((child_mask & (1 << 0)) && cx < 31) atomicOr(&smem_wave_out[cy][cx + 1], 1u << z);
                        if ((child_mask & (1 << 1)) && cx > 0)  atomicOr(&smem_wave_out[cy][cx - 1], 1u << z);
                        if ((child_mask & (1 << 2)) && cy < 31) atomicOr(&smem_wave_out[cy + 1][cx], 1u << z);
                        if ((child_mask & (1 << 3)) && cy > 0)  atomicOr(&smem_wave_out[cy - 1][cx], 1u << z);
                        if ((child_mask & (1 << 4)) && z < 31)  reg_z_out[t] |= (1u << (z + 1));
                        if ((child_mask & (1 << 5)) && z > 0)   reg_z_out[t] |= (1u << (z - 1));
                    }
                    read_ptr++;
                }
            }
        }
        __syncthreads();

        int my_active = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            uint32_t next_w = smem_wave_out[cy][cx] | reg_z_out[t];
            reg_z_out[t] = 0;
            reg_wave_in[t] = next_w;          
            smem_wave_in[cy][cx] = next_w;
            smem_wave_out[cy][cx] = 0; 
            if (next_w > 0) {
                atomicOr(&smem_final_mask[cy][cx], next_w); 
                my_active = 1;
            }
        }
        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();
        active_wave = __syncthreads_count(my_active > 0);
    }

    // --- 2x2 TILE REDUCTION ---
    int tile_x = tid % 16;
    int tile_y = tid / 16;
    int cx0 = tile_x * 2 + 0;
    int cx1 = tile_x * 2 + 1;
    int cy0 = tile_y * 2 + 0;
    int cy1 = tile_y * 2 + 1;

    uint32_t m0 = smem_final_mask[cy0][cx0]; 
    uint32_t m1 = smem_final_mask[cy0][cx1]; 
    uint32_t m2 = smem_final_mask[cy1][cx0]; 
    uint32_t m3 = smem_final_mask[cy1][cx1]; 

    int my_tile_popc = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);

    int warp_sum = my_tile_popc;
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
        if (lane_id >= offset) warp_sum += n;
    }
    int my_warp_base_offset = warp_sum - my_tile_popc;

    if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
    __syncthreads();

    if (warp_id == 0) {
        int w_base = (lane_id < 8) ? smem_warp_sums[lane_id] : 0;
        int w_sum = w_base;
        #pragma unroll
        for (int offset = 1; offset < 8; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
            if (lane_id >= offset) w_sum += n;
        }
        if (lane_id < 8) smem_warp_sums[lane_id] = w_sum - w_base;
    }
    __syncthreads();

    int my_tile_base_offset = smem_warp_sums[warp_id] + my_warp_base_offset;

    // Write the results into the temporary buffers
    staging_tile_masks[chunkIdx * 256 + tid]   = make_uint4(m0, m1, m2, m3);
    staging_tile_offsets[chunkIdx * 256 + tid] = (uint16_t)my_tile_base_offset;

    // The last thread knows the chunk's total density count
    if (tid == 255) {
        out_chunk_density_counts[chunkIdx] = my_tile_base_offset + my_tile_popc;
    }
}

// ===========================================================================
// 2. COMPUTE ALIGNED CHUNK SIZES (16-byte alignment!)
// ===========================================================================
extern "C" __global__ void compute_transcoded_chunk_sizes_aligned_kernel(
    const uint32_t* in_density_counts,
    uint32_t* out_chunk_sizes_bytes,
    unsigned int chunkCount)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < chunkCount) {
        uint32_t densities_bytes = in_density_counts[i];
        // 4096 (masks) + 512 (offsets) + densities. Align the final size to 16 bytes:
        uint32_t raw_size = 4608 + densities_bytes;
        out_chunk_sizes_bytes[i] = (raw_size + 15) & ~15;
    } else if (i == chunkCount) {
        out_chunk_sizes_bytes[i] = 0; // For the exclusive scan
    }
}

// ===========================================================================
// 3. O(1) PACKER INTO A DENSE BITSTREAM (WITH PERFECT DENSITY GATHER)
// ===========================================================================
extern "C" __global__ void pack_transcoded_bitstream_uint4_kernel(
    uint8_t* out_compacted_bitstream,
    const uint4* staging_tile_masks,
    const uint16_t* staging_tile_offsets,
    const uint8_t* staging_densities_global,
    const uint32_t* in_density_counts,
    const uint32_t* in_global_offsets_bytes,
    unsigned int chunkCount)
{
    int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    uint32_t density_count = in_density_counts[chunkIdx];
    uint32_t my_global_offset = in_global_offsets_bytes[chunkIdx];

    // Guarantee the data section starts at a 16-byte-aligned address
    size_t headerSize = 16;
    size_t tocSize = chunkCount * 20; // 20 bytes per TOC entry
    size_t dataSectionStart = (headerSize + tocSize + 15) & ~15;

    if (chunkIdx == 0 && tid == 0) {
        uint32_t* header = (uint32_t*)out_compacted_bitstream;
        header[0] = chunkCount;
        uint32_t total_data_bytes = in_global_offsets_bytes[chunkCount];
        header[1] = (uint32_t)(dataSectionStart + total_data_bytes); // totalSizeBytes

        // Tagged as the tile format: same header and TOC shape as the CA stream,
        // but toc[4] means something else entirely (see voxelCodec.h).
        header[2] = compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_UINT4_TILE);
        header[3] = 0;
    }

    if (tid == 0) {
        uint32_t* toc_ptr = (uint32_t*)(out_compacted_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx;
        toc_ptr[1] = 0;
        toc_ptr[2] = 0;
        // Chunk data offset relative to the start of the bitstream
        toc_ptr[3] = dataSectionStart + my_global_offset; 
        toc_ptr[4] = density_count; // Store the number of valid densities
    }
    __syncthreads();

    // The base address is perfectly aligned for uint4
    uint8_t* my_chunk_dest = out_compacted_bitstream + dataSectionStart + my_global_offset;
    
    uint4* dest_masks       = (uint4*)my_chunk_dest;
    uint16_t* dest_offsets  = (uint16_t*)(my_chunk_dest + 4096);
    uint8_t* dest_densities = my_chunk_dest + 4608;

    // Read the prepared mask and offset for this thread's tile
    uint4 m = staging_tile_masks[chunkIdx * 256 + tid];
    uint16_t my_tile_offset = staging_tile_offsets[chunkIdx * 256 + tid];

    // 1 & 2. Write the mask and the offset
    dest_masks[tid] = m;
    dest_offsets[tid] = my_tile_offset;

    // 3. PERFECT DENSITY GATHER (each thread collects its own 2x2 tile)
    const uint8_t* my_staging_densities = staging_densities_global + (chunkIdx * 32768);

    int tile_x = tid % 16;
    int tile_y = tid / 16;
    
    int cx0 = tile_x * 2 + 0;
    int cx1 = tile_x * 2 + 1;
    int cy0 = tile_y * 2 + 0;
    int cy1 = tile_y * 2 + 1;

    uint32_t masks_arr[4] = {m.x, m.y, m.z, m.w};
    int cx_arr[4]         = {cx0, cx1, cx0, cx1};
    int cy_arr[4]         = {cy0, cy0, cy1, cy1};

    int write_ptr = my_tile_offset;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t mask_copy = masks_arr[c];
        int staging_base_idx = cy_arr[c] * 1024 + cx_arr[c] * 32;
        
        while (mask_copy > 0) {
            uint32_t z = __ffs(mask_copy) - 1;
            mask_copy &= ~(1u << z);
            
            // Fetch the valid density from its absolute position and place it into the dense stream
            dest_densities[write_ptr++] = my_staging_densities[staging_base_idx + z];
        }
    }
}