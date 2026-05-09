#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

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
    unsigned int chunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x; 
    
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
    int chunk_base_1d = chunkIdx * 32768;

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
        
        int base_idx = chunk_base_1d + cy * 1024 + cx * 32;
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
        int write_ptr = chunk_base_1d + smem_chunk_head + read_warp_offset + my_warp_offset;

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

                    if (write_ptr < chunk_base_1d + 32768) {
                        uint32_t d = in_densities[chunk_base_1d + cy * 1024 + cx * 32 + z];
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

    if (tid == 0) out_payload_counts[chunkIdx] = smem_chunk_head;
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
// OPTIMIZED PACKER (O(1) per block) - ОБНОВЛЕН ДЛЯ РАЗДЕЛЬНОЙ ЗАПИСИ
// ===========================================================================
extern "C" __global__ void pack_bitstream_kernel_optimized(
    uint8_t* out_bitstream,
    const uint16_t* in_seeds,
    const unsigned int* in_seed_counts,
    const unsigned int* in_seed_offsets,
    const uint16_t* in_temp_payloads,
    const unsigned int* in_payload_counts,
    const unsigned int* in_global_offsets, 
    unsigned int chunkCount)
{
    int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    uint32_t s_count = in_seed_counts[chunkIdx];
    uint32_t p_count = in_payload_counts[chunkIdx];
    
    uint32_t global_offset = in_global_offsets[chunkIdx];

    size_t headerSize = 16; 
    size_t tocSize = chunkCount * 20; 

    if (chunkIdx == 0 && tid == 0) {
        uint32_t* header = (uint32_t*)out_bitstream;
        header[0] = chunkCount;
        
        uint32_t total_elements = in_global_offsets[chunkCount]; 
        // Итоговый размер в байтах остается тем же (total_elements * 2 байта)
        header[1] = headerSize + tocSize + (total_elements * sizeof(uint16_t));
    }

    if (tid == 0) {
        uint32_t* toc_ptr = (uint32_t*)(out_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx; 
        toc_ptr[1] = 0;        
        toc_ptr[2] = 0;        
        
        uint32_t data_words_start = (headerSize + tocSize) / 2;
        toc_ptr[3] = (data_words_start + global_offset) * 2; // Смещение в байтах
        
        uint16_t* toc_counts = (uint16_t*)(&toc_ptr[4]);
        toc_counts[0] = s_count;
        toc_counts[1] = p_count;
    }

    __syncthreads(); 

    // Базовый адрес данных текущего чанка в байтах
    uint8_t* chunk_base = out_bitstream + headerSize + tocSize + (global_offset * 2);
    
    // Раскладываем указатели на 3 непрерывные секции
    uint16_t* final_seeds    = (uint16_t*)chunk_base;
    uint8_t* final_masks    = chunk_base + (s_count * 2);
    uint8_t* final_densities = final_masks + p_count;
    
    uint32_t s_offset = in_seed_offsets[chunkIdx];
    for (int i = tid; i < s_count; i += blockDim.x) {
        final_seeds[i] = in_seeds[s_offset + i];
    }
    
    // Читаем из временного 16-битного буфера и раскладываем по 8-битным массивам
    uint32_t p_src_base = chunkIdx * 32768;
    for (int i = tid; i < p_count; i += blockDim.x) {
        uint16_t temp_payload = in_temp_payloads[p_src_base + i];
        final_masks[i]     = (uint8_t)(temp_payload & 0x3F);
        final_densities[i] = (uint8_t)(temp_payload >> 6);
    }
}

// ===========================================================================
// DECOMPRESSION MEGAKERNEL (GPU Decoder) - ОБНОВЛЕН ДЛЯ РАЗДЕЛЬНОГО ЧТЕНИЯ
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

    // Настраиваем раздельные указатели для чтения
    const uint8_t* chunk_base = in_bitstream + data_offset_bytes;
    const uint16_t* seeds     = (const uint16_t*)chunk_base;
    const uint8_t* masks     = chunk_base + (seed_count * 2);
    const uint8_t* densities = masks + payload_count;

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

    while (active_wave > 0) 
    {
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
            int w_sum = (lane_id < 8) ? smem_warp_sums[lane_id] : 0;
            #pragma unroll
            for (int offset = 1; offset < 8; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < 8) {
                smem_warp_sums[lane_id] = w_sum - ((lane_id < 8) ? smem_warp_sums[lane_id] : 0); 
                if (lane_id == 7) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        int read_warp_offset = smem_warp_sums[warp_id];
        int read_ptr = smem_chunk_head + read_warp_offset + my_warp_offset;

        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t];
            
            if (w > 0) {
                int cx = tx + TILE_X[t];
                int cy = ty + TILE_Y[t];
                
                while (w > 0) {
                    uint32_t z = __ffs(w) - 1;
                    w &= ~(1u << z); 

                    // Читаем маску и плотность по одному индексу из разных массивов
                    uint8_t child_mask = masks[read_ptr];
                    uint8_t density    = densities[read_ptr];
                    read_ptr++;

                    out_densities[chunk_base_1d + cy * 1024 + cx * 32 + z] = density;

                    if ((child_mask & (1 << 0)) && cx < 31) atomicOr(&smem_wave_out[cy][cx + 1], 1u << z);
                    if ((child_mask & (1 << 1)) && cx > 0)  atomicOr(&smem_wave_out[cy][cx - 1], 1u << z);
                    if ((child_mask & (1 << 2)) && cy < 31) atomicOr(&smem_wave_out[cy + 1][cx], 1u << z);
                    if ((child_mask & (1 << 3)) && cy > 0)  atomicOr(&smem_wave_out[cy - 1][cx], 1u << z);
                    
                    if ((child_mask & (1 << 4)) && z < 31)  reg_z_out[t] |= (1u << (z + 1));
                    if ((child_mask & (1 << 5)) && z > 0)   reg_z_out[t] |= (1u << (z - 1));
                }
            }
        }
        __syncthreads();

        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            uint32_t next_w = smem_wave_out[cy][cx] | reg_z_out[t];
            
            reg_z_out[t] = 0;
            reg_wave_in[t] = next_w;          
            
            smem_wave_in[cy][cx] = next_w;
            smem_wave_out[cy][cx] = 0;              
            
            if (next_w > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();

        active_wave = __syncthreads_count(my_active > 0);
    }
}