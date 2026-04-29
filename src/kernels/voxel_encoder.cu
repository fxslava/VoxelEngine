#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

// ===========================================================================
// PTX ИНТРИНСИКИ (Для обхода ограничений компилятора)
// ===========================================================================

// Выполняет логику: (A & ~B & C) за 1 такт. LUT = 0x20
__device__ __forceinline__ uint32_t ptx_and_not_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0x20;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

// Извлекает 1 бит из src_reg по динамическому индексу pos_reg
__device__ __forceinline__ uint32_t ptx_bfe_1(uint32_t src_reg, uint32_t pos_reg) {
    uint32_t bit;
    asm("bfe.u32 %0, %1, %2, 1;" : "=r"(bit) : "r"(src_reg), "r"(pos_reg));
    return bit;
}

// Извлекает 8 бит (1 байт) из src_reg по индексу байта byte_idx (0-3)
__device__ __forceinline__ uint32_t ptx_bfe_8(uint32_t src_reg, uint32_t byte_idx) {
    uint32_t res;
    uint32_t bit_pos = byte_idx << 3; 
    asm("bfe.u32 %0, %1, %2, 8;" : "=r"(res) : "r"(src_reg), "r"(bit_pos));
    return res;
}

// Вставляет 'len' бит из 'insert_val' в 'base_val', начиная с позиции 'pos'
__device__ __forceinline__ uint32_t ptx_bfi(uint32_t insert_val, uint32_t base_val, uint32_t pos, uint32_t len) {
    uint32_t res;
    asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(res) : "r"(insert_val), "r"(base_val), "r"(pos), "r"(len));
    return res;
}

// ===========================================================================
// ХЕЛПЕРЫ ДЛЯ ЧТЕНИЯ SMEM (Безопасность границ)
// ===========================================================================
__device__ __forceinline__ uint32_t get_W(int y, int x, const uint32_t W[32][33]) {
    if (x >= 0 && x <= 31 && y >= 0 && y <= 31) return W[y][x];
    return 0;
}

__device__ __forceinline__ uint32_t get_V(int y, int x, const uint32_t G[32][33], const uint32_t V[32][33]) {
    if (x >= 0 && x <= 31 && y >= 0 && y <= 31) return G[y][x] & ~V[y][x];
    return 0;
}

// ===========================================================================
// МЕГАКЕРНЕЛ СЖАТИЯ (Tiled 256 + SWAR + PTX Intrinsics)
// Сетка: Grid(chunkCount), Block(256)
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

    // --- SHARED MEMORY (~16.8 KB) ---
    __shared__ uint32_t smem_geometry[32][33];
    __shared__ uint32_t smem_visited[32][33];
    __shared__ uint32_t smem_wave_in[32][33];  
    __shared__ uint32_t smem_wave_out[32][33]; 
    
    __shared__ uint32_t smem_warp_sums[32]; 
    __shared__ uint32_t smem_chunk_head; 
    __shared__ uint32_t smem_block_payload_count;

    // --- 0. ИНИЦИАЛИЗАЦИЯ SMEM ---
    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        smem_wave_in[cy][cx] = 0;
        smem_wave_out[cy][cx] = 0;
        smem_visited[cy][cx] = 0;
    }
    if (tid < 32) smem_warp_sums[tid] = 0;
    __syncthreads();

    // --- 1. ИНЪЕКЦИЯ СИДОВ ---
    int my_seed_count = in_seed_counts[chunkIdx];
    int seed_base = in_seed_offsets[chunkIdx];
    int chunk_base_1d = chunkIdx * 32768;

    for (int i = tid; i < my_seed_count; i += 256) {
        uint16_t s = in_seeds[seed_base + i];

        // ИСПРАВЛЕННОЕ ИЗВЛЕЧЕНИЕ ОСЕЙ!
        int sz = s % 32;          // Самый быстрый индекс (z)
        int sx = (s / 32) % 32;   // Средний индекс (x)
        int sy = s / 1024;        // Самый медленный индекс (y)

        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
        atomicOr(&smem_visited[sy][sx], (1u << sz));
    }

    if (tid == 0) smem_chunk_head = 0; // ИЗМЕНИТЬ my_seed_count на 0 !!!
    __syncthreads();

    // --- 2. ЗАГРУЗКА ПЛОТНОСТЕЙ И ГЕОМЕТРИИ (BFI Optimization) ---
    uint32_t density_packed[4][8] = {0}; 
    
    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        uint32_t my_geometry = 0;
        
        int base_idx = chunk_base_1d + cy * 1024 + cx * 32;
        for (int z = 0; z < 32; ++z) {
            uint8_t d = in_densities[base_idx + z]; 
            if (d > 0) {
                my_geometry |= (1u << z);
                uint32_t bit_pos = (z & 3) << 3; 
                density_packed[t][z / 4] = ptx_bfi(d, density_packed[t][z / 4], bit_pos, 8);
            }
        }
        smem_geometry[cy][cx] = my_geometry;
        smem_wave_in[cy][cx] &= my_geometry; 
        smem_visited[cy][cx] &= my_geometry;
    }
    __syncthreads();

    // --- 3. ЦИКЛ КЛЕТОЧНОГО АВТОМАТА ---
    int active_wave = 1; 

    while (active_wave > 0) 
    {
        // === ПРОХОД 1: Мгновенный Prefix Sum ===
        int my_payload_count = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            my_payload_count += __popc(smem_wave_in[cy][cx]);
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

        int my_block_offset = smem_warp_sums[warp_id] + my_warp_offset;
        int write_ptr = chunk_base_1d + smem_chunk_head + my_block_offset;

        // === ПРОХОД 2: SWAR Tie-Breaker + LOP3/BFE/BFI ===
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            uint32_t w = smem_wave_in[cy][cx];
            
            if (w > 0) {
                // Валидные таргеты (Geometry & ~Visited)
                uint32_t v0   = get_V(cy, cx + 1, smem_geometry, smem_visited);
                uint32_t v1   = get_V(cy, cx - 1, smem_geometry, smem_visited);
                uint32_t v2   = get_V(cy + 1, cx, smem_geometry, smem_visited);
                uint32_t v3   = get_V(cy - 1, cx, smem_geometry, smem_visited);
                uint32_t v4_5 = get_V(cy, cx, smem_geometry, smem_visited);

                // Соседи для разрешения Z-конфликтов
                uint32_t z_neighbors = get_W(cy, cx-1, smem_wave_in) | get_W(cy, cx+1, smem_wave_in) | 
                                       get_W(cy-1, cx, smem_wave_in) | get_W(cy+1, cx, smem_wave_in);

                // Вычисление масок захвата детей (SWAR + lop3.b32)
                uint32_t m0 = w & v0;
                
                uint32_t b1 = get_W(cy, cx - 2, smem_wave_in);
                uint32_t m1 = ptx_and_not_and(w, b1, v1);
                
                uint32_t b2 = get_W(cy + 1, cx - 1, smem_wave_in) | get_W(cy + 1, cx + 1, smem_wave_in);
                uint32_t m2 = ptx_and_not_and(w, b2, v2);
                
                uint32_t b3 = get_W(cy - 1, cx - 1, smem_wave_in) | get_W(cy - 1, cx + 1, smem_wave_in) | get_W(cy - 2, cx, smem_wave_in);
                uint32_t m3 = ptx_and_not_and(w, b3, v3);
                
                uint32_t b4 = z_neighbors >> 1;
                uint32_t c4 = v4_5 >> 1;
                uint32_t m4 = ptx_and_not_and(w, b4, c4);
                
                uint32_t b5 = (z_neighbors << 1) | (w << 2);
                uint32_t c5 = v4_5 << 1;
                uint32_t m5 = ptx_and_not_and(w, b5, c5);

                // Запись успешных захватов в следующую волну
                if (m0) atomicOr(&smem_wave_out[cy][cx + 1], m0);
                if (m1) atomicOr(&smem_wave_out[cy][cx - 1], m1);
                if (m2) atomicOr(&smem_wave_out[cy + 1][cx], m2);
                if (m3) atomicOr(&smem_wave_out[cy - 1][cx], m3);
                if (m4) atomicOr(&smem_wave_out[cy][cx], m4 << 1); 
                if (m5) atomicOr(&smem_wave_out[cy][cx], m5 >> 1); 

                // Генерация Payload (bfe.u32 + bfi.b32)
                uint32_t wave_copy = w;
                while (wave_copy > 0) {
                    uint32_t z = __ffs(wave_copy) - 1;
                    wave_copy &= ~(1u << z); 
                    
                    // Параллельная экстракция битов направлений
                    uint32_t child_mask = 
                        (ptx_bfe_1(m0, z)     ) |
                        (ptx_bfe_1(m1, z) << 1) |
                        (ptx_bfe_1(m2, z) << 2) |
                        (ptx_bfe_1(m3, z) << 3) |
                        (ptx_bfe_1(m4, z) << 4) |
                        (ptx_bfe_1(m5, z) << 5);

                    if (write_ptr < chunk_base_1d + 32768) {
                        // Извлекаем плотность и вбиваем ее в маску за 1 такт!
                        uint32_t d = ptx_bfe_8(density_packed[t][z / 4], z & 3);
                        uint16_t payload = (uint16_t)ptx_bfi(d, child_mask, 6, 8);
                        
                        out_temp_payloads[write_ptr++] = payload;
                    }
                }
            }
        }
        
        __syncthreads();

        // === ПРОХОД 3: Свап буферов ===
        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            uint32_t next_w = smem_wave_out[cy][cx];
            
            smem_wave_in[cy][cx] = next_w;          
            smem_visited[cy][cx] |= next_w;         
            smem_wave_out[cy][cx] = 0;              
            
            if (next_w > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();

        active_wave = __syncthreads_count(my_active > 0);
    }

    if (tid == 0) out_payload_counts[chunkIdx] = smem_chunk_head;
}

extern "C" __global__ void pack_bitstream_kernel(
    uint8_t* out_bitstream,
    const uint16_t* in_seeds,
    const uint32_t* in_seed_counts,
    const uint32_t* in_seed_offsets,
    const uint16_t* in_temp_payloads,
    const uint32_t* in_payload_counts,
    const void* chunk_coords, // Опционально
    uint32_t chunkCount)
{
    // Один блок обрабатывает сборку одного чанка
    int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    // --- 1. Нулевой поток блока считает смещения и пишет TOC ---
    __shared__ uint32_t smem_chunk_global_offset;
    
    if (tid == 0) {
        // Считаем смещение для текущего чанка
        uint32_t offset = 0;
        for (int i = 0; i < chunkIdx; ++i) {
            offset += in_seed_counts[i] + in_payload_counts[i];
        }
        smem_chunk_global_offset = offset;

        size_t headerSize = 16; // sizeof(VoxelBitstreamHeader)
        size_t tocSize = chunkCount * 20; // sizeof(VoxelChunkTOCEntry)

        // Заполняем Глобальный Заголовок (только поток 0 чанка 0)
        if (chunkIdx == 0) {
            uint32_t* header = (uint32_t*)out_bitstream;
            header[0] = chunkCount;
            
            // Считаем полное количество элементов во всех чанках
            uint32_t total_elements = 0;
            for (int i = 0; i < chunkCount; ++i) {
                total_elements += in_seed_counts[i] + in_payload_counts[i];
            }
            
            // Записываем точный итоговый размер в байтах!
            header[1] = headerSize + tocSize + (total_elements * sizeof(uint16_t));
        }

        // Пишем TOC (Table of Contents) для текущего чанка
        uint32_t* toc_ptr = (uint32_t*)(out_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx; // x (заглушка)
        toc_ptr[1] = 0;        // y
        toc_ptr[2] = 0;        // z
        
        // Указатель на начало данных в словах (uint16_t)
        uint32_t data_words_start = (headerSize + tocSize) / 2;
        toc_ptr[3] = (data_words_start + offset) * 2; // offset in bytes
        
        uint16_t* toc_counts = (uint16_t*)(&toc_ptr[4]);
        toc_counts[0] = in_seed_counts[chunkIdx];
        toc_counts[1] = in_payload_counts[chunkIdx];
    }
    __syncthreads();

    // --- 2. Параллельное копирование Сидов и Payload-ов ---
    size_t headerSize = 16;
    size_t tocSize = chunkCount * 20;
    uint16_t* final_data = (uint16_t*)(out_bitstream + headerSize + tocSize);
    
    uint32_t global_base = smem_chunk_global_offset;
    
    // Копируем сиды
    uint32_t s_count = in_seed_counts[chunkIdx];
    uint32_t s_offset = in_seed_offsets[chunkIdx];
    for (int i = tid; i < s_count; i += blockDim.x) {
        final_data[global_base + i] = in_seeds[s_offset + i];
    }
    
    // Копируем Payloads
    uint32_t p_count = in_payload_counts[chunkIdx];
    uint32_t p_src_base = chunkIdx * 32768;
    for (int i = tid; i < p_count; i += blockDim.x) {
        final_data[global_base + s_count + i] = in_temp_payloads[p_src_base + i];
    }
}