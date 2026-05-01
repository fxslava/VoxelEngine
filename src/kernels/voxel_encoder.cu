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
// ХЕЛПЕРЫ ДЛЯ ЧТЕНИЯ SMEM СОСЕДЕЙ (Безопасность границ)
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
// МЕГАКЕРНЕЛ СЖАТИЯ (Tiled 256 + SWAR + PTX Intrinsics + Register Cache)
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

        int sz = s % 32;          // Z
        int sx = (s / 32) % 32;   // X
        int sy = s / 1024;        // Y

        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
        atomicOr(&smem_visited[sy][sx], (1u << sz));
    }

    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    // --- 2. ЗАГРУЗКА И КЭШИРОВАНИЕ В РЕГИСТРЫ ---
    uint32_t density_packed[4][8] = {0}; 
    
    // Наши новые 16 регистров для отвязки от Shared Memory!
    uint32_t reg_geometry[4] = {0};
    uint32_t reg_visited[4] = {0};
    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0}; // Накопитель Z-сдвигов
    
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
        
        // Маскируем сиды и записываем в SMEM для соседей
        smem_geometry[cy][cx] = my_geometry;
        uint32_t my_w = smem_wave_in[cy][cx] & my_geometry;
        uint32_t my_v = smem_visited[cy][cx] & my_geometry;
        
        smem_wave_in[cy][cx] = my_w; 
        smem_visited[cy][cx] = my_v;
        
        // Забираем финальные значения в личные регистры
        reg_geometry[t] = my_geometry;
        reg_wave_in[t] = my_w;
        reg_visited[t] = my_v;
    }
    __syncthreads();

    // --- 3. ЦИКЛ КЛЕТОЧНОГО АВТОМАТА ---
    int active_wave = 1; 

    while (active_wave > 0) 
    {
        // === ПРОХОД 1: Мгновенный Prefix Sum (Чтение из регистров!) ===
        int my_payload_count = 0;
        for (int t = 0; t < 4; ++t) {
            my_payload_count += __popc(reg_wave_in[t]); // SMEM больше не нужен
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
            uint32_t w = reg_wave_in[t]; // Читаем свою волну из регистра!
            
            if (w > 0) {
                int cx = tx + TILE_X[t];
                int cy = ty + TILE_Y[t];
                
                // Соседей читаем из SMEM
                uint32_t v0   = get_V(cy, cx + 1, smem_geometry, smem_visited);
                uint32_t v1   = get_V(cy, cx - 1, smem_geometry, smem_visited);
                uint32_t v2   = get_V(cy + 1, cx, smem_geometry, smem_visited);
                uint32_t v3   = get_V(cy - 1, cx, smem_geometry, smem_visited);
                
                // Себя вычисляем мгновенно в регистрах!
                uint32_t v4_5 = reg_geometry[t] & ~reg_visited[t];

                uint32_t z_neighbors = get_W(cy, cx-1, smem_wave_in) | get_W(cy, cx+1, smem_wave_in) | 
                                       get_W(cy-1, cx, smem_wave_in) | get_W(cy+1, cx, smem_wave_in);

                // SWAR Логика захвата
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

                // X/Y соседям отправляем атомарно в их почтовые ящики (SMEM)
                if (m0) atomicOr(&smem_wave_out[cy][cx + 1], m0);
                if (m1) atomicOr(&smem_wave_out[cy][cx - 1], m1);
                if (m2) atomicOr(&smem_wave_out[cy + 1][cx], m2);
                if (m3) atomicOr(&smem_wave_out[cy - 1][cx], m3);
                
                // Внутренние Z-сдвиги копим в СВОИХ регистрах (без атомиков!)
                if (m4) reg_z_out[t] |= (m4 << 1); 
                if (m5) reg_z_out[t] |= (m5 >> 1); 

                // Генерация Payload
                uint32_t wave_copy = w;
                while (wave_copy > 0) {
                    uint32_t z = __ffs(wave_copy) - 1;
                    wave_copy &= ~(1u << z); 
                    
                    uint32_t child_mask = 
                        (ptx_bfe_1(m0, z)     ) |
                        (ptx_bfe_1(m1, z) << 1) |
                        (ptx_bfe_1(m2, z) << 2) |
                        (ptx_bfe_1(m3, z) << 3) |
                        (ptx_bfe_1(m4, z) << 4) |
                        (ptx_bfe_1(m5, z) << 5);

                    if (write_ptr < chunk_base_1d + 32768) {
                        uint32_t d = ptx_bfe_8(density_packed[t][z / 4], z & 3);
                        uint16_t payload = (uint16_t)ptx_bfi(d, child_mask, 6, 8);
                        out_temp_payloads[write_ptr++] = payload;
                    }
                }
            }
        }
        
        __syncthreads(); // Ожидаем, пока все разложат почту

        // === ПРОХОД 3: Свап буферов (Регистры <-> SMEM) ===
        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            // Сшиваем: то, что прислали соседи (SMEM) + наши собственные Z-шаги (Reg)
            uint32_t next_w = smem_wave_out[cy][cx] | reg_z_out[t];
            
            // Обновляем локальные регистры
            reg_z_out[t] = 0; 
            reg_wave_in[t] = next_w;          
            reg_visited[t] |= next_w;         
            
            // Публикуем в SMEM, чтобы соседи могли нас прочитать на следующей итерации
            smem_wave_in[cy][cx] = next_w;
            smem_visited[cy][cx] = reg_visited[t];
            
            // Очищаем почтовый ящик
            smem_wave_out[cy][cx] = 0;              
            
            if (next_w > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();

        active_wave = __syncthreads_count(my_active > 0);
    }

    if (tid == 0) out_payload_counts[chunkIdx] = smem_chunk_head;
}

// ===========================================================================
// Упаковщик (остался без изменений)
// ===========================================================================
extern "C" __global__ void pack_bitstream_kernel(
    uint8_t* out_bitstream,
    const uint16_t* in_seeds,
    const uint32_t* in_seed_counts,
    const uint32_t* in_seed_offsets,
    const uint16_t* in_temp_payloads,
    const uint32_t* in_payload_counts,
    const void* chunk_coords, 
    uint32_t chunkCount)
{
    int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ uint32_t smem_chunk_global_offset;
    
    if (tid == 0) {
        uint32_t offset = 0;
        for (int i = 0; i < chunkIdx; ++i) {
            offset += in_seed_counts[i] + in_payload_counts[i];
        }
        smem_chunk_global_offset = offset;

        size_t headerSize = 16; 
        size_t tocSize = chunkCount * 20; 

        if (chunkIdx == 0) {
            uint32_t* header = (uint32_t*)out_bitstream;
            header[0] = chunkCount;
            uint32_t total_elements = 0;
            for (int i = 0; i < chunkCount; ++i) {
                total_elements += in_seed_counts[i] + in_payload_counts[i];
            }
            header[1] = headerSize + tocSize + (total_elements * sizeof(uint16_t));
        }

        uint32_t* toc_ptr = (uint32_t*)(out_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx; 
        toc_ptr[1] = 0;        
        toc_ptr[2] = 0;        
        
        uint32_t data_words_start = (headerSize + tocSize) / 2;
        toc_ptr[3] = (data_words_start + offset) * 2; 
        
        uint16_t* toc_counts = (uint16_t*)(&toc_ptr[4]);
        toc_counts[0] = in_seed_counts[chunkIdx];
        toc_counts[1] = in_payload_counts[chunkIdx];
    }
    __syncthreads();

    size_t headerSize = 16;
    size_t tocSize = chunkCount * 20;
    uint16_t* final_data = (uint16_t*)(out_bitstream + headerSize + tocSize);
    
    uint32_t global_base = smem_chunk_global_offset;
    
    uint32_t s_count = in_seed_counts[chunkIdx];
    uint32_t s_offset = in_seed_offsets[chunkIdx];
    for (int i = tid; i < s_count; i += blockDim.x) {
        final_data[global_base + i] = in_seeds[s_offset + i];
    }
    
    uint32_t p_count = in_payload_counts[chunkIdx];
    uint32_t p_src_base = chunkIdx * 32768;
    for (int i = tid; i < p_count; i += blockDim.x) {
        final_data[global_base + s_count + i] = in_temp_payloads[p_src_base + i];
    }
}

// ===========================================================================
// МЕГАКЕРНЕЛ РАСПАКОВКИ (GPU Decoder)
// Сетка: Grid(chunkCount), Block(256)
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

    // --- SHARED MEMORY ---
    __shared__ uint32_t smem_wave_in[32][33];  
    __shared__ uint32_t smem_wave_out[32][33]; 
    __shared__ uint32_t smem_warp_sums[32]; 
    __shared__ uint32_t smem_chunk_head; 
    __shared__ uint32_t smem_block_payload_count;

    // --- 0. ИНИЦИАЛИЗАЦИЯ ---
    for (int t = 0; t < 4; ++t) {
        smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_wave_out[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
    }
    if (tid < 32) smem_warp_sums[tid] = 0;
    __syncthreads();

    // --- 1. ПАРСИНГ ЗАГОЛОВКОВ (Без C++ структур, чистая арифметика указателей) ---
    const uint32_t* header = (const uint32_t*)in_bitstream;
    uint32_t chunkCount = header[0];
    if (chunkIdx >= chunkCount || chunkIdx >= expectedChunkCount) return;

    // Смещение до TOC конкретного чанка (Заголовок 16 байт + размер TOC Entry 20 байт)
    const uint32_t* toc = (const uint32_t*)(in_bitstream + 16 + chunkIdx * 20);
    uint32_t data_offset_bytes = toc[3];
    uint32_t counts = toc[4]; 
    uint32_t seed_count = counts & 0xFFFF;       // Младшие 16 бит
    uint32_t payload_count = counts >> 16;       // Старшие 16 бит

    // Если этот чанк был полностью пустой (воздух), выходим
    if (seed_count == 0 && payload_count == 0) return;

    // Указатели на данные чанка
    const uint16_t* chunk_data = (const uint16_t*)(in_bitstream + data_offset_bytes);
    const uint16_t* seeds = chunk_data;
    const uint16_t* payloads = chunk_data + seed_count;

    // --- 2. ИНЪЕКЦИЯ СИДОВ ---
    for (int i = tid; i < seed_count; i += 256) {
        uint16_t s = seeds[i];
        int sz = s % 32;          
        int sx = (s / 32) % 32;   
        int sy = s / 1024;        
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
    }

    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    // Загружаем начальную волну в регистры
    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0};
    for (int t = 0; t < 4; ++t) {
        reg_wave_in[t] = smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]];
    }

    // --- 3. ЦИКЛ ДЕКОДИРОВАНИЯ ---
    int active_wave = 1;
    int chunk_base_1d = chunkIdx * 32768;

    while (active_wave > 0) 
    {
        // === ПРОХОД 1: Мгновенный Prefix Sum для чтения Payloads ===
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

        // Смещение в массиве payloads для ТЕКУЩЕГО потока
        int read_ptr = smem_chunk_head + smem_warp_sums[warp_id] + my_warp_offset;

        // === ПРОХОД 2: Распаковка и запись в VRAM ===
        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t];
            
            if (w > 0) {
                int cx = tx + TILE_X[t];
                int cy = ty + TILE_Y[t];
                
                while (w > 0) {
                    uint32_t z = __ffs(w) - 1;
                    w &= ~(1u << z); 

                    // 1. Читаем Payload
                    uint16_t p = payloads[read_ptr++];
                    uint8_t child_mask = p & 0x3F;
                    uint8_t density = p >> 6;

                    // 2. Ставим воксель в глобальную VRAM (БЕЗ АТОМИКОВ, прямая запись!)
                    out_densities[chunk_base_1d + cy * 1024 + cx * 32 + z] = density;

                    // 3. Раскрываем маску детей
                    // X/Y отправляем соседям в SMEM
                    if ((child_mask & (1 << 0)) && cx < 31) atomicOr(&smem_wave_out[cy][cx + 1], 1u << z);
                    if ((child_mask & (1 << 1)) && cx > 0)  atomicOr(&smem_wave_out[cy][cx - 1], 1u << z);
                    if ((child_mask & (1 << 2)) && cy < 31) atomicOr(&smem_wave_out[cy + 1][cx], 1u << z);
                    if ((child_mask & (1 << 3)) && cy > 0)  atomicOr(&smem_wave_out[cy - 1][cx], 1u << z);
                    
                    // Внутренние Z-шаги оставляем себе в регистрах (как мы делали в оптимизированном энкодере)
                    if ((child_mask & (1 << 4)) && z < 31)  reg_z_out[t] |= (1u << (z + 1));
                    if ((child_mask & (1 << 5)) && z > 0)   reg_z_out[t] |= (1u << (z - 1));
                }
            }
        }
        __syncthreads();

        // === ПРОХОД 3: Свап буферов ===
        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            uint32_t next_w = smem_wave_out[cy][cx] | reg_z_out[t];
            
            reg_z_out[t] = 0;
            reg_wave_in[t] = next_w;          
            
            // В декодере нам не нужен массив smem_visited! 
            // Мы просто пушим волну для следующей итерации
            smem_wave_in[cy][cx] = next_w;
            smem_wave_out[cy][cx] = 0;              
            
            if (next_w > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();

        active_wave = __syncthreads_count(my_active > 0);
    }
}