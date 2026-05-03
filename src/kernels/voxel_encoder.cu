#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

// ===========================================================================
// PTX ИНТРИНСИКИ И ХЕЛПЕРЫ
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

// Вставляет 'len' бит из 'insert_val' в 'base_val', начиная с позиции 'pos'
__device__ __forceinline__ uint32_t ptx_bfi(uint32_t insert_val, uint32_t base_val, uint32_t pos, uint32_t len) {
    uint32_t res;
    asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(res) : "r"(insert_val), "r"(base_val), "r"(pos), "r"(len));
    return res;
}

// Хелпер: проверяет 4 байта из uint32_t и ставит биты со сдвигом z_base (Векторизация)
__device__ __forceinline__ uint32_t eval_4b(uint32_t val, int z_base) {
    uint32_t mask = 0;
    if (val) { // Быстрый пропуск пустых секторов (воздуха)
        if (val & 0x000000FF) mask |= (1u << (z_base + 0));
        if (val & 0x0000FF00) mask |= (1u << (z_base + 1));
        if (val & 0x00FF0000) mask |= (1u << (z_base + 2));
        if (val & 0xFF000000) mask |= (1u << (z_base + 3));
    }
    return mask;
}

// Хелперы для чтения SMEM соседей
__device__ __forceinline__ uint32_t get_W(int y, int x, const uint32_t W[32][33]) {
    if (x >= 0 && x <= 31 && y >= 0 && y <= 31) return W[y][x];
    return 0;
}

__device__ __forceinline__ uint32_t get_V(int y, int x, const uint32_t G[32][33], const uint32_t V[32][33]) {
    if (x >= 0 && x <= 31 && y >= 0 && y <= 31) return G[y][x] & ~V[y][x];
    return 0;
}

// ===========================================================================
// МЕГАКЕРНЕЛ СЖАТИЯ (The Ultimate Edition: Gather + Vectorized SMEM Cache)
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

    // --- SHARED MEMORY (~44.6 KB / 48 KB limit) ---
    __shared__ uint8_t smem_densities[32768];  // Векторизованный кэш всего чанка (32 KB)
    __shared__ uint32_t smem_geometry[32][33]; // ~4.2 KB
    __shared__ uint32_t smem_visited[32][33];  // ~4.2 KB
    __shared__ uint32_t smem_wave_in[32][33];  // ~4.2 KB
    
    __shared__ uint32_t smem_warp_sums[32]; 
    __shared__ uint32_t smem_chunk_head; 
    __shared__ uint32_t smem_block_payload_count;

    int chunk_base_1d = chunkIdx * 32768;

    // --- 0. ИНИЦИАЛИЗАЦИЯ И ВЕКТОРИЗОВАННАЯ ЗАГРУЗКА ---
    // 1. Грузим чанк из VRAM в SMEM векторами по 16 байт (uint4). Идеальный Coalescing!
    uint4* smem_vec = (uint4*)smem_densities;
    const uint4* gmem_vec = (const uint4*)(&in_densities[chunk_base_1d]);
    for (int i = tid; i < 2048; i += 256) {
        smem_vec[i] = gmem_vec[i];
    }

    // 2. Инициализируем рабочие матрицы
    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        smem_wave_in[cy][cx] = 0;
        smem_visited[cy][cx] = 0;
    }
    if (tid < 32) smem_warp_sums[tid] = 0;
    if (tid == 0) smem_chunk_head = 0;
    
    __syncthreads(); // Ждем завершения загрузки кэша

    // --- 1. ИНЪЕКЦИЯ СИДОВ ---
    int my_seed_count = in_seed_counts[chunkIdx];
    int seed_base = in_seed_offsets[chunkIdx];

    for (int i = tid; i < my_seed_count; i += 256) {
        uint16_t s = in_seeds[seed_base + i];
        int sz = s % 32;          
        int sx = (s / 32) % 32;   
        int sy = s / 1024;        
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
        atomicOr(&smem_visited[sy][sx], (1u << sz));
    }
    __syncthreads();

    // --- 2. ПОСТРОЕНИЕ ГЕОМЕТРИИ (Без Bank Conflicts) ---
    uint32_t reg_geometry[4] = {0};
    uint32_t reg_visited[4] = {0};
    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0}; 
    
    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        uint32_t my_geometry = 0;
        
        // Берем указатель на колонку Z как на массив 128-битных векторов
        uint4* col_ptr = (uint4*)&smem_densities[cy * 1024 + cx * 32];
        
        // Читаем Z(0..15) за 1 инструкцию!
        uint4 v0 = col_ptr[0];
        my_geometry |= eval_4b(v0.x, 0);
        my_geometry |= eval_4b(v0.y, 4);
        my_geometry |= eval_4b(v0.z, 8);
        my_geometry |= eval_4b(v0.w, 12);
        
        // Читаем Z(16..31) за 1 инструкцию!
        uint4 v1 = col_ptr[1];
        my_geometry |= eval_4b(v1.x, 16);
        my_geometry |= eval_4b(v1.y, 20);
        my_geometry |= eval_4b(v1.z, 24);
        my_geometry |= eval_4b(v1.w, 28);
        
        smem_geometry[cy][cx] = my_geometry;
        
        uint32_t my_w = smem_wave_in[cy][cx] & my_geometry;
        uint32_t my_v = smem_visited[cy][cx] & my_geometry;
        
        smem_wave_in[cy][cx] = my_w; 
        smem_visited[cy][cx] = my_v;
        
        reg_geometry[t] = my_geometry;
        reg_wave_in[t] = my_w;
        reg_visited[t] = my_v;
    }
    __syncthreads();

    // --- 3. ЦИКЛ КЛЕТОЧНОГО АВТОМАТА ---
    int active_wave = 1; 
    int num_warps = blockDim.x / 32;

    while (active_wave > 0) 
    {
        // === ПРОХОД 1: Мгновенный Prefix Sum ===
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
            int w_sum = (lane_id < num_warps) ? smem_warp_sums[lane_id] : 0;
            #pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < num_warps) {
                smem_warp_sums[lane_id] = w_sum - ((lane_id < num_warps) ? smem_warp_sums[lane_id] : 0); 
                if (lane_id == num_warps - 1) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        int read_warp_offset = smem_warp_sums[warp_id]; 
        int write_ptr = chunk_base_1d + smem_chunk_head + read_warp_offset + my_warp_offset;

        // === ПРОХОД 2: SENDER (Payloads) + GATHER (Next Wave) ===
        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t]; 
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            uint32_t my_v = reg_geometry[t] & ~reg_visited[t];

            // --- 1. GATHER LOGIC (Читаем волны соседей из SMEM) ---
            uint32_t w_L = get_W(cy, cx - 1, smem_wave_in);
            uint32_t w_R = get_W(cy, cx + 1, smem_wave_in);
            uint32_t w_U = get_W(cy - 1, cx, smem_wave_in);
            uint32_t w_D = get_W(cy + 1, cx, smem_wave_in);

            uint32_t recv_L = w_L & my_v;
            uint32_t recv_R = ptx_and_not_and(w_R, w_L, my_v);
            uint32_t recv_U = ptx_and_not_and(w_U, w_L | w_R, my_v);
            uint32_t recv_D = ptx_and_not_and(w_D, w_L | w_R | w_U, my_v);
            
            uint32_t z_neighbors = w_L | w_R | w_U | w_D;
            uint32_t m4 = ptx_and_not_and(w, z_neighbors >> 1, my_v >> 1);
            uint32_t m5 = ptx_and_not_and(w, (z_neighbors << 1) | (w << 2), my_v << 1);

            if (m4) reg_z_out[t] |= (m4 << 1); 
            if (m5) reg_z_out[t] |= (m5 >> 1); 

            // --- 2. SENDER LOGIC (Генерация Payload) ---
            if (w > 0) {
                // Bounds safety is implicitly guaranteed by get_V() returning 0
                uint32_t v0 = get_V(cy, cx + 1, smem_geometry, smem_visited);
                uint32_t v1 = get_V(cy, cx - 1, smem_geometry, smem_visited);
                uint32_t v2 = get_V(cy + 1, cx, smem_geometry, smem_visited);
                uint32_t v3 = get_V(cy - 1, cx, smem_geometry, smem_visited);

                uint32_t m0 = w & v0;
                uint32_t m1 = ptx_and_not_and(w, get_W(cy, cx - 2, smem_wave_in), v1);
                uint32_t m2 = ptx_and_not_and(w, get_W(cy + 1, cx - 1, smem_wave_in) | get_W(cy + 1, cx + 1, smem_wave_in), v2);
                uint32_t m3 = ptx_and_not_and(w, get_W(cy - 1, cx - 1, smem_wave_in) | get_W(cy - 1, cx + 1, smem_wave_in) | get_W(cy - 2, cx, smem_wave_in), v3);

                uint32_t wave_copy = w;
                while (wave_copy > 0) {
                    uint32_t z = __ffs(wave_copy) - 1;
                    wave_copy &= ~(1u << z); 
                    
                    uint32_t child_mask = 
                        (ptx_bfe_1(m0, z)     ) | (ptx_bfe_1(m1, z) << 1) |
                        (ptx_bfe_1(m2, z) << 2) | (ptx_bfe_1(m3, z) << 3) |
                        (ptx_bfe_1(m4, z) << 4) | (ptx_bfe_1(m5, z) << 5);

                    if (write_ptr < chunk_base_1d + 32768) {
                        // Читаем плотность из сверхбыстрого SMEM кэша!
                        uint32_t d = smem_densities[cy * 1024 + cx * 32 + z];
                        uint16_t payload = (uint16_t)ptx_bfi(d, child_mask, 6, 8);
                        out_temp_payloads[write_ptr++] = payload;
                    }
                }
            }

            // --- 3. ОБНОВЛЕНИЕ ВОЛНЫ (В регистрах) ---
            uint32_t next_w = recv_L | recv_R | recv_U | recv_D | reg_z_out[t];
            reg_z_out[t] = 0; 
            reg_wave_in[t] = next_w;          
            reg_visited[t] |= next_w;
        }

        __syncthreads(); 

        // === ПРОХОД 3: ПУБЛИКАЦИЯ В SMEM ===
        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            
            smem_wave_in[cy][cx] = reg_wave_in[t];
            smem_visited[cy][cx] = reg_visited[t]; 
            
            if (reg_wave_in[t] > 0) my_active = 1;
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
// ХЕЛПЕР: Считаем суммарный размер каждого чанка
// Сетка: Grid((chunkCount + 255) / 256), Block(256)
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
        // [МАГИЯ СКАНА] Добавляем 0 в конец массива. 
        // Алгоритм Exclusive Scan положит сюда итоговую сумму всех элементов!
        out_chunk_sizes[i] = 0; 
    }
}

// ===========================================================================
// ОПТИМИЗИРОВАННЫЙ УПАКОВЩИК (O(1) на блок)
// Сетка: Grid(chunkCount), Block(256)
// ===========================================================================
extern "C" __global__ void pack_bitstream_kernel_optimized(
    uint8_t* out_bitstream,
    const uint16_t* in_seeds,
    const unsigned int* in_seed_counts,
    const unsigned int* in_seed_offsets,
    const uint16_t* in_temp_payloads,
    const unsigned int* in_payload_counts,
    const unsigned int* in_global_offsets, // <- Результат работы твоего скана!
    unsigned int chunkCount)
{
    int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    uint32_t s_count = in_seed_counts[chunkIdx];
    uint32_t p_count = in_payload_counts[chunkIdx];
    
    // Мгновенно получаем глобальное смещение за O(1)! 
    // Никаких циклов и ожидания других блоков.
    uint32_t global_offset = in_global_offsets[chunkIdx];

    size_t headerSize = 16; 
    size_t tocSize = chunkCount * 20; 

    // Только 0-й поток нулевого блока пишет глобальный заголовок файла
    if (chunkIdx == 0 && tid == 0) {
        uint32_t* header = (uint32_t*)out_bitstream;
        header[0] = chunkCount;
        
        // Забираем общий размер из самой последней ячейки массива оффсетов
        uint32_t total_elements = in_global_offsets[chunkCount]; 
        header[1] = headerSize + tocSize + (total_elements * sizeof(uint16_t));
    }

    // 0-й поток каждого блока пишет TOC (Table of Contents) для своего чанка
    if (tid == 0) {
        uint32_t* toc_ptr = (uint32_t*)(out_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx; 
        toc_ptr[1] = 0;        
        toc_ptr[2] = 0;        
        
        uint32_t data_words_start = (headerSize + tocSize) / 2;
        toc_ptr[3] = (data_words_start + global_offset) * 2; 
        
        uint16_t* toc_counts = (uint16_t*)(&toc_ptr[4]);
        toc_counts[0] = s_count;
        toc_counts[1] = p_count;
    }

    // Обязательный барьер, чтобы гарантировать, что заголовки записаны
    __syncthreads(); 

    // Пишем данные. 256 потоков коалесцированно (сплошным блоком) 
    // перекидывают сиды и пейлоады из временных буферов в финальный битстрим.
    uint16_t* final_data = (uint16_t*)(out_bitstream + headerSize + tocSize);
    
    uint32_t s_offset = in_seed_offsets[chunkIdx];
    for (int i = tid; i < s_count; i += blockDim.x) {
        final_data[global_offset + i] = in_seeds[s_offset + i];
    }
    
    uint32_t p_src_base = chunkIdx * 32768;
    for (int i = tid; i < p_count; i += blockDim.x) {
        final_data[global_offset + s_count + i] = in_temp_payloads[p_src_base + i];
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