#pragma once
#include <vector>
#include <cstdint>
#include <algorithm>

namespace compute::cpu {

struct VoxelChunkTOCEntry {
    uint32_t chunkX, chunkY, chunkZ, dataOffset;
    uint16_t seedCount, totalElements;
};

struct VoxelBitstreamHeader {
    uint32_t chunkCount, totalSizeBytes, reserved[2];
};

class CpuVoxelEncoder {
    static constexpr int CHUNK_SIZE = 32;
    static constexpr int VOXELS_PER_CHUNK = 32768;

    // Кроссплатформенный аналог __ffs / __builtin_ctz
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

    // Хелперы для безопасного чтения масок (Точная копия GPU)
    static inline uint32_t get_W(int y, int x, const uint32_t W[32][32]) {
        if (x >= 0 && x < 32 && y >= 0 && y < 32) return W[y][x];
        return 0;
    }

    static inline uint32_t get_V(int y, int x, const uint32_t G[32][32], const uint32_t V[32][32]) {
        if (x >= 0 && x < 32 && y >= 0 && y < 32) return G[y][x] & ~V[y][x];
        return 0;
    }

public:
    // Измененная сигнатура: теперь энкодер принимает заранее найденные сиды
    static void compressBatch(
        const std::vector<uint8_t>& densities, 
        const std::vector<std::vector<uint16_t>>& all_seeds,
        uint32_t chunkCount, 
        std::vector<uint8_t>& outBitstream) 
    {
        std::vector<std::vector<uint16_t>> all_payloads(chunkCount);
        
        for (uint32_t c = 0; c < chunkCount; ++c) {
            const uint8_t* chunk_densities = &densities[c * VOXELS_PER_CHUNK];
            const auto& seeds = all_seeds[c];

            uint32_t geometry[32][32] = {0};
            uint32_t visited[32][32] = {0};
            uint32_t wave_in[32][32] = {0};
            uint32_t wave_out[32][32] = {0};

            // --- 1. ЗАГРУЗКА ПЛОТНОСТЕЙ ---
            // Внимание: Сохраняем 1D развертку как в GPU (z - непрерывен)
            for (int cy = 0; cy < 32; ++cy) {
                for (int cx = 0; cx < 32; ++cx) {
                    uint32_t my_geom = 0;
                    int base_idx = cy * 1024 + cx * 32;
                    for (int z = 0; z < 32; ++z) {
                        if (chunk_densities[base_idx + z] > 0) {
                            my_geom |= (1u << z);
                        }
                    }
                    geometry[cy][cx] = my_geom;
                }
            }

            // --- 2. ИНЪЕКЦИЯ СИДОВ ---
            for (uint16_t s : seeds) {
                int sx = s % 32;
                int sy = (s / 32) % 32;
                int sz = s / 1024;
                wave_in[sy][sx] |= (1u << sz);
                visited[sy][sx] |= (1u << sz);
            }

            for (int cy = 0; cy < 32; ++cy) {
		        for (int cx = 0; cx < 32; ++cx) {
		            wave_in[cy][cx] &= geometry[cy][cx];
		            visited[cy][cx] &= geometry[cy][cx];
		        }
		    }

            // --- 3. ЦИКЛ КЛЕТОЧНОГО АВТОМАТА (SWAR Edition) ---
            std::vector<uint16_t> payloads;
            int active_wave = 1;

            const int TILE_X[4] = {0, 16, 0, 16};
            const int TILE_Y[4] = {0, 0, 16, 16};

            while (active_wave > 0) {
                
                // Чтобы порядок записи Payload'ов совпал с GPU, мы ОБЯЗАНЫ 
                // итерироваться строго по паттерну запуска 256 потоков (Тайлинг 16x16)
                for (int tid = 0; tid < 256; ++tid) {
                    int tx = tid % 16;
                    int ty = tid / 16;
                    
                    for (int t = 0; t < 4; ++t) {
                        int cx = tx + TILE_X[t];
                        int cy = ty + TILE_Y[t];
                        uint32_t w = wave_in[cy][cx];
                        
                        if (w > 0) {
                            // Идентичная логика валидации соседей
                            uint32_t v0   = get_V(cy, cx + 1, geometry, visited);
                            uint32_t v1   = get_V(cy, cx - 1, geometry, visited);
                            uint32_t v2   = get_V(cy + 1, cx, geometry, visited);
                            uint32_t v3   = get_V(cy - 1, cx, geometry, visited);
                            uint32_t v4_5 = get_V(cy, cx, geometry, visited);

                            uint32_t z_neighbors = get_W(cy, cx-1, wave_in) | get_W(cy, cx+1, wave_in) | 
                                                   get_W(cy-1, cx, wave_in) | get_W(cy+1, cx, wave_in);

                            // SWAR Вычисление масок захвата
                            uint32_t m0 = w & v0;
                            uint32_t m1 = w & ~get_W(cy, cx - 2, wave_in) & v1;
                            uint32_t m2 = w & ~(get_W(cy + 1, cx - 1, wave_in) | get_W(cy + 1, cx + 1, wave_in)) & v2;
                            uint32_t m3 = w & ~(get_W(cy - 1, cx - 1, wave_in) | get_W(cy - 1, cx + 1, wave_in) | get_W(cy - 2, cx, wave_in)) & v3;
                            uint32_t m4 = w & ~(z_neighbors >> 1) & (v4_5 >> 1);
                            uint32_t m5 = w & ~(z_neighbors << 1) & ~(w << 2) & (v4_5 << 1);

                            // Запись захватов в wave_out
                            if (m0) wave_out[cy][cx + 1] |= m0;
                            if (m1) wave_out[cy][cx - 1] |= m1;
                            if (m2) wave_out[cy + 1][cx] |= m2;
                            if (m3) wave_out[cy - 1][cx] |= m3;
                            if (m4) wave_out[cy][cx] |= (m4 << 1);
                            if (m5) wave_out[cy][cx] |= (m5 >> 1);

                            // Сборка Payloads (Полностью эквивалентно __ffs, bfe, bfi)
                            uint32_t wave_copy = w;
                            while (wave_copy > 0) {
                                int z = countr_zero(wave_copy);
                                wave_copy &= ~(1u << z);

                                uint16_t child_mask = 0;
                                child_mask |= ((m0 >> z) & 1) << 0;
                                child_mask |= ((m1 >> z) & 1) << 1;
                                child_mask |= ((m2 >> z) & 1) << 2;
                                child_mask |= ((m3 >> z) & 1) << 3;
                                child_mask |= ((m4 >> z) & 1) << 4;
                                child_mask |= ((m5 >> z) & 1) << 5;

                                uint8_t d = chunk_densities[cy * 1024 + cx * 32 + z];
                                payloads.push_back((child_mask & 0x3F) | (static_cast<uint16_t>(d) << 6));
                            }
                        }
                    }
                }

                // --- ПРОХОД 3: Свап буферов (Имитация __syncthreads) ---
                active_wave = 0;
                for (int cy = 0; cy < 32; ++cy) {
                    for (int cx = 0; cx < 32; ++cx) {
                        uint32_t next_w = wave_out[cy][cx];
                        wave_in[cy][cx] = next_w;
                        visited[cy][cx] |= next_w;
                        wave_out[cy][cx] = 0;
                        
                        if (next_w > 0) active_wave = 1;
                    }
                }
            }
            all_payloads[c] = payloads;
        }

        // --- ФАЗА СБОРКИ БИНАРНИКА (Без изменений) ---
        uint32_t totalElements = 0;
        for (uint32_t c = 0; c < chunkCount; ++c) {
            totalElements += all_seeds[c].size() + all_payloads[c].size(); // Добавили сиды!
        }

        size_t headerSize = sizeof(VoxelBitstreamHeader);
        size_t tocSize = chunkCount * sizeof(VoxelChunkTOCEntry);
        // Обрати внимание: сиды теперь не пишутся в сам бинарник Payload-ов
        size_t totalBytes = headerSize + tocSize + (totalElements * sizeof(uint16_t));
        outBitstream.resize(totalBytes, 0);

        VoxelBitstreamHeader* header = reinterpret_cast<VoxelBitstreamHeader*>(outBitstream.data());
        header->chunkCount = chunkCount;
        header->totalSizeBytes = totalBytes;

        VoxelChunkTOCEntry* toc = reinterpret_cast<VoxelChunkTOCEntry*>(outBitstream.data() + headerSize);
        uint16_t* dataPtr = reinterpret_cast<uint16_t*>(outBitstream.data() + headerSize + tocSize);
        
        uint32_t currentOffsetWords = 0;
        for (uint32_t c = 0; c < chunkCount; ++c) {
            toc[c].chunkX = c; toc[c].chunkY = 0; toc[c].chunkZ = 0;
            toc[c].dataOffset = headerSize + tocSize + (currentOffsetWords * sizeof(uint16_t));
            toc[c].seedCount = all_seeds[c].size(); 
            toc[c].totalElements = all_payloads[c].size();

            std::copy(all_seeds[c].begin(), all_seeds[c].end(), dataPtr + currentOffsetWords);
			currentOffsetWords += all_seeds[c].size();

            std::copy(all_payloads[c].begin(), all_payloads[c].end(), dataPtr + currentOffsetWords);
            currentOffsetWords += all_payloads[c].size();
        }
    }
};

} // namespace compute::cpu