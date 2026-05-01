#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace test_utils {

// ===========================================================================
// ГЕНЕРАТОРЫ ТОПОЛОГИИ ДЛЯ ТЕСТОВ И БЕНЧМАРКОВ
// ===========================================================================

// 1. Генерация 2.5D ландшафта (Строгое 6-связное многообразие)
inline void generateHeightmapChunk(int offsetX, int offsetY, std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int seedZ = -1;

    // Лямбда для вычисления высоты
    auto getHeight = [&](int px, int py) -> int {
        float gx = offsetX * 32.0f + px;
        float gy = offsetY * 32.0f + py;

        float h = std::sin(gx * 0.1f) * 4.0f + 
                  std::cos(gy * 0.1f) * 4.0f + 
                  std::sin((gx + gy) * 0.05f) * 3.0f + 
                  16.0f;

        // Оставляем зазор от пола и потолка чанка
        return std::clamp(static_cast<int>(h), 1, 30);
    };

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            int z_curr = getHeight(x, y);
            
            // Ищем минимальную высоту среди 4-х прямых соседей
            int z_min = z_curr;
            z_min = std::min(z_min, getHeight(x - 1, y));
            z_min = std::min(z_min, getHeight(x + 1, y));
            z_min = std::min(z_min, getHeight(x, y - 1));
            z_min = std::min(z_min, getHeight(x, y + 1));

            // Строим колонку ровно от z_min до z_curr
            for (int z = z_min; z <= z_curr; ++z) {
                int idx = z + x * 32 + y * 1024;
                if (z == z_curr) {
                    densities[idx] = 200; // Поверхность
                } else {
                    densities[idx] = 250; // Вертикальная "стена" сшивки
                }
            }

            // Гарантированный корень топологии
            if (x == 16 && y == 16) {
                seedZ = z_curr;
            }
        }
    }

    int seedIdx = seedZ + 16 * 32 + 16 * 1024;
    out_seeds.push_back(static_cast<uint16_t>(seedIdx));
}

// 2. Генерация сложной 3D топологии (Сфера + Летающий остров)
inline void generateComplexTopologyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int centerX = 16, centerY = 16, centerZ = 16;
    float radius = 12.0f;

    for (int z = 0; z < 32; ++z) {
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                float dist = std::sqrt(std::pow(x - centerX, 2) + std::pow(y - centerY, 2) + std::pow(z - centerZ, 2));
                int idx = z + x * 32 + y * 1024;
                
                // Основная сфера
                if (dist <= radius) densities[idx] = 255;
                
                // "Летающий остров" 
                if (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 2 && z <= 4) densities[idx] = 128;
            }
        }
    }
    
    // Два сида для оторванных друг от друга кусков породы
    int seed1 = 16 + 16 * 32 + 16 * 1024; // (z=16, x=16, y=16) внутри сферы
    int seed2 = 3 + 3 * 32 + 3 * 1024;    // (z=3, x=3, y=3) внутри острова
    
    densities[seed1] = 255;
    densities[seed2] = 128;

    out_seeds.push_back(static_cast<uint16_t>(seed1));
    out_seeds.push_back(static_cast<uint16_t>(seed2));
}

// 3. Генерация монолитного куба
inline void generateSolidChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 255); // Сплошной монолитный куб
    out_seeds.push_back(16 + 16 * 32 + 16 * 1024); // Один сид в самом центре
}

// 4. Генерация пустоты (воздуха)
inline void generateEmptyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0); // Чистый воздух
    // Сидов нет!
}

} // namespace test_utils