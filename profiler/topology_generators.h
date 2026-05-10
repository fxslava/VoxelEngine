#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace test_utils {

// ===========================================================================
// ГЕНЕРАТОРЫ ТОПОЛОГИИ ДЛЯ ТЕСТОВ И БЕНЧМАРКОВ (С АНТИАЛИАСИНГОМ)
// ===========================================================================

// 1. Генерация 2.5D ландшафта (6-связное многообразие с оценкой объема породы)
inline void generateHeightmapChunk(int offsetX, int offsetY, std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int seedZ = -1;

    // Лямбда для вычисления точной float-высоты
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
            
            // Ищем минимальную высоту среди 4-х прямых соседей для непрерывности сшивки
            float h_min = h_curr;
            h_min = std::min(h_min, getHeightFloat(x - 1, y));
            h_min = std::min(h_min, getHeightFloat(x + 1, y));
            h_min = std::min(h_min, getHeightFloat(x, y - 1));
            h_min = std::min(h_min, getHeightFloat(x, y + 1));

            int z_min = std::clamp(static_cast<int>(h_min), 1, 30);

            // Строим колонку ровно от z_min до z_curr
            for (int z = z_min; z <= z_curr; ++z) {
                int idx = z + x * 32 + y * 1024;
                
                // Оцениваем, насколько центр вокселя погружен в породу относительно h_curr.
                // Дает плавную градацию на поверхности и 255 в глубине сшивки.
                float submersion = h_curr - static_cast<float>(z) + 0.5f; 
                int d = std::clamp(static_cast<int>(submersion * 255.0f), 1, 255);
                
                densities[idx] = static_cast<uint8_t>(d);
            }

            // Фиксируем корень топологии
            if (x == 16 && y == 16) {
                seedZ = z_curr;
            }
        }
    }

    int seedIdx = seedZ + 16 * 32 + 16 * 1024;
    out_seeds.push_back(static_cast<uint16_t>(seedIdx));
}

// 2. Генерация полой 3D оболочки (Сфера + Летающий остров с учетом материала)
inline void generateComplexTopologyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0);
    int centerX = 16, centerY = 16, centerZ = 16;
    float radius = 12.0f;

    for (int z = 0; z < 32; ++z) {
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                float dist = std::sqrt(std::pow(x - centerX, 2) + std::pow(y - centerY, 2) + std::pow(z - centerZ, 2));
                int idx = z + x * 32 + y * 1024;
                
                // Вычисляем погружение относительно поверхности сферы
                float submersion = radius - dist;
                
                // Вокселизуем строго ОБОЛОЧКУ (shell) толщиной в 2 вокселя.
                // Всё, что глубже submersion > 1.5f, остается пустым воздухом (0).
                if (submersion >= -0.5f && submersion <= 1.5f) {
                    // Оценка объема материала в вокселе (антиалиасинг границы)
                    float fraction = 0.5f + submersion;
                    int d = std::clamp(static_cast<int>(fraction * 255.0f), 1, 255);
                    densities[idx] = static_cast<uint8_t>(d);
                }
                
                // "Летающий остров" (оставляем небольшой плотной породой)
                if (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 2 && z <= 4) {
                    densities[idx] = 128;
                }
            }
        }
    }
    
    // Сиды обязаны лежать строго на существующей породе!
    // Так как центр сферы теперь пустой, берем гарантированную точку на скорлупе (z = 16 + 12 = 28)
    int seed1 = 28 + 16 * 32 + 16 * 1024; 
    int seed2 = 3 + 3 * 32 + 3 * 1024;    // Внутри острова
    
    // Подстраховка активации сидов
    if (densities[seed1] == 0) densities[seed1] = 127;
    if (densities[seed2] == 0) densities[seed2] = 128;

    out_seeds.push_back(static_cast<uint16_t>(seed1));
    out_seeds.push_back(static_cast<uint16_t>(seed2));
}

// 3. Генерация монолитного куба
inline void generateSolidChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 255); 
    out_seeds.push_back(16 + 16 * 32 + 16 * 1024); 
}

// 4. Генерация пустоты (воздуха)
inline void generateEmptyChunk(std::vector<uint8_t>& densities, std::vector<uint16_t>& out_seeds) {
    densities.assign(32768, 0); 
}

} // namespace test_utils