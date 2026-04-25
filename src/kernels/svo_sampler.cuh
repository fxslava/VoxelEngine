// svo_sampler.cuh
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Константы состояний SVO (должны совпадать с C++)
#define SVO_PAGE_EMPTY    0xFFFFFFFF
#define SVO_PAGE_SOLID    0xFFFFFFFE
#define SVO_PAGE_FALLBACK 0xFFFFFFFD

/**
 * @brief Универсальная функция получения плотности вокселя по глобальным координатам.
 * * Автоматически вычисляет нужный макро-чанк (pageTable) и локальные координаты
 * внутри чанка (lodPool). Гарантирует корректное сэмплирование даже на границах
 * чанков, что критически важно для сшивания (бесшовности) меша в Marching Cubes.
 */
__device__ inline uint8_t getVoxelDensityLOD(
    int gx, int gy, int gz, 
    const uint32_t* __restrict__ pageTable, 
    const uint8_t* __restrict__ lodPool, 
    int gridX, int gridY, int gridZ, int lodDim) 
{
    // Защита от выхода за пределы глобальной сетки
    if (gx < 0 || gy < 0 || gz < 0) return 0;
    
    int cx = gx / lodDim; 
    int cy = gy / lodDim; 
    int cz = gz / lodDim;
    
    if (cx >= gridX || cy >= gridY || cz >= gridZ) return 0;

    // Читаем состояние макро-чанка
    uint32_t pageState = pageTable[(cy * gridX * gridZ) + (cz * gridX) + cx];
    
    // Оптимизация (Empty Space Skipping) на уровне целого чанка
    if (pageState == SVO_PAGE_EMPTY) return 0;
    if (pageState == SVO_PAGE_SOLID) return 255;
    if (pageState == SVO_PAGE_FALLBACK) return 0; // Для Fallback геометрия строится отдельно (тайлы)

    // Если чанк детализирован, читаем конкретный воксель
    int lx = gx % lodDim; 
    int ly = gy % lodDim; 
    int lz = gz % lodDim;
    
    return lodPool[pageState * (lodDim * lodDim * lodDim) + ly * (lodDim * lodDim) + lz * lodDim + lx];
}