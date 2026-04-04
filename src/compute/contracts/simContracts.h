#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute {

    // Формат данных Struct of Arrays (SoA) для максимальной пропускной способности памяти
    struct ParticleSoA {
        CUdeviceptr positions;  // float4 (x, y, z, life)
        CUdeviceptr velocities; // float4 (x, y, z, mass)
        
        uint32_t maxParticles;
        CUdeviceptr activeCount; // Указатель на uint32_t в памяти GPU (atomic counter)
    };

    // Данные о внешнем мире (передаются в узлы коллизий и сил)
    struct EnvironmentPayload {
        CUtexObject heightmap = 0; // Аппаратная билинейная фильтрация
        
        float heightmapScaleX = 1.0f;
        float heightmapScaleZ = 1.0f;
        float heightmapMaxY = 1.0f;
        
        // Место для SDF или SVO в будущем
    };

}