#pragma once
#include <cuda.h>
#include <cstdint>

namespace compute {

    // То, что уходит на отрисовку в DirectX 12
    struct RenderParticle {
        float x, y, z;
        float life; // Можно использовать для цвета/прозрачности
    };

    struct RenderPayload {
        CUdeviceptr renderBuffer; // Импортированный из DX12 буфер (массив RenderParticle)
        CUdeviceptr renderCount;  // Счётчик для DX12 (ExecuteIndirect аргумент)
        uint32_t maxRenderParticles;
        uint32_t decimationFactor; // 1 = рисуем все, 2 = половину, 10 = каждую десятую
        // В будущем добавим сюда позицию камеры для LOD
    };

    // Слайс в глобальном пуле частиц.
    // SoA с ping-pong буферами: front = frame%2, back = 1-frame%2.
    // Scratch-буферы для компакции живут здесь же — CPU free list для частиц не нужен:
    // свободные слоты всегда [compactedCount..count), известны на GPU.
    struct ParticleSlice {
        CUdeviceptr positions[2];    // float4[count]: (x, y, z, life), ping-pong
        CUdeviceptr velocities[2];   // float4[count]: (x, y, z, mass), ping-pong
        CUdeviceptr aliveMask;       // uint32_t[count], scratch: 1=жива, 0=мертва
        CUdeviceptr prefixSums;      // uint32_t[count], scratch: exclusive scan aliveMask
        CUdeviceptr compactedCount;  // uint32_t* на device: prefix[N-1] + mask[N-1]
        CUdeviceptr cubTemp;         // CUB temp storage (запрошен при alloc)
        size_t      cubTempBytes;
        uint32_t    count;           // maxParticles в слайсе
        uint32_t    frame;           // счётчик кадров (front = frame%2)
    };

    // Данные о внешнем мире (передаются в узлы коллизий, сил, эрозии)
    struct EnvironmentPayload {
        CUtexObject  heightmap     = 0; // read-only sampling
        CUsurfObject heightmapSurf = 0; // read/write для эрозии
        float heightmapScaleX = 1.0f;
        float heightmapScaleZ = 1.0f;
        float heightmapMaxY   = 1.0f;
        // Место для SDF или SVO в будущем
    };

    // Всё что передаётся графу при initialize():
    // слайс частиц + окружение + опциональный terrain-массив (владелец CUarray)
    struct SimDataBundle {
        ParticleSlice      particles{};
        EnvironmentPayload env{};
        CUarray            heightmapArray = nullptr; // опционально, для эрозии
    };

}
