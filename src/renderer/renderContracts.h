#pragma once
#include <DirectXMath.h>
#include <cstdint>

namespace renderer {

    // ==========================================
    // Register: b0 (Root Constants / Push Constants)
    // Размер: Строго 16 байт (4 x uint32_t)
    // ==========================================
    struct alignas(16) PushConstants {
        uint32_t vbIdx;       // Индекс вершинного буфера (или inVertIdx для Compute)
        uint32_t chunkId;     // Индекс сабмеша/чанка (или inIdxIdx для Compute)
        uint32_t materialId;  // ID материала (или outUavIdx для Compute)
        uint32_t extraData;   // Свободный слот для паддинга или кастомной логики
    };

    // ==========================================
    // Register: b1 (Constant Buffer View)
    // Размер: Кратный 256 байтам (Требование DX12 для CBV)
    // ==========================================
    struct alignas(256) SceneData {
        DirectX::XMMATRIX model;
        DirectX::XMMATRIX view;
        DirectX::XMMATRIX proj;
        DirectX::XMMATRIX mvp;
        DirectX::XMMATRIX prevMvp; // Матрица объекта в прошлом кадре
        DirectX::XMFLOAT2 jitter;  // Сдвиг камеры (в UV координатах: -1..1)
        DirectX::XMFLOAT2 _pad;    // Выравнивание до 16 байт
    };

    // ==========================================
    // Register: b1 (Используем тот же слот CBV, что и для SceneData)
    // ==========================================
    struct alignas(256) LightingData {
        DirectX::XMFLOAT4 cameraPos;
        DirectX::XMFLOAT4 lightDir;   // xyz = направление, w = интенсивность
        DirectX::XMFLOAT4 lightColor; // rgb = цвет
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t emissiveAoTexIdx;
        uint32_t worldPosTexIdx;
        uint32_t velocityTexIdx; 
        uint32_t viewMode; // Наш g_viewMode
        // --- [NEW] ДЛЯ ТОЧЕЧНОГО СВЕТА ---
        uint32_t pointLightsBufferIdx; // Индекс StructuredBuffer'а в Bindless куче
        uint32_t pointLightCount;      // Сколько ламп в кадре
    };

    // --- !!! Это новые контракты от CUDA которые нужно учесть в globalRootSignature

    // Строго совпадает с D3D12_DRAW_INDEXED_INSTANCED_ARGUMENTS
    struct DrawIndirectArgs {
        uint32_t IndexCountPerInstance;
        uint32_t InstanceCount;         // <-- Сюда CUDA будет делать atomicAdd
        uint32_t StartIndexLocation;
        int32_t  BaseVertexLocation;
        uint32_t StartInstanceLocation;
    };

    // 4 байта на инстанс патча карты высот
    struct alignas(4) TileInstance {
        uint32_t packedXZ; // [16 бит X] [16 бит Z]
    };

    // 4 байта на инстанс вокселя-оболочки
    struct alignas(4) ShellInstance {
        uint16_t x;
        uint16_t y;
        uint16_t z;
        uint16_t color565; // RGB565 цвет вокселя (пока белый: 0xFFFF)
    };
}