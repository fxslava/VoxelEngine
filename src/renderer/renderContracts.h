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

	// ==========================================
    // Register: b2 (Material Data)
    // ==========================================
    struct alignas(256) MaterialData {
        DirectX::XMFLOAT4 albedoColor;
        DirectX::XMFLOAT3 emissiveColor;
        float roughness;
        float metallic;
        float occlusion;
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t metalRoughTexIdx;
        uint32_t aoTexIdx;
        uint32_t emissiveTexIdx;
        uint32_t heightTexIdx;
        float heightScale;
    };

    // ==========================================
    // [NEW] Register: b4 (Voxel World Config)
    // ==========================================
    struct alignas(256) VoxelWorldData {
        uint32_t gridDimensionsX;
        uint32_t gridDimensionsY;
        uint32_t gridDimensionsZ;
        uint32_t voxelPageSize;
        
        DirectX::XMFLOAT3 worldMin;
        float voxelSize;
    };

    // --- !!! Это новые контракты от CUDA которые нужно учесть в globalRootSignature

    // 16 байт: Для классического DrawInstanced (Воксели)
    struct alignas(16) DrawIndirectArgs {
        uint32_t VertexCountPerInstance; 
        uint32_t InstanceCount;          
        uint32_t StartVertexLocation;    
        uint32_t StartInstanceLocation;  
    };

    // 20 байт: Для DrawIndexedInstanced (Тайлы патчей ландшафта)
    struct alignas(4) DrawIndexedIndirectArgs {
        uint32_t IndexCountPerInstance;
        uint32_t InstanceCount;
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