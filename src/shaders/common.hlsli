#ifndef COMMON_HLSLI
#define COMMON_HLSLI

// ==========================================
// 1. СТРУКТУРЫ ДАННЫХ (Общие для всех)
// ==========================================
struct Vertex
{
    float3 position;
    float4 color;
    float2 uv;
    float3 normal;
    float3 tangent;
};

struct PointLight
{
    float3 position;
    float radius;
    float3 color;
    float intensity;
};

// ==========================================
// 2. ROOT CONSTANTS & CONSTANT BUFFERS
// ==========================================
// b0
cbuffer PushConstants : register(b0)
{
    uint vbIdx;
    uint chunkId;
    uint materialId;
    uint extraData;
};

// b1
cbuffer SceneData : register(b1)
{
    float4x4 model;
    float4x4 view;
    float4x4 proj;
    float4x4 mvp;
    float4x4 prevMvp;
    float2 jitter;
    float2 scenePad;
};

// b2
cbuffer MaterialData : register(b2)
{
    float4 albedoColor;
    float3 emissiveColor;
    float roughness;
    float metallic;
    float occlusion;
    uint albedoTexIdx;
    uint normalTexIdx;
    uint metalRoughTexIdx;
    uint aoTexIdx;
    uint emissiveTexIdx;
    uint heightTexIdx;
    float heightScale;
};

// b3 (Чтобы не было конфликта с MaterialData в lighting.hlsl)
cbuffer LightingData : register(b3)
{
    float4 cameraPos;
    float4 lightDir;
    float4 lightColor;
    uint ld_albedoTexIdx;
    uint ld_normalTexIdx;
    uint ld_emissiveAoTexIdx;
    uint ld_worldPosTexIdx;
    uint ld_velocityTexIdx;
    uint viewMode;
    uint pointLightsBufferIdx;
    uint pointLightCount;
};

// ==========================================
// [NEW] b4 - Специфичные данные воксельного мира
// ==========================================
cbuffer VoxelWorldData : register(b4)
{
    uint3 gridDimensions; // Размеры SVO сетки в макро-чанках (gridX, gridY, gridZ)
    uint voxelPageSize; // Размер макро-чанка в вокселях (обычно 32)
    
    float3 worldMin; // Глобальная стартовая позиция сетки
    float voxelSize; // Физический размер одного вокселя (масштаб)
};

// ==========================================
// 3. BINDLESS ARRAYS (Строго мапятся на Root Signature)
// ==========================================
// --- SRV (t0) ---
Texture2D<float4> Textures[] : register(t0, space0);
ByteAddressBuffer RawBuffers[] : register(t0, space1);
Buffer<uint> IndexBuffers[] : register(t0, space2);
StructuredBuffer<Vertex> BindlessVertices[] : register(t0, space3);
StructuredBuffer<PointLight> BindlessPointLights[] : register(t0, space4);
StructuredBuffer<float4> ParticleBuffers[] : register(t0, space5);

// --- UAV (u0) ---
RWTexture2D<float4> RWTextures[] : register(u0, space0);
RWByteAddressBuffer RWRawBuffers[] : register(u0, space1);
RWStructuredBuffer<Vertex> RWVertexBuffers[] : register(u0, space2);

// --- Samplers ---
SamplerState linearSampler : register(s0);
SamplerState texSampler : register(s1);

// ==========================================
// 4. УТИЛИТЫ
// ==========================================
float3 UnpackNormal(float3 n)
{
    return normalize(n * 2.0 - 1.0);
}

float2 CalculateVelocity(float4 currentClipPos, float4 prevClipPos)
{
    float2 currentNDC = currentClipPos.xy / currentClipPos.w;
    float2 prevNDC = prevClipPos.xy / prevClipPos.w;
    
    // Снимаем джиттер текущего кадра, чтобы вектор указывал на чистое геометрическое смещение
    currentNDC -= jitter;
    
    // Переводим разницу из NDC [-1, 1] в UV [0, 1]
    float2 velocity = (currentNDC - prevNDC) * 0.5f;
    
    // Инвертируем Y из-за разницы систем координат DX12 (NDC Y вверх, UV Y вниз)
    velocity.y = -velocity.y;
    
    return velocity;
}

#endif // COMMON_HLSLI