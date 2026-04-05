#ifndef COMMON_HLSLI
#define COMMON_HLSLI

// ==========================================
// BINDLESS DESCRIPTOR HEAPS
// ==========================================
Texture2D<float4> Textures[] : register(t0, space0);
ByteAddressBuffer RawBuffers[] : register(t0, space1);
Buffer<uint> IndexBuffers[] : register(t0, space2);
RWTexture2D<float4> RWTextures[] : register(u0, space0);
RWByteAddressBuffer RWRawBuffers[] : register(u0, space1);
StructuredBuffer<float4> ParticleBuffers[] : register(t0, space1);

SamplerState texSampler : register(s0); // Переименовано для совместимости с pbr.hlsl

// ==========================================
// PUSH CONSTANTS (b0) -> 100% Match renderContracts.h
// ==========================================
cbuffer PushConstants : register(b0)
{
    uint vbIdx;
    uint chunkId;
    uint materialId;
    uint extraData;
};

// ==========================================
// SCENE DATA (b1) -> 100% Match renderContracts.h
// ==========================================
cbuffer SceneData : register(b1)
{
    float4x4 model;
    float4x4 view;
    float4x4 proj;
    float4x4 mvp;
    float4x4 prevMvp;
    float2 jitter;
    float2 scenePad; // Выравнивание до 16 байт
};

// ==========================================
// MATERIAL DATA (b2) -> 100% Match pbr.hlsl
// ==========================================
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

// ==========================================
// UTILITY FUNCTIONS
// ==========================================
float3 UnpackNormal(float3 n)
{
    return normalize(n * 2.0 - 1.0);
}

float2 CalculateVelocity(float4 currentClipPos, float4 prevClipPos)
{
    float2 currentNDC = currentClipPos.xy / currentClipPos.w;
    float2 prevNDC = prevClipPos.xy / prevClipPos.w;
    
    currentNDC -= jitter;
    return currentNDC - prevNDC;
}

#endif // COMMON_HLSLI