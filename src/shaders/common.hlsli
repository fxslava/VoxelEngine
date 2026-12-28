#ifndef COMMON_HLSLI
#define COMMON_HLSLI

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

cbuffer PushConstants : register(b0)
{
    uint vbIdx;
    uint chunkId;
    uint materialId;
    uint extraData;
};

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

    uint roughnessChannel;
    uint metallicChannel;
};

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
    uint w6Pool,w6Table,w6Enabled,w6View;
    float4 w6Grid;
    float4x4 lightVP[4];
    float4 splitEnds, shadowPitch, sky, fixture;
    uint shadowMap, cascadeCount, shadowSize, pcf;
    float depthBias, normalBias;
    uint lightingView, lightingFrame;
    float4 volume;
    uint cells, pages, atlas, jobs;
    float spacing, history, indirectScale;
    uint useProbes;
    float4 cine[24];
    uint captureGrid;
};

#ifndef CUSTOM_FRAME_DATA
cbuffer VoxelWorldData : register(b4)
{
    uint3 gridDimensions;
    uint voxelPageSize;

    float3 worldMin;
    float voxelSize;

    float3 voxelCameraPos;

    uint   coarseCascadeMask;

    float4 lodMaxWorldRows[3];
};

float LodMaxWorld(uint lod)
{
    return lodMaxWorldRows[lod >> 2u][lod & 3u];
}

#endif
Texture2D<float4> Textures[] : register(t0, space0);
ByteAddressBuffer RawBuffers[] : register(t0, space1);
Buffer<uint> IndexBuffers[] : register(t0, space2);
StructuredBuffer<Vertex> BindlessVertices[] : register(t0, space3);
StructuredBuffer<PointLight> BindlessPointLights[] : register(t0, space4);
StructuredBuffer<float4> ParticleBuffers[] : register(t0, space5);

RWTexture2D<float4> RWTextures[] : register(u0, space0);
RWByteAddressBuffer RWRawBuffers[] : register(u0, space1);
RWStructuredBuffer<Vertex> RWVertexBuffers[] : register(u0, space2);

RWStructuredBuffer<uint> RWUintBuffers[] : register(u0, space3);

SamplerState linearSampler : register(s0);
SamplerState texSampler : register(s1);

float3 UnpackNormal(float3 n)
{
    return normalize(n * 2.0 - 1.0);
}

float SelectChannel(float4 value, uint channel)
{
    const float4 mask = float4(channel == 0, channel == 1, channel == 2, channel == 3);
    return dot(value, mask);
}

float2 CalculateVelocity(float4 currentClipPos, float4 prevClipPos)
{
    float2 currentNDC = currentClipPos.xy / currentClipPos.w;
    float2 prevNDC = prevClipPos.xy / prevClipPos.w;

    currentNDC -= jitter;

    float2 velocity = (currentNDC - prevNDC) * 0.5f;

    velocity.y = -velocity.y;

    return velocity;
}

#endif
