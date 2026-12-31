#ifndef COMMON_HLSLI
#define COMMON_HLSLI

#ifndef ISOLITH_VERTEX_BYTES
#define ISOLITH_VERTEX_BYTES 60
#endif

#if ISOLITH_VERTEX_BYTES == 16
// Inverse of packTerrainNormal in computeMesh.hlsl. Consumers normalize
// after decoding, as they do for FP32 normals.
float3 decodeTerrainNormal(uint bits) {
    if ((bits >> 30) == 3u) return 0;
    float2 p = (float2(bits & 32767u, (bits >> 15) & 32767u) - 16383.f) / 16383.f;
    float3 n = float3(p, 1.f - abs(p.x) - abs(p.y));
    if (n.z < 0)
        n.xy = (1 - abs(p.yx)) * float2(p.x < 0 ? -1 : 1, p.y < 0 ? -1 : 1);
    return n;
}
#endif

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
    uint geoHeight,geoQuality,geoIsolated;
    float4 geoLight,geoBump,geoLayerBump,geoAO,geoFootprint;
    float4 environment[8]; // see prepareEnvironment in core/atmosphere.h
    uint4 vegViews; // page SRV, page UAV, field SRV, enabled (1+diagnostic view)
    float4 vegDistance; // near, far, first physical level, strength
    float4 vegControls; // variation, normal, roughness, signed Vista mode
    float4 vegBoost; // first LOD, last LOD, endpoint multiplier, grazing gain
    uint4 vegTexture; // raw descriptor, resolution, level count, vegetation style
    float4 vegGrainParams; // texel scale, grain, cluster mix, pigment variation
    float4 vegMorph; // soft normals, relief suppression, inverse metres, mean tile alpha
    float4 vegStatsParams; // far LOD, extreme LOD, soil influence, hue variation
    float4 vistaContact; // intensity, radius, falloff, density
    float4 vistaSurface; // cluster, visibility floor, leaf AO, roughness variation
    uint4 astroView; // star bins, HDR texture, viewport width and height
    uint4 astroMeta; // texture width, stars, tile count, mip count
    float4 astroAxis; // cos/sin of sidereal rotation and tilt
    float4 astroGain; // star/galaxy radiance, star/galaxy chroma
    float4 astroOptics; // halo and spike fractions, scintillation, extinction
    uint4 graphViews;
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
    float4 sectionClip; // dot(sectionClip, float4(world,1)) >= 0
    float4 isolationLo, isolationHi;
};

bool retainedByBox(float3 world) {
    return isolationLo.w==0 || (all(world>=isolationLo.xyz) && all(world<=isolationHi.xyz))==(isolationLo.w>0);
}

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
