#include "common.hlsli"
struct MaterialContext {
    float3 position;
    float3 normal;
    float lod;
    float footprint;
    float4 mask;
    uint seed;
};
struct SurfaceMaterial {
    float3 albedo;
    float3 normal;
    float height;
    float roughness;
    float ao;
    float metallic;
    float3 projection;
    float3 weights;
};
float4 sgParam(uint i) { return asfloat(RawBuffers[graphViews.x].Load4(i*16)); }
