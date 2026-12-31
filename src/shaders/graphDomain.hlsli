#include "common.hlsli"
// A reflected reference to a live texture, for nonuniform selection before
// sampling. It serializes as a URI like Texture2D, never as a heap index.
typedef uint TextureIndex;
struct MaterialContext {
    float3 position;
    float3 normal;
    float lod;
    float footprint;
    float4 mask;
    uint seed;
    // The page lattice remains exact even where adjacent float positions coincide.
    int3 site;
    float3 origin;
    float spacing;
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
