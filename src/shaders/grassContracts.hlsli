// Wave 10. C++17 and HLSL 5.1. All compute runs on the direct queue.
// CPU headers under src/renderer/passes/, namespace renderer::grass.
// GrassZones::plan(float x,float z,float spacing,uint32_t frame) returns
// std::vector<Chunk> sized chunkCount, each index is persistent physical slot.
// GrassPools::plan(std::vector<Chunk>&,const uint32_t* feedback,uint32_t frame)
// updates geometry slots, dirty. feedback is 4 uints per chunk, frame-lagged
// [identity,visibleCount0,visibleCount1,visibleCount2], nullptr if unavailable.
// Upload chunks after both. Main handles edit invalidation via zones.invalidate
// (float minX,float minZ,float maxX,float maxZ). All structs are tightly packed.
// Dispatch order HiZ -> Distribute -> Visibility -> Generate -> Compact -> draw.
// Instance stages [numthreads(256,1,1)] one group per chunk dispatch(chunkCount,1,1).
// Visibility counts over live instances regardless of geometry readiness.
// Compact appends uint instanceIndex at refs[lod*patchCount+offset], increments
// args instanceCount at lod*stride+4 (20 bytes indexed, 16 otherwise). Main clears bitsets, feedback, args,
// and binds resources. Indirect triangles (point debug as 2 triangles).
#ifdef __cplusplus
#pragma once
#include <cstdint>
#include <vector>
namespace renderer::grass {
struct Chunk {
    int32_t x,z;
    uint32_t identity,dirty; // identity 0 inactive, bit0 instances, bits1..3 LOD
    uint32_t slot[3],reserved; // 0xffffffff missing
    int32_t y;
    uint32_t pageSlot,pad0,pad1;
};
static_assert(sizeof(Chunk)==48);
inline constexpr uint32_t Slots[3]={64,160,384};
}
#else
cbuffer Grass : register(b0) {
    row_major float4x4 vp;
    float3 eye; float spacing;
    uint width,height,frame,displayMode; // 1 points 2 lines 3 grass 4 LOD 5 residency
    uint realMask,level,hizOffset,hizPrev; // offsets in uints
    uint hizWidth,hizHeight,prevWidth,prevHeight;
    float3 maskOrigin; float maskPitch;
    uint buckets,stride; float tolerance; uint sectionAxis;
    float patchRadius,tintStrength,tintFalloff,darkness;
    uint3 bladeCount; float sectionPlane; // 24/8/3, max 30/10/3
    uint3 vertexCount; uint indexedDraw; // unique vertices per patch when indexed
    uint3 vertexBase; float sectionSign; // computed from actual per-LOD slot counts
    uint patchCount,bitWords; float lod0End,lod1End;
    float rangeM,thinStart,thinPower,thinFloor;
};
cbuffer GrassMaterial : register(b2) {
    float4 w6Grid;
    uint materialRevision,materialPublication,legacyTint; float grassInfluence;
    float3 grassColor; float grassBrightness;
#ifdef GRASS_HDR
    float2 foliageJitter; uint foliageTemporal, foliagePad;
    row_major float4x4 foliagePreviousVP;
#endif
};
struct FieldInfo { float3 origin; float pitch; uint offset,buckets,linearFilter,padding; };
cbuffer GrassColormap : register(b3) {
    float3 colorOrigin; float colorPitch;
    uint colorBuckets,colorStride; float colorTolerance,materialRefinement;
    float3 sceneFallback; uint terrainRefinement;
    FieldInfo vegetationEdit,albedoEdit;
    float4 boxLo,boxHi;
    float bladeScale; uint onlyMesh, subdivisions, voxelMode;
    float3 volumeMin; float pagePitch;
    uint meshRules, coatingOffset;
};
// Expand the accepted region for conservative patch visibility. Use zero
// margin for actual root tests so an edit never invalidates blade caches.
bool keepGrass(float3 p,float margin) {
    float coordinate = sectionAxis==0 ? p.x : (sectionAxis==1 ? p.y : p.z);
    bool retained = (coordinate-sectionPlane)*sectionSign >= -margin;
    if(boxLo.w>0) retained = retained && all(p>=boxLo.xyz-margin) && all(p<=boxHi.xyz+margin);
    if(boxLo.w<0) retained = retained && (any(p<boxLo.xyz+margin) || any(p>boxHi.xyz-margin));
    return retained;
}
ByteAddressBuffer colorData : register(t11);
ByteAddressBuffer terrainPool : register(t9);
ByteAddressBuffer terrainTable : register(t10);
ByteAddressBuffer terrainCoatings : register(t15);
struct Chunk { int2 key; uint identity,dirty; uint3 slot; uint reserved; int y; uint pageSlot, pad0, pad1; };
struct Instance { float3 pos; float weight; float4 quat; uint3 stamps; uint id; };
struct BladeVertex { uint xy,z,rootXZ,color; }; // packed RGBA8 low byte red
Texture2D<float4> worldTex : register(t0); // world.xyz w=2 terrain
Texture2D<float4> albedoTex : register(t1);
StructuredBuffer<Chunk> chunks : register(t2);
ByteAddressBuffer heights : register(t3); // world height float32 [4097][4097] X fast from (-1000,-1000)
ByteAddressBuffer maskData : register(t4);
RWStructuredBuffer<Instance> instances : register(u0);
RWStructuredBuffer<BladeVertex> geometry : register(u1); // independent partitions by LOD
RWStructuredBuffer<uint> bits : register(u2); // lod*bitWords+instance/32
RWStructuredBuffer<uint> feedback : register(u3);
RWStructuredBuffer<uint> refs : register(u4);
RWByteAddressBuffer args : register(u5);
RWStructuredBuffer<uint> hiz : register(u6); // linear clip.w, max pyramid including sky
RWStructuredBuffer<uint> stats : register(u7); // 45 diagnostic counters
// Packed BladeVertex.xy stores half2 vertex offset relative to the blade root,
// z stores low half Z and high RGB555 + validity for the root's unlit
// terrain sample. rootXZ stores half2 world horizontal offset of blade
// root from patch center, color RGBA8 linear intrinsic RGB and normalized
// height in alpha. Compute offsets already oriented by patch quaternion.
// Main supplies float3 bladeRoot(Instance patchData,float2 xz) to VS.
// Bounds fit 1.15 m with radius <= .23 m and max blade length .66 m.
// Functions defined by main before includes

float3 rotateGrass(float4 q,float3 v);
// Includes by main in order grassDistribution.hlsli (B Distribute),
// grassVisibility.hlsli (D HiZ, Visibility, Compact), grassGeometry.hlsli (C Generate).
// Main VS/PS read same resources via SRVs t5..t7 and handle debug modes.
#endif
