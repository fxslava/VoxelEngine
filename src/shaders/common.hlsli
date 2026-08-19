#ifndef COMMON_HLSLI
#define COMMON_HLSLI

// ==========================================
// 1. DATA STRUCTURES (shared by all shaders)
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
//
// Layout must stay byte-for-byte identical to struct MaterialData in
// src/core/renderContracts.h. The field *names* are a contract too: the reflected
// MaterialComponent path keys its properties by hashed name, so renaming one here
// silently stops src/scene/scene.h from being able to set it.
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

    // Which channel of metalRoughTexIdx feeds each scalar: 0=R, 1=G, 2=B, 3=A,
    // a core::TextureChannel. glTF packs roughness in G and metallic in B; an
    // ORM map adds occlusion in R; other authoring tools differ, which is why
    // this is data and not a convention baked into the sampling below.
    uint roughnessChannel;
    uint metallicChannel;
};

// b3 (named to avoid clashing with MaterialData in lighting.hlsl)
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
// [NEW] b4 - voxel-world specific data
// ==========================================
cbuffer VoxelWorldData : register(b4)
{
    uint3 gridDimensions; // SVO grid size in macro-chunks (gridX, gridY, gridZ)
    uint voxelPageSize; // Macro-chunk size in voxels (normally 32)

    float3 worldMin; // Global origin of the grid
    float voxelSize; // Physical size of a single voxel (world scale)

    // ── For PageIdFeedbackPass, which reports a CASCADE as well as a chunk ──
    //
    // Only that pass fills these; every other consumer of b4 leaves them zero
    // and never reads them. They are here rather than in push constants because
    // b0 is four uints and all four are already spoken for, and because the
    // camera and the band table are properties of the voxel world's framing --
    // which is what this block is.
    //
    // Layout must stay byte-for-byte identical to struct VoxelWorldData in
    // src/core/renderContracts.h, which static_asserts the two offsets that a
    // field inserted rather than appended would move.
    float3 voxelCameraPos;   // world space

    // Bit l set means cascade l is addressed by GROUP, not by chunk. See
    // VoxelWorldData::coarseCascadeMask in src/core/renderContracts.h. It
    // shares voxelCameraPos's row so the band table below starts on a
    // 16-byte boundary, which is where HLSL aligns a float4 array.
    uint   coarseCascadeMask;

    // Outer edge of each cascade, in world units, cascade 0 first. Three
    // float4s rather than a float[11] because HLSL gives each element of a
    // cbuffer float array its own 16-byte row -- see the note on
    // VoxelWorldData::lodMaxWorld. Read it through LodMaxWorld() below and
    // never by indexing a row directly.
    float4 lodMaxWorldRows[3];
};

/// Outer edge of cascade @p lod, in world units. Zero means the table has
/// never been published, which every consumer treats as "everything is LOD0" --
/// the direction that over-reports detail and so costs a bake rather than
/// hiding one.
float LodMaxWorld(uint lod)
{
    return lodMaxWorldRows[lod >> 2u][lod & 3u];
}

// ==========================================
// 3. BINDLESS ARRAYS (must map exactly onto the Root Signature)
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

// A plain uint per element, for compute passes whose output is an index rather
// than geometry. Its own space because HLSL cannot declare two unbounded arrays
// of different types over the same register and space -- the three above are
// already spoken for, and reading a StructuredBuffer<uint> UAV through
// RWRawBuffers would need a RAW view that bindlessRegistry::createUavBuffer
// does not create. The matching descriptor range is in
// PipelineManager::buildGlobalRootSignature().
RWStructuredBuffer<uint> RWUintBuffers[] : register(u0, space3);

// --- Samplers ---
SamplerState linearSampler : register(s0);
SamplerState texSampler : register(s1);

// ==========================================
// 4. UTILITIES
// ==========================================
float3 UnpackNormal(float3 n)
{
    return normalize(n * 2.0 - 1.0);
}

// ==========================================
// One channel of a packed map, by index.
//
// Written as a mask and a dot product rather than the obvious `value[channel]`,
// which is legal HLSL but not free: a float4 indexed by a value the compiler
// cannot fold is not addressable in a register, so DXC materialises the vector
// into an `alloca [4 x float]` -- an indexable temp -- and reads it back. That is
// visible in the DXIL for `-T ps_6_2` and is the classic cause of scratch-memory
// traffic in an otherwise ALU-bound pixel shader.
//
// The mask compiles to four compares and a dot, stays entirely in registers, and
// costs two DXIL instructions more than the indexed form. It is also immune to
// the divergence question: channel comes from a constant buffer, so it is
// wave-uniform today, but nothing about this helper depends on that remaining
// true.
//
// `channel` is a core::TextureChannel (0=R, 1=G, 2=B, 3=A). An out-of-range
// value yields a zero mask and therefore 0.0 -- C++ side clamps it long before
// here (core::toTextureChannel), so this is the floor and not the guard.
// ==========================================
float SelectChannel(float4 value, uint channel)
{
    const float4 mask = float4(channel == 0, channel == 1, channel == 2, channel == 3);
    return dot(value, mask);
}

float2 CalculateVelocity(float4 currentClipPos, float4 prevClipPos)
{
    float2 currentNDC = currentClipPos.xy / currentClipPos.w;
    float2 prevNDC = prevClipPos.xy / prevClipPos.w;
    
    // Remove this frame's jitter so the vector holds pure geometric motion
    currentNDC -= jitter;
    
    // Remap the delta from NDC [-1, 1] into UV [0, 1]
    float2 velocity = (currentNDC - prevNDC) * 0.5f;
    
    // Flip Y: in DX12 NDC Y points up while UV Y points down
    velocity.y = -velocity.y;
    
    return velocity;
}

#endif // COMMON_HLSLI