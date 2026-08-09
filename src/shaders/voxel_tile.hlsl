#include "common.hlsli"

struct VSOutput {
    float4 position  : SV_POSITION;
    float3 worldPos  : WORLD_POS;
    float3 normal    : NORMAL;
    float2 uv        : TEXCOORD;
    float4 currPos   : CURR_POS;
    float4 prevPos   : PREV_POS;
};

struct TileInstance {
    uint packedXZ; // [16-bit X] [16-bit Z]
};

// Bind our new array
StructuredBuffer<TileInstance> TileInstances[] : register(t0, space6);

// ==========================================
// 32x32 PATCH GENERATION (Vertex Pulling)
// ==========================================

VSOutput VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VSOutput output;

    // 1. Fetch the macro-chunk instance data
    uint packedXZ = TileInstances[vbIdx][iid].packedXZ;
    uint cx = packedXZ & 0xFFFF;
    uint cz = packedXZ >> 16;

    // 2. Local vertex indices
    uint lx = vid % voxelPageSize; // Use the b4 constant instead of a hardcoded 32
    uint lz = vid / voxelPageSize;

    // 3. Coordinates in local voxel space
    float3 pos;
    pos.x = (float(cx) * float(voxelPageSize)) + float(lx);
    pos.y = 0.0f;
    pos.z = (float(cz) * float(voxelPageSize)) + float(lz);

    // ==========================================
    // 4. EXACT UV DERIVATION VIA THE VOXEL WORLD
    // ==========================================
    float totalVoxelsX = float(gridDimensions.x * voxelPageSize);
    float totalVoxelsZ = float(gridDimensions.z * voxelPageSize);

    float2 terrainUV = float2(pos.x / totalVoxelsX, pos.z / totalVoxelsZ);

    float h = 0.0f;
    if (heightTexIdx != 0) {
        h = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV, 0).r;
    }
    
    // Convert the height (in metres) back into the local voxel scale
    pos.y = (h * heightScale) / model._22;

    // 5. Normal reconstruction.
    // The gradient step is exactly one voxel.
    float texelSizeX = 1.0f / totalVoxelsX;
    float texelSizeZ = 1.0f / totalVoxelsZ;
    
    float hL = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV - float2(texelSizeX, 0), 0).r;
    float hR = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV + float2(texelSizeX, 0), 0).r;
    float hD = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV - float2(0, texelSizeZ), 0).r;
    float hU = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV + float2(0, texelSizeZ), 0).r;
    
    float3 localNormal = normalize(float3(
        (hL - hR) * heightScale / model._22, 
        2.0f, 
        (hD - hU) * heightScale / model._22
    ));

    // 6. Transforms
    output.worldPos = mul(float4(pos, 1.0f), model).xyz;
    output.position = mul(float4(pos, 1.0f), mvp);
    output.normal   = normalize(mul(localNormal, (float3x3)model));
    output.uv       = terrainUV;

    // 7. Velocity for TAA
    output.currPos = output.position;
    output.prevPos = mul(float4(pos, 1.0f), prevMvp);

    return output;
}

// ==========================================
// PIXEL SHADER (simplified PBR)
// ==========================================

struct GBufferOutput {
    float4 AlbedoMetallic  : SV_Target0;
    float4 NormalRoughness : SV_Target1;
    float4 EmissiveAO      : SV_Target2;
    float4 WorldPos        : SV_Target3;
    float2 Velocity        : SV_Target4;
};

GBufferOutput PSMain(VSOutput input) {
    GBufferOutput output;

    // FALLBACK tiles use the default terrain colour (an albedo texture could be sampled here instead)
    float3 albedo = float3(0.5f, 0.5f, 0.5f);
    
    // Compute velocity
    float2 a = (input.currPos.xy / input.currPos.w) - jitter;
    float2 b = (input.prevPos.xy / input.prevPos.w);
    float2 velocity = (a - b) * 0.5f;
    velocity.y *= -1.0f;

    output.AlbedoMetallic  = float4(albedo, 0.0f); // Non-metal
    output.NormalRoughness = float4(input.normal * 0.5f + 0.5f, 0.8f); // Rough terrain
    output.EmissiveAO      = float4(0, 0, 0, 1.0f);
    output.WorldPos        = float4(input.worldPos, 1.0f);
    output.Velocity        = velocity;

    return output;
}