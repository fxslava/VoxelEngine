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
    uint packedXZ;
};

StructuredBuffer<TileInstance> TileInstances[] : register(t0, space6);

VSOutput VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VSOutput output;

    uint packedXZ = TileInstances[vbIdx][iid].packedXZ;
    uint cx = packedXZ & 0xFFFF;
    uint cz = packedXZ >> 16;

    uint lx = vid % voxelPageSize;
    uint lz = vid / voxelPageSize;

    float3 pos;
    pos.x = (float(cx) * float(voxelPageSize)) + float(lx);
    pos.y = 0.0f;
    pos.z = (float(cz) * float(voxelPageSize)) + float(lz);

    float totalVoxelsX = float(gridDimensions.x * voxelPageSize);
    float totalVoxelsZ = float(gridDimensions.z * voxelPageSize);

    float2 terrainUV = float2(pos.x / totalVoxelsX, pos.z / totalVoxelsZ);

    float h = worldMin.y;
    if (heightTexIdx != 0) {
        h = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV, 0).r;
    }

    pos.y = (h - worldMin.y) / model._22;

    float texelSizeX = 1.0f / totalVoxelsX;
    float texelSizeZ = 1.0f / totalVoxelsZ;

    float hL = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV - float2(texelSizeX, 0), 0).r;
    float hR = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV + float2(texelSizeX, 0), 0).r;
    float hD = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV - float2(0, texelSizeZ), 0).r;
    float hU = Textures[heightTexIdx].SampleLevel(texSampler, terrainUV + float2(0, texelSizeZ), 0).r;

    float3 localNormal = normalize(float3(
        (hL - hR) / model._22,
        2.0f,
        (hD - hU) / model._22
    ));

    output.worldPos = mul(float4(pos, 1.0f), model).xyz;
    output.position = mul(float4(pos, 1.0f), mvp);
    output.normal   = normalize(mul(localNormal, (float3x3)model));
    output.uv       = terrainUV;

    output.currPos = output.position;
    output.prevPos = mul(float4(pos, 1.0f), prevMvp);

    return output;
}

struct GBufferOutput {
    float4 AlbedoMetallic  : SV_Target0;
    float4 NormalRoughness : SV_Target1;
    float4 EmissiveAO      : SV_Target2;
    float4 WorldPos        : SV_Target3;
    float2 Velocity        : SV_Target4;
};

GBufferOutput PSMain(VSOutput input) {
    GBufferOutput output;

    float3 albedo = float3(0.5f, 0.5f, 0.5f);

    float2 a = (input.currPos.xy / input.currPos.w) - jitter;
    float2 b = (input.prevPos.xy / input.prevPos.w);
    float2 velocity = (a - b) * 0.5f;
    velocity.y *= -1.0f;

    output.AlbedoMetallic  = float4(albedo, 0.0f);
    output.NormalRoughness = float4(input.normal * 0.5f + 0.5f, 0.8f);
    output.EmissiveAO      = float4(0, 0, 0, 1.0f);
    output.WorldPos        = float4(input.worldPos, 2.0f);
    output.Velocity        = velocity;

    return output;
}
