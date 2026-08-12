#include "common.hlsli"

struct VSInput {
    float3 position : POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
    float3 normal   : NORMAL;
    float3 tangent  : TANGENT;
};

struct PSInput {
    float4 position  : SV_POSITION;
    float3 worldPos  : WORLD_POS; 
    float4 color     : COLOR;
    float2 uv        : TEXCOORD;
    float3 normal    : NORMAL;
    float3 tangentWS : TANGENT;
    float4 currPos   : CURR_POS; 
    float4 prevPos   : PREV_POS;
};

// ==========================================
// VERTEX SHADERS
// ==========================================
PSInput VSMain_IA(VSInput input) {
    PSInput output;
    float3 pos = input.position;

    if (heightTexIdx != 0) {
        float2 heightmapUV = float2(input.uv.x, input.uv.y); 
        float h = Textures[heightTexIdx].SampleLevel(texSampler, heightmapUV, 0).r;
        pos.y += h * heightScale;
    }

    output.position = mul(float4(pos, 1.0f), mvp);
    output.worldPos = mul(float4(pos, 1.0f), model).xyz;
    output.normal = normalize(mul(input.normal, (float3x3)model));
    output.tangentWS = normalize(mul(input.tangent, (float3x3)model));    
    output.color = input.color;
    output.uv = input.uv;
    output.currPos = output.position;
    output.prevPos = mul(float4(pos, 1.0f), prevMvp);

    return output;
}

PSInput VSMain_Bindless(uint vertexID : SV_VertexID) {
    Vertex v = BindlessVertices[vbIdx][vertexID];

    PSInput output;
    float3 pos = v.position;

    if (heightTexIdx != 0) {
        float2 heightmapUV = float2(v.uv.x, v.uv.y);
        float h = Textures[heightTexIdx].SampleLevel(texSampler, heightmapUV, 0).r;
        pos.y += h * heightScale;
    }

    output.position = mul(float4(pos, 1.0f), mvp);
    output.worldPos = mul(float4(pos, 1.0f), model).xyz;
    output.normal = normalize(mul(v.normal, (float3x3)model));
    output.tangentWS = normalize(mul(v.tangent, (float3x3)model));   
    output.color = v.color;
    output.uv = v.uv;
    output.currPos = output.position;
    output.prevPos = mul(float4(v.position, 1.0f), prevMvp);
    
    return output;
}

// ==========================================
// PIXEL SHADER (DEFERRED G-BUFFER)
// ==========================================
struct GBufferOutput {
    float4 AlbedoMetallic  : SV_Target0;
    float4 NormalRoughness : SV_Target1; 
    float4 EmissiveAO      : SV_Target2;
    float4 WorldPos        : SV_Target3;
    float2 Velocity        : SV_Target4;
};

GBufferOutput PSMain(PSInput input) {
    GBufferOutput output;
    
    // 1. Albedo
    float4 albedo = albedoColor;
    if (albedoTexIdx != 0) {
        albedo *= Textures[albedoTexIdx].Sample(texSampler, input.uv);
    }
    
    // 2. Metallic & Roughness
    //
    // One sample, two channels, routed by the material rather than fixed at
    // glTF's G/B. The convention used to live here, which meant any other packing
    // -- an ORM map, a single greyscale mask reused for both scalars, a tool that
    // swaps the two -- was unshadeable without editing this line, and the
    // material had no way to say which one it was authored against.
    //
    // The factors still multiply in, so an untextured material is described by
    // them alone and a textured one is scaled by them -- glTF's own semantics.
    float r = roughness;
    float m = metallic;
    if (metalRoughTexIdx != 0) {
        float4 mr = Textures[metalRoughTexIdx].Sample(texSampler, input.uv);
        r *= SelectChannel(mr, roughnessChannel);
        m *= SelectChannel(mr, metallicChannel);
    }

    // 3. Normal Mapping
    float3 N = normalize(input.normal);
    if (heightTexIdx != 0 && normalTexIdx == 0) {
        float3 dp1 = ddx(input.worldPos);
        float3 dp2 = ddy(input.worldPos);

        N = normalize(cross(dp1, dp2)); 
    } else if (normalTexIdx != 0) {
        float3 tangentNormal = Textures[normalTexIdx].Sample(texSampler, input.uv).xyz * 2.0f - 1.0f;
        float3 T = normalize(input.tangentWS);
        
        T = normalize(T - dot(T, N) * N);
        
        float3 B = cross(N, T);
        float3x3 TBN = float3x3(T, B, N);
        N = normalize(mul(tangentNormal, TBN));
    }

    float3 emissive = emissiveColor;
    if (emissiveTexIdx != 0) emissive *= Textures[emissiveTexIdx].Sample(texSampler, input.uv).rgb;

    float ao = occlusion;
    if (aoTexIdx != 0) ao *= Textures[aoTexIdx].Sample(texSampler, input.uv).r;

    output.AlbedoMetallic = float4(albedo.rgb * input.color.rgb, m);
    output.NormalRoughness = float4(N * 0.5f + 0.5f, r);
    output.EmissiveAO = float4(emissive, ao);
    output.WorldPos = float4(input.worldPos, 1.0f);

    // Replaced manual calculation with utility function
    output.Velocity = CalculateVelocity(input.currPos, input.prevPos);
    
    return output;
}