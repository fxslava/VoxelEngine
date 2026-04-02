struct Vertex {
    float3 position;
    float4 color;
    float2 uv;
    float3 normal;
    float3 tangent;
};

// b0: Push Constants
cbuffer PushConstants : register(b0) {
    uint vertexBufferIndex;
    uint chunkId;      
    uint materialId;
    uint extraData;
};

// b1: SceneData
cbuffer SceneData : register(b1) {
    matrix model;
    matrix view;
    matrix proj;
    matrix mvp;
    matrix prevMvp;
    float2 jitter;
};

// b2: PBR Material Data
cbuffer MaterialData : register(b2) {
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

Texture2D bindlessTextures[] : register(t0, space0);
StructuredBuffer<Vertex> BindlessVertices[] : register(t0, space1);
SamplerState texSampler : register(s0);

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
        float h = bindlessTextures[heightTexIdx].SampleLevel(texSampler, input.uv, 0).r;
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
    Vertex v = BindlessVertices[vertexBufferIndex][vertexID];
    PSInput output;
    float3 pos = v.position;

    if (heightTexIdx != 0) {
        float h = bindlessTextures[heightTexIdx].SampleLevel(texSampler, v.uv, 0).r;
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
        albedo *= bindlessTextures[albedoTexIdx].Sample(texSampler, input.uv);
    }
    
    // 2. Metallic & Roughness
    float r = roughness;
    float m = metallic;
    if (metalRoughTexIdx != 0) {
        float4 mr = bindlessTextures[metalRoughTexIdx].Sample(texSampler, input.uv);
        r *= mr.g; 
        m *= mr.b; 
    }

    // 3. Normal Mapping
    float3 N = normalize(input.normal);

    if (heightTexIdx != 0 && normalTexIdx == 0) {
        float3 dp1 = ddx(input.worldPos);
        float3 dp2 = ddy(input.worldPos);

        N = normalize(cross(dp1, dp2)); 
    } else if (normalTexIdx != 0) {
        float3 tangentNormal = bindlessTextures[normalTexIdx].Sample(texSampler, input.uv).xyz * 2.0f - 1.0f;
        
        float3 T = normalize(input.tangentWS);
        
        T = normalize(T - dot(T, N) * N);
        
        float3 B = cross(N, T);
        
        float3x3 TBN = float3x3(T, B, N);
        N = normalize(mul(tangentNormal, TBN));
    }

    float3 emissive = emissiveColor;
    if (emissiveTexIdx != 0) emissive *= bindlessTextures[emissiveTexIdx].Sample(texSampler, input.uv).rgb;

    float ao = occlusion;
    if (aoTexIdx != 0) ao *= bindlessTextures[aoTexIdx].Sample(texSampler, input.uv).r;

    output.AlbedoMetallic = float4(albedo.rgb * input.color.rgb, m);
    output.NormalRoughness = float4(N * 0.5f + 0.5f, r);
    output.EmissiveAO = float4(emissive, ao);
    output.WorldPos = float4(input.worldPos, 1.0f);

    float2 currNDC = input.currPos.xy / input.currPos.w;
    float2 prevNDC = input.prevPos.xy / input.prevPos.w;
    currNDC -= jitter;
    float2 velocity = (currNDC - prevNDC) * 0.5f;
    velocity.y = -velocity.y;
    output.Velocity = velocity;
    
    return output;
}