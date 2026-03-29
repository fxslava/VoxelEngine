// ==========================================
// GLOBAL ROOT SIGNATURE LAYOUT
// ==========================================

cbuffer RootConstants : register(b0) {
    uint textureIndex;
    uint chunkId;      
    uint materialId;   
};

cbuffer SceneData : register(b1) {
    matrix model;
    matrix view;
    matrix proj;
    matrix mvp;
};

Texture2D bindlessTextures[] : register(t0);

SamplerState texSampler : register(s0);

// ==========================================
// VERTEX SHADER
// ==========================================
struct VSInput {
    float3 position : POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
    float3 normal   : NORMAL;
};

struct PSInput {
    float4 position : SV_POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
    float3 normal   : NORMAL;
};

PSInput VSMain(VSInput input) {
    PSInput output;
    output.position = mul(float4(input.position, 1.0f), mvp);
    output.normal = normalize(mul(input.normal, (float3x3)model));
    output.color = input.color;
    output.uv = input.uv;
    return output;
}

// ==========================================
// PIXEL SHADER (GEOMETRY PASS)
// ==========================================
struct GBufferOutput {
    float4 Albedo : SV_Target0;
    float4 Normal : SV_Target1;
};

GBufferOutput PSMain(PSInput input) {
    GBufferOutput output;
    
    float4 texColor = bindlessTextures[textureIndex].Sample(texSampler, input.uv);
    
    output.Albedo = texColor * input.color;
    
    float3 worldNormal = normalize(input.normal);
    output.Normal = float4(worldNormal * 0.5f + 0.5f, 1.0f);
    
    return output;
}