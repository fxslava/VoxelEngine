struct Vertex {
    float3 position;
    float4 color;
    float2 uv;
    float3 normal;
};

cbuffer RootConstants : register(b0) {
    uint vertexBufferIndex;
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

Texture2D bindlessTextures[] : register(t0, space0);
StructuredBuffer<Vertex> BindlessVertices[] : register(t0, space1);

SamplerState texSampler : register(s0);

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

// ==========================================
// VERTEX SHADER 1: IA
// ==========================================
PSInput VSMain_IA(VSInput input) {
    PSInput output;
    output.position = mul(float4(input.position, 1.0f), mvp);
    output.normal = normalize(mul(input.normal, (float3x3)model));
    output.color = input.color;
    output.uv = input.uv;
    return output;
}

// ==========================================
// VERTEX SHADER 2: Bindless Vertex Pulling
// ==========================================
PSInput VSMain_Bindless(uint vertexID : SV_VertexID) {
    Vertex v = BindlessVertices[vertexBufferIndex][vertexID];

    PSInput output;
    output.position = mul(float4(v.position, 1.0f), mvp);
    output.normal = normalize(mul(v.normal, (float3x3)model));
    output.color = v.color;
    output.uv = v.uv;
    return output;
}

// ==========================================
// PIXEL SHADER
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