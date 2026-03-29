// ==========================================
// VERTEX SHADER
// ==========================================
cbuffer MVPBuffer : register(b0) {
    matrix mvp;
};

struct VSInput {
    float3 position : POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
};

struct PSInput {
    float4 position : SV_POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
};

PSInput VSMain(VSInput input) {
    PSInput output;
    
    // Correct Row-Major multiplication: Vector * Matrix
    output.position = mul(float4(input.position, 1.0f), mvp);
    
    output.color = input.color;
    output.uv = input.uv;
    return output;
}

// ==========================================
// PIXEL SHADER (GEOMETRY PASS)
// ==========================================
cbuffer MaterialData : register(b1) {
    uint textureIndex;
};

// Bindless array of all textures in the global SRV heap
Texture2D bindlessTextures[] : register(t0);
SamplerState texSampler : register(s0);

// Multiple Render Targets (MRT) Output Structure
struct GBufferOutput {
    float4 Albedo : SV_Target0;
    float4 Normal : SV_Target1;
};

GBufferOutput PSMain(PSInput input) {
    GBufferOutput output;
    
    // Sample texture from Bindless array
    float4 texColor = bindlessTextures[textureIndex].Sample(texSampler, input.uv);
    
    // Target 0: Write Albedo combined with vertex color
    output.Albedo = texColor * input.color;
    
    // Target 1: Write Normal (Temporary placeholder pointing up Z-axis)
    output.Normal = float4(0.0f, 0.0f, 1.0f, 1.0f);
    
    return output;
}