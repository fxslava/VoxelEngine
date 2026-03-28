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
    output.position = mul(float4(input.position, 1.0f), mvp);
    output.color = input.color;
    output.uv = input.uv;
    return output;
}

cbuffer MaterialData : register(b1) {
    uint textureIndex;
};

Texture2D bindlessTextures[] : register(t0);
SamplerState texSampler : register(s0);

float4 PSMain(PSInput input) : SV_TARGET {
    float4 texColor = bindlessTextures[textureIndex].Sample(texSampler, input.uv);
    
    return texColor * input.color;
}