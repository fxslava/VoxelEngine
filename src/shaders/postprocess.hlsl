struct PSInput {
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD;
};

// ==========================================
// VERTEX SHADER (Fullscreen Triangle)
// ==========================================
PSInput VSMain(uint vertexID : SV_VertexID) {
    PSInput output;
    // Магическая формула для генерации полноэкранного треугольника из 3 вершин
    output.uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(output.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return output;
}

// ==========================================
// PIXEL SHADER
// ==========================================
cbuffer Params : register(b0) {
    uint hdrTexIdx;
    uint3 _pad;
};

Texture2D<float4> bindlessTextures[] : register(t0, space0);
SamplerState texSampler : register(s0);

float4 PSMain(PSInput input) : SV_Target0 {
    // 1. Читаем линейный HDR цвет (сглаженный после TAA или сырой)
    float3 hdrColor = bindlessTextures[hdrTexIdx].SampleLevel(texSampler, input.uv, 0).rgb;

    // 2. ACES Film Tonemapping (Кинематографичный контраст)
    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;
    float3 ldrColor = saturate((hdrColor * (a * hdrColor + b)) / (hdrColor * (c * hdrColor + d) + e));

    // 3. Gamma Correction (Линейное пространство -> Пространство монитора sRGB)
    ldrColor = pow(ldrColor, float3(1.0/2.2, 1.0/2.2, 1.0/2.2));

    return float4(ldrColor, 1.0f);
}