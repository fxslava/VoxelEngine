#define BLOCK_SIZE 8

struct PushConstants {
    uint srcIdx;        
    uint dstIdx;        
    uint srcMipLevel;   
    uint extraData;     
};

ConstantBuffer<PushConstants> pushData : register(b0);
SamplerState linearSampler : register(s0);

// ==========================================
// SM 6.5 Bindless (Unbounded Arrays)
// Убедись, что твоя Global Root Signature мапит 
// эти регистры (t0 и u0) на Descriptor Tables!
// ==========================================
Texture2D<float4>   bindlessSRVs[] : register(t0, space0);
RWTexture2D<float4> bindlessUAVs[] : register(u0, space0);

[numthreads(BLOCK_SIZE, BLOCK_SIZE, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID) {
    // Обращаемся к массивам по индексу из Bindless Registry
    Texture2D<float4> srcTex = bindlessSRVs[pushData.srcIdx];
    RWTexture2D<float4> dstTex = bindlessUAVs[pushData.dstIdx];

    uint dstWidth, dstHeight;
    dstTex.GetDimensions(dstWidth, dstHeight);

    if (DTid.x >= dstWidth || DTid.y >= dstHeight) return;

    uint srcWidth, srcHeight, numLevels;
    srcTex.GetDimensions(pushData.srcMipLevel, srcWidth, srcHeight, numLevels);

    float2 texelSize = float2(1.0f / srcWidth, 1.0f / srcHeight);
    float2 uv = (float2(DTid.xy) + 0.5f) * texelSize * 2.0f;

    float4 color = srcTex.SampleLevel(linearSampler, uv, pushData.srcMipLevel);

    dstTex[DTid.xy] = color;
}