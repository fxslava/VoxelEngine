#include "common.hlsli"

#define BLOCK_SIZE 8

// ==========================================
// SM 6.5 Bindless (Unbounded Arrays)
// Ensure your Global Root Signature maps 
// these registers (t0 and u0) to Descriptor Tables!
// ==========================================

[numthreads(BLOCK_SIZE, BLOCK_SIZE, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID) {
    // Access arrays by index from the Bindless Registry
    // pushData.srcIdx -> vbIdx, pushData.dstIdx -> chunkId
    Texture2D<float4> srcTex = Textures[vbIdx];
    RWTexture2D<float4> dstTex = RWTextures[chunkId];

    uint dstWidth, dstHeight;
    dstTex.GetDimensions(dstWidth, dstHeight);

    if (DTid.x >= dstWidth || DTid.y >= dstHeight) return;
    
    uint srcWidth, srcHeight, numLevels;
    // pushData.srcMipLevel -> materialId
    srcTex.GetDimensions(materialId, srcWidth, srcHeight, numLevels);

    float2 texelSize = float2(1.0f / srcWidth, 1.0f / srcHeight);
    float2 uv = (float2(DTid.xy) + 0.5f) * texelSize * 2.0f;

    float4 color = srcTex.SampleLevel(linearSampler, uv, materialId);

    dstTex[DTid.xy] = color;
}