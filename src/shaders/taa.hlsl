#include "common.hlsli"

[numthreads(8, 8, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID) {
    uint width, height;
    RWTextures[extraData].GetDimensions(width, height);
    float2 resolution = float2(width, height);

    if (DTid.x >= (uint)resolution.x || DTid.y >= (uint)resolution.y) return;

    int2 pos = DTid.xy;
    float2 uv = (float2(pos) + 0.5f) / resolution;

    float3 currentColor = Textures[vbIdx].Load(int3(pos, 0)).rgb;
    float2 velocity = Textures[chunkId].Load(int3(pos, 0)).rg;

    float2 historyUV = uv - velocity;

    float3 historyColor = Textures[materialId].SampleLevel(linearSampler, historyUV, 0).rgb;

    float3 minColor = currentColor;
    float3 maxColor = currentColor;

    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            if (x == 0 && y == 0) continue;
            float3 neighbor = Textures[vbIdx].Load(int3(pos + int2(x, y), 0)).rgb;
            minColor = min(minColor, neighbor);
            maxColor = max(maxColor, neighbor);
        }
    }

    historyColor = clamp(historyColor, minColor, maxColor);

    float blendFactor = (historyUV.x < 0.0 || historyUV.x > 1.0 || historyUV.y < 0.0 || historyUV.y > 1.0) ?
        1.0 : 0.1;

    float3 finalColor = lerp(historyColor, currentColor, blendFactor);

    RWTextures[extraData][pos] = float4(finalColor, 1.0f);
}
