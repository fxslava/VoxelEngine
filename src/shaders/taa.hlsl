#include "common.hlsli"

[numthreads(8, 8, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID) {
    // Parameter interpretation:
    // colorIdx    -> vbIdx       (Current frame SceneColor)
    // velocityIdx -> chunkId     (GBuffer_Velocity)
    // historyIdx  -> materialId  (Previous frame HistoryRead)
    // outputIdx   -> extraData   (Where to write: HistoryWrite UAV)

    uint width, height;
    RWTextures[extraData].GetDimensions(width, height);
    float2 resolution = float2(width, height);

    if (DTid.x >= (uint)resolution.x || DTid.y >= (uint)resolution.y) return;

    int2 pos = DTid.xy;
    float2 uv = (float2(pos) + 0.5f) / resolution;

    // 1. Read current color and velocity
    float3 currentColor = Textures[vbIdx].Load(int3(pos, 0)).rgb;
    float2 velocity = Textures[chunkId].Load(int3(pos, 0)).rg;

    // 2. Find pixel coordinates in the PREVIOUS frame
    float2 historyUV = uv - velocity;
    
    // 3. Read history (with bilinear interpolation)
    float3 historyColor = Textures[materialId].SampleLevel(linearSampler, historyUV, 0).rgb;
    
    // 4. NEIGHBORHOOD CLAMPING (Ghosting elimination)
    // Gather 3x3 neighbors from the current frame to determine allowed color boundaries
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

    // Clamp history color to the boundaries of current neighbors (kills ghosting)
    historyColor = clamp(historyColor, minColor, maxColor);
    
    // 5. BLENDING
    // Blend: 10% new frame, 90% history (classic TAA ratio)
    // If out of bounds - take 100% of the new frame
    float blendFactor = (historyUV.x < 0.0 || historyUV.x > 1.0 || historyUV.y < 0.0 || historyUV.y > 1.0) ?
        1.0 : 0.1;
    
    float3 finalColor = lerp(historyColor, currentColor, blendFactor);

    // 6. Write result
    RWTextures[extraData][pos] = float4(finalColor, 1.0f);
}