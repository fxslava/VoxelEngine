#define CUSTOM_FRAME_DATA
#include "common.hlsli"
cbuffer Reprojection : register(b4) {
    row_major float4x4 currentToPrevious;
    float4 eye, previousEye;
    uint world, reset;
};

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

    float4 surface=Textures[world].Load(int3(pos,0));
    bool valid=surface.w>.5;
    float range=valid ? min(65000,distance(surface.xyz,eye.xyz)) : 0;
    float expected=valid ? min(65000,distance(surface.xyz,previousEye.xyz)) : 0;
    if(!valid) {
        float4 prev=mul(float4(uv*float2(2,-2)+float2(-1,1),1,1),currentToPrevious);
        historyUV=prev.xy/max(.0001,prev.w)*float2(.5,-.5)+.5;
    }
    if(reset || any(historyUV<=0) || any(historyUV>=1)) {
        RWTextures[extraData][pos]=float4(currentColor,range);
        return;
    }
    float4 old=Textures[materialId].SampleLevel(linearSampler,clamp(historyUV,.5/resolution,1-.5/resolution),0);
    // Compare the reprojected surface in the previous camera's metric.
    // Sky uses zero, so a streamed-in triangle never inherits background.
    if((old.a>0)!=valid || abs(expected-old.a)>max(.06,.007*expected) || !all(isfinite(old))) {
        RWTextures[extraData][pos]=float4(currentColor,range);
        return;
    }
    float3 historyColor=old.rgb;

    float3 minColor = currentColor;
    float3 maxColor = currentColor;

    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            if (x == 0 && y == 0) continue;
            float3 neighbor = Textures[vbIdx].Load(int3(clamp(pos + int2(x, y),0,int2(width,height)-1), 0)).rgb;
            minColor = min(minColor, neighbor);
            maxColor = max(maxColor, neighbor);
        }
    }

    historyColor = clamp(historyColor, minColor, maxColor);

    float motion=length((historyUV-uv)*resolution);
    float contrast=length(currentColor-historyColor)/(.2+length(currentColor));
    float blendFactor=saturate(.11+.45*smoothstep(1,28,motion)+.65*smoothstep(.35,1,contrast));

    float3 finalColor = lerp(historyColor, currentColor, blendFactor);

    RWTextures[extraData][pos] = float4(finalColor, range);
}
