#define CUSTOM_FRAME_DATA
#include "common.hlsli"

cbuffer SolarSettings : register(b4) {
    float2 solarUV, diskRight;
    float2 diskUp;
    float response;
    uint resetSolar, foliageDepth;
};
groupshared float4 flux[64];

// Equal-area spiral quadrature of the actual HDR disk. GBuffer.w is
// zero only for the sky. Deferred cutout foliage keeps its own clip-W
// depth, so test both receivers independently at every sub-disk sample.
[numthreads(64,1,1)]
void MeasureDisk(uint lane:SV_GroupIndex) {
    uint width,height;
    Textures[chunkId].GetDimensions(width,height);
    float s,c;
    sincos(2.39996323*lane,s,c);
    float2 uv=solarUV+sqrt((lane+.5)/64.)*(diskRight*c+diskUp*s);
    int3 p=int3(floor(uv*float2(width,height)),0);
    float4 v=0;
    if(all(uv>=0.) && all(uv<1.) && Textures[chunkId].Load(p).w<.5) {
        bool visible=true;
        [branch] if(foliageDepth!=0xffffffffu)
            visible=Textures[foliageDepth].Load(p).a<=0;
        if(visible) {
            float3 hdr=max(0.,Textures[vbIdx].Load(p).rgb);
            float peak=max(hdr.x,max(hdr.y,hdr.z));
            // Keep the color of the attenuated source. Compress radiance
            // at the upper end so extreme solar EV cannot flood the frame.
            float glare=smoothstep(1.,5.,peak)*peak/(peak+12.);
            v=float4(hdr*(glare/max(peak,.001)),1.);
        }
    }
    flux[lane]=v;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint stride=32;stride;stride>>=1) {
        if(lane<stride) flux[lane]+=flux[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane!=0) return;
    float4 now=flux[0]/64.;
    // Close immediately behind a mountain, even if the previous sample
    // was fully visible. Damp small changes of the cutout silhouette.
    [branch] if(!resetSolar && now.w>0) {
        float4 old=Textures[materialId].Load(int3(0,0,0));
        now.rgb=lerp(old.rgb*min(1.,now.w/max(.001,old.w)),now.rgb,response);
    }
    RWTextures[extraData][uint2(0,0)]=now;
}
