#define CUSTOM_FRAME_DATA
#include "common.hlsli"

cbuffer MeterSettings : register(b4) {
    float4 limits;     // lower/upper percentile, min/max EV
    float4 adaptation; // brighten, darken, seconds, compensation
    uint resetMeter, automaticLamp;
};

// A fixed number of tiles avoids any dependence on viewport-sized atomic buffers.
// Every fourth pixel in both directions represents a 4x4 pixel footprint.
groupshared uint histogram[64];
[numthreads(8,8,1)]
void Histogram(uint3 id:SV_DispatchThreadID, uint3 group:SV_GroupID, uint lane:SV_GroupIndex) {
    histogram[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint w,h;
    Textures[vbIdx].GetDimensions(w,h);
    for(uint y=id.y*4;y<h;y+=18*32)
    for(uint x=id.x*4;x<w;x+=32*32) {
        float l=Textures[vbIdx].Load(int3(x,y,0)).a;
        uint bin=uint(clamp((log2(max(l,1e-6))+14)*3.2,0,63));
        InterlockedAdd(histogram[bin],1);
    }
    GroupMemoryBarrierWithGroupSync();
    RWTextures[extraData][uint2(lane,group.x+32*group.y)]=float(histogram[lane]).xxxx;
}

[numthreads(64,1,1)]
void Reduce(uint lane:SV_GroupIndex) {
    uint count=0;
    [loop] for(uint tile=0;tile<576;++tile)
        count+=uint(Textures[vbIdx].Load(int3(lane,tile,0)).r);
    histogram[lane]=count;
    GroupMemoryBarrierWithGroupSync();
    if(lane!=0) return;
    uint samples=0, peak=1;
    [loop] for(int i=0;i<64;i++){
        samples+=histogram[i];
        peak=max(peak,histogram[i]);
    }
    float low=limits.x*samples, high=limits.y*samples;
    float sum=0, weight=0, prefix=0;
    [loop] for(int j=0;j<64;j++){
        float next=prefix+histogram[j];
        float mass=max(0,min(next,high)-max(prefix,low));
        sum+=mass*((j+.5)/3.2-14);
        weight+=mass;
        prefix=next;
        RWTextures[extraData][uint2(j+1,0)]=float4(float(histogram[j])/peak,mass>0,0,0);
    }
    float mean=sum/max(1,weight);
    // Suppress sensor gain in a sealed black room. The metering input never
    // contains the camera light, exposure gain, bloom or editor helpers.
    float target=clamp(log2(.18)-max(mean,-7)+adaptation.w,limits.z,limits.w);
    target=lerp(clamp(0,limits.z,limits.w),target,smoothstep(-13,-8,mean));
    float cave=automaticLamp ? 1-smoothstep(-7.5,-4,mean) : 0;
    float2 state=float2(target,cave);
    if(!resetMeter) {
        float2 old=Textures[chunkId].Load(int3(0,0,0)).xy;
        float rate=target>old.x?adaptation.x:adaptation.y;
        if(abs(target-old.x)<.035) state.x=old.x;
        state=lerp(old,state,1-exp(-adaptation.z*float2(rate,2.4)));
        state.x=clamp(state.x,limits.z,limits.w);
    }
    RWTextures[extraData][uint2(0,0)]=float4(state,mean,target);
}
