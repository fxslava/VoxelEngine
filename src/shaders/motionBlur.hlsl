#define CUSTOM_FRAME_DATA
#include "common.hlsli"

cbuffer MotionData : register(b4) {
    row_major float4x4 skyToPrevious;
    float4 forwardDepth;
    float exposureRatio, radiusLimit;
    uint maxTaps, leafTexture;
};

// Match the full-lighting winner. Foliage writes clip W and velocity
// over the terrain without changing GBuffer_WorldPos. Sky is depth zero.
float receiverDepth(int2 pixel) {
    [branch] if(leafTexture!=0xffffffffu) {
        float leaf=Textures[leafTexture].Load(int3(pixel,0)).a;
        if(leaf>0) return leaf;
    }
    float4 surface=Textures[materialId].Load(int3(pixel,0));
    return surface.w>.5 ? max(.0001,dot(float4(surface.xyz,1),forwardDepth)) : 0;
}

[numthreads(8,8,1)]
void CSMain(uint3 tid:SV_DispatchThreadID) {
    uint width,height;
    RWTextures[extraData].GetDimensions(width,height);
    if(tid.x>=width || tid.y>=height) return;

    int2 p=int2(tid.xy);
    float2 size=float2(width,height);
    float z=receiverDepth(p);
    float2 speed;
    [branch] if(z>0) {
        speed=Textures[chunkId].Load(int3(p,0)).xy;
    } else {
        float2 uv=(float2(p)+.5)/size;
        float4 old=mul(float4(uv*float2(2,-2)+float2(-1,1),1,1),skyToPrevious);
        speed=old.w>0 ? uv-(old.xy/old.w*float2(.5,-.5)+.5) : 0;
    }
    if(!all(isfinite(speed)) || any(abs(speed)>1)) speed=0;
    float2 span=.5*speed*size*exposureRatio;
    float radius=length(span);
    span*=min(1.,radiusLimit/max(.0001,radius));
    radius=min(radius,radiusLimit);
    float4 center=Textures[vbIdx].Load(int3(p,0));

    // Wave-sized subtiles of each 8x8 group. A stationary tile performs no
    // gathers. Never dilate a fast neighbor's direction across silhouettes.
    float peak=WaveActiveMax(radius);
    [branch] if(peak<.5) {
        RWTextures[extraData][p]=center;
        return;
    }

    float3 color=center.rgb;
    float weight=1.;
    [branch] if(radius>=.5) {
        // Integrate each tap's overlap with a box shutter. Endpoints fade
        // in continuously without rescaling all offsets on each new tap.
        // Once the tap budget fills, stretch the strata to cover the span.
        uint limit=maxTaps/2u;
        float halfWidth=min(radius,float(limit)+.5);
        uint pairs=min(limit,(uint)floor(halfWidth+.5));
        float2 stride=span/halfWidth;
        [loop] for(uint i=1;i<=pairs;++i) {
            int2 offset=int2(round(stride*i));
            float overlap=saturate(halfWidth+.5-float(i));
            [unroll] for(int side=-1;side<=1;side+=2) {
                int2 q=p+offset*side;
                if(any(q<0) || any(q>=int2(width,height))) continue;
                float other=receiverDepth(q);
                if((z==0)!=(other==0)) continue;
                float tolerance=max(.005,.015*z);
                float w=1.-smoothstep(.35,1.,abs(other-z)/tolerance);
                if(w<=0) continue;
                // Point loads protect the rejected side of a silhouette.
                w*=overlap;
                color+=w*Textures[vbIdx].Load(int3(q,0)).rgb;
                weight+=w;
            }
        }
    }
    RWTextures[extraData][p]=float4(color/weight,center.a);
}
