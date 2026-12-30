#include "common.hlsli"
#include "stellarOptics.hlsli"

// One four-byte list head per tile. Zero is the terminator.
[numthreads(128,1,1)]
void Clear(uint3 tid:SV_DispatchThreadID) {
    if(tid.x<astroMeta.z) RWRawBuffers[chunkId].Store(4*tid.x,0);
}

[numthreads(128,1,1)]
void Project(uint3 tid:SV_DispatchThreadID) {
    uint id=tid.x;
    if(id>=astroMeta.y) return;
    float4 star=asfloat(RawBuffers[vbIdx].Load4(id*32));
    float4 cs=astroAxis;
    float z=cs.x*star.z-cs.y*star.x;
    float3 dir=float3(cs.x*star.x+cs.y*star.z,cs.z*star.y+cs.w*z,cs.z*z-cs.w*star.y);
    if(dir.y<=0 || dot(dir,cine[0].xyz)<=.0001) return;
    float2 center=stellarScreen(dir);
    if(any(center < -6) || any(center >= float2(astroView.zw)+6)) return;

    float3 rgb=asfloat(RawBuffers[vbIdx].Load3(32*id+16));
    float3 flux=stellarColor(rgb,astroGain.z)*star.w*astroGain.x;
    [branch] if(astroOptics.z>0) {
        // Smooth, deterministic and independent of pixel position.
        float phase=6.2831853*frac(float(id)*.618034);
        float s=cine[3].y*(3+.5*phase);
        flux*=1+astroOptics.z*lerp(.18,.025,saturate(dir.y))*(.67*sin(s+phase)+.33*sin(1.73*s));
    }

    // Normalize on the full footprint, including offscreen pixels.
    float2 base=floor(center)+.5-center;
    float4 sx=0,sy=0;
    [unroll] for(int i=-6;i<=6;++i) {
        float2 d=base+i;
        sx+=exp2(d.x*d.x*stellarKernel);
        sy+=exp2(d.y*d.y*stellarKernel);
    }
    float halo=astroOptics.x,spike=astroOptics.y;
    float4 weight=float4(1-halo-spike,halo,.5*spike,.5*spike)/(sx.xyzw*sy.xywz);
    uint node=4*astroMeta.z+64*id;
    RWRawBuffers[chunkId].Store4(node+16,asuint(float4(center,flux.rg)));
    RWRawBuffers[chunkId].Store(node+32,asuint(flux.b));
    RWRawBuffers[chunkId].Store4(node+36,asuint(weight));

    // At most four tiles cover a 13x13 footprint. Each tile has a
    // distinct next pointer inside the source record, so no append overflow.
    int2 p=int2(floor(center));
    int2 lo=max(0,p-6)/16,hi=min(int2(astroView.zw)-1,p+6)/16;
    uint link=node;
    [loop] for(int y=lo.y;y<=hi.y;++y)
        [loop] for(int x=lo.x;x<=hi.x;++x) {
            uint old;
            RWRawBuffers[chunkId].InterlockedExchange(4*(uint(x)+uint(y)*materialId),link,old);
            RWRawBuffers[chunkId].Store(link,old);
            link+=4;
        }
}
