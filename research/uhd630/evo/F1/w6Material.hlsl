#include "common.hlsli"
#define W6_FN
#define W6_SQRT sqrt
#define W6_FLOOR floor
#define W6_SIN sin
#define W6_ABS abs
#define W6_POW pow
#include "w6Geology.hlsli"

// One group per brick. Each component of each unique corner is read once.
groupshared float corners[12][24];
float w6Bilerp(uint i,uint c,float x,float y) {
    return lerp(lerp(corners[i][c],corners[i+1][c],x),
                lerp(corners[i+2][c],corners[i+3][c],x),y);
}
[numthreads(64,1,1)]
void Decode(uint3 g: SV_GroupID, uint t: SV_GroupIndex) {
    uint start=g.x*112;
    int4 k=asint(RawBuffers[vbIdx].Load4(start));
    uint4 meta=RawBuffers[vbIdx].Load4(start+16);
    float4 grid=asfloat(RawBuffers[vbIdx].Load4(start+80));
    uint4 tag=RawBuffers[vbIdx].Load4(start+96);
    for(uint it=t;it<12*7;it+=64) {
        uint j=it/7, c=8+2*(it%7);
        uint v=RawBuffers[vbIdx].Load(start+32+4*j);
        uint pairBits=RawBuffers[chunkId].Load(2*(v*meta.w+c));
        corners[j][c]=f16tof32(pairBits&65535);
        corners[j][c+1]=f16tof32(pairBits>>16);
    }
    GroupMemoryBarrierWithGroupSync();
    int3 coord=k.xyz*4+int3(t&3,(t>>2)&3,t>>4);
    float pitch=grid.w*(float(1u<<(k.w+4))*(1.0/16.0));
    float3 pos=grid.xyz+float3(coord)*pitch;
    float3 f=frac(float3(coord)*(float(1u<<(k.w+4))*(1.0/16.0))/float(1u<<meta.z));
    W6In a;
    a.x=pos.x;a.y=pos.y;a.z=pos.z;a.spacing=pitch;
    a.seed=meta.y;a.layer=tag.y;a.gain=asfloat(tag.x);a.surface=float(tag.z&1);
#define SOLID(C) lerp(w6Bilerp(4,C,f.x,f.y),w6Bilerp(8,C,f.x,f.y),f.z)
#define SKIN(C) w6Bilerp(0,C,f.x,f.z)
    a.r=SOLID(8);a.g=SOLID(9);a.b=SOLID(10);a.rough=SOLID(11);
    a.metal=SOLID(12);a.vein=SOLID(13);a.relief=SOLID(14);a.phase=SOLID(15);
    a.sr=SKIN(8);a.sg=SKIN(9);a.sb=SKIN(10);a.srough=SKIN(11);
    a.smetal=SKIN(12);a.svein=SKIN(13);a.srelief=SKIN(14);a.height=SKIN(15);
    a.nx=SKIN(16);a.ny=SKIN(17);a.nz=SKIN(18);a.grass=SKIN(19);a.snow=SKIN(20);
    W6Out result=w6Decode(a);
    RWRawBuffers[materialId].Store4((meta.x*64+t)*16,uint4(result.color,result.relief,result.masks,result.emission));
}
