#include "common.hlsli"
#include "w6Address.hlsli"
#define W6_TABLE RawBuffers[w6Table]
#include "w6Slots.hlsli"

// Reuse heights, never evaluate geology here. The whole 4^3 page and
// the addresses of its 26 potential neighbors fit in 364 bytes of LDS.
groupshared uint owners[27];
groupshared float tile[64];
float pageHeight(int3 d,uint i,float fallback) {
    uint owner=owners[13+d.x+3*d.y+9*d.z];
    if(owner==~0u) return fallback;
    return asfloat(RawBuffers[geoHeight].Load((owner*64+i)*4));
}
float neighbor(int3 q,float fallback) {
    uint3 t=asuint(q)&3;
    uint i=t.x+4*t.y+16*t.z;
    int3 d=q>>2;
    if(all(d==0)) return tile[i];
    return pageHeight(d,i,fallback);
}
static const int3 directions[9]={
    int3(1,0,0),int3(0,1,0),int3(0,0,1),
    int3(1,1,0),int3(1,-1,0),int3(1,0,1),
    int3(1,0,-1),int3(0,1,1),int3(0,1,-1)
};
[numthreads(64,1,1)]
void Detail(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    int4 k=asint(RawBuffers[vbIdx].Load4((group.x+extraData)*16));
    uint slot=uint(k.w)>>4, lod=k.w&15;
    uint index=slot*64+lane;
    float h=asfloat(RawBuffers[geoHeight].Load(index*4));
    tile[lane]=h;
    // Every tap can cross at most two page faces. The axial directions
    // cover the single-face crossings of the diagonal taps as well.
    uint count=geoQuality==2?9:3;
    if(lane<2*count) {
        int3 d=directions[lane>>1];
        if(lane&1) d=-d;
        owners[13+d.x+3*d.y+9*d.z]=w6Slot(k.xyz+d,lod);
    }
    GroupMemoryBarrierWithGroupSync();
    int3 local=int3(lane&3,(lane>>2)&3,lane>>4);
    float pitch=w6Grid.w*float(1u<<lod);
    float scale=32./(pitch*geoBump.w);
    float3 grad=0;
    float occ=0;
    [loop] for(uint j=0;j<count;j++) {
        int3 d=directions[j];
        float a=neighbor(local+d,-1.),b=neighbor(local-d,-1.);
        if(j<3) {
            float diff=(a>=0 && b>=0) ? (a-b)*.5 : a>=0 ? a-h : b>=0 ? h-b : 0.;
            grad[j]=diff*scale;
        }
        if(!geoQuality || min(a,b)<0) continue;
        float2 horizon=float2(a-h,b-h);
        float invLen=j<3?1.:.70710678;
        [unroll] for(int stepSize=2;stepSize<=4;stepSize*=2) {
            if(pitch*stepSize<=geoAO.z*invLen) {
                // One page away, each tap retains this thread's local index.
                float2 sampleH;
                if(stepSize==4) sampleH=float2(pageHeight(d,lane,-1.),pageHeight(-d,lane,-1.));
                else sampleH=float2(neighbor(local+d*stepSize,-1.),neighbor(local-d*stepSize,-1.));
                horizon=max(horizon,lerp(horizon,(sampleH-h)/stepSize,step(0,sampleH)));
            }
        }
        // Opposite signed horizons cancel the slope of a planar ramp.
        float slope=max(0.,.5*(horizon.x+horizon.y)*scale*invLen);
        occ+=slope*rsqrt(1.+slope*slope)*saturate(geoAO.z*invLen/pitch);
    }
    float visibility=exp(-.23*occ*(8./count));
    uint3 encoded=uint3(round(clamp(grad*.25,-1.,1.)*127.+128.));
    RWRawBuffers[materialId].Store(index*16+4,encoded.x|(encoded.y<<8)|(encoded.z<<16)|(uint(visibility*255+.5)<<24));
}
