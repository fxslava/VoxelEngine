#include "common.hlsli"
#include "w6Address.hlsli"
#define W6_TABLE RawBuffers[w6Table]
#include "w6Slots.hlsli"
#ifdef GEO_AUTHORED
#define Fields RawBuffers[chunkId]
#define GEO_DETAIL_ONLY
#include "geoFieldWeights.hlsli"
#include "geoAsset.hlsli"
#else
#include "geoTuning.hlsli"
#endif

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
// The axial taps vary a single base-4 digit of the tile index.
// Keep both page owners live through the 1, 2 and 4 step samples.
float axialHeight(int lane,int stride,int coord,int delta,uint owner) {
    int t=coord+delta;
    int i=lane+((t&3)-coord)*stride;
    if(uint(t)<4u) return tile[i];
    if(owner==~0u) return -1.;
    return asfloat(RawBuffers[geoHeight].Load((owner*64+i)*4));
}
float axialGradient(int lane,int stride,int coord,int face,float h,
                    float pitch,float scale,inout float occ) {
    uint up=owners[13+face],down=owners[13-face];
    float a=axialHeight(lane,stride,coord,1,up);
    float b=axialHeight(lane,stride,coord,-1,down);
    float diff=(a>=0 && b>=0) ? (a-b)*.5 : a>=0 ? a-h : b>=0 ? h-b : 0.;
    if(geoQuality && min(a,b)>=0.) {
        float forward=a-h,backward=b-h;
        [unroll] for(int stepSize=2;stepSize<=4;stepSize*=2) {
            if(pitch*stepSize<=(geoAO.z*GEO_FACTOR(shade.z))) {
                float plus=axialHeight(lane,stride,coord,stepSize,up);
                float minus=axialHeight(lane,stride,coord,-stepSize,down);
                forward=max(forward,lerp(forward,(plus-h)/stepSize,step(0,plus)));
                backward=max(backward,lerp(backward,(minus-h)/stepSize,step(0,minus)));
            }
        }
        float slope=max(0.,.5*(forward+backward)*scale);
        occ+=slope*rsqrt(1.+slope*slope)*saturate((geoAO.z*GEO_FACTOR(shade.z))/pitch);
    }
    return diff*scale;
}
[numthreads(64,1,1)]
void Detail(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    if(RawBuffers[chunkId].Load(72)&8u) return;
    int4 k=asint(RawBuffers[vbIdx].Load4((group.x+extraData)*16));
    uint slot=uint(k.w)>>4, lod=k.w&15;
    // This classification belongs to the resident slot, which can be older
    // than the current graph revision while BrushFirst drains pending edits.
    [branch] if(graphViews.w) {
        uint mode=RawBuffers[graphViews.y].Load(4*slot);
        if(mode==3u || mode==5u) return;
    }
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
#ifdef GEO_AUTHORED
    geoBlend(w6Grid.xyz+float3(k.xyz*4+local)*pitch);
#endif
    float scale=32./(pitch*geoBump.w);
    float occ=0;
    float3 grad;
    grad.x=axialGradient(lane,1,local.x,1,h,pitch,scale,occ);
    grad.y=axialGradient(lane,4,local.y,3,h,pitch,scale,occ);
    grad.z=axialGradient(lane,16,local.z,9,h,pitch,scale,occ);
    [loop] for(uint j=3;j<count;j++) {
        int3 d=directions[j];
        float a=neighbor(local+d,-1.),b=neighbor(local-d,-1.);
        if(min(a,b)<0) continue;
        float2 horizon=float2(a-h,b-h);
        float invLen=.70710678;
        [unroll] for(int stepSize=2;stepSize<=4;stepSize*=2) {
            if(pitch*stepSize<=(geoAO.z*GEO_FACTOR(shade.z))*invLen) {
                // One page away, each tap retains this thread's local index.
                float2 sampleH;
                if(stepSize==4) sampleH=float2(pageHeight(d,lane,-1.),pageHeight(-d,lane,-1.));
                else sampleH=float2(neighbor(local+d*stepSize,-1.),neighbor(local-d*stepSize,-1.));
                horizon=max(horizon,lerp(horizon,(sampleH-h)/stepSize,step(0,sampleH)));
            }
        }
        // Opposite signed horizons cancel the slope of a planar ramp.
        float slope=max(0.,.5*(horizon.x+horizon.y)*scale*invLen);
        occ+=slope*rsqrt(1.+slope*slope)*saturate((geoAO.z*GEO_FACTOR(shade.z))*invLen/pitch);
    }
    grad*=GEO_FACTOR(shade.x);
    float visibility=exp(-.23*occ*GEO_FACTOR(shade.y)*(8./count));
    uint3 encoded=uint3(round(clamp(grad*.25,-1.,1.)*127.+128.));
    RWRawBuffers[materialId].Store(index*16+4,encoded.x|(encoded.y<<8)|(encoded.z<<16)|(uint(visibility*255+.5)<<24));
}
