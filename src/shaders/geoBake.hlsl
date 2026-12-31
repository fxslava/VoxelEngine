#include "common.hlsli"
#define Fields RawBuffers[chunkId]
bool geoGranite() { return Fields.Load(4)!=0; }
#include "geoPalette.hlsli"

#include "geoFieldWeights.hlsli"
#ifdef GEO_AUTHORED
#include "geoAsset.hlsli"
#include "geoAlbedo.hlsli"
#endif
// The generator and its site anchors share one scaled coordinate system.
// Sample the editable field back in world metres, never in tiled coordinates.
float4 geoWeights(float3 site) { return geoFieldWeights(site/geoBump.w); }
#include "geoGenerator.hlsli"
#include "geoVegetationBake.hlsli"
uint geoPack(float4 v) {
    uint4 b=uint4(saturate(v)*255+.5);
    return b.x|(b.y<<8)|(b.z<<16)|(b.w<<24);
}
#ifdef ISOLITH_GRAPH
#include "graphSurface.hlsli"
#endif
[numthreads(64,1,1)]
void Bake(uint3 group:SV_GroupID,uint threadID:SV_GroupIndex) {
    // Morton order puts each consecutive eight threads in a 2x2x2 cube,
    // and sixteen in a 4x2x2 slab. Keep the atlas and height indices XYZ.
    uint x=(threadID&1)|((threadID>>2)&2);
    uint y=((threadID>>1)&1)|((threadID>>3)&2);
    uint z=((threadID>>2)&1)|((threadID>>4)&2);
    uint lane=x+4*y+16*z;
    // Camera and edit batches share one job buffer. The second indirect
    // dispatch begins after the actual admissions, not the camera grant.
    uint jobs=vbIdx&0x7fffffffu;
    uint first=0;
    [branch] if(vbIdx&0x80000000u) first=RawBuffers[jobs].Load(108);
    uint start=(group.x+first)*112;
    int4 k=asint(RawBuffers[jobs].Load4(start));
    uint2 meta=RawBuffers[jobs].Load2(start+16);
    float4 grid=asfloat(RawBuffers[jobs].Load4(start+80));
    float pitch=grid.w*float(1u<<(k.w+4))/16.;
    [branch] if(vegViews.w && lane<32) vegetationBake(meta.x,lane,k,grid.xyz+float3(k.xyz*4)*pitch,pitch);
    int3 coord=k.xyz*4+int3(x,y,z);
    float3 p=grid.xyz+float3(coord)*pitch;
#ifdef GEO_AUTHORED
    float4 w=geoBlend(p);
    uint count=geoOctaves;
#else
    float4 w=geoFieldWeights(p);
    uint count=Fields.Load(8);
#endif
    GeoSample s=geoGenerate(p*geoBump.w,w,meta.y,count,asfloat(Fields.Load4(16)));
#ifdef ISOLITH_GRAPH
    graphBake(meta.x,lane,grid.xyz+float3(k.xyz*4)*pitch,p,k.w,pitch,meta.y,coord,grid.xyz,s.albedo);
#endif
#ifdef GEO_AUTHORED
    s.albedo=terrainColor(s.albedo,p);
#endif
    uint address=64*meta.x+lane;
    uint color=geoPack(float4(pow(saturate(s.albedo),1./2.2),0))|(s.paletteID<<24);
    RWRawBuffers[materialId].Store4(address*16,uint4(color,0xff808080,geoPack(w),s.cellID));
    RWRawBuffers[extraData].Store(address*4,asuint(s.height));
}
