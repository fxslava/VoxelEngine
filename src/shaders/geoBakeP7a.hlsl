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
#include "geoGeneratorP7a.hlsli"
#include "geoVegetationBake.hlsli"
uint geoPack(float4 v) {
    uint4 b=uint4(saturate(v)*255+.5);
    return b.x|(b.y<<8)|(b.z<<16)|(b.w<<24);
}
#ifdef ISOLITH_GRAPH
#include "graphSurface.hlsli"
#endif
#include "geoBakePage.hlsli"
[numthreads(64,1,1)]
void Bake(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint3 local=uint3(lane&3,(lane>>2)&3,lane>>4);
    geoBakePage(group.x,lane,local);
}
