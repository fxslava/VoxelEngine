#include "geoBench.hlsli"
bool geoGranite() { return preset==5; }
float4 geoWeights(float3 world) {
    if(preset==0) return 0.;
    if(preset==1 || preset==5) return float4(1.,0.,0.,0.);
    if(preset==2) return float4(0.,1.,0.,0.);
    if(preset==3) return float4(0.,0.,1.,0.);
    if(preset==4) return float4(0.,0.,0.,1.);
    float u=saturate(.5+world.x/96.);
    float v=saturate(.5+world.z/96.);
    return float4((1.-u)*(1.-v),u*(1.-v),v*u,v*(1.-u));
}
#include "geoPalette.hlsli"
#ifdef GEO_CAPTURE_BANDS
#define GEO_TEST_BANDS flags
#endif
#include "geoGenerator.hlsli"

[numthreads(64,1,1)]
void Main(uint3 group: SV_GroupID,uint t: SV_GroupIndex) {
    uint i=group.x*64+t;
    float3 p;
    if(depth>1) {
        uint3 brick=uint3(group.x%(width/4),group.x/(width/4)%(height/4),group.x/(width*height/16));
        uint3 xyz=brick*4+uint3(t&3,(t>>2)&3,t>>4);
        p=center+(float3(xyz)-float3(width,height,depth)*.5)*zoom;
        i=(xyz.z*height+xyz.y)*width+xyz.x;
    } else {
        float2 uv=(float2(i%width,i/width)+.5-.5*float2(width,height))*(128./(height*zoom));
        p=center+float3(uv.x,0.,uv.y);
        if(view==1) p=center+float3(uv.x,uv.y,0.);
        if(view==3) p=center+float3(0.,uv.x,uv.y);
        if(view==2) p=center+float3(uv.x,.8*uv.y,.6*uv.y);
    }
    float4 w=geoWeights(p);
    GeoSample a=geoGenerate(p,w,seed,octaves,params);
    storeSample(i,a.albedo,a.height,a.cellID,a.paletteID,w.z,w.w);
}
