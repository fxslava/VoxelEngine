// The preview shares the authored production generator, palette and seed.
// Sample the 3D field over a sphere once per asset edit. Rotating the sample
// or moving the light never reruns geology or touches terrain residency.
#define CUSTOM_FRAME_DATA
#include "common.hlsli"
cbuffer PreviewData : register(b4) {
    float4 morphology, deposits, gravel, detail;
    float3 shading;
    uint preset;
    uint4 palette;
    float4 probability;
    float4 parameters;
    uint seed, octaves;
    float radius, atlasSize;
    float2 orientation, lightAngles;
    float2 outputSize;
};

float2 fold(float2 p) {
    return (1.-abs(p.yx))*float2(p.x<0.?-1.:1.,p.y<0.?-1.:1.);
}
float3 sampleDirection(uint2 texel) {
    float2 p=(float2(texel)+.5)*2./atlasSize-1.;
    float3 n=float3(p,1.-dot(abs(p),1.));
    if(n.z<0.) n.xy=fold(p);
    return normalize(n);
}
uint2 sampleTexel(float3 n) {
    float2 p=n.xy/dot(abs(n),1.);
    if(n.z<0.) p=fold(p);
    return uint2(clamp((p*.5+.5)*atlasSize,0.,atlasSize-1.));
}

#ifdef PREVIEW_BAKE
#define GEO_AUTHORED
#include "geoModes.hlsli"
#include "geoAssetPalette.hlsli"
float3 geoAssetPalette(float3 anchor,uint component,uint cellID,out uint paletteID) {
    return geoChooseMineral(palette[component],component,probability[component],
                            float(cellID>>8)*(1./16777216.),1.,paletteID);
}
#ifdef PREVIEW_P7A
#include "geoGeneratorP7a.hlsli"
#else
#include "geoGenerator.hlsli"
#endif
[numthreads(8,8,1)]
void BakeSample(uint3 id:SV_DispatchThreadID) {
    uint2 texel=id.xy+uint2(0,extraData);
    geoTuning.morph=morphology;
    geoTuning.deposits=deposits;
    geoTuning.gravel=gravel;
    geoTuning.detail=detail;
    geoTuning.shade=shading;
    geoTuning.granite=preset==5?1.:0.;
    float4 w=float4(preset==1 || preset==5,preset==2,preset==3,preset==4);
    float3 position=float3(28.,-16.,36.)+sampleDirection(texel)*radius;
    GeoSample s=geoGenerate(position,w,seed,octaves,parameters);
    RWTextures[materialId][texel]=float4(s.albedo,s.height);
}
#else
float2 rotate(float2 p,float a) {
    float s,c;
    sincos(a,s,c);
    return float2(p.x*c-p.y*s,p.x*s+p.y*c);
}
float3 toSample(float3 n) {
    n.yz=rotate(n.yz,orientation.y);
    n.xz=rotate(n.xz,orientation.x);
    return n;
}
float4 surface(float3 n) {
    return Textures[vbIdx].Load(int3(sampleTexel(toSample(n)),0));
}
// Tangent derivatives of the same normalized relief used in geoDetail.
// Reproject taps in 3D so neither the octahedron seams nor silhouette
// introduce a false step in the normal.
float relief(float3 n,float3 axis,float h,inout float occ) {
    float stride=4./atlasSize;
    float scale=32./(stride*radius);
    float a=surface(n+axis*stride).a-h;
    float b=surface(n-axis*stride).a-h;
    float slope=max(0.,.5*(a+b)*scale);
    occ+=slope*rsqrt(1.+slope*slope)*saturate(shading.z/(stride*radius));
    return clamp((a-b)*.5*scale*shading.x,-4.,4.);
}
[numthreads(8,8,1)]
void LightSample(uint3 id:SV_DispatchThreadID) {
    float2 p=(id.xy+.5-outputSize*.5)/(outputSize.y*.43);
    p.y=-p.y-.04;
    float3 bg=lerp(float3(.025,.034,.045),float3(.071,.087,.102),saturate(.6+.42*p.y));
    float2 shadow=float2((p.x-.08)*1.48,(p.y+1.)*10.);
    bg*=1.-.74*exp(-dot(shadow,shadow));
    float r2=dot(p,p);
    float3 rgb=bg;
    if(r2<1.) {
        float3 n=float3(p,sqrt(1.-r2));
        float4 s=surface(n);
        float3 tangent=normalize(cross(abs(n.y)<.98?float3(0,1,0):float3(0,0,1),n));
        float3 bitangent=cross(n,tangent);
        float occ=0.;
        float dx=relief(n,tangent,s.a,occ);
        float dy=relief(n,bitangent,s.a,occ);
        float3 normal=normalize(n-tangent*dx-bitangent*dy);
        float visibility=exp(-.92*occ*shading.y);
        float3 light=float3(sin(lightAngles.x)*cos(lightAngles.y),
                            sin(lightAngles.y),cos(lightAngles.x)*cos(lightAngles.y));
        float direct=saturate(dot(normal,light))*saturate(.5+2.*dot(n,light));
        float3 sky=lerp(float3(.11,.09,.08),float3(.31,.36,.44),.5+.5*normal.y);
        float rim=.22*pow(1.-n.z,3.);
        float3 color=s.rgb*(sky*visibility+float3(1.05,1.,.92)*direct+rim);
        rgb=lerp(bg,color,saturate((1.-r2)*outputSize.y*.215));
    }
    RWTextures[materialId][id.xy]=float4(pow(saturate(rgb),1./2.2),1.);
}
#endif
