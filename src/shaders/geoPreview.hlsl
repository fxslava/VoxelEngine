// The preview shares the authored production generator, palette and seed.
// Sample the 3D field on each shape once per asset edit. Rotating the sample
// or moving the light never reruns geology or touches terrain residency.
#define CUSTOM_FRAME_DATA
#include "common.hlsli"
cbuffer PreviewData : register(b4) {
    float4 morphology, deposits, gravel, detail;
    float3 shading;
    uint preset;
    uint4 count;
    float4 colors[64];
    float4 parameters;
    uint seed, octaves;
    float radius;
    uint shape;
    float4 enabledDeposits;
    float2 orientation, lightAngles;
    uint viewShape;
    float zoom;
    float2 outputSize;
    float atlasSize;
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
float3 geoAssetPalette(float3 anchor,uint component,uint cellID,out uint paletteID) {
    float r=float(cellID>>8)*(1./16777216.);
    uint base=component*16;
    uint end=base+clamp(count[component],1u,16u);
    paletteID=base;
    [loop] for(uint j=base;j<end;++j) {
        paletteID=j;
        if(r<colors[j].w) break;
    }
    return colors[paletteID].rgb;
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
    geoTuning.enabled=enabledDeposits.xyz;
    geoTuning.granite=preset==5?1.:0.;
    float4 w=float4(preset==1 || preset==5,preset==2,preset==3,preset==4);
    float3 local=sampleDirection(texel);
    if(shape==1) local/=max(max(abs(local.x),abs(local.y)),abs(local.z));
    if(shape==2) local=float3((float2(texel)+.5)*2./atlasSize-1.,0.);
    float3 position=float3(28.,-16.,36.)+local*radius;
    GeoSample s=geoGenerate(position,w,seed,octaves,parameters);
    RWTextures[materialId][texel]=float4(s.albedo,s.height);
}
#else
float2 rotate(float2 p,float a) {
    float s,c;
    sincos(a,s,c);
    return float2(p.x*c-p.y*s,p.x*s+p.y*c);
}
// A cube initially shows three faces, even with zero orbit in an old profile.
float2 orbit() {
    return orientation+(shape==1 ? float2(.64,-.43) : float2(0,0));
}
float3 toSample(float3 n) {
    n.yz=rotate(n.yz,orbit().y);
    n.xz=rotate(n.xz,orbit().x);
    return n;
}
float3 toView(float3 p) {
    p.xz=rotate(p.xz,-orbit().x);
    p.yz=rotate(p.yz,-orbit().y);
    return p;
}
float4 surface(float3 p) {
    uint2 uv=shape==2 ? uint2(clamp((p.xy*.5+.5)*atlasSize,0.,atlasSize-1.)) : sampleTexel(p);
    return Textures[vbIdx].Load(int3(uv,0));
}

// Orthographic ray in the rotated object's local coordinates. Intersect
// the actual faces so lighting and the mineral sample follow the object.
bool intersectShape(float2 uv,out float3 p,out float3 n) {
    float scale=shape==1 ? .65 : shape==2 ? .88 : 1.;
    float3 origin=toSample(float3(uv/(zoom*scale),0.));
    float3 ray=toSample(float3(0,0,1));
    float3 inv=sign(ray+1e-12)/max(abs(ray),.000001);
    if(shape==2) {
        p=origin-ray*origin.z*inv.z;
        n=float3(0,0,sign(ray.z));
        return abs(ray.z)>.0001 && all(abs(p.xy)<=1.);
    }
    if(shape==1) {
        float3 u=(-1.-origin)*inv,v=(1.-origin)*inv;
        float3 lo=min(u,v),hi=max(u,v);
        float t=min(hi.x,min(hi.y,hi.z));
        p=origin+t*ray;
        n=(t==hi.x ? float3(1,0,0) : t==hi.y ? float3(0,1,0) : float3(0,0,1))*sign(ray);
        return max(lo.x,max(lo.y,lo.z))<=t;
    }
    float d=1.-dot(origin,origin);
    p=n=origin+ray*sqrt(max(d,0.));
    return d>=0.;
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
    float3 pointOnShape,n;
    float3 rgb=bg;
    if(intersectShape(p,pointOnShape,n)) {
        float4 s=surface(pointOnShape);
        float3 tangent=normalize(cross(abs(n.y)<.98?float3(0,1,0):float3(0,0,1),n));
        float3 bitangent=cross(n,tangent);
        float occ=0.;
        float dx=relief(pointOnShape,tangent,s.a,occ);
        float dy=relief(pointOnShape,bitangent,s.a,occ);
        float3 normal=toView(normalize(n-tangent*dx-bitangent*dy));
        n=toView(n);
        float visibility=exp(-.92*occ*shading.y);
        float3 light=float3(sin(lightAngles.x)*cos(lightAngles.y),
                            sin(lightAngles.y),cos(lightAngles.x)*cos(lightAngles.y));
        float direct=saturate(dot(normal,light))*saturate(.5+2.*dot(n,light));
        float3 sky=lerp(float3(.11,.09,.08),float3(.31,.36,.44),.5+.5*normal.y);
        float rim=.22*pow(saturate(1.-n.z),3.);
        float3 color=s.rgb*(sky*visibility+float3(1.05,1.,.92)*direct+rim);
        rgb=color;
    }
    RWTextures[materialId][id.xy]=float4(pow(saturate(rgb),1./2.2),1.);
}
#endif
