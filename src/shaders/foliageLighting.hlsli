// Full-mode forward receivers. The common frame layout, shadow atlas,
// sparse probe volumes and atmosphere are the ones used for this terrain.
#define spacing probeSpacing
#define surface probeSurface
#define w6Grid lightingGrid
#include "common.hlsli"
#include "sun.hlsli"
#include "probeSample.hlsli"
#include "atmosphere.hlsli"
#include "environment.hlsli"
#undef w6Grid
#undef surface
#undef spacing

struct FoliageOutput {
    float4 hdr : SV_Target0;
    float2 motion : SV_Target1;
};

float3 safeLeafNormal(float3 n,float3 fallback) {
    float l2=dot(n,n);
    return l2>1e-16 ? n*rsqrt(l2) : fallback;
}

FoliageOutput shadeFoliage(float2 pixel,float3 world,float3 albedo,float3 N,float3 outward) {
    float2 uv=pixel/outputSize;
    float3 toEye=cameraPos.xyz-world;
    float range=max(1e-5,length(toEye));
    float3 V=toEye/range;
    N=safeLeafNormal(N,outward);
    // Use the view-facing side of each thin leaf. Its underlying support
    // stays outward for receiver bias, sky accessibility and probe offsets.
    N*=dot(N,V)<0 ? -1 : 1;
    float3 direct=environmentDirect(world,N,outward,leafTransmission);
    [loop] for(uint id=0;id<pointLightCount;++id) {
        PointLight lamp=BindlessPointLights[pointLightsBufferIdx][id];
        float3 delta=lamp.position-world;
        float r2=lamp.radius*lamp.radius;
        float d2=dot(delta,delta);
        if(d2>=r2) continue;
        float cosine=dot(N,delta)*rsqrt(max(1e-8,d2));
        float window=saturate(1-d2*d2/(r2*r2));
        direct+=lamp.color*(lamp.intensity*window*window/(d2+.0001)*.318309886)*
            (saturate(cosine)+leafTransmission*saturate(-cosine));
    }
    IndirectSample probes=(IndirectSample)0;
    [branch] if(useProbes && foliageGather) probes=gatherLight(world,N,outward);
    float3 bounce=probes.flux.rgb*indirectScale;
    float3 fill=environmentSky(world,N,outward,probes);
    float3 radiance=albedo*(direct+bounce+fill);
    FoliageOutput o;
    float4 old=mul(float4(world,1),foliagePreviousVP);
    float2 previousUV=old.xy/max(old.w,.0001)*float2(.5,-.5)+.5;
    o.motion=clamp(uv-foliageJitter*float2(.5,-.5)-previousUV,-2,2);
    if(lightingView==1 || viewMode==0) o.hdr=float4(albedo,1);
    else if(lightingView==2 || viewMode==1) o.hdr=float4(.5+.5*N,1);
    else if(lightingView==3) o.hdr=float4(albedo*direct,1);
    else if(lightingView==4) {
        uint tile;
        float visibility=sunVisibility(world,outward,pcf,tile);
        o.hdr=float4(visibility.xxx,1);
    }
    else if(lightingView==6) o.hdr=float4(albedo*bounce,1);
    else if(lightingView>=7 && lightingView<=12) o.hdr=float4(probeDebug(probes),1);
    else {
        if(cine[3].x!=1) radiance=environmentAir(radiance,world,uv);
        o.hdr=float4(radiance+editorLight(albedo,N,V,range),dot(max(0,radiance),float3(.2126,.7152,.0722)));
    }
    return o;
}
