// Raster only receiver data. The fullscreen lighting shader resolves
// the winning thin leaf once, irrespective of blade and card overdraw.
struct FoliageOutput {
    float4 albedoDepth : SV_Target0;
    float2 motion : SV_Target1;
    float4 normals : SV_Target2;
};

float3 safeLeafNormal(float3 n,float3 fallback) {
    float l2=dot(n,n);
    return l2>1e-16 ? n*rsqrt(l2) : fallback;
}

float2 packLeafNormal(float3 n) {
    float2 p=n.xy/max(dot(abs(n),1.),1e-8);
    if(n.z<0) p=(1-abs(p.yx))*float2(p.x<0?-1:1,p.y<0?-1:1);
    return p*.5+.5;
}

FoliageOutput storeFoliage(float2 pixel,float clipW,float3 world,float3 albedo,float3 N,float3 outward) {
    FoliageOutput o;
    if(dot(N,N)<1e-16) N=outward;
    if(dot(N,eye-world)<0) N=-N;
    o.normals=float4(packLeafNormal(N),packLeafNormal(outward));
    o.albedoDepth=float4(albedo,clipW);
    float2 uv=pixel/outputSize;
    float4 old=mul(float4(world,1),foliagePreviousVP);
    float2 previousUV=old.xy/max(old.w,.0001)*float2(.5,-.5)+.5;
    o.motion=clamp(uv-foliageJitter*float2(.5,-.5)-previousUV,-2,2);
    return o;
}
