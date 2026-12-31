#include "Blend.hlsli"

// @node id="Material.PBR" name="PBR Texture Set" category="Material" domain="Material"
// @doc "Sample an albedo + height, XY normal and packed ambient occlusion / roughness / metallic triplet."
// @input pigment editor="pbr.pigment"
// @input relief editor="pbr.relief"
// @input arm editor="pbr.arm"
// @input uv semantic="UV"
// @input u default="1,0,0"
// @input v default="0,0,1"
// @input intensity default=1
// @input n semantic="SurfaceNormal"
SurfaceMaterial sgPBR(Texture2D pigment,Texture2D relief,Texture2D arm,SamplerState wrapMode,
                      float2 uv,float mip,float3 n,float3 u,float3 v,float intensity) {
    float4 p=pigment.SampleLevel(wrapMode,uv,mip);
    float2 xy=relief.SampleLevel(wrapMode,uv,mip).xy*2-1;
    float3 a=arm.SampleLevel(wrapMode,uv,mip).rgb;
    float3 perturb=(u*xy.x+v*xy.y)*intensity;
    // Remove the component along the actual geometric normal. A flat map
    // therefore returns n on every projection, including opposing faces.
    float3 normalWS=sgUnit(n+perturb-n*dot(perturb,n),n);
    SurfaceMaterial m={p.rgb,normalWS,p.a,a.g,a.r,a.b,abs(n),float3(1,0,0)};
    return m;
}

// @node id="Material.Triplanar" name="Triplanar Projection" category="Material" domain="Material"
// @input pigment editor="pbr.pigment"
// @input relief editor="pbr.relief"
// @input arm editor="pbr.arm"
// @input p semantic="WorldPosition"
// @input n semantic="SurfaceNormal"
// @input footprint semantic="Footprint"
// @input metres editor="tileWidth" default=1.3 min=0.001 max=200
// @input rotation min=-360 max=360
// @input sharpness default=3 min=0.1 max=20
// @input contrast default=1.6 min=0 max=8
// @input width default=0.3 min=0.001 max=2
// @input intensity default=1 min=0 max=5
// @input heightGain default=1 min=0 max=5
// @input tint default="1,1,1" editor="color"
// @input aoStrength default=1 min=0 max=1
// @input planar static=1 default=0
SurfaceMaterial sgTriplanar(Texture2D pigment,Texture2D relief,Texture2D arm,SamplerState wrapMode,
    float3 p,float3 n,float footprint,float metres,float rotation,float2 offset,float3 axisOffset,
    float sharpness,float contrast,float width,float intensity,float heightGain,float heightOffset,
    float3 tint,float roughnessBias,float aoStrength,bool planar) {
    float3 weights=pow(abs(n),max(.1,sharpness));
    if(planar) weights=float3(0,1,0);
    uint w,h;
    pigment.GetDimensions(w,h);
    float mip=max(0,log2(max(w,h)*max(.000001,footprint)/max(.001,metres)));
    float a=radians(rotation),cs=cos(a),sn=sin(a);
    SurfaceMaterial samples[3];
    [unroll] for(int i=0;i<3;i++) {
        samples[i]=(SurfaceMaterial)0;
        [branch] if(weights[i]>0.00001) {
            float3 u=i==0?float3(0,1,0):i==1?float3(0,0,1):float3(1,0,0);
            float3 v=i==0?float3(0,0,1):i==1?float3(1,0,0):float3(0,1,0);
            u*=n[i]<0?-1:1;
            float3 tu=cs*u-sn*v,tv=sn*u+cs*v;
            float2 uv=float2(dot(p,tu),dot(p,tv))/max(.001,metres)+offset+axisOffset[i];
            samples[i]=sgPBR(pigment,relief,arm,wrapMode,uv,mip,n,tu,tv,intensity);
            samples[i].height=saturate((samples[i].height-.5)*heightGain+.5+heightOffset);
        } else weights[i]=0;
    }
    float3 blend=sgPriority(weights,float3(samples[0].height,samples[1].height,samples[2].height),contrast,width);
    SurfaceMaterial m=sgCombine(samples[0],samples[1],samples[2],blend);
    m.albedo*=tint;
    m.projection=blend;
    m.roughness=saturate(m.roughness+roughnessBias);
    m.ao=lerp(1,m.ao,aoStrength);
    return m;
}
