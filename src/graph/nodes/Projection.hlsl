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
    // Both middle UNORM codes encode a neutral component (including
    // the green channel after reversing the normal map convention).
    xy=sign(xy)*max(0.,abs(xy)-1./255.)*(255./254.);
    float3 a=arm.SampleLevel(wrapMode,uv,mip).rgb;
    float3 perturb=(u*xy.x+v*xy.y)*intensity;
    // Remove the component along the actual geometric normal. A flat map
    // therefore returns n on every projection, including opposing faces.
    float3 normalWS=sgUnit(n+perturb-n*dot(perturb,n),n);
    SurfaceMaterial m={p.rgb,normalWS,p.a,a.g,a.r,a.b,abs(n),float3(1,0,0)};
    return m;
}

// Reduce each byte of a signed grid index modulo one tile before summing.
// All factors are powers of two. This also keeps the phase consistent when
// a coarser LOD doubles the spacing and halves its site index.
float sgLatticePhase(int3 site,float3 frequency) {
    float3 f=abs(frequency);
    float3 phase=frac(f)*float3(site&255)
                +frac(f*256.)*float3((site>>8)&255)
                +frac(f*65536.)*float3((site>>16)&255)
                +frac(f*16777216.)*float3(site>>24);
    return dot(frac(phase),sign(frequency));
}
float sgWorldPhase(float3 p,float3 frequency) {
    float3 base=floor(p);
    return sgLatticePhase(int3(base),frequency)+dot(p-base,frequency);
}
float sgTilePhase(MaterialContext grid,float3 p,float3 frequency) {
    if(grid.spacing>0 && all(p==grid.position))
        return sgWorldPhase(grid.origin,frequency)+sgLatticePhase(grid.site,grid.spacing*frequency);
    return sgWorldPhase(p,frequency);
}

// @node id="Material.Triplanar" name="Triplanar Projection" category="Material" domain="Material"
// @input pigment editor="pbr.pigment"
// @input relief editor="pbr.relief"
// @input arm editor="pbr.arm"
// @input p semantic="WorldPosition"
// @input n semantic="SurfaceNormal"
// @input footprint semantic="Footprint"
// @input grid semantic="Context"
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
    float3 p,float3 n,float footprint,MaterialContext grid,float metres,float rotation,float2 offset,float3 axisOffset,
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
            float size=max(.001,metres);
            float2 uv;
            [branch] if(any(abs(p)>size*2048.))
                uv=float2(sgTilePhase(grid,p,tu/size),sgTilePhase(grid,p,tv/size));
            else uv=float2(dot(p,tu),dot(p,tv))/size;
            uv+=offset+axisOffset[i];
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
