#include "grassContracts.hlsli"
Texture2D<float4> colorAtlas : register(t12);
#define COLOR_ATLAS colorAtlas
#define MASK_BUFFER maskData
#define bucketCount buckets
#define pitch maskPitch
static const uint surface=1,channel=0;
#include "maskSample.hlsli"
#undef pitch
#undef bucketCount
#include "grassFields.hlsli"
float sampleMask(float3 p) {
    [branch] if(!realMask) return 1.0;
    if(!buckets) return 0;
    float coverage,dy;
    bool missing,attached;
    float base=maskSample((p-maskOrigin)/maskPitch,coverage,dy,missing,attached);
    [branch] if(vegetationEdit.buckets) {
        float v=correction(vegetationEdit,p,127.f/255.f).x*255.f/127.f-1;
        base=lerp(base,step(0,v),saturate(abs(v)));
    }
    // Explicit distribution masks replace the Mountain suitability channel.
    if(!vegetationEdit.padding) return base;
    float density=0.;
    [loop] for(uint j=0;j<vegetationEdit.padding;j++) {
        uint address=48*j;
        uint4 rule=fieldEdits.Load4(address+32);
        float weight=base;
        if(rule.y&2) {
            FieldInfo grid;
            float4 origin=asfloat(fieldEdits.Load4(address));
            uint4 info=fieldEdits.Load4(address+16);
            grid.origin=origin.xyz; grid.pitch=origin.w;
            grid.offset=info.x; grid.buckets=info.y; grid.linearFilter=info.z; grid.padding=0;
            weight=asfloat(rule.w);
            if(info.y) weight=correction(grid,p,weight)[rule.x];
        }
        density+=(rule.y&1?1.-weight:weight)*asfloat(rule.z);
    }
    return saturate(density);
}
float3 rotateGrass(float4 q,float3 v) {
    return v+2*cross(q.xyz,cross(q.xyz,v)+q.w*v);
}
#undef MASK_BUFFER
#include "colorSample.hlsli"
#include "grassDistribution.hlsli"
#include "grassVisibility.hlsli"
// Use exactly the deferred terrain filter and residency rules. The grass
// pass uses root SRVs instead of the lighting pass's bindless descriptors.
#define W6_RESOLVE_ONLY
#define W6_FILTER
#define W6_POOL terrainPool
#define W6_TABLE terrainTable
#define cameraPos eye
#include "w6Lighting.hlsli"
#undef cameraPos
#include "grassGeometry.hlsli"

[numthreads(256,1,1)]
void ResetGrass(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x;
    if(i<3*bitWords) bits[i]=0;
    if(i<36) stats[i]=0;
    if(i<3) {
        uint references=bladeCount[i]*(15u-6u*i);
        uint offset=i*(indexedDraw ? 20u : 16u);
        args.Store4(offset,uint4(displayMode<3?6:references,0,0,0));
        if(indexedDraw) args.Store(offset+16,0);
    }
}

cbuffer DrawInfo : register(b1) { uint drawLod; float2 outputSize; }
StructuredBuffer<Instance> roots : register(t5);
StructuredBuffer<BladeVertex> blades : register(t6);
StructuredBuffer<uint> visible : register(t7);
StructuredBuffer<uint> depths : register(t8);
struct Pixel {float4 p:SV_Position; float3 color:COLOR;};

Pixel GrassVS(uint vid:SV_VertexID,uint iid:SV_InstanceID) {
    uint index=visible[drawLod*patchCount+iid];
    Instance r=roots[index];
    Pixel o;
    // Clip by actual blade root, not patch center. Keep the cached instances intact.
    if(displayMode<3) {
        float4 p=mul(float4(r.pos,1),vp);
        float4 q=mul(float4(r.pos+rotateGrass(r.quat,float3(0,.52,0)),1),vp);
        static const float2 corners[6]={float2(-1,0),float2(1,0),float2(-1,1),float2(-1,1),float2(1,0),float2(1,1)};
        float2 corner=corners[vid];
        o.p=p;
        o.color=float3(.1,1,.75);
        if(displayMode==1) {
            o.p.xy+=float2(corner.x,2*corner.y-1)*3*p.w/outputSize;
        } else {
            float2 dir=(q.xy*p.w-p.xy*q.w)*outputSize;
            float2 side=float2(-dir.y,dir.x)/max(.00001,length(dir));
            o.p=lerp(p,q,corner.y);
            o.p.xy+=side*corner.x*1.6*o.p.w/outputSize;
            o.color=lerp(float3(0,.8,1),float3(1,.9,.13),corner.y);
        }
        if(!keepGrass(r.pos,0)) o.p=float4(0,0,-1,1);
        return o;
    }
    Chunk info=chunks[index>>8];
    uint slot=info.slot[drawLod];
    uint offset=vertexBase[drawLod]+(slot*256+(index&255))*vertexCount[drawLod];
    BladeVertex v=blades[offset+vid];
    float4 color=float4((v.color>>uint4(0,8,16,24))&255)/255;
    float2 xz=f16tof32(uint2(v.rootXZ,v.rootXZ>>16)&65535u);
    float3 local=f16tof32(uint3(v.xy,v.xy>>16,v.z)&65535u);
    float3 base=bladeRoot(r,xz);
    o.p=mul(float4(base+local,1),vp);
    if(!keepGrass(base,0)) o.p=float4(0,0,-1,1);
    // Linear base albedo remains independent of the scalar distribution.
    // The lower stem is in the occluded canopy, the tip in direct light.
    float3 shaded;
    [branch] if(legacyTint) {
        float influence=tintStrength*(1-pow(color.a,tintFalloff));
        float3 intrinsic=color.rgb*(1-darkness);
        int2 rootPixel;
        float3 albedo=asfloat(r.stamps);
        if(distributionPixel(base,rootPixel)) albedo=albedoTex.Load(int3(rootPixel,0)).rgb;
        float3 tint=albedo*lerp(float3(.14,.16,.11),float3(.12,.25,.075),color.a);
        shaded=lerp(intrinsic,tint,influence)*lerp(.42,1,color.a);
    } else {
        // Keep the original per-blade hue and variation around the editor's
        // linear grass color. The tint controls never evict cached geometry.
        float3 grassAlbedo=color.rgb*(grassColor/float3(.0455,.1425,.0265));
        float3 encoded=float3((v.z>>uint3(16,21,26))&31u)/31;
        bool valid=(v.z&0x80000000u)!=0;
        float3 terrainAlbedo=lerp(grassAlbedo,encoded*encoded,valid?tintStrength:0);
        float t=pow(saturate(color.a),tintFalloff);
        float3 albedo=lerp(terrainAlbedo,grassAlbedo,t*grassInfluence);
        shaded=albedo*grassBrightness*lerp(.42,1,color.a);
    }
    o.color=sqrt(saturate(shaded));
    if(displayMode==4) o.color=drawLod==0?float3(.2,1,.38):drawLod==1?float3(1,.65,.1):float3(.28,.65,1);
    if(displayMode==5) o.color=(info.dirty&(2u<<drawLod))?float3(1,.08,.23):.25+.75*frac(float3(.618,.377,.781)*(slot+1));
    return o;
}
float4 GrassPS(Pixel i):SV_Target {
    uint2 uv=min(uint2(i.p.xy/outputSize*float2(width,height)),uint2(width,height)-1);
    float depth=asfloat(depths[uv.y*width+uv.x]);
    if(1/i.p.w>depth+(displayMode==1?.09:.015)) discard;
    return float4(i.color,1);
}
