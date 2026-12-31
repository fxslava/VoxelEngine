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
float suitability(float3 p) {
    [branch] if(!realMask) return 1.0;
    if(!buckets) return 0;
    float coverage,dy;
    bool missing,attached;
    float base=maskSample((p-maskOrigin)/maskPitch,coverage,dy,missing,attached);
    [branch] if(vegetationEdit.buckets) {
        float v=correction(vegetationEdit,p,127.f/255.f).x*255.f/127.f-1;
        base=lerp(base,step(0,v),saturate(abs(v)));
    }
    return base;
}

// Voxel mode reuses t4 for the immutable VVM1 attachment. This load runs
// once per newly admitted candidate, never once per mesh layer or draw.
float originalExterior(float3 p) {
    [branch] if(!buckets) return 0;
    float4 grid=asfloat(maskData.Load4(0));
    uint2 dims=maskData.Load2(16);
    float2 cell=(p.xz-grid.xy)/grid.z-.5;
    float2 f=frac(cell);
    float3 sum=0;
    [unroll] for(uint i=0;i<4;i++) {
        int2 d=int2(i&1,i>>1);
        int2 c=int2(floor(cell))+d;
        if(all(uint2(c)<dims)) {
            uint2 tap=maskData.Load2(24+8*(c.x+c.y*dims.x));
            float2 w=lerp(1.-f,f,float2(d));
            if(tap.x) sum+=w.x*w.y*float3((tap.x&255)/255.,asfloat(tap.y),1.);
        }
    }
    return abs(p.y-sum.y/max(1.e-6,sum.z))<=grid.w ? sum.x : 0.;
}

// Shared with GrassFields::Rule. Mesh rules follow the blade rules in the
// same fenced upload generation. All sparse addresses are byte offsets.
static const uint ruleBytes=144;
FieldInfo distributionGrid(uint address) {
    FieldInfo grid;
    float4 origin=asfloat(fieldEdits.Load4(address));
    uint4 info=fieldEdits.Load4(address+16);
    grid.origin=origin.xyz; grid.pitch=origin.w;
    grid.offset=info.x; grid.buckets=info.y; grid.linearFilter=info.z; grid.padding=0;
    return grid;
}

// Eligibility uses the unaligned outward normal. Slope is measured from
// world up across the entire sphere. Asset tilt and yaw are applied later.
float signedUp(float3 outward) {
    return clamp(dot(outward,float3(0,1,0)),-1.,1.);
}
bool eligibleSurface(float4 limits,float3 p,float3 outward) {
    float up=signedUp(outward);
    return up>=limits.x && up<=limits.y && p.y>=limits.z && p.y<=limits.w;
}
float ruleDensity(uint address,float3 p,float3 outward,float base) {
    float4 limits=asfloat(fieldEdits.Load4(address+48));
    if(!eligibleSurface(limits,p,outward)) return 0;
    uint4 rule=fieldEdits.Load4(address+32);
    // Only constrain procedural suitability. A painted Pair contributes
    // its premultiplied amount even far from the original surface.
    if(voxelMode && !(rule.y&8u)) base=1.;
    float weight=base;
    if(rule.y&2) {
        FieldInfo grid=distributionGrid(address);
        weight=asfloat(rule.w);
        if(rule.y&4) {
            float2 edit=grid.buckets ? correction(grid,p,0).rg : 0;
            weight=saturate(edit.x+base*(1-edit.y));
        } else if(grid.buckets) weight=correction(grid,p,weight)[rule.x];
    }
    return (rule.y&1?1.-weight:weight)*asfloat(rule.z);
}
float4 distributionPaint(uint address,float3 pos) {
    if(!fieldEdits.Load(address+132)) return 0;
    FieldInfo grid=distributionGrid(address+64);
    float4 value=asfloat(fieldEdits.Load4(address+96));
    if(grid.buckets) value=correction(grid,pos,value);
    return value;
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
#define W6_COAT_BUFFER terrainCoatings
#define W6_COAT_OFFSET coatingOffset
#define cameraPos eye
#include "w6Lighting.hlsli"
#undef cameraPos
#include "grassGeometry.hlsli"

[numthreads(256,1,1)]
void ResetGrass(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x;
    if(i<3*bitWords) bits[i]=0;
    if(i<45) stats[i]=0;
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
// Interpolate clip W explicitly, in the units stored by HiZ level zero.
// Share the fragment test across procedural blades and all mesh LODs.
bool hiddenByTerrain(float2 pixel,float clipW,float toleranceM) {
    uint2 uv=min(uint2(pixel/outputSize*float2(width,height)),uint2(width,height)-1);
    return clipW>asfloat(depths[uv.y*width+uv.x])+toleranceM;
}
#ifdef GRASS_HDR
#include "foliageLighting.hlsli"
#endif
struct Pixel {
    float4 p:SV_Position;
    float3 color:COLOR;
    float clipW:TEXCOORD0;
#ifdef GRASS_HDR
    float3 world:TEXCOORD1;
    nointerpolation float3 support:TEXCOORD2;
#endif
};

Pixel GrassVS(uint vid:SV_VertexID,uint iid:SV_InstanceID) {
    uint index=visible[drawLod*patchCount+iid];
    Instance r=roots[index];
    Pixel o=(Pixel)0;
    // Clip by actual blade root, not patch center. Keep the cached instances intact.
    if(displayMode<3) {
        float4 p=mul(float4(r.pos,1),vp);
        float4 q=mul(float4(r.pos+.52*surfaceNormal(r),1),vp);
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
        if(voxelMode && displayMode==2) {
            float up=signedUp(surfaceNormal(r));
            float3 tip=up>.5 ? float3(.1,1,.24) : up<-.5 ? float3(1,.18,.34) : float3(1,.72,.06);
            o.color=lerp(.15*tip,tip,corner.y);
        }
        o.clipW=o.p.w;
        return o;
    }
    Chunk info=chunks[index>>8];
    uint slot=info.slot[drawLod];
    uint offset=vertexBase[drawLod]+(slot*256+(index&255))*vertexCount[drawLod];
    BladeVertex v=blades[offset+vid];
    float4 color=float4((v.color>>uint4(0,8,16,24))&255)/255;
    float2 xz=f16tof32(uint2(v.rootXZ,v.rootXZ>>16)&65535u);
    float3 local=f16tof32(uint3(v.xy,v.xy>>16,v.z)&65535u);
    uint address=(max(1u,uint(r.weight))-1u)*ruleBytes;
    float inheritance=1;
    [branch] if(albedoEdit.padding) {
        inheritance=asfloat(fieldEdits.Load(address+128));
        if(fieldEdits.Load(address+136)) {
            float4 transform=asfloat(fieldEdits.Load4(address+112));
            float size=lerp(transform.x,transform.y,distributionRandom(r.id,0x939ebe54));
            float angle=lerp(transform.z,transform.w,distributionRandom(r.id,0x82aaea31));
            float s,c;
            sincos(angle,s,c);
            local.xz=c*local.xz+s*float2(local.z,-local.x);
            local*=size;
            xz=c*xz+s*float2(xz.y,-xz.x);
        }
    }
    // Voxel blades are cached in local space. Apply layer yaw about the
    // aligned axis, retaining the true tangent plane for every footprint.
    [branch] if(voxelMode) {
        float3 n=surfaceNormal(r);
        float factor=1;
        if(vegetationEdit.padding) factor=ruleAlignment(address,1.);
        float sn,cs;
        sincos(6.2831853*distributionRandom(r.id,0x38caf21bu),sn,cs);
        local.xz=cs*local.xz+sn*float2(local.z,-local.x);
        local=rotateGrass(volumeTilt(alignedNormal(n,factor)),local);
    }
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
        float3 terrainAlbedo=lerp(grassAlbedo,encoded*encoded,valid?tintStrength*inheritance:0);
        float t=pow(saturate(color.a),tintFalloff);
        float3 albedo=lerp(terrainAlbedo,grassAlbedo,t*grassInfluence);
        [branch] if(albedoEdit.padding) {
            float4 edit=distributionPaint(address,base);
            albedo=lerp(albedo,edit.rgb,edit.a);
        }
        shaded=albedo*grassBrightness*lerp(.42,1,color.a);
    }
#ifdef GRASS_HDR
    o.world=base+local;
    o.support=surfaceNormal(r);
    o.p.xy+=foliageJitter*o.p.w;
    o.color=shaded;
#else
    o.color=sqrt(saturate(shaded));
    if(displayMode==4) o.color=drawLod==0?float3(.2,1,.38):drawLod==1?float3(1,.65,.1):float3(.28,.65,1);
    if(displayMode==5) o.color=(info.dirty&(2u<<drawLod))?float3(1,.08,.23):.25+.75*frac(float3(.618,.377,.781)*(slot+1));
#endif
    o.clipW=o.p.w;
    return o;
}
#ifdef GRASS_HDR
FoliageOutput GrassPS(Pixel i) {
    float3 geometric=cross(ddy(i.world),ddx(i.world));
    if(hiddenByTerrain(i.p.xy,i.clipW,.015)) discard;
    float3 normal=safeLeafNormal(geometric,i.support);
    // A soft curvature bias approximates the rolled cross-section of blades.
    return storeFoliage(i.p.xy,i.clipW,i.world,i.color,normal+.22*i.support,i.support);
}
#else
float4 GrassPS(Pixel i):SV_Target {
    if(hiddenByTerrain(i.p.xy,i.clipW,displayMode==1?.09:.015)) discard;
    return float4(i.color,1);
}
#endif
#include "grassMeshes.hlsli"
