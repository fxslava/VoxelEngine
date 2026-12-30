#include "geoTuning.hlsli"

// See wave6::StackUpload. Byte addresses here, word offsets in the payload.
// The standard lanes share an RGBA lookup. Arbitrary fields have independent
// page directories, sampling grids, fallback values and filters.
float geoMask(uint tail,uint offset,uint channel,float3 world) {
    uint header=tail+4*offset;
    float4 grid=asfloat(Fields.Load4(header));
    uint2 info=Fields.Load2(header+16);
    float fallback=asfloat(Fields.Load(header+32+channel*4));
    float3 p=(world-grid.xyz)/grid.w-(info.y?.5:0.);
    int3 base=int3(floor(p));
    float3 f=frac(p);
    float value=0.;
    [loop] for(uint i=0;i<(info.y?8u:1u);++i) {
        int3 d=int3(i&1,(i>>1)&1,i>>2);
        int3 q=base+d;
        uint page=geoFind(q>>2,info.x,header+48);
        float v=fallback;
        if(page) {
            uint3 t=asuint(q)&3;
            uint packed=Fields.Load(tail+4*(page+t.x+4*t.z+16*t.y));
            v=float((packed>>(channel*8))&255)/255.;
        }
        float3 w=lerp(1.-f,f,float3(d));
        value+=v*(info.y?w.x*w.y*w.z:1.);
    }
    return value;
}
float geoContribution(uint tail,uint row,float3 world,float4 lanes) {
    uint4 mask=Fields.Load4(row+112);
    float v=0.;
    [branch] if(mask.x) v=geoMask(tail,mask.x,mask.y,world);
    else v=lanes[mask.y];
    return max(0.,(mask.w?1.-v:v)*asfloat(mask.z));
}
static float geoSurfaceMass;
static uint geoOctaves;
float4 geoBlend(float3 world) {
    uint tail=4*Fields.Load(64);
    uint n=min(8u,Fields.Load(tail));
    float4 lanes=geoFieldWeights(world);
    float4 weights=0.;
    float mass=0., octaves=0.;
    GeoTuning a=(GeoTuning)0;
    // The last interval is the explicit field-free default material.
    [loop] for(uint i=0;i<=n;++i) {
        uint row=tail+16+128*(i==n?0:i+1);
        float w;
        [branch] if(i==n) w=max(0.,1.-mass);
        else {
            w=geoContribution(tail,row,world,lanes);
            mass+=w;
        }
        [branch] if(w>0.) {
            uint preset=Fields.Load(row+76);
            weights+=w*float4(preset==1 || preset==5,preset==2,preset==3,preset==4);
            a.granite+=preset==5?w:0.;
            a.morph+=w*asfloat(Fields.Load4(row));
            a.deposits+=w*asfloat(Fields.Load4(row+16));
            a.gravel+=w*asfloat(Fields.Load4(row+32));
            a.detail+=w*asfloat(Fields.Load4(row+48));
            a.shade+=w*asfloat(Fields.Load3(row+64));
            octaves+=w*Fields.Load(row+96);
            a.enabled+=w*asfloat(Fields.Load3(row+100));
        }
    }
    geoSurfaceMass=mass;
    float scale=rcp(max(1.,mass));
    geoOctaves=min(Fields.Load(8),uint(round(octaves*scale)));
    geoTuning.granite=a.granite*scale;
    geoTuning.enabled=a.enabled*scale;
    geoTuning.morph=a.morph*scale;
    geoTuning.deposits=a.deposits*scale;
    geoTuning.gravel=a.gravel*scale;
    geoTuning.detail=a.detail*scale;
    geoTuning.shade=a.shade*scale;
    return weights*scale;
}
#ifndef GEO_DETAIL_ONLY
#include "geoAssetPalette.hlsli"
// Choose an assignment once at the stable geological site. The same
// random variate then chooses one mineral within that interval. No color
// interpolation or per-assignment generator evaluation is required.
float3 geoAssetPalette(float3 anchor,uint component,uint cellID,out uint paletteID) {
    uint tail=4*Fields.Load(64);
    uint n=geoSurfaceMass>0.?min(8u,Fields.Load(tail)):0;
    float3 world=anchor/geoBump.w;
    float4 lanes=0.;
    [branch] if(n) lanes=geoFieldWeights(world);
    float total=0.;
    // A custom mask can require eight sparse lookups. Keep the eight
    // contributions for the interval selection instead of sampling twice.
    float4 low=0., high=0.;
    [loop] for(uint i=0;i<n;++i) {
        float w=geoContribution(tail,tail+16+128*(i+1),world,lanes);
        if(i<4) low[i&3]=w;
        else high[i&3]=w;
        total+=w;
    }
    float r=float(cellID>>8)*(1./16777216.)*max(1.,total);
    uint chosen=tail+16;
    float width=max(0.,1.-total);
    [loop] for(uint j=1;j<=n;++j) {
        uint row=tail+16+128*j;
        float w=j<=4?low[(j-1)&3]:high[(j-1)&3];
        if(r<w) { chosen=row; width=w; break; }
        r-=w;
    }
    uint span=Fields.Load(chosen+80+4*component);
    return geoChooseMineral(tail,span,r,width,paletteID);
}
#endif
