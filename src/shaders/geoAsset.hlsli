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
float4 geoBlend(float3 world) {
    uint tail=4*Fields.Load(64);
    uint n=Fields.Load(tail);
    float4 lanes=geoFieldWeights(world);
    float4 weights=0.;
    float mass=0.;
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
        }
    }
    geoSurfaceMass=mass;
    float scale=rcp(max(1.,mass));
    geoTuning.granite=a.granite*scale;
    geoTuning.morph=a.morph*scale;
    geoTuning.deposits=a.deposits*scale;
    geoTuning.gravel=a.gravel*scale;
    geoTuning.detail=a.detail*scale;
    geoTuning.shade=a.shade*scale;
    return weights*scale;
}
#ifndef GEO_DETAIL_ONLY
// Choose an assignment once at the stable geological site. The same
// random variate then chooses one mineral within that interval. No color
// interpolation or per-assignment generator evaluation is required.
float3 geoAssetPalette(float3 anchor,uint component,uint cellID,out uint paletteID) {
    uint tail=4*Fields.Load(64);
    uint n=geoSurfaceMass>0.?Fields.Load(tail):0;
    float3 world=anchor/geoBump.w;
    float4 lanes=0.;
    [branch] if(n) lanes=geoFieldWeights(world);
    float total=0.;
    [loop] for(uint i=1;i<=n;++i)
        total+=geoContribution(tail,tail+16+128*i,world,lanes);
    float r=float(cellID>>8)*(1./16777216.)*max(1.,total);
    uint chosen=tail+16;
    float width=max(0.,1.-total);
    [loop] for(uint j=1;j<=n;++j) {
        uint row=tail+16+128*j;
        float w=geoContribution(tail,row,world,lanes);
        if(r<w) { chosen=row; width=w; break; }
        r-=w;
    }
    uint mode=Fields.Load(chosen+80+4*component);
    float multiplier=asfloat(Fields.Load(chosen+96+4*component));
    uint2 span=geoModes[mode*4+component];
    float extra=(multiplier-1.)*geoCDF[span.x].y;
    r*=1.+extra;
    paletteID=0;
    [loop] for(uint k=0;k<span.y;++k) {
        float2 item=geoCDF[span.x+k];
        paletteID=uint(item.x);
        if(k+1==span.y || r<width*(item.y+extra)) break;
    }
    return geoColors[paletteID];
}
#endif
