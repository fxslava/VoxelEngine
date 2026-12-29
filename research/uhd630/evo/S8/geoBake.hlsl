#include "common.hlsli"
#define Fields RawBuffers[chunkId]
bool geoGranite() { return Fields.Load(4)!=0; }
#include "geoPalette.hlsli"

uint geoFind(int3 key,uint mask) {
    uint3 b=asuint(key);
    uint index=(b.x*73856093u^b.y*19349663u^b.z*83492791u)&mask;
    [loop] for(uint j=0;j<=mask;j++) {
        uint4 row=Fields.Load4(80+16*index);
        if(!row.w || all(row.xyz==b)) return row.w;
        index=(index+1)&mask;
    }
    return 0;
}
float4 geoFieldWeights(float3 world) {
    uint mask=Fields.Load(0),mode=Fields.Load(12);
    if(mode) return float4(mode==2,mode==3,mode==4,mode==5);
    if(!mask) return 0;
    float4 grid=asfloat(Fields.Load4(48));
    float3 p=(world-grid.xyz)/grid.w-.5;
    int3 base=int3(floor(p));
    float3 f=frac(p);
    uint first=geoFind(base>>2,mask);
    if(!first && all((base>>2)==((base+1)>>2))) return 0;
    float4 v=0;
    [loop] for(uint i=0;i<8;i++) {
        int3 d=int3(i&1,(i>>1)&1,i>>2);
        int3 q=base+d;
        uint page=first;
        [branch] if(any((q>>2)!=(base>>2))) page=geoFind(q>>2,mask);
        if(page) {
            uint3 t=asuint(q)&3;
            uint a=Fields.Load(4*(page+t.x+4*t.z+16*t.y));
            float3 k=lerp(1-f,f,float3(d));
            v+=float4(uint4(a,a>>8,a>>16,a>>24)&255)*(k.x*k.y*k.z/255.);
        }
    }
    v*=asfloat(Fields.Load4(32));
    return v/max(1.,dot(v,1.));
}
// The generator and its site anchors share one scaled coordinate system.
// Sample the editable field back in world metres, never in tiled coordinates.
float4 geoWeights(float3 site) { return geoFieldWeights(site/geoBump.w); }
#include "geoGenerator.hlsli"
uint geoPack(float4 v) {
    uint4 b=uint4(saturate(v)*255+.5);
    return b.x|(b.y<<8)|(b.z<<16)|(b.w<<24);
}
// Experimental two-dispatch ABI. The first 256 bytes per page form
// the original height plane. An appended 36 bytes per sample carry
// unquantized field weights, blended height, anchor and cell key.
// Fields[64] is the page capacity in slots. Order Rock before Bake
// with a UAV barrier on extraData.
uint geoScratch(uint address) {
    return Fields.Load(64)*256u+address*36u;
}
[numthreads(64,1,1)]
void Bake(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint start=group.x*112;
    int4 k=asint(RawBuffers[vbIdx].Load4(start));
    uint2 meta=RawBuffers[vbIdx].Load2(start+16);
    float4 grid=asfloat(RawBuffers[vbIdx].Load4(start+80));
    float pitch=grid.w*float(1u<<(k.w+4))/16.;
    int3 coord=k.xyz*4+int3(lane&3,(lane>>2)&3,lane>>4);
    float3 p=grid.xyz+float3(coord)*pitch;
    uint address=64*meta.x+lane;
    uint scratch=geoScratch(address);
    float4 w=asfloat(RWRawBuffers[extraData].Load4(scratch));
    float4 ha=asfloat(RWRawBuffers[extraData].Load4(scratch+16));
    GeoObject rock;
    rock.h=ha.x;
    rock.anchor=ha.yzw;
    rock.key=RWRawBuffers[extraData].Load(scratch+32);
    rock.component=0;
    GeoSample s=geoGenerate(p*geoBump.w,w,meta.y,rock,asfloat(Fields.Load4(16)));
    uint color=geoPack(float4(pow(saturate(s.albedo),1./2.2),0))|(s.paletteID<<24);
    RWRawBuffers[materialId].Store4(address*16,uint4(color,0xff808080,geoPack(w),s.cellID));
    RWRawBuffers[extraData].Store(address*4,asuint(s.height));
}
