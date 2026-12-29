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

float probeFissure(float3 q,uint seed,float chance) {
    GeoPair pair=(GeoPair)0;
    int3 cell=int3(floor(q));
    pair.a.key=geoKey(cell,seed);
    pair.b.key=geoKey(cell+int3(1,0,0),seed);
    pair.a.d=.5-frac(q);
    pair.b.d=pair.a.d+float3(1,0,0)+.24*(geoRandom(pair.b.key)-.5);
    pair.b.score=1.5*geoUnit(geoAvalanche(pair.a.key));
    pair.third=pair.b.score+.3*geoUnit(geoAvalanche(pair.b.key));
    return geoFissure(pair,q,seed,chance);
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
    float4 w=geoFieldWeights(p);

    uint seed=meta.y;
    uint address=64*meta.x+lane;
    float3 world=p*geoBump.w;
    float3 q=world/128.;
    uint octaves=clamp(Fields.Load(8),1u,20u);
    w=max(0.,w);
    w/=max(1.,dot(w,1.));
    GeoControls controls=geoControls(w,asfloat(Fields.Load4(16)));
    int3 cell=int3(floor(q*10.));
    uint key=geoKey(cell,seed);
    float h=.06*(geoUnit(key)-.5);
    uint payload=0;
    uint tag=0;

    h-=controls.fractureDepth*.0045*(
        probeFissure(q*10.,seed,controls.fractureChance)+
        probeFissure(q*10.,seed^0x7552649du,controls.fractureChance));
    if(controls.bedding>0.) {
        float2 beds=geoBedding(q,h,seed);
        h-=controls.bedding*beds.y;
        tag=asuint(beds.x);
    }
    if(controls.foliation>0.) {
        float4 bands=geoFoliation(q,h,key,seed,0)*controls.foliation;
        payload=geoPack(float4(.5+bands.x,bands.zw,0));
        h-=bands.y;
    }

    RWRawBuffers[materialId].Store4(address*16,uint4(payload,0xff808080,geoPack(w),tag));
    RWRawBuffers[extraData].Store(address*4,asuint(saturate(.5+4.*h)));
}
