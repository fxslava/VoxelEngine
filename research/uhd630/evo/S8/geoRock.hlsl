#include "geoBake.hlsl"

[numthreads(64,1,1)]
void Rock(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint start=group.x*112;
    int4 k=asint(RawBuffers[vbIdx].Load4(start));
    uint2 meta=RawBuffers[vbIdx].Load2(start+16);
    float4 grid=asfloat(RawBuffers[vbIdx].Load4(start+80));
    float pitch=grid.w*float(1u<<(k.w+4))/16.;
    int3 coord=k.xyz*4+int3(lane&3,(lane>>2)&3,lane>>4);
    float3 p=grid.xyz+float3(coord)*pitch;
    float4 w=geoFieldWeights(p);
    GeoObject rock=geoRockLayers(p*geoBump.w,w,meta.y,Fields.Load(8),asfloat(Fields.Load4(16)));
    uint scratch=geoScratch(64*meta.x+lane);
    RWRawBuffers[extraData].Store4(scratch,asuint(w));
    RWRawBuffers[extraData].Store4(scratch+16,asuint(float4(rock.h,rock.anchor)));
    RWRawBuffers[extraData].Store(scratch+32,rock.key);
}
