// Reuse tools/evolution/replay.cpp as-is. SRVs 0/1/4 are jobs, fields and
// the transitioned height buffer. UAVs 5/6 are the output and height scratch.
ByteAddressBuffer RawBuffers[] : register(t0, space1);
RWByteAddressBuffer RWRawBuffers[] : register(u0, space1);
static const uint4 vegViews=uint4(4,6,1,1);
static const uint4 vegTexture=uint4(1,0,0,7);
static const float4 geoFootprint=float4(0,0,5,0);
static const float4 vegStatsParams=float4(5,9,0,0);
static const float4 vegMorph=0;
static const float4 w6Grid=float4(0,0,0,1./1024.);
bool geoGranite() { return false; }
float4 geoWeights(float3 p) { return 0; }
#include "geoPalette.hlsli"
#include "geoGenerator.hlsli"
#include "geoVegetationBake.hlsli"
#include "geoVegetationGrain.hlsli"
#include "vistaOptics.hlsli"

#define Fields RawBuffers[1]
#define Pool RWRawBuffers[5]
#define Cache RawBuffers[4]
static const uint profiles=4288;
static const uint colors=profiles+48;
static const uint pixels=colors+3*28*16;

// Write the production signed, camera-independent page. Initialize the
// unused tail of replay's 256 B per brick for the two poison validations.
[numthreads(64,1,1)]
void Bake(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint slot=group.x;
#if REFERENCE
    if(lane<37) RWRawBuffers[6].Store(148*slot+4*lane,0);
#else
    int4 key=asint(RawBuffers[0].Load4(112*slot));
    float pitch=w6Grid.w*float(1u<<(key.w+4));
    if(lane<32) vegetationBake(slot,lane,key,float3(key.xyz*4)*pitch,pitch);
#endif
    if(lane<27) RWRawBuffers[6].Store(148*Fields.Load(64)+108*slot+4*lane,0);
}

float4 unpack8(uint packed) {
    return float4(uint4(packed,packed>>8,packed>>16,packed>>24)&255u)/255.;
}
struct Sample {
    float4 color; // Premultiplied albedo, coverage
    float3 normal;
    float4 properties; // Ground visibility, leaf visibility, roughness, variance
};
Sample cluster(float2 uv) {
    uint2 dim=Fields.Load2(4256);
    float2 q=uv*dim-.5,f=frac(q);
    Sample s=(Sample)0;
    [unroll] for(int i=0;i<4;i++) {
        int2 d=int2(i&1,i>>1);
        uint2 c=uint2(clamp(int2(floor(q))+d,0,int2(dim)-1));
        uint3 tap=Fields.Load3(pixels+12*(c.x+c.y*dim.x));
        float4 a=unpack8(tap.x), v=unpack8(tap.z);
        float2 w=lerp(1.-f,f,float2(d));
        float mass=w.x*w.y*a.a;
        s.color+=float4(a.rgb,1.)*mass;
        s.normal+=(2.*unpack8(tap.y).xyz-1.)*mass;
        s.properties+=float4(v.x*w.x*w.y,v.yzw*mass);
    }
    return s;
}
float3 palette(float3 weights,float value) {
    // Same number of cache lookups for all quantile resolutions.
    uint bin=min(uint(saturate(value)*BINS),BINS-1);
    float3 pigment=0;
    [unroll] for(uint i=0;i<3;i++)
        pigment+=weights[i]*asfloat(Fields.Load3(colors+448*i+16*(BINS-4+bin)));
    return pigment;
}
float4 profile(uint i) {
    return asfloat(Fields.Load4(profiles+16*i));
}
// Experimental 720-byte per-species transfer, in the same axis order
// and cell-center convention as vista_optics_fit.sample_lut.
float sampleLut(uint start,float3 q) {
    uint3 base=uint3(floor(q));
    float3 f=frac(q);
    float result=0;
    [unroll] for(uint i=0;i<8;i++) {
        uint3 corner=(i>>uint3(0,1,2))&1u;
        uint3 index=min(base+corner,uint3(5,5,10));
        uint address=start+2*((index.x*6+index.y)*10+(index.z%10));
        uint bits=Fields.Load(address&~3u);
        float3 w=lerp(1.-f,f,float3(corner));
        result+=w.x*w.y*w.z*f16tof32(bits>>((address&2)*8));
    }
    return result;
}
float transfer(float3 weights,float3 L,float3 V) {
    float angle=atan2(L.z,L.x)-atan2(V.z,V.x);
    float3 q=float3(clamp(6.*float2(V.y,L.y)-.5,0.,5.),
                    10.*frac(angle*.159154943091895-.05));
    uint start=Fields.Load(4264);
    float result=0;
    [unroll] for(uint i=0;i<3;i++) result+=weights[i]*sampleLut(start+720*i,q);
    return result;
}
float visibility(float mass,float density,float footprint) {
    return max(.27,exp2(-mass*density*(.2+.8*footprint)));
}
float3 canopy(float3 grad,float variance) {
    return normalize(float3(-grad.x,1.+variance,-grad.z));
}

// 64 receivers per brick, sharing the same GPU-resident data and writing a
// linear four-float result. No screenshot, depth prepass or presentation.
[numthreads(64,1,1)]
void Detail(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint slot=group.x;
    int4 key=asint(RawBuffers[0].Load4(112*slot));
    float3 coord=key.xyz*4+float3(lane&3,(lane>>2)&3,lane>>4)+float3(.36,.52,.81);
    float3 world=coord*(w6Grid.w*32.);
    float2 uv=frac(world.xz*.7);
    float4 result=float4(world,1.);
    float4 g=vegGrain(slot,world,5.,2.8);
    float3 moments=asfloat(Cache.Load3(slot*148));
    float3 mass=moments*float3(.55,.32,.13);
    float optical=dot(mass,1.);
    float3 blend=mass/max(1.e-6,optical);
    float value=.5+.5*g.x;
    float3 pigment=palette(blend,value);
    Sample s=cluster(uv);
    float3 N=canopy(g.yzw,.12);
    float3 L=normalize(float3(uv*2.-1.,.36).xzy);
    float3 V=normalize(float3(-.8,.15,uv.y-.5));
    float4 coeff=profile(0)*blend.x+profile(1)*blend.y+profile(2)*blend.z;
#if TABLE
    float light=transfer(blend,L,V);
#else
    float light=vistaResponse(coeff,saturate(L.y),saturate(V.y),dot(L,V));
#endif
#if GRAIN
    result=g;
#elif CLUSTER
    result=s.color+s.properties+float4(s.normal,0.);
#elif AO
    result=float4(visibility(optical,.75,value),visibility(optical,.25,value),value,optical);
#elif NORMAL
    result=float4(N,value);
#elif PALETTE
    result=float4(pigment,value);
#elif REFLECTANCE
    result=float4(light,L);
#elif COMPLETE
    float coverage=1.-exp(-optical*(1.+.23*g.x));
    float ground=visibility(optical,.75,value);
    float leaf=visibility(optical,.25,value);
    float roughness=.66+.11*g.x;
#if PROJECTED
    pigment+=.55*(s.color.rgb-s.color.a*pigment);
    N=normalize(N+.48*s.normal);
    ground=lerp(ground,s.properties.x,.52);
    leaf+=.55*(s.properties.y-leaf*s.color.a);
    roughness+=.55*(s.properties.z-s.color.a*roughness)+.1*s.properties.w;
#endif
    float3 soil=float3(.15,.11,.07)*(.35*ground+saturate(L.y));
    float3 canopyLight=.35*leaf+light*(.4+.6*saturate(dot(N,L)));
    result=float4(lerp(soil,pigment*canopyLight,coverage),roughness);
#endif
    Pool.Store4((64*slot+lane)*16,asuint(result));
}
