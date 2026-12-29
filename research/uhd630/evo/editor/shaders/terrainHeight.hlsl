// Private 32x32 sample page, followed by 32 pre-dab samples on each
// of the -X, +X, -Z, +Z faces. All offsets are in floats.
ByteAddressBuffer heights : register(t0);
RWByteAddressBuffer result : register(u0);
#include "terrainProjection.hlsli"

float valueAt(int2 site) {
    uint h=asuint(site.x)*0x9e3779b9u ^ asuint(site.y)*0x85ebca6bu ^ 0x452821e6u;
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    return float(h)/2147483647.5f-1.f;
}
float worldNoise(float2 p) {
    int2 cell=int2(floor(p));
    float2 t=frac(p);
    t=t*t*(3.f-2.f*t);
    float a=lerp(valueAt(cell),valueAt(cell+int2(1,0)),t.x);
    float b=lerp(valueAt(cell+int2(0,1)),valueAt(cell+int2(1,1)),t.x);
    return lerp(a,b,t.y);
}
void accumulate(uint index,float h,inout float sum,inout uint count) {
    uint bits=heights.Load(4*index);
    if (bits!=0xff7fffffu) { sum+=asfloat(bits)-h; ++count; }
}

[numthreads(256,1,1)]
void terrain_height_brush(uint3 id : SV_DispatchThreadID) {
    uint n=id.x;
    if (n>=1024) return;
    uint x=n&31, z=n>>5;
    float2 world=origin.xz+float2(x,z)*pitch;
    float2 offset=abs(world-center.xz);
    float t=(square!=0 ? max(offset.x,offset.y) : length(offset))/radius;
    uint bits=heights.Load(4*n);
    if (bits==0xff7fffffu || t>1.f) {
        result.Store(4*n,bits);
        return;
    }
    float h=asfloat(bits);
    float weight=polarity;
    [branch] if(maskSize.x!=0) weight*=alphaAt(float3(world.x-center.x,0,world.y-center.z));
    if (t>hardness) weight*=pow(saturate((1.f-t)/(1.f-hardness)),falloff);
    float shift=0.f;
    float target=h;
    switch (tool) {
        case 0: shift=strength; break;
        case 1: shift=-strength; break;
        case 2: {
            // Sum local differences to leave a constant patch bit-exact.
            precise float sum=0;
            uint count=2;
            accumulate(x==0 ? 1024+z : n-1,h,sum,count);
            accumulate(x==31 ? 1056+z : n+1,h,sum,count);
            accumulate(z==0 ? 1088+x : n-32,h,sum,count);
            accumulate(z==31 ? 1120+x : n+32,h,sum,count);
            shift=min(1.f,strength)*(sum/count);
            break;
        }
        case 3: target=reference; break;
        case 4: target=center.y; break;
        case 5: shift=strength*worldNoise(world*frequency); break;
        case 6: {
            float level=(h-reference)/frequency;
            target=reference+sign(level)*floor(abs(level)+.5f)*frequency;
            break;
        }
        case 7: shift=strength*.5f*(1.f+cos(3.141592653589793f*t)); break;
    }
    shift=weight*(shift+min(1.f,strength)*(target-h));
    result.Store(4*n,shift==0.f ? bits : asuint(max(bottom,h+shift)));
}
