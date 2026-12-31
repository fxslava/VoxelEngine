// One wave compiles a resident brick's coverage moments. This runs inside
// both geology generators, under the normal camera or BrushFirst grant.
// All data is independent of the current camera and visible instance list.
#include "geoVegetationGrainMode.hlsli"
#include "geoMeadowBake.hlsli"
#define VegInput RawBuffers[vegViews.z]
float vegMeanSquare(float2 scales) {
    return (dot(scales,scales)+scales.x*scales.y)/3.;
}
// The page owns every point between its first sample and the next page.
// Only prove an absence when the entire trilinear halo is unsupported.
bool vegAbsent(uint field,uint flags,float3 lo,float3 hi,float pitch) {
    if(!field || (flags&8u)) return false;
    uint h=4*field;
    float fallback=asfloat(VegInput.Load(h+32+4*(flags&3u)));
    if((flags&4u) ? fallback<1. : fallback>0.) return false;
    // A coarse tangent-plane mask can draw support from adjacent tiles.
    // Read its immutable hierarchy directly in shading. A cached empty
    // proof would become stale after an edit in a neighboring region.
    if(pitch>asfloat(VegInput.Load(h+12))) return false;
    uint3 info=VegInput.Load3(h+16);
    uint box=4*info.z;
    if(any(hi<asfloat(VegInput.Load3(box))) || any(lo>asfloat(VegInput.Load3(box+12)))) return true;
    float4 grid=asfloat(VegInput.Load4(h));
    float halo=info.y?.5:0.;
    int3 first=int3(floor((lo-grid.xyz)/grid.w-halo))>>2;
    int3 last=int3(floor((hi-grid.xyz)/grid.w+halo))>>2;
    if(any(first!=last)) return false;
    uint3 k=asuint(first);
    uint hash=(k.x*73856093u ^ k.y*19349663u ^ k.z*83492791u)&info.x;
    [loop] for(uint i=0;i<=info.x;i++) {
        uint4 entry=VegInput.Load4(h+48+16*((hash+i)&info.x));
        if(!entry.w) return true;
        if(all(entry.xyz==k)) return false;
    }
    return false;
}
// Take only the signed lattice construction and avalanche used by the
// sediment generator's geoNoise and geoNearest. No owner search, site
// jitter, warped stones or sediment morphology. Unit = two texels at
// refinement five, so all shared child and parent nodes have equal keys.
uint vegGrainWord(int4 key,uint lane,bool reduced) {
    const uint stream=0x361e421du;
    uint shift=uint(key.w+9)-uint(geoFootprint.z);
    int3 origin=asint(asuint(key.xyz)<<(shift+1));
    int interval=int(1u<<shift);
    uint3 a=geoAxisKeys(origin,0),c=geoAxisKeys(origin,2*interval);
    uint bits=0;
    [branch] if(reduced) {
        // The sediment lattice uses six axis products and
        // four shared XY combinations. Pack all eight corners into one word.
        uint4 xy=uint4(a.x,c.x,a.x,c.x)^uint4(a.yy,c.yy);
        [unroll] for(uint i=0;i<8;i++) {
            uint code=geoAvalanche(xy[i&3]^(i<4?a.z:c.z)^stream)>>28;
            bits|=code<<(4*i);
        }
        return bits;
    }
    // Three 3x3 planes of four-bit samples. Each plane's first eight
    // nodes fit one word. The fourth packs all three (+X,+Y) overflows.
    uint3 b=geoAxisKeys(origin,interval);
    uint3 z=uint3(a.z,b.z,c.z);
    if(lane==3) {
        [unroll] for(uint k=0;k<3;k++)
            bits|=(geoAvalanche(c.x^c.y^z[k]^stream)>>28)<<(4*k);
    } else {
        uint3 x=uint3(a.x,b.x,c.x);
        uint3 y=uint3(a.y,b.y,c.y);
        uint plane=z[min(lane,2u)]^stream;
        [unroll] for(uint i=0;i<8;i++)
            bits|=(geoAvalanche(x[i%3]^y[i/3]^plane)>>28)<<(4*i);
    }
    return bits;
}
// A fully covered heightfield already supplies a unique XZ substrate.
// Compute only its signed XZ lattice knots. Repeat the row bits, preserving
// the existing Vista decoder, derivative convention and page-edge phase.
uint vegColumnGrain(int4 key,uint lane,bool reduced) {
    uint shift=uint(key.w+9)-uint(geoFootprint.z);
    int3 origin=asint(asuint(int3(key.x,0,key.z))<<(shift+1));
    int stepSize=int(1u<<shift);
    uint3 a=geoAxisKeys(origin,0),c=geoAxisKeys(origin,2*stepSize);
    const uint stream=0x361e421du;
    [branch] if(reduced) {
        uint4 hash=uint4(a.x,c.x,a.x,c.x)^uint4(a.zz,c.zz)^stream;
        uint4 code=uint4(geoAvalanche(hash.x),geoAvalanche(hash.y),geoAvalanche(hash.z),geoAvalanche(hash.w))>>28;
        uint low=code.x|(code.y<<4),high=code.z|(code.w<<4);
        return (low|(low<<8))|((high|(high<<8))<<16);
    }
    uint3 b=geoAxisKeys(origin,stepSize);
    uint3 z=uint3(a.z,b.z,c.z);
    uint row=0;
    [unroll] for(uint j=0;j<3;++j) {
        uint3 x=uint3(a.x,b.x,c.x);
        uint hash=lane==3 ? (c.x^z[j]) : (x[j]^z[min(lane,2u)]);
        row|=(geoAvalanche(hash^stream)>>28)<<(4*j);
    }
    return lane==3 ? row : row|(row<<12)|(row<<24);
}
uint vegBakeGrain(int4 key,uint lane,bool reduced,bool projected) {
    [branch] if(projected) return vegColumnGrain(key,lane,reduced);
    return vegGrainWord(key,lane,reduced);
}
void vegetationBake(uint slot,uint lane,int4 key,float3 lo,float pitch,bool projected) {
    uint record=0;
    if(lane<VegInput.Load(0)) {
        uint row=144+128*lane;
        uint flags=VegInput.Load(row+8);
        float4 elevation=asfloat(VegInput.Load4(row+32));
        // Include all taps for which this slot can be the lower owner.
        if(lo.y+4*pitch>=elevation.x && lo.y<=elevation.y) {
            float spacing=asfloat(VegInput.Load(4));
            float area;
            if(flags&16) {
                // Analytic crossed blade area per tuft, in square metres.
                area=.058;
            } else {
                // Full-resolution integral, independent of the RGBA8 tail.
                // Multiply by capture area to cancel transparent padding.
                float2 size=asfloat(VegInput.Load2(row+48));
                area=size.x*size.y*asfloat(VegInput.Load(row+104));
            }
            float scale2=vegMeanSquare(asfloat(VegInput.Load2(row+72)))*vegMeanSquare(elevation.zw);
            float depth=area*scale2/(spacing*spacing);
            // Store the full nonnegative FP32 moment. Its sign bit holds
            // the support proof. The immutable row owns the matching mean RGB.
            record=asuint(depth);
            if(vegAbsent(VegInput.Load(row),flags,lo,lo+4.*pitch,pitch)) record|=0x80000000u;
        }
    }
    uint address=slot*148;
    RWRawBuffers[vegViews.y].Store(address+lane*4,record);
    if(lane==0) RWRawBuffers[vegViews.y].Store(address+128,VegInput.Load(4240));
    [branch] if(vegBakedMeadow(float(key.w+4))) {
        [branch] if(lane<3)
            RWRawBuffers[vegViews.y].Store(address+132+lane*4,meadowRow(key,lane,pitch));
        // Use the spare word to break repeating clusters in automatic mode.
        if(lane==3 && vegTexture.w==7u)
            RWRawBuffers[vegViews.y].Store(address+144,vegBakeGrain(key,lane,true,projected));
    } else if(vegHasGrain() && lane<4) {
        bool reduced=vegReducedGrain(float(key.w+4));
        [branch] if(!reduced || lane==0)
            RWRawBuffers[vegViews.y].Store(address+132+lane*4,vegBakeGrain(key,lane,reduced,projected));
    }
}
#undef VegInput
