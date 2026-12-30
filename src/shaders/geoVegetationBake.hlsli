// One wave compiles a resident brick's coverage moments. This runs inside
// both geology generators, under the normal camera or BrushFirst grant.
// All data is independent of the current camera and visible instance list.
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
void vegetationBake(uint slot,uint lane,float3 lo,float pitch) {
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
    RWRawBuffers[vegViews.y].Store(slot*132+lane*4,record);
    if(lane==0) RWRawBuffers[vegViews.y].Store(slot*132+128,VegInput.Load(4240));
}
#undef VegInput
