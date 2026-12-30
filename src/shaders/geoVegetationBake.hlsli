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
// The same physical node always uses the same integer key. In units
// of two texels at refinement five, a child corner and the corresponding
// parent midpoint coincide. Do not seed by slot, dispatch order or eye.
uint vegGrainNode(uint3 p) {
    uint h=0x361e421du+p.x*0x8da6b343u+p.y*0xd8163841u+p.z*0xcb1ab31fu;
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu;
    return h>>28;
}
// Three 3x3 planes of 4-bit samples. Each plane's first eight nodes
// fit one word. The last word stores all three (+X,+Y) overflows.
uint vegGrainWord(int4 key,uint lane) {
    uint shift=uint(key.w+9)-uint(geoFootprint.z);
    uint3 origin=asuint(key.xyz)*2u;
    uint bits=0;
    [unroll] for(uint i=0;i<8;i++) {
        uint xy=lane==3?8u:i;
        uint z=lane==3?i:lane;
        uint3 node=origin+uint3(xy%3u,xy/3u,z);
        if(z<3) bits|=vegGrainNode(node<<shift)<<(4*i);
    }
    return bits;
}
void vegetationBake(uint slot,uint lane,int4 key,float3 lo,float pitch) {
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
    [branch] if(vegTexture.w>=2u && lane<4)
        RWRawBuffers[vegViews.y].Store(address+132+lane*4,vegGrainWord(key,lane));
}
#undef VegInput
