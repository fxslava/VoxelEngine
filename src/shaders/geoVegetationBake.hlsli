// One wave compiles a resident brick's coverage moments. This runs inside
// both geology generators, under the normal camera or BrushFirst grant.
// All data is independent of the current camera and visible instance list.
#define VegInput RawBuffers[vegViews.z]
float vegMeanSquare(float2 scales) {
    return (dot(scales,scales)+scales.x*scales.y)/3.;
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
            uint mean=VegInput.Load(row+88);
            float area;
            if(flags&16) {
                // Analytic crossed blade area per tuft, in square metres.
                mean=VegInput.Load(8);
                area=.058;
            } else {
                // The final offline mip is a coverage-weighted mean. Fold
                // the physical capture area back in so padding is neutral.
                float2 size=asfloat(VegInput.Load2(row+48));
                area=size.x*size.y*(float(mean>>24)/255.);
            }
            float scale2=vegMeanSquare(asfloat(VegInput.Load2(row+72)))*vegMeanSquare(elevation.zw);
            float depth=area*scale2/(spacing*spacing);
            // Log encoding retains thin blades as well as large clusters.
            uint optical=uint(clamp(round(log2(1.+depth*16.)*16.),0.,255.));
            record=(mean&0xffffffu)|(optical<<24);
        }
    }
    RWRawBuffers[vegViews.y].Store(slot*128+lane*4,record);
}
#undef VegInput
