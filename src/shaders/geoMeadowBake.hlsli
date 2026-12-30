#ifndef GEO_MEADOW_BAKE
#define GEO_MEADOW_BAKE
// Top-down tile for a meadow. The three rows include both endpoints.
// The row key is formed in signed integer texels before conversion so
// neighboring pages and negative coordinates agree at every shared edge.
#define TileIn RawBuffers[vegTexture.x]
float2 meadowMoment(uint lod,float2 uv) {
    uint3 dir=TileIn.Load3(32*lod);
    float4 avg=asfloat(TileIn.Load4(32*lod+16));
    float2 q=uv*dir.z-.5, f=frac(q);
    float4 integral=0;
    [unroll] for(uint i=0;i<4;i++) {
        int2 stepXY=int2(i&1,i>>1);
        uint2 pixel=asuint(int2(floor(q))+stepXY)&(dir.z-1);
        uint value=TileIn.Load(dir.x+4*(pixel.x+pixel.y*dir.z));
        float4 c=float4(uint4(value,value>>8,value>>16,value>>24)&255u)/255.;
        float2 w=lerp(1.-f,f,float2(stepXY));
        integral+=w.x*w.y*c.a*float4(c.rgb,1.);
    }
    return float2(integral.a-avg.a,dot(integral.rgb-avg.rgb*integral.a,float3(.2126,.7152,.0722)));
}
#undef TileIn
uint meadowRow(int4 key,uint row,float pitch) {
    float lod=clamp(log2(max(1.,2.*pitch*vegTexture.y*vegMorph.z)),0.,float(vegTexture.z-1));
    uint bits=0;
    [unroll] for(uint i=0;i<3;++i) {
        int2 cell=key.xz*4+2*int2(i,row);
        float2 q=(w6Grid.xz+float2(cell)*pitch)*vegMorph.z;
        float2 uv=frac(float2(.8*q.x-.6*q.y,.6*q.x+.8*q.y));
        float2 result;
        [branch] if(vegTexture.w==9u) {
            // Reduced sampler uses a single, coarser, area-filtered mip.
            result=meadowMoment(min(uint(ceil(lod))+1,vegTexture.z-1),uv);
        } else {
            result=lerp(meadowMoment(uint(lod),uv),meadowMoment(min(uint(lod)+1,vegTexture.z-1),uv),frac(lod));
        }
        uint2 code=uint2(clamp(round(result*float2(24.,96.)),-15.,15.)+15.);
        bits|=(code.x|(code.y<<5))<<(10*i);
    }
    return bits;
}
#endif
