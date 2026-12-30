#ifndef GEO_VEGETATION_GRAIN
#define GEO_VEGETATION_GRAIN
#include "geoVegetationGrainMode.hlsli"

// Extract an XY quad at either one or two lattice intervals. Only its
// upper-right corner can straddle the word, for a single conditional move.
float4 vegGrainPlane(uint bits,uint overflow,uint first,uint stepSize) {
    uint4 indices=first+uint4(0,1,3,4)*stepSize;
    uint4 code=(bits>>((indices&7u)*4u))&15u;
    if(indices.w==8u) code.w=overflow&15u;
    return float4(code)*(2./15.)-1.;
}

// Sediment geoNoise cubic weights with an analytic spatial gradient. At a
// shared face, both pages give the same value and tangential derivatives,
// and the derivative along the crossing axis tends to zero on both sides.
float4 vegGrainBand(float4 low,float4 high,float3 f,float inverseWidth) {
    float3 w=f*f*(3.-2.*f);
    float3 slope=6.*f*(1.-f)*inverseWidth;
    float4 plane=lerp(low,high,w.z);
    float2 rows=lerp(plane.xz,plane.yw,w.x);
    float value=lerp(rows.x,rows.y,w.y);
    float dx=lerp(plane.y-plane.x,plane.w-plane.z,w.y);
    float dy=rows.y-rows.x;
    float4 depth=high-low;
    float2 delta=lerp(depth.xz,depth.yw,w.x);
    float dz=lerp(delta.x,delta.y,w.y);
    return float4(value,slope*float3(dx,dy,dz));
}

// For a complete integral material level, return a symmetric scalar in
// [-1,1] and its XYZ gradient per texel. The reduced path decodes
// the same four-texel band as the full lattice from one word.
// Use the same fractional coordinates as w6Filter, even for negative keys.
float4 vegGrain(uint slot,float3 world,float level,float size) {
    if(!vegHasGrain()) return 0;
    uint address=148*slot+132;
    float3 q=(world-w6Grid.xyz)/(w6Grid.w*float(1u<<uint(level)));
    float3 phase=frac(q*.25);
    bool tile=vegBakedMeadow(level);
    [branch] if(tile || vegReducedGrain(level)) {
        uint bits=RawBuffers[vegViews.x].Load(address+(tile?12:0));
        float4 low=float4((bits>>uint4(0,4,8,12))&15u)*(2./15.)-1.;
        float4 high=float4((bits>>uint4(16,20,24,28))&15u)*(2./15.)-1.;
        return vegGrainBand(low,high,phase,.25);
    }
    uint4 packed=RawBuffers[vegViews.x].Load4(address);
    uint3 cell=min(uint3(phase*2.),1u);
    uint2 planes=cell.z?packed.yz:packed.xy;
    uint corner=packed.w>>(4*cell.z);
    uint first=cell.x+3*cell.y;
    float4 narrow=vegGrainBand(vegGrainPlane(planes.x,corner,first,1),
                               vegGrainPlane(planes.y,corner>>4,first,1),
                               phase*2.-cell,.5);
    float4 wide=vegGrainBand(vegGrainPlane(packed.x,packed.w,0,2),
                             vegGrainPlane(packed.z,packed.w>>8,0,2),
                             phase,.25);
    // The wide band is the next level's narrow band. Retain a little of
    // both even at the size endpoints, then let the material blend levels.
    float mix=.125+.75*smoothstep(2.,4.,size);
    // Favor shared corner values just before the single-band boundary.
    if(vegTexture.w==7u) mix=lerp(mix,1.,smoothstep(vegStatsParams.y-3.,vegStatsParams.y,vegPhysicalLevel(level)));
    return lerp(narrow,wide,mix);
}
#endif
