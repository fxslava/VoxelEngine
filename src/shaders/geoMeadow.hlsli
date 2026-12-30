#ifndef ISOLITH_GEO_MEADOW
#define ISOLITH_GEO_MEADOW
#include "geoVegetationGrain.hlsli"
// Each tile stores a periodic, original-color top-down capture. Interpolate
// premultiplied pigments and normals across the wrap, including mip tails.
#define Meadow RawBuffers[vegTexture.x]
struct MeadowSample {
    float4 residual;
    float2 tangent;
};
MeadowSample meadowLevel(uint level,float2 uv) {
    uint3 meta=Meadow.Load3(level*32);
    float4 mean=asfloat(Meadow.Load4(level*32+16));
    float2 grid=uv*meta.z-.5, f=frac(grid);
    float4 sum=0;
    float2 slope=0;
    [unroll] for(int i=0;i<4;i++) {
        int2 d=int2(i&1,i>>1);
        uint2 ij=asuint(int2(floor(grid))+d)&(meta.z-1);
        uint offset=(ij.x+ij.y*meta.z)*4;
        float4 c=w6Bytes(Meadow.Load(meta.x+offset));
        float2 w=lerp(1.-f,f,float2(d));
        float alpha=c.a*w.x*w.y;
        sum+=alpha*float4(c.rgb,1.);
        slope+=alpha*(2.*w6Bytes(Meadow.Load(meta.y+offset)).xz-1.);
    }
    MeadowSample t;
    t.residual=float4(sum.rgb-mean.rgb*sum.a,sum.a-mean.a);
    t.tangent=slope;
    return t;
}
#undef Meadow

float2 meadowUnpack(uint bits,uint i) {
    return (float2((bits>>(10*i))&31u,(bits>>(10*i+5))&31u)-15.)/float2(24.,96.);
}
float4 meadowCached(uint slot,float3 p,float pitch) {
    uint3 packed=RawBuffers[vegViews.x].Load3(slot*148+132);
    float2 q=2.*frac((p.xz-w6Grid.xz)/(4.*pitch));
    uint2 d=min(uint2(q),1u);
    float2 f=q-d;
    float2 w=f*f*(3.-2.*f);
    uint2 rows=d.y?packed.yz:packed.xy;
    float2 a=meadowUnpack(rows.x,d.x),b=meadowUnpack(rows.x,d.x+1);
    float2 c=meadowUnpack(rows.y,d.x),e=meadowUnpack(rows.y,d.x+1);
    float2 delta=float2(lerp(b.x-a.x,e.x-c.x,w.y),lerp(c.x-a.x,e.x-b.x,w.x));
    return float4(lerp(lerp(a,b,w.x),lerp(c,e,w.x),w.y),3.*f*(1.-f)*delta);
}

// Texture axes follow the dominant planting plane, not screen coordinates.
// Fade toward the angular bisector to hide seams. Coarser bricks retain the
// layer means even if the tile itself no longer spans two samples.
void meadowSurface(uint slot,float3 p,float3 geom,float level,float pitch,float keepPigment,float3 spread,
                   inout float coverage,inout float3 leaf,inout float3 detail) {
    float original=coverage;
    float signal=0;
    float3 pigment=0;
    float3 bend=0;
    bool cached=vegBakedMeadow(level);
    [branch] if(cached) {
        float4 tint=meadowCached(slot,p,pitch);
        float gain=vegGrainParams.z*smoothstep(.35,.8,geom.y);
        signal=gain*tint.x;
        pigment=gain*(.25*tint.y+.55*leaf*tint.x);
        bend=-gain*float3(tint.z,0,tint.w);
    }
#ifndef CACHED_COVERAGE
    [branch] if(vegTexture.y && vegTexture.w<=4u &&
               vegGrainParams.z>0 && pitch*vegMorph.z<.125) {
        float3 a=abs(geom);
        float3 x=a.x>max(a.y,a.z)?float3(0,0,1):float3(1,0,0);
        float3 y=a.y>=max(a.x,a.z)?float3(0,0,1):float3(0,1,0);
        float face=max(a.x,max(a.y,a.z));
        float edge=max(min(a.x,a.y),min(a.z,max(a.x,a.y)));
        float weight=vegGrainParams.z*smoothstep(0.,.2,face-edge)*
            (1.-smoothstep(.045,.125,pitch*vegMorph.z));
        // Rotate off axis, preserving the physical capture size. Modulate
        // with separate, aperiodic brick grain rather than repeating it too.
        float2 q=float2(dot(p,x),dot(p,y))*vegMorph.z;
        float2 uv=frac(float2(.8*q.x-.6*q.y,.6*q.x+.8*q.y));
        float lod=clamp(log2(max(1.,pitch*vegTexture.y*vegMorph.z/max(.55,face))),0.,float(vegTexture.z-1));
        MeadowSample l=meadowLevel(uint(lod),uv);
        MeadowSample h=meadowLevel(min(uint(lod)+1,vegTexture.z-1),uv);
        float4 d=lerp(l.residual,h.residual,frac(lod));
        float2 n=lerp(l.tangent,h.tangent,frac(lod));
        signal+=weight*d.a;
        pigment+=weight*(.25*d.rgb+.55*leaf*d.a);
        bend+=weight*((.8*n.x+.6*n.y)*x+(.8*n.y-.6*n.x)*y);
    }
#endif
    [branch] if(vegHasGrain()) {
        float4 g=vegGrain(slot,p,level,vegGrainParams.x);
        float strength=vegTexture.w==7u ? lerp(1.,.56,smoothstep(vegStatsParams.y-2.,vegStatsParams.y,vegPhysicalLevel(level))) :
                       (vegReducedGrain(level)?.56:1.);
        float scale=vegGrainParams.y*strength;
        signal+=scale*g.x;
        pigment+=leaf*scale*g.x;
        // The signed derivatives have zero expectation. Use the measured
        // per-channel deviation, with bounded chroma shifts on dark plants.
        float3 chroma=clamp(g.yzw-g.zwy,-1.,1.);
        pigment+=vegStatsParams.w*min(spread,leaf)*chroma;
        bend-=scale*g.yzw;
    }
    // Odd perturbation around the same expected occupancy at every density.
    // Apply the pigment fluctuation to mass to avoid multiplying two
    // correlated signals. Empty and fully opaque coverage stay at the limits.
    float bound=max(1.,vegGrainParams.z+vegGrainParams.y);
    coverage+=.9*min(original,1.-original)*signal/bound;
    leaf+=keepPigment*vegGrainParams.w*(original/max(coverage,1.e-7))*pigment;
    detail+=vegMorph.x*(bend-geom*dot(bend,geom));
}
#endif
