#ifndef ISOLITH_GEO_PALETTE
#define ISOLITH_GEO_PALETTE
#include "geoModes.hlsli"

// cellID is already a uniformly avalanched hash of signed site, scale, class
// and seed. The top 24 bits map exactly to [0,1), even at UINT_MAX.
float3 geoPalette(float4 weights,uint component,uint cellID,out uint paletteID) {
#ifdef GEO_NO_PALETTE
    paletteID=0;
    return .44;
#else
    float4 w=max(0,weights);
    float mass=max(1.,(w.x+w.y)+(w.z+w.w));
    float r=float(cellID>>8)*(1./16777216.)*mass;
    // Keep the residual in the same units as the four authored weights.
    // Right-open intervals skip zero support, including at a shared boundary.
    float2 pairMass=float2(w.x+w.y,w.z+w.w);
    uint material=0;
    float width=mass-(pairMass.x+pairMass.y);
    if(r<pairMass.x+pairMass.y || width<=0) {
        bool high=r>=pairMass.x && pairMass.y>0;
        if(high) r-=pairMass.x;
        float2 pairWeights=high?w.zw:w.xy;
        bool second=r>=pairWeights.x && pairWeights.y>0;
        if(second) r-=pairWeights.x;
        material=1+2*uint(high)+uint(second);
        width=second?pairWeights.y:pairWeights.x;
    } else r-=pairMass.x+pairMass.y;
    if(material==1 && geoGranite()) material=5;
    uint2 span=geoModes[material*4+component];
#ifdef GEO_DIVIDE
    r/=width;
    width=1;
#endif
    // Last entry absorbs any rounding at the upper endpoint. A singleton
    // consumes its ID without a CDF comparison.
    paletteID=0;
    [loop] for(uint j=0;j<span.y;++j) {
        float2 item=geoCDF[span.x+j];
        paletteID=uint(item.x);
        if(j+1==span.y || r<width*item.y) break;
    }
    return geoColors[paletteID];
#endif
}
#endif
