// CompiledMinerals stores a sparse inclusive CDF per component.
// A binary upper bound skips intervals at exact shared boundaries.
// Keep the original draw in assignment units to avoid division.
float3 geoChooseMineral(uint tail,uint span,float r,float width,out uint paletteID) {
    uint2 offsets=Fields.Load2(tail+4);
    uint base=tail+4*offsets.y+8*(span>>8);
    uint lo=0, hi=clamp(span&255,1u,16u)-1;
    [loop] while(lo<hi) {
        uint mid=(lo+hi)>>1;
        float cutoff=asfloat(Fields.Load(base+8*mid+4));
        if(r<width*cutoff) hi=mid;
        else lo=mid+1;
    }
    paletteID=Fields.Load(base+8*lo);
    return asfloat(Fields.Load3(tail+4*offsets.x+16*paletteID));
}
