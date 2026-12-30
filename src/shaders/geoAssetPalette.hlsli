// One discrete draw for the terrain assignment interval or an isolated sample.
float3 geoChooseMineral(uint mode,uint component,float multiplier,
                        float r,float width,out uint paletteID) {
    uint2 span=geoModes[mode*4+component];
    float extra=(multiplier-1.)*geoCDF[span.x].y;
    r*=1.+extra;
    paletteID=0;
    [loop] for(uint k=0;k<span.y;++k) {
        float2 item=geoCDF[span.x+k];
        paletteID=uint(item.x);
        if(k+1==span.y || r<width*(item.y+extra)) break;
    }
    return geoColors[paletteID];
}
