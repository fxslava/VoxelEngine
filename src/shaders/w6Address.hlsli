#ifndef W6_ADDRESS
#define W6_ADDRESS
uint w6Hash(int3 brick, uint lod) {
    uint3 bits=asuint(brick);
    uint v=bits.x*73856093u ^ bits.y*19349663u ^ bits.z*83492791u ^ (lod-4u)*2654435761u;
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
float w6Level(float3 world) {
    float density=170.;
#ifdef COMMON_HLSLI
    if(geoIsolated) density=geoBump.z;
#endif
    return clamp(log2(max(distance(cameraPos.xyz,world)/(w6Grid.w*density),1.0)),0.0,7.0);
}
#endif
