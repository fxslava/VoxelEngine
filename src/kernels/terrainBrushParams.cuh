#pragma once
#include <cstdint>

// Plain data shared by the PTX entry points and both host dispatchers.
// Ten 16-byte rows, also mirrored by terrainProjection.hlsli (cs_5_1).
struct TerrainBrushParams {
    float ox,oy,oz,pitch;
    float cx,cy,cz,radius;
    float strength,hardness,falloff,reference;
    float frequency,polarity;
    uint32_t tool,square;
    uint32_t neighbors;
    float bottom;
    uint32_t width,height;
    float nx,ny,nz,depth;
    float tx,ty,tz,cosScale;
    float bx,by,bz,sinScale;
    float gain,bias,axialWarp,invRadiusSq;
    float offsetU,offsetV;
    uint32_t worldMapping,reserved;
};
static_assert(sizeof(TerrainBrushParams)==40*4);
