#ifndef GEO_VEGETATION_GRAIN_MODE
#define GEO_VEGETATION_GRAIN_MODE
// Shared by the two brick generators and the lighting pass. Always select
// the layout by the physical owner level, never by the requested fraction.
// Express crossover values on the refinement-five scale. Lower refinement
// starts at a larger physical pitch. Filter between adjacent actual levels.
float vegPhysicalLevel(float level) { return level+5.-geoFootprint.z; }
bool vegBakedMeadow(float level) {
    return vegTexture.y!=0 && (vegTexture.w==8u || vegTexture.w==9u ||
          (vegTexture.w==7u && vegPhysicalLevel(level)<vegStatsParams.x));
}
bool vegHasGrain() {
    return vegTexture.w>=2u && vegTexture.w!=8u && vegTexture.w!=9u;
}
bool vegReducedGrain(float level) {
    return vegTexture.w==6u || (vegTexture.w==7u && vegPhysicalLevel(level)>=vegStatsParams.y);
}
#endif
