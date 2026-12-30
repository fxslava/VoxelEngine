#ifndef GEO_VEGETATION_GRAIN_MODE
#define GEO_VEGETATION_GRAIN_MODE
// Shared by the two brick generators and the lighting pass. Always select
// the layout by the physical owner level, never by the requested fraction.
bool vegHasGrain() {
    return vegTexture.w>=2u && vegTexture.w!=8u && vegTexture.w!=9u;
}
bool vegReducedGrain(float level) {
    return vegTexture.w==6u || (vegTexture.w==7u && level>=vegStatsParams.y);
}
#endif
