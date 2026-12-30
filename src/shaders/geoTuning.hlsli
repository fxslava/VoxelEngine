#ifndef ISOLITH_GEO_TUNING
#define ISOLITH_GEO_TUNING
#ifdef GEO_AUTHORED
// Multipliers relative to the accepted preset constants. Each invocation
// interpolates these once, before traversing the shared geology generator.
struct GeoTuning {
    float4 morph;     // clusters, jitter, rock scale, angularity
    float4 deposits;  // fractures, stratification, scree, sediment
    float4 gravel;    // scale, shape, roundness, sand
    float4 detail;    // fine detail, noise scale, persistence, height
    float3 shade;     // normal strength, AO strength, AO radius
    float granite;
    float3 enabled;
};
static GeoTuning geoTuning;
#define GEO_FACTOR(member) geoTuning.member
#else
#define GEO_FACTOR(member) 1.
#endif
#endif
