#ifndef ISOLITH_GEO_SUPPORT
#define ISOLITH_GEO_SUPPORT
// Shared by the CPU residency control and GPInvalidate. Detail reads
// neighboring heights, never their anchor-selected palette. Both feed
// an eight-tap lighting interpolation that can cross one further sample.
#ifdef __cplusplus
namespace wave6 {
inline
#endif
float geoSupportRadius(float pitch,float anchorReach,float aoReach) {
    float taps=aoReach>=4.f*pitch ? 4.f : (aoReach>=2.f*pitch ? 2.f : 1.f);
    float detailReach=taps*pitch;
    return pitch+(anchorReach>detailReach ? anchorReach : detailReach);
}
#ifdef __cplusplus
}
#endif
#endif
