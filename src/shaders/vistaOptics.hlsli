#ifndef VISTA_OPTICS
#define VISTA_OPTICS
// Unit white irradiance, outgoing radiance times pi per unit linear albedo.
// L and V point out of the canopy. muI and muO are upper-hemisphere cosines.
// Coefficients are diffuse, wrap, forward scattering and front-lit gain.
float vistaResponse(float4 c,float muI,float muO,float LdotV) {
    float forward=saturate(-LdotV);
    float phase=.5+.5*LdotV;
    return c.x*muI+c.y+c.z*forward*forward*forward*forward+c.w*phase*phase;
}
#endif
