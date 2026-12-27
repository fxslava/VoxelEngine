#pragma once
#include "core/lightingSettings.h"
#include <DirectXMath.h>

// Shared by the lighting PS and the irradiance update. Column terms are
// dimensionless optical depths. Fog coefficients and distances are SI.
inline void prepareAtmosphere(const LightingSettings& s, float altitude, float timeSeconds,
                              DirectX::XMFLOAT4* cine, DirectX::XMFLOAT4& lightColor,
                              DirectX::XMFLOAT4& sky) {
    constexpr float rad = .01745329252f;
    const auto& c = s.cine;
    const float h = (std::max)(0.f, altitude);
    const float ray = c.rayleigh * std::exp(-h/8000.f);
    const float mie = c.mie * std::exp(-h/1200.f);
    const float ozone = c.absorption * std::clamp((35000.f-h)/20000.f, 0.f, 1.f);
    const float mu = s.sunDirection()[1];
    // Finite optical path at grazing angles, accounting approximately for
    // curvature and the different scale heights of the two populations.
    auto airMass = [](float cosZenith, float curvature) {
        return 1.f / std::sqrt(cosZenith*cosZenith + curvature);
    };
    float molecular = airMass((std::max)(mu,0.f),.0008f);
    float aerosol = airMass((std::max)(mu,0.f),.00012f);
    float absorbing = airMass((std::max)(mu,0.f),.007f);
    float day = std::clamp(.5f+mu*90.f,0.f,1.f);
    float twilight = std::clamp(1.f+mu*7.f,0.f,1.f);
    float highSun = std::sqrt(std::clamp(mu,0.f,1.f));
    // Optical depth per RGB band for a vertical column at the camera.
    cine[4] = {.0464f*ray,.1084f*ray,.2648f*ray, c.atmosphere ? c.haze : 0.f};
    cine[5] = {.016f*ozone,.042f*ozone,.002f*ozone,.0053f*mie};
    cine[6] = {lightColor.x, lightColor.y, lightColor.z, c.sunRadius*rad};
    cine[7] = {0,0,0,c.halo};
    if (c.atmosphere) {
        auto channel = [&](float& sun, float& ambient, float& scatter, float r, float o, float blue) {
            float tau = r*molecular + cine[5].w*aerosol + o*absorbing;
            // A representative in-scatter altitude sees only a partial
            // column. The upper sky still catches sunlight after sunset.
            scatter = sun*twilight*std::exp(-.40f*tau);
            sun *= day*std::exp(-tau);
            ambient *= twilight * (.48f+.62f*highSun) *
                ((.36f+.64f*ray)*blue + .15f*mie) * std::exp(-o*absorbing*.5f);
        };
        channel(lightColor.x,sky.x,cine[7].x,cine[4].x,cine[5].x,.80f);
        channel(lightColor.y,sky.y,cine[7].y,cine[4].y,cine[5].y,.91f);
        channel(lightColor.z,sky.z,cine[7].z,cine[4].z,cine[5].z,1.f);
    }
    cine[8] = {c.fogBase,c.heightFog ? c.fogDensity : 0.f,c.fogFalloff,c.fogNear};
    cine[9] = {c.mistBase,c.mist ? c.mistDensity : 0.f,c.mistFalloff,c.fogDistance};
    float drift = timeSeconds*c.windSpeed;
    cine[10] = {c.noiseStrength,1.f/(std::max)(1.f,c.noiseScale),
                drift*std::cos(c.windDirection*rad),drift*std::sin(c.windDirection*rad)};
    cine[11] = {c.localCenter[0],c.localCenter[1],c.localCenter[2],1.f/(std::max)(.01f,c.localRadius)};
    cine[12] = {c.fogColor[0],c.fogColor[1],c.fogColor[2],c.localFog ? c.localDensity : 0.f};
    cine[13] = {c.extinction,std::clamp(c.anisotropy,-.9f,.9f),
                c.volumetric ? c.volumeStrength : 0.f,float(std::clamp(c.volumeSteps,1,96))};
    cine[14] = {c.atmosphere ? 1.f : 0.f,c.volumetric ? 1.f : 0.f,
                (c.heightFog||c.mist||c.localFog) ? 1.f : 0.f,twilight};
}
