#pragma once
#include "core/lightingSettings.h"
#include <DirectXMath.h>

// Common constants for the deferred, foliage and probe shaders. A zero
// environment selects the original Full lighting model.
inline void prepareEnvironment(const LightingSettings& s, DirectX::XMFLOAT4 (&v)[8]) {
    constexpr float rad=.01745329252f;
    const auto& e=s.environment;
    for (auto& row : v) row={0,0,0,0};
    if (!e.enabled) return;
    const auto m=e.moonDirection();
    const float up=std::clamp(m[1]*10,0.f,1.f);
    const float intensity=e.moonIntensity*up;
    const float night=s.nightWeight();
    const float b=e.nightBrightness;
    v[0]={1,float(s.moonCastsShadows()),float(e.bounce),e.bounceStrength};
    v[1]={m[0],m[1],m[2],e.moonDiameter*.5f*rad};
    v[2]={e.moonColor[0],e.moonColor[1],e.moonColor[2],e.moonLighting ? intensity*e.phase : 0.f};
    v[3]={e.moonHalo,e.moonHaloRadius*rad,e.moonHaloFalloff,e.phase};
    v[4]={b*e.zenith[0],b*e.zenith[1],b*e.zenith[2],e.stars};
    v[5]={b*e.horizon[0],b*e.horizon[1],b*e.horizon[2],night};
    v[6]={e.sunHaloRadius*rad,e.sunHaloFalloff,e.moonVisible ? intensity : 0.f,s.cine.halo};
    // Interpolate towards lunar CSM visibility after the solar disk sets.
    v[7].y=e.groundBounce;
    v[7].x=s.sunIntensity==0 ? 1.f : std::clamp(-s.elevation-.5f,0.f,1.f);
}

// Shared by the lighting PS and the irradiance update. Column terms are
// dimensionless optical depths. Fog coefficients and distances are SI.
inline void prepareAtmosphere(const LightingSettings& s, float altitude, float timeSeconds,
                              DirectX::XMFLOAT4* cine, DirectX::XMFLOAT4& lightColor,
                              DirectX::XMFLOAT4& sky) {
    constexpr float rad = .01745329252f;
    const auto& c = s.cine;
    const auto& e = s.environment;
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
    if (e.enabled) {
        day=day*day*(3-2*day);
        twilight=1-s.nightWeight();
    }
    float highSun = std::sqrt(std::clamp(mu,0.f,1.f));
    // Optical depth per RGB band for a vertical column at the camera.
    cine[4] = {.0464f*ray,.1084f*ray,.2648f*ray, c.atmosphere ? c.haze : 0.f};
    cine[5] = {.016f*ozone,.042f*ozone,.002f*ozone,.0053f*mie};
    cine[6] = {lightColor.x, lightColor.y, lightColor.z, c.sunRadius*rad};
    cine[7] = {0,0,0,c.halo};
    if (c.atmosphere) {
        auto channel = [&](float& sun, float& ambient, float& scatter, float r, float o, float blue) {
            float tau = r*molecular + cine[5].w*aerosol + o*absorbing;
            if (e.enabled) tau*=e.attenuation;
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
    if (e.enabled) {
        auto fill = [&](float& sun,float& ambient,int i) {
            if (!c.atmosphere) {
                sun*=day;
                ambient*=twilight;
            }
            const float night=e.nightBrightness*(.75f*e.zenith[i]+.25f*e.horizon[i]);
            ambient=sky.w*ambient+s.nightWeight()*night;
        };
        fill(lightColor.x,sky.x,0);
        fill(lightColor.y,sky.y,1);
        fill(lightColor.z,sky.z,2);
        sky.w=1;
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
