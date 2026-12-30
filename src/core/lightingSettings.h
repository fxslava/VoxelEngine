#pragma once
#include "core/cinematicSettings.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// Disabled in legacy scenes. All RGB values are linear, angles are degrees.
struct EnvironmentSettings {
    bool enabled = false;
    float sunHaloRadius = 12, sunHaloFalloff = 3, attenuation = 1;
    float moonAzimuth = 225, moonElevation = 40, moonDiameter = .52f;
    std::array<float,3> moonColor{.56f,.73f,1};
    bool moonVisible = true, moonLighting = true;
    float moonIntensity = .35f, phase = 1; // illuminated fraction
    float moonHalo = .35f, moonHaloRadius = 7, moonHaloFalloff = 4;
    std::array<float,3> zenith{.025f,.052f,.14f}, horizon{.13f,.19f,.32f};
    float nightBrightness = .24f, stars = 1;
    // Sidereal hour and skyRotation both advance the meridian in RA.
    float skyRotation=176.42f, skyTilt=49, siderealTime=0;
    float starHalo=.12f, starSpikes=.04f, scintillation=0;
    float skyExtinction=1, milkyWay=1;
    float stellarSaturation=1, stellarExposure=0;
    float galaxySaturation=1, galaxyExposure=0;
    int bounce = 1; // 0 off, 1 column, 2 filtered columns
    float bounceStrength = 1;
    float groundBounce = 0; // diffuse lower hemisphere, zero in legacy scenes

    std::array<float,3> moonDirection() const {
        constexpr float rad = .01745329252f;
        const float h = std::cos(moonElevation*rad);
        return {h*std::cos(moonAzimuth*rad),std::sin(moonElevation*rad),h*std::sin(moonAzimuth*rad)};
    }
};

// Scene-owned. Distances are in metres, angles in degrees, colors in linear RGB.
struct LightingSettings {
    bool enabled = true;
    float azimuth = 35, elevation = 48, sunIntensity = 4, temperature = 5700;
    bool colorOverride = false;
    std::array<float, 3> sunColor{1, 1, 1};

    bool shadows = true;
    int resolution = 2048, cascades = 4;
    float shadowDistance = 2000, depthBias = .65f, normalBias = 1.5f;
    std::array<float, 4> splits{30, 120, 500, 2000};
    int pcf = 1; // kernel radius in texels

    bool gi = true;
    float probeSpacing = 2, probeDensity = 1;
    int updateBudget = 128;
    float temporal = .85f, indirectIntensity = 1;
    int probeMemoryMB = 16;

    float skyIntensity = .35f;
    std::array<float, 3> skyColor{.55f, .72f, 1};
    float exposure = 0; // EV
    int toneMap = 0; // 0 ACES, 1 Reinhard, 2 linear clamp
    int view = 0; // 0 combined, 1 unlit, 2 normals, 3 direct, 4 shadow, 5 cascades,
                  // 6 indirect, 7 positions, 8 LOD, 9 validity, 10 irradiance, 11 visibility, 12 age

    CinematicSettings cine;
    EnvironmentSettings environment;

    // Keep the solar ephemeris independent from the one shadow atlas.
    bool moonCastsShadows() const {
        const auto& e=environment;
        return e.enabled && e.moonLighting && e.moonIntensity>0 && e.phase>0 &&
               e.moonElevation>0 && (elevation<=-.5f || sunIntensity==0);
    }

    float nightWeight() const {
        float x=std::clamp((2.f-elevation)/10.f,0.f,1.f);
        return x*x*(3-2*x);
    }

    // Preset IDs are shared by the Lighting panel and sparse scene commands.
    // Keep existing shadow, GI and post-processing quality budgets.
    void applyEnvironment(int preset) {
        if (preset<1 || preset>5) return;
        environment={};
        environment.enabled=true;
        enabled=gi=shadows=cine.atmosphere=true;
        colorOverride=false;
        view=cine.diagnostic=0;
        cine.autoExposure=false;
        cine.rayleigh=cine.absorption=cine.halo=1;
        cine.sunRadius=.27f;
        cine.mie=preset==2 ? 1.5f : .6f;
        cine.haze=preset==5 ? .12f : .35f;
        skyColor={.55f,.72f,1};
        skyIntensity=.4f;
        azimuth=310;
        temperature=6000;
        sunIntensity=5;
        exposure=0;
        indirectIntensity=1;
        switch (preset) {
        case 1: elevation=52; break;
        case 2: elevation=6; temperature=4650; exposure=.6f; break;
        case 3: elevation=-4; exposure=1; environment.phase=.55f; break;
        case 4: elevation=-12; exposure=1.3f; break;
        case 5: elevation=40; environment.bounce=2; environment.bounceStrength=1.6f;
                indirectIntensity=1.4f; exposure=1; break;
        }
    }

    // Frame-only preview settings, excluded from scene serialization.
    uint32_t captureGrid = 256, bloomDivisor = 1;

    // Unit vector from the receiver to the sun. +X rotates toward +Z.
    std::array<float, 3> sunDirection() const {
        constexpr float rad = .01745329252f;
        const float h = std::cos(elevation * rad);
        return {h * std::cos(azimuth * rad), std::sin(elevation * rad), h * std::sin(azimuth * rad)};
    }

    std::array<float, 3> sunRGB() const {
        if (colorOverride) return sunColor;
        // Three narrow-band samples of Planck radiance relative to 6500 K.
        // The wavelength factor cancels in each ratio. Normalize the peak
        // channel to keep intensity under the artist's control.
        const float kelvin = std::clamp(temperature, 1500.f, 12000.f);
        const auto band = [kelvin](float nm) {
            const float c = 1.4387769e7f / nm;
            return std::expm1(c / 6500.f) / std::expm1(c / kelvin);
        };
        const float r = band(610), g = band(550), b = band(460);
        const float peak = (std::max)({r, g, b});
        return {r / peak, g / peak, b / peak};
    }
};

struct LightingStats {
    uint32_t residentPages = 0, activeProbes = 0, invalidProbes = 0, updates = 0;
    uint32_t classifiedActive = 0, classifiedInvalid = 0;
    uint64_t atlasBytes = 0, shadowBytes = 0;
    float shadowMs = -1, giMs = -1, compositionMs = -1, convergenceMs = -1;
};

// Main-thread frame snapshot and renderer telemetry. Never read or written by
// the async scene IO tasks, which only operate on private registries.
inline LightingSettings gLightingSettings;
inline LightingStats gLightingStats;

// Script-only overrides. Do not write into scene settings or preview preferences.
struct ShadowReview {
    int view = 0, cascade = -1, filter = -1;
};
inline ShadowReview gShadowReview;
inline std::array<float, 4> gLightingFixture{}; // Offline validation only. Never persisted.
