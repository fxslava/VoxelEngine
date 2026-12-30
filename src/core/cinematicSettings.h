#pragma once
#include <array>

// Scene controls. Keep the 0.8.0 path intact until a feature is enabled.
// Distances use metres, angles degrees and density/falloff reciprocal metres.
struct CinematicSettings {
    bool atmosphere = false, heightFog = false, mist = false, localFog = false;
    bool volumetric = false, ao = false, bloom = false, autoExposure = false;
    int quality = 2, diagnostic = 0; // diagnostic is session-only
    int volumeSteps = 16, aoSlices = 3, aoSteps = 4, bloomLevels = 5;
    bool aoHalf = true, thresholdFree = false;

    float rayleigh = 1, mie = 1, absorption = 1, haze = 1, sunRadius = .35f, halo = 1;
    float fogBase = 0, fogDensity = .00055f, fogFalloff = .004f;
    float mistBase = 10, mistDensity = .0045f, mistFalloff = .04f;
    std::array<float, 3> localCenter{0, 0, 0};
    float localRadius = 25, localDensity = .015f;
    float extinction = 1, anisotropy = .58f, fogDistance = 5000, fogNear = 2;
    std::array<float, 3> fogColor{.72f, .84f, 1};
    float noiseStrength = .2f, noiseScale = 90, windDirection = 35, windSpeed = 0;
    float volumeStrength = 1;
    float aoRadius = 2.5f, aoStrength = .8f, aoFalloff = .65f;
    float bloomStrength = .075f, bloomRadius = .7f, bloomThreshold = 1.1f, bloomKnee = .5f;
    float anamorphic = 1;
    bool flare = false;
    int flareAperture = 6;
    float flareIntensity = .36f, flareFalloff = 1.25f, flareGhosts = .45f;
    float flareDispersion = .25f, flareStreak = .32f, flareLength = 1.f;
    float compensation = 0, minEV = -3, maxEV = 3;
    float lowPercentile = .05f, highPercentile = .95f, brightenSpeed = 1.25f, darkenSpeed = 3;
    bool nightGrade = false;
    float nightMix = .78f, nightEV = 0, nightContrast = .94f, nightSaturation = .72f;
    std::array<float,3> nightShadows{.56f,.74f,1}, nightMidtones{.75f,.86f,1};
};

// Editor preference only. Never put this in the scene registry.
struct CameraLightSettings {
    int mode = 0; // Off, fill, flashlight, automatic
    float intensity = .85f, temperature = 4900, radius = 32, attenuation = 2;
    float innerAngle = 17, outerAngle = 34;
};
inline CameraLightSettings gCameraLight;
