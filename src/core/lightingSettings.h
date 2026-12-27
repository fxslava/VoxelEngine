#pragma once
#include <array>
#include <cstdint>

// Scene-owned. Distances are in metres, angles in degrees, colors in linear RGB.
struct LightingSettings {
    float azimuth = 35, elevation = 48, sunIntensity = 4, temperature = 5700;
    bool colorOverride = false;
    std::array<float, 3> sunColor{1, 1, 1};

    bool shadows = true;
    int resolution = 2048, cascades = 4;
    float shadowDistance = 2000, depthBias = .65f, normalBias = 1.5f;
    int pcf = 1; // kernel radius in texels

    bool gi = true;
    float probeSpacing = 2, probeDensity = 1;
    int updateBudget = 128;
    float temporal = .85f, indirectIntensity = 1;
    int probeMemoryMB = 64;

    float skyIntensity = .35f;
    std::array<float, 3> skyColor{.55f, .72f, 1};
    float exposure = 0; // EV
    int toneMap = 0; // 0 ACES, 1 Reinhard, 2 linear clamp
    int view = 0; // 0 combined, 1 unlit, 2 normals, 3 direct, 4 shadow, 5 cascades,
                  // 6 indirect, 7 positions, 8 LOD, 9 validity, 10 irradiance, 11 visibility, 12 age
};

struct LightingStats {
    uint32_t residentPages = 0, activeProbes = 0, invalidProbes = 0, updates = 0;
    uint64_t atlasBytes = 0, shadowBytes = 0;
    float shadowMs = -1, giMs = -1, compositionMs = -1, convergenceMs = -1;
};

// Main-thread frame snapshot and renderer telemetry. Never read or written by
// the async scene IO tasks, which only operate on private registries.
inline LightingSettings gLightingSettings;
inline LightingStats gLightingStats;
