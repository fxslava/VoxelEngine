#pragma once
#include "core/cinematicSettings.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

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
