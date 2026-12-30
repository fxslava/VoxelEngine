#pragma once
#include "core/lightingSettings.h"
#include "core/graphicsOptions.h"

namespace editor::lighting {
    inline constexpr const char* looks[] = {
        "Neutral Modeling", "Clear Mountain Day", "Golden Hour",
        "Misty Canyon Morning", "Dramatic Sunset", "Overcast Mountains",
        "Atmospheric Underground", "Cave Exploration", "Cinematic Landscape"
    };

    // Preserve the artist's material, sun and fog choices when trading cost for detail.
    inline void applyQuality(LightingSettings& s, int q) {
        if (q < 0 || q > 3) return;
        auto& c = s.cine;
        c.quality = q;
        c.volumeSteps = std::array{6, 10, 16, 28}[q];
        c.aoSlices = std::array{1, 2, 3, 5}[q];
        c.aoSteps = std::array{2, 3, 4, 6}[q];
        c.aoHalf = q != 3;
        c.bloomLevels = 3 + q;
        s.resolution = 512 << q;
        s.cascades = (std::min)(4, 2 + q);
        s.pcf = q == 0 ? 0 : q == 3 ? 2 : 1;
        s.updateBudget = 32 << q;
    }

    // Applied only to the renderer snapshot. Never lower the quality stored
    // in the scene, change a feature toggle, or raise a smaller author budget.
    struct LightingPreview {
        bool limited = false;
        int grid = 0, atlasMiB = 0, bloom = 0; // 0 follows the profile
        unsigned nearShadowMetres = 0;

        static LightingPreview fromEnvironment(bool integrated) {
            LightingPreview p;
            p.limited = integrated && core::graphicsOption("ISOLITH_QUALITY", 4, 0, 3) == 4;
            p.grid = core::graphicsOption("ISOLITH_GI_GRID", 0, 128, 256);
            if (p.grid && p.grid != 128 && p.grid != 256)
                throw std::invalid_argument("ISOLITH_GI_GRID must be 128 or 256");
            p.atlasMiB = core::graphicsOption("ISOLITH_PROBE_MIB", 0, 1, 32);
            p.bloom = core::graphicsOption("ISOLITH_BLOOM_DIVISOR", 0, 1, 2);
            p.nearShadowMetres = core::graphicsOption("ISOLITH_SHADOW_NEAR_M", 0, 0, 2000);
            return p;
        }

        void apply(LightingSettings& s) const {
            s.captureGrid = grid ? grid : limited ? 128 : 256;
            s.bloomDivisor = bloom ? bloom : limited ? 2 : 1;
            if (limited) {
                LightingSettings low;
                applyQuality(low, 0);
                s.resolution = (std::min)(s.resolution, low.resolution);
                s.cascades = (std::min)(s.cascades, low.cascades);
                // The two-shell fit normally normalizes the first two
                // authored splits to the entire sun distance. For close
                // modeling let the user bound the inner shell explicitly.
                if (nearShadowMetres && s.cascades == 2 && s.shadowDistance > 0) {
                    s.splits[0] = (std::min)(s.splits[0],
                        float(nearShadowMetres) * s.splits[1] / s.shadowDistance);
                }
                s.pcf = low.pcf;
                s.updateBudget = (std::min)(s.updateBudget, low.updateBudget);
                s.probeMemoryMB = (std::min)(s.probeMemoryMB, 4);
                s.cine.volumeSteps = (std::min)(s.cine.volumeSteps, low.cine.volumeSteps);
                s.cine.aoSlices = (std::min)(s.cine.aoSlices, low.cine.aoSlices);
                s.cine.aoSteps = (std::min)(s.cine.aoSteps, low.cine.aoSteps);
                s.cine.aoHalf = true;
                s.cine.bloomLevels = (std::min)(s.cine.bloomLevels, low.cine.bloomLevels);
            }
            if (atlasMiB) s.probeMemoryMB = atlasMiB;
        }
    };
    inline LightingPreview preview;

    // One-based IDs are also used by the launchers and terrain scripts.
    inline void applyLook(LightingSettings& s, CameraLightSettings& camera, int id) {
        if (id < 1 || id > 9) return;
        auto& c = s.cine;
        CinematicSettings fresh;
        fresh.quality = c.quality;
        fresh.volumeSteps = c.volumeSteps;
        fresh.aoSlices = c.aoSlices;
        fresh.aoSteps = c.aoSteps;
        fresh.aoHalf = c.aoHalf;
        fresh.bloomLevels = c.bloomLevels;
        c = fresh;
        s.environment.enabled = false;
        c.ao = c.atmosphere = c.bloom = true;
        s.enabled = s.shadows = s.gi = true;
        s.view = s.toneMap = 0;
        s.colorOverride = false;
        s.exposure = 0;
        s.indirectIntensity = 1;
        s.skyColor = {.55f, .72f, 1};
        camera.mode = id == 8 ? 3 : 0;
        const auto sun = [&](float az, float el, float intensity, float kelvin, float sky) {
            s.azimuth = az;
            s.elevation = el;
            s.sunIntensity = intensity;
            s.temperature = kelvin;
            s.skyIntensity = sky;
        };
        switch (id) {
        case 1:
            sun(35, 48, 4, 5900, .48f);
            c.aoStrength = .65f;
            c.bloomStrength = .018f;
            c.haze = .12f;
            break;
        case 2:
            sun(310, 55, 5, 6000, .37f);
            c.mie = .46f;
            c.haze = .38f;
            c.bloomStrength = .042f;
            break;
        case 3:
            sun(244, 17, 6, 4050, .39f);
            c.heightFog = c.volumetric = true;
            c.fogDensity = .00024f;
            c.anisotropy = .65f;
            break;
        case 4:
            sun(68, 7, 6, 4800, .33f);
            c.heightFog = c.mist = c.volumetric = true;
            c.aoRadius = 9;
            c.mistBase = 448;
            c.mistDensity = .009f;
            c.mistFalloff = .052f;
            c.fogBase = 420;
            c.fogDensity = .00039f;
            c.fogFalloff = .008f;
            c.noiseStrength = .48f;
            c.noiseScale = 76;
            c.halo = .85f;
            c.anisotropy = .53f;
            break;
        case 5:
            sun(85, 4, 7, 4000, .32f);
            c.mie = 1.4f;
            c.halo = 1.2f;
            c.sunRadius = .52f;
            c.bloomStrength = .105f;
            c.heightFog = c.volumetric = true;
            c.fogDensity = .00037f;
            break;
        case 6:
            sun(38, 41, 1.3f, 6500, .72f);
            s.skyColor = {.84f, .91f, 1};
            c.mie = 3.2f;
            c.rayleigh = .75f;
            c.haze = 1.4f;
            c.heightFog = c.mist = true;
            c.halo = .3f;
            c.bloomStrength = .035f;
            break;
        case 7:
        case 8:
            sun(35, 64, 5, 5600, .38f);
            s.indirectIntensity = 1.35f;
            c.heightFog = c.volumetric = true;
            c.fogDensity = .006f;
            c.fogFalloff = .001f;
            c.fogNear = .4f;
            c.fogDistance = 400;
            c.aoStrength = .6f;
            c.aoRadius = 1.25f;
            c.autoExposure = id == 8;
            c.maxEV = 2.5f;
            break;
        case 9:
            sun(61, 16, 5.2f, 4950, .44f);
            c.heightFog = c.mist = c.volumetric = true;
            c.aoRadius = 6;
            c.mistBase = -8;
            c.mistDensity = .003f;
            c.mistFalloff = .032f;
            c.fogBase = 25;
            c.fogDensity = .00022f;
            c.fogFalloff = .005f;
            break;
        }
    }

    inline void applyStage(CinematicSettings& c, CameraLightSettings& camera, int stage) {
        if (stage < 0 || stage > 7) return;
        c.ao = stage >= 1;
        c.atmosphere = stage >= 2;
        c.heightFog = c.mist = stage >= 3;
        c.localFog = false;
        c.volumetric = stage >= 4;
        c.bloom = stage >= 5;
        c.autoExposure = stage == 6;
        if (stage != 7) camera.mode = 0;
    }
}
