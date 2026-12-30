#pragma once
#include "core/lightingSettings.h"

#include <nlohmann/json.hpp>

namespace core {
    // One field list covers both JSON directions, including sparse script
    // overrides. Session diagnostics and editor lighting are deliberately absent.
    template<class Settings, class Visitor>
    void cinematicFields(Settings& c, Visitor field) {
        field("atmosphere", c.atmosphere, 0, 1);
        field("heightFog", c.heightFog, 0, 1);
        field("mist", c.mist, 0, 1);
        field("localFog", c.localFog, 0, 1);
        field("volumetric", c.volumetric, 0, 1);
        field("ao", c.ao, 0, 1);
        field("bloom", c.bloom, 0, 1);
        field("autoExposure", c.autoExposure, 0, 1);
        field("quality", c.quality, 0, 3);
        field("volumeSteps", c.volumeSteps, 4, 48);
        field("aoSlices", c.aoSlices, 1, 6);
        field("aoSteps", c.aoSteps, 2, 8);
        field("bloomLevels", c.bloomLevels, 3, 7);
        field("aoHalf", c.aoHalf, 0, 1);
        field("thresholdFree", c.thresholdFree, 0, 1);
        field("rayleigh", c.rayleigh, 0, 5);
        field("mie", c.mie, 0, 8);
        field("absorption", c.absorption, 0, 5);
        field("haze", c.haze, 0, 8);
        field("sunRadius", c.sunRadius, .05, 3);
        field("halo", c.halo, 0, 5);
        field("fogBase", c.fogBase, -100000, 100000);
        field("fogDensity", c.fogDensity, 0, 1);
        field("fogFalloff", c.fogFalloff, .00001, 1);
        field("mistBase", c.mistBase, -100000, 100000);
        field("mistDensity", c.mistDensity, 0, 1);
        field("mistFalloff", c.mistFalloff, .00001, 1);
        field("localCenter", c.localCenter, -100000, 100000);
        field("localRadius", c.localRadius, .1, 10000);
        field("localDensity", c.localDensity, 0, 1);
        field("extinction", c.extinction, 0, 8);
        field("anisotropy", c.anisotropy, -.9, .93);
        field("fogDistance", c.fogDistance, 1, 50000);
        field("fogNear", c.fogNear, 0, 49999);
        field("fogColor", c.fogColor, 0, 1);
        field("noiseStrength", c.noiseStrength, 0, 1);
        field("noiseScale", c.noiseScale, .1, 10000);
        field("windDirection", c.windDirection, 0, 360);
        field("windSpeed", c.windSpeed, 0, 100);
        field("volumeStrength", c.volumeStrength, 0, 5);
        field("aoRadius", c.aoRadius, .01, 100);
        field("aoStrength", c.aoStrength, 0, 3);
        field("aoFalloff", c.aoFalloff, 0, 1);
        field("bloomStrength", c.bloomStrength, 0, 1);
        field("bloomRadius", c.bloomRadius, 0, 1);
        field("bloomThreshold", c.bloomThreshold, 0, 32);
        field("bloomKnee", c.bloomKnee, 0, 1);
        field("anamorphic", c.anamorphic, .25, 4);
        field("flare", c.flare, 0, 1);
        field("flareAperture", c.flareAperture, 3, 12);
        field("flareIntensity", c.flareIntensity, 0, 2);
        field("flareFalloff", c.flareFalloff, .25, 4);
        field("flareGhosts", c.flareGhosts, 0, 2);
        field("flareDispersion", c.flareDispersion, 0, 1);
        field("flareStreak", c.flareStreak, 0, 2);
        field("flareLength", c.flareLength, .1, 4);
        field("compensation", c.compensation, -8, 8);
        field("minEV", c.minEV, -8, 8);
        field("maxEV", c.maxEV, -8, 8);
        field("lowPercentile", c.lowPercentile, 0, .99);
        field("highPercentile", c.highPercentile, .01, 1);
        field("brightenSpeed", c.brightenSpeed, .05, 12);
        field("darkenSpeed", c.darkenSpeed, .05, 12);
        field("nightGrade", c.nightGrade, 0, 1);
        field("nightMix", c.nightMix, 0, 1);
        field("nightEV", c.nightEV, -3, 3);
        field("nightContrast", c.nightContrast, .65, 1.4);
        field("nightSaturation", c.nightSaturation, 0, 1.5);
        field("nightShadows", c.nightShadows, 0, 1);
        field("nightMidtones", c.nightMidtones, 0, 1);
    }

    template<class Settings, class Visitor>
    void environmentFields(Settings& e, Visitor field) {
        field("enabled",e.enabled,0,1);
        field("sunHaloRadius",e.sunHaloRadius,.1,90);
        field("sunHaloFalloff",e.sunHaloFalloff,.1,12);
        field("attenuation",e.attenuation,0,4);
        field("moonAzimuth",e.moonAzimuth,0,360);
        field("moonElevation",e.moonElevation,-90,90);
        field("moonDiameter",e.moonDiameter,.1,15);
        field("moonColor",e.moonColor,0,1);
        field("moonVisible",e.moonVisible,0,1);
        field("moonLighting",e.moonLighting,0,1);
        field("moonIntensity",e.moonIntensity,0,8);
        field("phase",e.phase,0,1);
        field("moonHalo",e.moonHalo,0,5);
        field("moonHaloRadius",e.moonHaloRadius,.1,90);
        field("moonHaloFalloff",e.moonHaloFalloff,.1,12);
        field("zenith",e.zenith,0,1);
        field("horizon",e.horizon,0,1);
        field("nightBrightness",e.nightBrightness,0,4);
        field("stars",e.stars,0,8);
        field("skyRotation",e.skyRotation,0,360);
        field("skyTilt",e.skyTilt,-90,90);
        field("siderealTime",e.siderealTime,0,24);
        field("skyExtinction",e.skyExtinction,0,4);
        field("starHalo",e.starHalo,0,0.6);
        field("starSpikes",e.starSpikes,0,0.3);
        field("scintillation",e.scintillation,0,1);
        field("stellarSaturation",e.stellarSaturation,0,2);
        field("stellarExposure",e.stellarExposure,-6,6);
        field("milkyWay",e.milkyWay,0,8);
        field("galaxySaturation",e.galaxySaturation,0,2);
        field("galaxyExposure",e.galaxyExposure,-6,6);
        field("bounce",e.bounce,0,2);
        field("bounceStrength",e.bounceStrength,0,4);
        field("groundBounce",e.groundBounce,0,1);
    }

    template<class Fields>
    void readLightingFields(const nlohmann::json& j, Fields fields) {
        if (!j.is_object()) return;
        fields([&](const char* key, auto& value, double lo, double hi) {
            using T = std::decay_t<decltype(value)>;
            auto it = j.find(key);
            if (it == j.end()) return;
            if constexpr (std::is_same_v<T, bool>) {
                if (it->is_boolean()) value = it->get<bool>();
            } else if constexpr (std::is_arithmetic_v<T>) {
                if (!it->is_number()) return;
                const auto n = it->get<double>();
                if (std::isfinite(n)) value = static_cast<T>(std::clamp(n, lo, hi));
            } else {
                if (!it->is_array() || it->size() != value.size()) return;
                auto next = value;
                for (size_t i = 0; i < next.size(); ++i) {
                    if (!(*it)[i].is_number()) return;
                    const auto n = (*it)[i].get<double>();
                    if (!std::isfinite(n)) return;
                    next[i] = static_cast<float>(std::clamp(n, lo, hi));
                }
                value = next;
            }
        });
    }

    inline void readCinematic(const nlohmann::json& j, CinematicSettings& c) {
        readLightingFields(j,[&](auto visit){ cinematicFields(c,visit); });
        c.fogNear = (std::min)(c.fogNear, c.fogDistance - 1);
        c.minEV = (std::min)(c.minEV, c.maxEV);
        c.lowPercentile = (std::min)(c.lowPercentile, c.highPercentile - .01f);
    }

    inline nlohmann::json writeLighting(const LightingSettings& s) {
        nlohmann::json cine, environment;
        environmentFields(s.environment,[&](const char* key,const auto& v,double,double){ environment[key]=v; });
        cinematicFields(s.cine, [&](const char* key, const auto& value, double, double) { cine[key] = value; });
        return {
            {"cine", std::move(cine)}, {"environment",std::move(environment)},
            {"enabled", s.enabled}, {"azimuth", s.azimuth}, {"elevation", s.elevation}, {"sunIntensity", s.sunIntensity},
            {"temperature", s.temperature}, {"colorOverride", s.colorOverride}, {"sunColor", s.sunColor},
            {"shadows", s.shadows}, {"resolution", s.resolution}, {"cascades", s.cascades},
            {"shadowDistance", s.shadowDistance}, {"splits", s.splits}, {"depthBias", s.depthBias},
            {"normalBias", s.normalBias}, {"pcf", s.pcf},
            {"gi", s.gi}, {"probeSpacing", s.probeSpacing}, {"probeDensity", s.probeDensity},
            {"updateBudget", s.updateBudget}, {"temporal", s.temporal},
            {"indirectIntensity", s.indirectIntensity}, {"probeMemoryMB", s.probeMemoryMB},
            {"skyIntensity", s.skyIntensity}, {"skyColor", s.skyColor}, {"exposure", s.exposure},
            {"toneMap", s.toneMap}, {"view", s.view}
        };
    }

    // Use defaults for legacy scenes and the last valid value for partial
    // automation commands. Bound resource requests before integer conversion.
    inline LightingSettings readLighting(const nlohmann::json& j, LightingSettings s = {}) {
        if (!j.is_object()) return s;
        const auto scalar = [&](const char* key, auto& value, double lo, double hi) {
            using T = std::decay_t<decltype(value)>;
            auto it = j.find(key);
            if (it == j.end() || !it->is_number()) return;
            const double n = it->get<double>();
            if (std::isfinite(n)) value = static_cast<T>(std::clamp(n, lo, hi));
        };
        const auto flag = [&](const char* key, bool& value) {
            auto it = j.find(key);
            if (it != j.end() && it->is_boolean()) value = it->get<bool>();
        };
        const auto vector = [&](const char* key, auto& values, float lo, float hi) {
            auto it = j.find(key);
            if (it == j.end() || !it->is_array() || it->size() != values.size()) return;
            auto next = values;
            for (size_t i = 0; i < next.size(); ++i) {
                if (!(*it)[i].is_number()) return;
                const auto n = (*it)[i].get<float>();
                if (!std::isfinite(n)) return;
                next[i] = std::clamp(n, lo, hi);
            }
            values = next;
        };
        if (auto it=j.find("environment"); it!=j.end() && it->is_object()) {
            // A preset is a one-time edit. Persist the resulting parameters.
            if (auto id=it->find("preset"); id!=it->end() && id->is_number_integer() && *id>=1 && *id<=5)
                s.applyEnvironment(id->get<int>());
            readLightingFields(*it,[&](auto visit){ environmentFields(s.environment,visit); });
        }
        scalar("azimuth", s.azimuth, 0, 360);
        scalar("elevation", s.elevation, -12, 90);
        if (auto cine = j.find("cine"); cine != j.end()) readCinematic(*cine, s.cine);
        flag("enabled", s.enabled);
        scalar("sunIntensity", s.sunIntensity, 0, 30);
        scalar("temperature", s.temperature, 1500, 12000);
        flag("colorOverride", s.colorOverride);
        vector("sunColor", s.sunColor, 0, 1);

        flag("shadows", s.shadows);
        int pixels = s.resolution;
        scalar("resolution", pixels, 512, 4096);
        if ((pixels & (pixels - 1)) == 0) s.resolution = pixels;
        scalar("cascades", s.cascades, 1, 4);
        scalar("shadowDistance", s.shadowDistance, 10, 10000);
        auto ends = s.splits;
        vector("splits", ends, 1, 10000);
        if (ends[0] + 1 <= ends[1] && ends[1] + 1 <= ends[2] && ends[2] + 1 <= ends[3])
            s.splits = ends;
        scalar("depthBias", s.depthBias, 0, 8);
        scalar("normalBias", s.normalBias, 0, 8);
        scalar("pcf", s.pcf, 0, 2);

        flag("gi", s.gi);
        scalar("probeSpacing", s.probeSpacing, .5, 32);
        scalar("probeDensity", s.probeDensity, .25, 4);
        scalar("updateBudget", s.updateBudget, 1, 2048);
        scalar("temporal", s.temporal, 0, .99);
        scalar("indirectIntensity", s.indirectIntensity, 0, 8);
        scalar("probeMemoryMB", s.probeMemoryMB, 1, 32);

        scalar("skyIntensity", s.skyIntensity, 0, 8);
        vector("skyColor", s.skyColor, 0, 1);
        scalar("exposure", s.exposure, -8, 8);
        scalar("toneMap", s.toneMap, 0, 2);
        scalar("view", s.view, 0, 12);
        return s;
    }
}
