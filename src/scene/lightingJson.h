#pragma once
#include "core/lightingSettings.h"

#include <nlohmann/json.hpp>

namespace core {
    inline nlohmann::json writeLighting(const LightingSettings& s) {
        return {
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
        scalar("azimuth", s.azimuth, 0, 360);
        scalar("elevation", s.elevation, 0, 90);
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
