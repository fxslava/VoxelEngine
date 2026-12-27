#pragma once
#include "core/lightingSettings.h"
#include "editor/editorScene.h"
#include "material/contract.h"

#include <imgui.h>
#include <initializer_list>

namespace editor::lighting {
    // Map the upper hemisphere to a rectangular pad. At the zenith the
    // retained azimuth determines which way the sun moves back down.
    inline bool drawSunPad(LightingSettings& s) {
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImVec2 size{(std::max)(100.f, ImGui::GetContentRegionAvail().x), 108};
        ImGui::InvisibleButton("Sun path", size);
        const bool active = ImGui::IsItemActive();
        if (active) {
            const auto mouse = ImGui::GetMousePos();
            s.azimuth = 360 * std::clamp((mouse.x - origin.x) / size.x, 0.f, 1.f);
            s.elevation = 90 * std::clamp(1 - (mouse.y - origin.y) / size.y, 0.f, 1.f);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Drag horizontally to rotate and vertically to raise the sun.");
        const auto point = [=](float x, float y) {
            return ImVec2(origin.x + x * size.x, origin.y + y * size.y);
        };
        auto* draw = ImGui::GetWindowDrawList();
        constexpr auto sky = IM_COL32(23, 45, 70, 255), haze = IM_COL32(97, 105, 117, 255);
        draw->AddRectFilledMultiColor(origin, point(1,1), sky, sky, haze, haze);
        constexpr auto grid = IM_COL32(220, 232, 255, 54);
        draw->AddLine(point(0,.5f), point(1,.5f), grid);
        const char* labels[] = {"+X", "+Z", "-X", "-Z"};
        for (int i = 0; i < 4; ++i) {
            const float x = i * .25f;
            draw->AddLine(point(x,0), point(x,1), grid);
            draw->AddText(point(x+.015f,.8f), IM_COL32(229, 237, 247, 215), labels[i]);
        }
        const auto center = point(s.azimuth / 360, 1 - s.elevation / 90);
        const auto rgb = s.sunRGB();
        const auto tint = ImGui::ColorConvertFloat4ToU32({rgb[0], rgb[1], rgb[2], 1});
        draw->PushClipRect(origin, point(1,1), true);
        draw->AddCircleFilled(center, 13, IM_COL32(247, 215, 164, 60));
        draw->AddCircleFilled(center, 7, tint);
        draw->AddCircle(center, 8, IM_COL32_WHITE);
        draw->PopClipRect();
        return active;
    }

    inline void drawTelemetry(const LightingStats& s) {
        ImGui::Text("%u pages    %u updates/frame", s.residentPages, s.updates);
        ImGui::Text("%u active    %u invalid probes", s.classifiedActive, s.classifiedInvalid);
        ImGui::Text("%u initialized    %u pending", s.activeProbes, s.invalidProbes);
        ImGui::Text("Atlas %.2f MiB    Shadows %.2f MiB",
                    s.atlasBytes / 1048576., s.shadowBytes / 1048576.);
        const auto time = [](const char* label, float ms) {
            if (ms < 0) ImGui::TextDisabled("%s   --", label);
            else ImGui::Text("%s   %.3f ms", label, ms);
        };
        time("Shadows", s.shadowMs);
        time("GI update", s.giMs);
        time("Composition", s.compositionMs);
        time("Convergence", s.convergenceMs);
    }

    inline int selectPreset(const char* label, std::initializer_list<const char*> names) {
        int selected = -1;
        if (ImGui::BeginCombo(label, "Apply preset...")) {
            int index = 0;
            for (auto name : names) {
                if (ImGui::Selectable(name)) selected = index;
                ++index;
            }
            ImGui::EndCombo();
        }
        return selected;
    }

    inline bool drawControls(LightingSettings& s) {
        constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
        constexpr auto logScale = ImGuiSliderFlags_Logarithmic | clamp;
        bool changed = ImGui::Checkbox("Enable lighting", &s.enabled);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Disable to inspect unlit materials and skip shadows and GI.");
        ImGui::PushItemWidth(-112);
        const int preset = selectPreset("Light", {"Daylight", "Sunset", "Cave inspection"});
        if (preset >= 0) {
            // Preserve residency budgets, filters and split locations.
            const LightingSettings defaults;
            s.azimuth = preset == 1 ? 210.f : defaults.azimuth;
            s.elevation = preset == 1 ? 8.f : preset == 2 ? 80.f : defaults.elevation;
            s.sunIntensity = preset == 1 ? 2.5f : defaults.sunIntensity;
            s.temperature = preset == 1 ? 2650.f : defaults.temperature;
            s.colorOverride = false;
            s.skyColor = defaults.skyColor;
            s.skyIntensity = preset == 1 ? .17f : defaults.skyIntensity;
            s.exposure = preset == 2 ? 2.5f : defaults.exposure;
            s.toneMap = defaults.toneMap;
            s.indirectIntensity = defaults.indirectIntensity;
            s.enabled = s.shadows = s.gi = true;
            s.view = 0;
            changed = true;
        }
        changed |= ImGui::Combo("View", &s.view,
            "Combined\0Unlit material\0Surface normals\0Direct only\0Shadow factor\0Shadow cascades\0"
            "Indirect only\0Probe positions\0Probe LOD\0Probe validity\0Probe irradiance\0"
            "Probe visibility\0Lighting update age\0");
        if (wave6::settings.enabled && wave6::settings.view != 0)
            ImGui::TextWrapped("Set Virtual Materials > View to Shaded to see lighting.");
        if (ImGui::CollapsingHeader("Sun", ImGuiTreeNodeFlags_DefaultOpen)) {
            changed |= drawSunPad(s);
            changed |= ImGui::SliderFloat("Azimuth", &s.azimuth, 0, 360, "%.1f deg", clamp);
            changed |= ImGui::SliderFloat("Elevation", &s.elevation, 0, 90, "%.1f deg", clamp);
            changed |= ImGui::SliderFloat("Intensity", &s.sunIntensity, 0, 30, "%.2f", clamp);
            ImGui::BeginDisabled(s.colorOverride);
            changed |= ImGui::SliderFloat("Temperature", &s.temperature, 1500, 12000, "%.0f K", clamp);
            ImGui::EndDisabled();
            changed |= ImGui::Checkbox("Color override", &s.colorOverride);
            if (s.colorOverride)
                changed |= ImGui::ColorEdit3("Sun RGB", s.sunColor.data(), ImGuiColorEditFlags_Float);
        }
        if (ImGui::CollapsingHeader("Shadows")) {
            changed |= ImGui::Checkbox("Enable shadows", &s.shadows);
            ImGui::BeginDisabled(!s.shadows);
            const int quality = selectPreset("Quality", {"Economy", "Balanced", "High", "Ultra"});
            if (quality >= 0) {
                s.resolution = 512 << quality;
                s.cascades = (std::min)(4, 2 + quality);
                s.pcf = quality == 0 ? 0 : quality == 3 ? 2 : 1;
                changed = true;
            }
            int pixels = s.resolution == 512 ? 0 : s.resolution == 1024 ? 1 : s.resolution == 2048 ? 2 : 3;
            if (ImGui::Combo("Resolution", &pixels, "512\0" "1024\0" "2048\0" "4096\0")) {
                s.resolution = 512 << pixels;
                changed = true;
            }
            changed |= ImGui::SliderInt("Cascades", &s.cascades, 1, 4, "%d", clamp);
            changed |= ImGui::SliderFloat("Distance", &s.shadowDistance, 10, 10000, "%.0f m", logScale);
            changed |= ImGui::SliderFloat("Depth bias", &s.depthBias, 0, 8, "%.2f tex", clamp);
            changed |= ImGui::SliderFloat("Normal bias", &s.normalBias, 0, 8, "%.2f tex", clamp);
            changed |= ImGui::Combo("Filter", &s.pcf, "Hard\0PCF 3 x 3\0PCF 5 x 5\0");
            if (s.cascades > 1 && ImGui::TreeNode("Split distances")) {
                ImGui::TextWrapped("Reference distances scale to the shadow distance.");
                const char* names[] = {"Split 1", "Split 2", "Split 3", "Split 4"};
                for (int i = 0; i < s.cascades; ++i) {
                    const float lo = i == 0 ? 1.f : s.splits[i - 1] + 1;
                    const float hi = i == 3 ? 10000.f : s.splits[i + 1] - 1;
                    changed |= ImGui::SliderFloat(names[i], &s.splits[i], lo, hi, "%.1f m", clamp);
                }
                ImGui::TextDisabled("Effective ends");
                for (int i = 0; i < s.cascades; ++i) {
                    if (i) ImGui::SameLine();
                    ImGui::Text("%.1f m", s.shadowDistance * s.splits[i] / s.splits[s.cascades - 1]);
                }
                ImGui::TreePop();
            }
            ImGui::EndDisabled();
        }
        if (ImGui::CollapsingHeader("Global illumination")) {
            changed |= ImGui::Checkbox("Enable GI", &s.gi);
            ImGui::BeginDisabled(!s.gi);
            changed |= ImGui::SliderFloat("Spacing", &s.probeSpacing, .5f, 32, "%.2f m", logScale);
            changed |= ImGui::SliderFloat("Density", &s.probeDensity, .25f, 4, "%.2f x", logScale);
            changed |= ImGui::SliderInt("Updates", &s.updateBudget, 1, 2048, "%d / frame", logScale);
            changed |= ImGui::SliderFloat("History", &s.temporal, 0, .99f, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Indirect", &s.indirectIntensity, 0, 8, "%.2f x", clamp);
            changed |= ImGui::SliderInt("Atlas budget", &s.probeMemoryMB, 1, 32, "%d MiB", clamp);
            ImGui::EndDisabled();
        }
        if (ImGui::CollapsingHeader("Environment")) {
            changed |= ImGui::SliderFloat("Sky intensity", &s.skyIntensity, 0, 8, "%.2f", clamp);
            changed |= ImGui::ColorEdit3("Sky RGB", s.skyColor.data(), ImGuiColorEditFlags_Float);
            changed |= ImGui::SliderFloat("Exposure", &s.exposure, -8, 8, "%+.2f EV", clamp);
            changed |= ImGui::Combo("Tone mapping", &s.toneMap, "ACES\0Reinhard\0Linear clamp\0");
        }
        if (ImGui::CollapsingHeader("Live counters")) drawTelemetry(gLightingStats);
        ImGui::PopItemWidth();
        return changed;
    }

    inline void drawPanel(EditorScene& scene, bool& open) {
        ImGui::SetNextWindowSize(ImVec2(370, 580), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Lighting", &open)) {
            auto& ctx = scene.registry().ctx();
            auto* stored = ctx.find<LightingSettings>();
            LightingSettings draft = stored ? *stored : LightingSettings{};
            if (drawControls(draft)) {
                ctx.insert_or_assign(draft);
                scene.markDirty();
            }
        }
        ImGui::End();
    }
}
