#pragma once
#include "core/lightingSettings.h"
#include "editor/editorScene.h"
#include "editor/input/cameraPreference.h"
#include "editor/input/graphicsPreference.h"
#include "core/logger.h"
#include "editor/input/cinematicPresets.h"
#include "material/contract.h"

#include <imgui.h>
#include <initializer_list>

namespace editor::lighting {
    // Map the upper hemisphere and twilight band to a rectangular pad. At the zenith the
    // retained azimuth determines which way the sun moves back down.
    inline bool drawSunPad(LightingSettings& s) {
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImVec2 size{(std::max)(100.f, ImGui::GetContentRegionAvail().x), 108};
        ImGui::InvisibleButton("Sun path", size);
        const bool active = ImGui::IsItemActive();
        if (active) {
            const auto mouse = ImGui::GetMousePos();
            s.azimuth = 360 * std::clamp((mouse.x - origin.x) / size.x, 0.f, 1.f);
            s.elevation = -12 + 102 * std::clamp(1 - (mouse.y - origin.y) / size.y, 0.f, 1.f);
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
        draw->AddLine(point(0,90.f/102), point(1,90.f/102), IM_COL32(255,195,120,165));
        draw->AddLine(point(0,.5f), point(1,.5f), grid);
        const char* labels[] = {"+X", "+Z", "-X", "-Z"};
        for (int i = 0; i < 4; ++i) {
            const float x = i * .25f;
            draw->AddLine(point(x,0), point(x,1), grid);
            draw->AddText(point(x+.015f,.8f), IM_COL32(229, 237, 247, 215), labels[i]);
        }
        const auto center = point(s.azimuth / 360, 1 - (s.elevation + 12) / 102);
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

    inline LightingPreference modePreference;

    // This control belongs to the editor. Do not mark the scene dirty or
    // invalidate material pages when switching between the two light paths.
    inline void drawMode(bool menu = false) {
        auto& m = wave6::settings;
        ImGui::PushID("Viewport lighting");
        auto option = [&](const char* label, bool simplified, const char* hint) {
            const bool selected = m.simplifiedLighting() == simplified;
            const bool pressed = menu ? ImGui::MenuItem(label, nullptr, selected)
                                      : ImGui::RadioButton(label, selected);
            ImGui::SetItemTooltip("%s", hint);
            if (!pressed) return;
            modePreference.select(m, simplified);
            LOG_INFO("[Lighting] requested={} materialView={} isolated={}", label, m.view, m.isolated());
            if (modePreference.saveFailed()) LOG_WARN("[Lighting] Cannot save graphics.json");
        };
        option("Simplified", true, "Preview geological materials with a single light, material normals and baked AO.");
        if (!menu) ImGui::SameLine();
        option("Full", false, "Use scene lighting, shadows and post-processing at the current preview quality.");
        if (m.enabled && m.view != 0) {
            ImGui::TextDisabled("Material diagnostic %d overrides lighting.", m.view);
            ImGui::TextDisabled("Choose Shaded in Virtual Materials.");
        } else if (m.simplifiedLighting() && (!m.enabled || !m.geology)) {
            ImGui::TextDisabled("Full is active for this scene.");
            ImGui::TextDisabled("Simplified requires procedural geology.");
        }
        if (modePreference.fromEnvironment() && m.editorEvaluation.has_value())
            ImGui::TextDisabled("Startup override from ISOLITH_GEO_EVAL");
        if (modePreference.saveFailed())
            ImGui::TextColored(ImVec4(1,.65f,.32f,1), "Session only. Cannot save graphics.json.");
        ImGui::PopID();
    }

    inline bool drawControls(LightingSettings& s) {
        constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
        constexpr auto logScale = ImGuiSliderFlags_Logarithmic | clamp;
        ImGui::SeparatorText("Viewport lighting");
        drawMode();
        ImGui::TextWrapped("A manual choice applies across scenes and is saved in your editor profile.");
        if (wave6::settings.isolated() && !wave6::settings.view)
            ImGui::TextWrapped("Adjust the preview light in Virtual Materials. Select Full to see scene lighting.");
        ImGui::SeparatorText("Scene lighting");
        ImGui::Checkbox("Limit preview for integrated GPUs", &preview.limited);
        if (preview.limited) {
            ImGui::TextWrapped("Low preview limits apply before rendering. Controls below edit the saved scene.");
        }
        bool changed = ImGui::Checkbox("Enable lighting", &s.enabled);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Disable to inspect unlit materials and skip shadows and GI.");
        ImGui::SameLine();
        if (ImGui::Button("Reset to Default")) {
            s = {};
            gCameraLight.mode = 0;
            changed = true;
        }
        ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * .56f);
        auto& c = s.cine;
        const int environmentPreset=selectPreset("Environment",{
            "Clear daylight","Warm sunset","Twilight","Moonlit night","Cave interior"});
        if (environmentPreset>=0) {
            s.applyEnvironment(environmentPreset+1);
            changed=true;
        }
        auto& e=s.environment;
        changed |= ImGui::Checkbox("Day / night environment", &e.enabled);
        ImGui::SetItemTooltip("Off restores the previous Full lighting model with current scene values.");
        if (ImGui::BeginCombo("Artistic look", "Apply preset...")) {
            for (int i = 0; i < 9; ++i) {
                if (ImGui::Selectable(looks[i])) {
                    applyLook(s, gCameraLight, i + 1);
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }
        if (s.view || c.diagnostic)
            ImGui::TextWrapped("A diagnostic is active. Select Final in Diagnostics for the composite.");
        if (ImGui::CollapsingHeader("Sun", ImGuiTreeNodeFlags_DefaultOpen)) {
            changed |= drawSunPad(s);
            changed |= ImGui::SliderFloat("Azimuth", &s.azimuth, 0, 360, "%.1f deg", clamp);
            changed |= ImGui::SliderFloat("Elevation", &s.elevation, -12, 90, "%.1f deg", clamp);
            changed |= ImGui::SliderFloat("Intensity", &s.sunIntensity, 0, 30, "%.2f", clamp);
            ImGui::BeginDisabled(s.colorOverride);
            changed |= ImGui::SliderFloat("Temperature", &s.temperature, 1500, 12000, "%.0f K", clamp);
            ImGui::EndDisabled();
            changed |= ImGui::Checkbox("Color override", &s.colorOverride);
            if (s.colorOverride)
                changed |= ImGui::ColorEdit3("Sun RGB", s.sunColor.data(), ImGuiColorEditFlags_Float);
            const auto sun=s.sunDirection();
            ImGui::TextDisabled("Direction  %.3f  %.3f  %.3f",sun[0],sun[1],sun[2]);
            float diameter=c.sunRadius*2;
            if (ImGui::SliderFloat("Sun diameter",&diameter,.1f,6,"%.2f deg",clamp)) {
                c.sunRadius=.5f*diameter;
                changed=true;
            }
            changed |= ImGui::SliderFloat("Sun halo",&c.halo,0,5,"%.2f x",clamp);
            ImGui::BeginDisabled(!e.enabled);
            changed |= ImGui::SliderFloat("Halo radius",&e.sunHaloRadius,.1f,90,"%.2f deg",logScale);
            changed |= ImGui::SliderFloat("Halo falloff",&e.sunHaloFalloff,.1f,12,"%.2f",clamp);
            changed |= ImGui::SliderFloat("Attenuation",&e.attenuation,0,4,"%.2f x",clamp);
            ImGui::SetItemTooltip("Optical depth along the sunlight path when physical sky is enabled.");
            ImGui::EndDisabled();
        }
        if (ImGui::CollapsingHeader("Moon")) {
            if (!e.enabled) ImGui::TextWrapped("Enable Day / night environment to see the moon.");
            ImGui::PushID("Moon");
            changed |= ImGui::Checkbox("Show moon",&e.moonVisible);
            changed |= ImGui::Checkbox("Illuminate surfaces",&e.moonLighting);
            changed |= ImGui::SliderFloat("Azimuth",&e.moonAzimuth,0,360,"%.1f deg",clamp);
            changed |= ImGui::SliderFloat("Elevation",&e.moonElevation,-90,90,"%.1f deg",clamp);
            const auto moon=e.moonDirection();
            ImGui::TextDisabled("Direction  %.3f  %.3f  %.3f",moon[0],moon[1],moon[2]);
            changed |= ImGui::SliderFloat("Diameter",&e.moonDiameter,.1f,15,"%.2f deg",logScale);
            changed |= ImGui::ColorEdit3("Moon RGB",e.moonColor.data(),ImGuiColorEditFlags_Float);
            changed |= ImGui::SliderFloat("Intensity",&e.moonIntensity,0,8,"%.3f",logScale);
            changed |= ImGui::SliderFloat("Lit fraction",&e.phase,0,1,"%.2f",clamp);
            changed |= ImGui::SliderFloat("Halo",&e.moonHalo,0,5,"%.2f x",clamp);
            changed |= ImGui::SliderFloat("Halo radius",&e.moonHaloRadius,.1f,90,"%.2f deg",logScale);
            changed |= ImGui::SliderFloat("Halo falloff",&e.moonHaloFalloff,.1f,12,"%.2f",clamp);
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Night sky")) {
            if (!e.enabled) ImGui::TextWrapped("Enable Day / night environment to see the night sky.");
            ImGui::TextWrapped("Lower the sun from +2 to -8 degrees to transition into night.");
            changed |= ImGui::ColorEdit3("Zenith",e.zenith.data(),ImGuiColorEditFlags_Float);
            changed |= ImGui::ColorEdit3("Horizon",e.horizon.data(),ImGuiColorEditFlags_Float);
            changed |= ImGui::SliderFloat("Brightness",&e.nightBrightness,0,4,"%.3f",logScale);
            changed |= ImGui::SliderFloat("Stars",&e.stars,0,8,"%.2f x",clamp);
            if(ImGui::TreeNode("Astronomical sky")) {
                changed |= ImGui::SliderFloat("Celestial rotation",&e.skyRotation,0.0f,360.0f,"%.2f deg",clamp);
                changed |= ImGui::SliderFloat("Polar tilt",&e.skyTilt,-90.0f,90.0f,"%.2f deg",clamp);
                changed |= ImGui::SliderFloat("Sidereal time",&e.siderealTime,0.0f,24.0f,"%.3f h",clamp);
                changed |= ImGui::SliderFloat("Horizon extinction",&e.skyExtinction,0.0f,4.0f,"%.2f x",clamp);
                changed |= ImGui::SliderFloat("Stellar halo",&e.starHalo,0.0f,0.6f,"%.2f",clamp);
                changed |= ImGui::SliderFloat("Diffraction spikes",&e.starSpikes,0.0f,0.3f,"%.2f",clamp);
                changed |= ImGui::SliderFloat("Scintillation",&e.scintillation,0.0f,1.0f,"%.2f",clamp);
                changed |= ImGui::SliderFloat("Star saturation",&e.stellarSaturation,0.0f,2.0f,"%.2f",clamp);
                changed |= ImGui::SliderFloat("Star exposure",&e.stellarExposure,-6.0f,6.0f,"%.2f EV",clamp);
                changed |= ImGui::SliderFloat("Milky Way",&e.milkyWay,0.0f,8.0f,"%.2f x",clamp);
                changed |= ImGui::SliderFloat("Galaxy saturation",&e.galaxySaturation,0.0f,2.0f,"%.2f",clamp);
                changed |= ImGui::SliderFloat("Galaxy exposure",&e.galaxyExposure,-6.0f,6.0f,"%.2f EV",clamp);
                ImGui::TextWrapped("Both layers rotate together. The reference meridian advances by 15 degrees per sidereal hour.");
                ImGui::TreePop();
            }
        }
        if (ImGui::CollapsingHeader("Sky bounce")) {
            if (!e.enabled || !s.gi)
                ImGui::TextWrapped("Enable Day / night environment and Global illumination to use sky bounce.");
            changed |= ImGui::Combo("Sky transport",&e.bounce,"Off\0One column\0Filtered columns\0");
            changed |= ImGui::SliderFloat("Ground hemisphere",&e.groundBounce,0,1,"%.2f",clamp);
            ImGui::SetItemTooltip("Diffuse lower hemisphere in exterior light. Zero retains the original sky response.");
            changed |= ImGui::SliderFloat("Sky bounce gain",&e.bounceStrength,0,4,"%.2f x",clamp);
            ImGui::TextWrapped("Adds one diffuse reflection to probe hits exposed to the sky. Global illumination controls the update budget and probe spacing.");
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
        if (ImGui::CollapsingHeader("Atmosphere")) {
            changed |= ImGui::Checkbox("Physical sky and aerial perspective", &c.atmosphere);
            changed |= ImGui::SliderFloat("Sky intensity", &s.skyIntensity, 0, 8, "%.2f", clamp);
            changed |= ImGui::ColorEdit3("Sky RGB", s.skyColor.data(), ImGuiColorEditFlags_Float);
            ImGui::BeginDisabled(!c.atmosphere);
            changed |= ImGui::SliderFloat("Rayleigh", &c.rayleigh, 0, 5, "%.2f x", clamp);
            changed |= ImGui::SliderFloat("Mie", &c.mie, 0, 8, "%.2f x", clamp);
            changed |= ImGui::SliderFloat("Absorption", &c.absorption, 0, 5, "%.2f x", clamp);
            changed |= ImGui::SliderFloat("Haze", &c.haze, 0, 8, "%.2f x", clamp);
            ImGui::EndDisabled();
        }
        if (ImGui::CollapsingHeader("Height Fog")) {
            const auto layer = [&](const char* title, bool& on, float& base, float& density, float& falloff) {
                ImGui::PushID(title);
                changed |= ImGui::Checkbox(title, &on);
                if (on) {
                    changed |= ImGui::DragFloat("Base altitude", &base, .5f, -100000, 100000, "%.1f m", clamp);
                    changed |= ImGui::SliderFloat("Density", &density, 0, 1, "%.5f / m", logScale);
                    changed |= ImGui::SliderFloat("Falloff", &falloff, .00001f, 1, "%.5f / m", logScale);
                }
                ImGui::PopID();
            };
            layer("Exponential height fog", c.heightFog, c.fogBase, c.fogDensity, c.fogFalloff);
            layer("Valley mist", c.mist, c.mistBase, c.mistDensity, c.mistFalloff);
            changed |= ImGui::Checkbox("Local fog sphere", &c.localFog);
            if (c.localFog) {
                changed |= ImGui::DragFloat3("Center (m)", c.localCenter.data(), .25f, -100000, 100000, "%.1f", clamp);
                changed |= ImGui::SliderFloat("Fog radius", &c.localRadius, .1f, 10000, "%.2f m", logScale);
                changed |= ImGui::SliderFloat("Local density", &c.localDensity, 0, 1, "%.5f / m", logScale);
            }
            ImGui::SeparatorText("Layer controls");
            changed |= ImGui::ColorEdit3("Scattering", c.fogColor.data(), ImGuiColorEditFlags_Float);
            changed |= ImGui::SliderFloat("Extinction", &c.extinction, 0, 8, "%.2f x", clamp);
            changed |= ImGui::SliderFloat("Start", &c.fogNear, 0, c.fogDistance - 1, "%.2f m", logScale);
            changed |= ImGui::SliderFloat("End", &c.fogDistance, c.fogNear + 1, 50000, "%.1f m", logScale);
            changed |= ImGui::SliderFloat("Noise strength", &c.noiseStrength, 0, 1, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Noise scale", &c.noiseScale, .1f, 10000, "%.2f m", logScale);
            changed |= ImGui::SliderFloat("Wind direction", &c.windDirection, 0, 360, "%.1f deg", clamp);
            changed |= ImGui::SliderFloat("Wind speed", &c.windSpeed, 0, 100, "%.2f m/s", logScale);
        }
        if (ImGui::CollapsingHeader("Volumetric Lighting")) {
            changed |= ImGui::Checkbox("Shadowed sunlight", &c.volumetric);
            changed |= ImGui::SliderFloat("Anisotropy", &c.anisotropy, -.9f, .93f, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Shaft strength", &c.volumeStrength, 0, 5, "%.2f x", clamp);
            if (c.volumetric && !s.shadows) ImGui::TextWrapped("Enable shadows for light shafts.");
        }
        if (ImGui::CollapsingHeader("Ambient Occlusion")) {
            changed |= ImGui::Checkbox("Horizon AO", &c.ao);
            changed |= ImGui::SliderFloat("AO radius", &c.aoRadius, .01f, 100, "%.2f m", logScale);
            changed |= ImGui::SliderFloat("AO strength", &c.aoStrength, 0, 3, "%.2f", clamp);
            changed |= ImGui::SliderFloat("AO falloff", &c.aoFalloff, 0, 1, "%.2f", clamp);
        }
        if (ImGui::CollapsingHeader("Solar lens flare")) {
            changed |= ImGui::Checkbox("Lens flare", &c.flare);
            ImGui::SetItemTooltip("Requires a visible solar disk and Full lighting. Depth and cutout foliage gate the HDR source.");
            ImGui::BeginDisabled(!c.flare);
            changed |= ImGui::SliderFloat("Flare energy", &c.flareIntensity, 0, 2, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Glare falloff", &c.flareFalloff, .25f, 4, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Lens ghosts", &c.flareGhosts, 0, 2, "%.2f", clamp);
            changed |= ImGui::SliderInt("Aperture blades", &c.flareAperture, 3, 12, "%d", clamp);
            changed |= ImGui::SliderFloat("Chromatic dispersion", &c.flareDispersion, 0, 1, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Anamorphic streak", &c.flareStreak, 0, 2, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Streak length", &c.flareLength, .1f, 4, "%.2f", clamp);
            ImGui::EndDisabled();
        }
        if (ImGui::CollapsingHeader("Bloom")) {
            changed |= ImGui::Checkbox("HDR bloom", &c.bloom);
            changed |= ImGui::SliderFloat("Bloom energy", &c.bloomStrength, 0, 1, "%.3f", clamp);
            changed |= ImGui::SliderFloat("Spread", &c.bloomRadius, 0, 1, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Anamorphic", &c.anamorphic, .25f, 4, "%.2f x", logScale);
            changed |= ImGui::Checkbox("Threshold-free", &c.thresholdFree);
            if (!c.thresholdFree) {
                changed |= ImGui::SliderFloat("Threshold", &c.bloomThreshold, 0, 32, "%.2f", logScale);
                changed |= ImGui::SliderFloat("Soft knee", &c.bloomKnee, 0, 1, "%.2f", clamp);
            }
        }
        if (ImGui::CollapsingHeader("Night color grading")) {
            changed |= ImGui::Checkbox("Night grade", &c.nightGrade);
            ImGui::SetItemTooltip("Fades in as the sun descends from +2 to -8 degrees. Applied after metering.");
            ImGui::BeginDisabled(!c.nightGrade);
            changed |= ImGui::SliderFloat("Grade mix", &c.nightMix, 0, 1, "%.2f", clamp);
            changed |= ImGui::ColorEdit3("Shadow tint", c.nightShadows.data(), ImGuiColorEditFlags_Float);
            changed |= ImGui::ColorEdit3("Midtone tint", c.nightMidtones.data(), ImGuiColorEditFlags_Float);
            changed |= ImGui::SliderFloat("Night saturation", &c.nightSaturation, 0, 1.5f, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Night contrast", &c.nightContrast, .65f, 1.4f, "%.2f", clamp);
            changed |= ImGui::SliderFloat("Night exposure", &c.nightEV, -3, 3, "%+.2f EV", clamp);
            ImGui::EndDisabled();
        }
        if (ImGui::CollapsingHeader("Exposure")) {
            changed |= ImGui::Checkbox("Automatic exposure", &c.autoExposure);
            if (c.autoExposure) {
                changed |= ImGui::SliderFloat("Compensation", &c.compensation, -8, 8, "%+.2f EV", clamp);
                changed |= ImGui::SliderFloat("Minimum", &c.minEV, -8, c.maxEV, "%+.2f EV", clamp);
                changed |= ImGui::SliderFloat("Maximum", &c.maxEV, c.minEV, 8, "%+.2f EV", clamp);
                changed |= ImGui::SliderFloat("Low quantile", &c.lowPercentile, 0, c.highPercentile-.01f, "%.2f", clamp);
                changed |= ImGui::SliderFloat("High quantile", &c.highPercentile, c.lowPercentile+.01f, 1, "%.2f", clamp);
                changed |= ImGui::SliderFloat("Bright to dark", &c.brightenSpeed, .05f, 12, "%.2f / s", logScale);
                changed |= ImGui::SliderFloat("Dark to bright", &c.darkenSpeed, .05f, 12, "%.2f / s", logScale);
            } else changed |= ImGui::SliderFloat("Manual EV", &s.exposure, -8, 8, "%+.2f EV", clamp);
            changed |= ImGui::Combo("Tone mapping", &s.toneMap, "ACES\0Reinhard\0Linear clamp\0");
        }
        if (ImGui::CollapsingHeader("Camera Light")) {
            auto& light = gCameraLight;
            ImGui::TextWrapped("Editor preference. Choose Off for clean reference captures.");
            bool save = ImGui::Combo("Mode", &light.mode,
                "Off\0Camera Fill Light\0Directional Flashlight\0Automatic Cave Light\0");
            const auto slider = [&](const char* name, float& v, float lo, float hi, const char* fmt) {
                ImGui::SliderFloat(name, &v, lo, hi, fmt, clamp);
                save |= ImGui::IsItemDeactivatedAfterEdit();
            };
            slider("Light strength", light.intensity, 0, 10, "%.2f");
            slider("Light color", light.temperature, 1500, 12000, "%.0f K");
            slider("Light radius", light.radius, .5f, 200, "%.1f m");
            slider("Attenuation", light.attenuation, .1f, 8, "%.2f");
            slider("Inner cone", light.innerAngle, 1, light.outerAngle - 1, "%.1f deg");
            slider("Outer cone", light.outerAngle, light.innerAngle + 1, 89, "%.1f deg");
            if (ImGui::Button("Reset camera light")) {
                light = {};
                save = true;
            }
            if (save) persistCameraLight();
            if (cameraLightSaveFailed) ImGui::TextWrapped("Camera light preference could not be saved.");
        }
        if (ImGui::CollapsingHeader("Rendering Quality")) {
            constexpr const char* names[] = {"Low", "Medium", "High", "Ultra"};
            if (ImGui::BeginCombo("Base quality", names[c.quality])) {
                for (int q = 0; q <= 3; ++q) {
                    if (ImGui::Selectable(names[q], q == c.quality)) {
                        preview.limited = false;
                        applyQuality(s, q);
                        changed = true;
                    }
                }
                ImGui::EndCombo();
            }
            changed |= ImGui::SliderInt("Volume steps", &c.volumeSteps, 4, 48, "%d", clamp);
            changed |= ImGui::Checkbox("Half-resolution AO", &c.aoHalf);
            changed |= ImGui::SliderInt("AO slices", &c.aoSlices, 1, 6, "%d", clamp);
            changed |= ImGui::SliderInt("AO steps", &c.aoSteps, 2, 8, "%d", clamp);
            changed |= ImGui::SliderInt("Bloom levels", &c.bloomLevels, 3, 7, "%d", clamp);
        }
        if (ImGui::CollapsingHeader("Diagnostics")) {
            if (ImGui::Combo("Cinematic", &c.diagnostic, "Final\0Raw scene color\0Depth\0Geometric normals\0"
                             "Ambient occlusion\0Fog transmittance\0Volumetric scattering\0Bloom\0Exposure histogram\0")) {
                changed |= s.view != 0;
                s.view = 0;
            }
            if (ImGui::Combo("Lighting", &s.view, "Combined\0Unlit material\0Material normals\0Direct only\0"
                             "Shadow factor\0Shadow cascades\0Indirect only\0Probe positions\0Probe LOD\0Probe validity\0"
                             "Probe irradiance\0Probe visibility\0Lighting update age\0")) {
                c.diagnostic = 0;
                changed = true;
            }
            if (ImGui::Button("Final")) {
                changed |= s.view != 0;
                c.diagnostic = s.view = 0;
            }
            drawTelemetry(gLightingStats);
        }
        ImGui::PopItemWidth();
        return changed;
    }

    inline void drawPanel(EditorScene& scene, bool& open) {
        ImGui::SetNextWindowSize(ImVec2(370, 580), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Lighting", &open)) {
            auto& ctx = scene.registry().ctx();
            auto* stored = ctx.find<LightingSettings>();
            LightingSettings draft = stored ? *stored : LightingSettings{};
            const auto previousView = draft.cine.diagnostic;
            const bool authored = drawControls(draft);
            if (authored || draft.cine.diagnostic != previousView) {
                ctx.insert_or_assign(draft);
                if (authored) scene.markDirty();
            }
        }
        ImGui::End();
    }
}
