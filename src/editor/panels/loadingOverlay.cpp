#include "editor/panels/loadingOverlay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <imgui.h>

namespace editor {
    namespace {
        constexpr float kPanelWidth  = 460.0f;
        constexpr float kBarHeight   = 10.0f;
        constexpr float kSmoothing   = 8.0f;
        constexpr float kEdgeMargin  = 18.0f;

        ImU32 dimColour() { return IM_COL32(8, 10, 14, 216); }
    }

    float LoadingOverlay::smoothTowards(float target) {
        const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0f, 0.1f);

        phase += dt;

        const float clamped = std::clamp(target, 0.0f, 1.0f);
        if (clamped < shownFraction) {
            shownFraction = clamped;
        } else {
            shownFraction += (clamped - shownFraction) * std::min(1.0f, kSmoothing * dt);
        }
        return shownFraction;
    }

    void LoadingOverlay::draw(const LoadingOverlayState& state) {
        if (!state.visible) {
            shownFraction = state.fraction;
            return;
        }

        smoothTowards(state.fraction);

        const ImVec2 display = ImGui::GetIO().DisplaySize;

        if (state.dimBackground) {
            ImDrawList* background = ImGui::GetBackgroundDrawList();
            background->AddRectFilled(ImVec2(0.0f, 0.0f), display, dimColour());
        }

        if (state.anchor == LoadingOverlayAnchor::BottomRight) {
            ImGui::SetNextWindowPos(ImVec2(display.x - kEdgeMargin, display.y - kEdgeMargin),
                                   ImGuiCond_Always, ImVec2(1.0f, 1.0f));
            ImGui::SetNextWindowBgAlpha(0.92f);
        } else {
            ImGui::SetNextWindowPos(ImVec2(display.x * 0.5f, display.y * 0.5f), ImGuiCond_Always,
                                   ImVec2(0.5f, 0.5f));
        }
        ImGui::SetNextWindowSize(ImVec2(kPanelWidth, 0.0f), ImGuiCond_Always);

        constexpr ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar
                                         | ImGuiWindowFlags_NoResize
                                         | ImGuiWindowFlags_NoMove
                                         | ImGuiWindowFlags_NoScrollbar
                                         | ImGuiWindowFlags_NoSavedSettings
                                         | ImGuiWindowFlags_NoNav
                                         | ImGuiWindowFlags_NoDocking
                                         | ImGuiWindowFlags_AlwaysAutoResize;

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22.0f, 20.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f);

        if (ImGui::Begin(windowId, nullptr, flags)) {
            ImGui::TextUnformatted(state.title.c_str());

            ImGui::Spacing();

            if (state.indeterminate) {
                const float sweep = 0.5f + 0.5f * std::sin(phase * 2.6f);
                const float width = ImGui::GetContentRegionAvail().x;

                const ImVec2 origin = ImGui::GetCursorScreenPos();
                ImDrawList* draw = ImGui::GetWindowDrawList();

                draw->AddRectFilled(origin, ImVec2(origin.x + width, origin.y + kBarHeight),
                                    ImGui::GetColorU32(ImGuiCol_FrameBg), kBarHeight * 0.5f);

                const float chunk = width * 0.28f;
                const float left  = origin.x + (width - chunk) * sweep;
                draw->AddRectFilled(ImVec2(left, origin.y),
                                    ImVec2(left + chunk, origin.y + kBarHeight),
                                    ImGui::GetColorU32(ImGuiCol_PlotHistogram),
                                    kBarHeight * 0.5f);

                ImGui::Dummy(ImVec2(width, kBarHeight));
            } else {
                char overlay[16];
                std::snprintf(overlay, sizeof(overlay), "%.0f%%", shownFraction * 100.0f);
                ImGui::ProgressBar(shownFraction, ImVec2(-FLT_MIN, kBarHeight * 1.6f), overlay);
            }

            ImGui::Spacing();

            if (!state.status.empty()) {
                ImGui::TextWrapped("%s", state.status.c_str());
            }

            if (!state.detail.empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
                ImGui::TextWrapped("%s", state.detail.c_str());
                ImGui::PopStyleColor();
            }

            if (state.cancellable) {
                ImGui::Spacing();
                if (ImGui::Button("Cancel", ImVec2(96.0f, 0.0f))) cancelRequested = true;
            }
        }
        ImGui::End();

        ImGui::PopStyleVar(2);
    }
}
