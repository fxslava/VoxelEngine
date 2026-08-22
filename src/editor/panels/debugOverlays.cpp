#include "editor/panels/debugOverlays.h"

#include "core/pageIdFeedback.h"

#include <algorithm>
#include <cstdio>

namespace editor::debug {

    namespace {

        ImU32 cascadeColour(uint32_t lod, uint32_t maxLod) {
            float rgb[3] = {};
            core::pageIdCascadeColour(lod, maxLod, rgb);
            return IM_COL32(static_cast<int>(rgb[0] * 255.0f),
                            static_cast<int>(rgb[1] * 255.0f),
                            static_cast<int>(rgb[2] * 255.0f), 255);
        }

    } // namespace

    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                           uint32_t maxLod, const char* caption) {
        const uint32_t cascades =
            std::clamp(maxLod, 2u, core::kPageIdPaletteCascades);

        ImDrawList* drawList = ImGui::GetWindowDrawList();

        const float textH  = ImGui::GetTextLineHeight();
        const float barH   = textH * 0.85f;
        const ImVec2 pad(10.0f, 8.0f);

        // Wide enough that consecutive ticks do not overprint each other. The
        // labels are the scale, so the bar is sized from them rather than the
        // other way round.
        const float tickW    = std::max(ImGui::CalcTextSize("10").x + 8.0f, 22.0f);
        const float barW     = tickW * static_cast<float>(cascades);
        const float capW     = caption ? ImGui::CalcTextSize(caption).x : 0.0f;
        const float boxW     = pad.x * 2.0f + std::max(barW, capW);
        const float boxH     = pad.y * 2.0f + barH + textH * 2.0f + 8.0f;

        const ImVec2 boxMin(imageTopLeft.x + 10.0f,
                            imageTopLeft.y + imageSize.y - boxH - 10.0f);
        const ImVec2 boxMax(boxMin.x + boxW, boxMin.y + boxH);

        drawList->AddRectFilled(boxMin, boxMax, IM_COL32(10, 11, 13, 205), 4.0f);
        drawList->AddRect(boxMin, boxMax, IM_COL32(60, 64, 70, 200), 4.0f);

        // --- The ramp ---------------------------------------------------------
        //
        // One quad per cascade rather than a smooth gradient: the encoding IS
        // discrete, and a continuous bar would invite reading a colour halfway
        // between two cascades as a cascade halfway between them.
        const float barY = boxMin.y + pad.y;
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            const float x0 = boxMin.x + pad.x + tickW * static_cast<float>(lod);
            drawList->AddRectFilled(ImVec2(x0, barY), ImVec2(x0 + tickW, barY + barH),
                                    cascadeColour(lod, cascades));
        }
        drawList->AddRect(ImVec2(boxMin.x + pad.x, barY),
                          ImVec2(boxMin.x + pad.x + barW, barY + barH),
                          IM_COL32(140, 146, 154, 190));

        // --- The ticks --------------------------------------------------------
        const float labelY = barY + barH + 2.0f;
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            char label[8] = {};
            std::snprintf(label, sizeof(label), "%u", lod);

            const float x0 = boxMin.x + pad.x + tickW * static_cast<float>(lod);
            const float w  = ImGui::CalcTextSize(label).x;
            drawList->AddText(ImVec2(x0 + (tickW - w) * 0.5f, labelY),
                              IM_COL32(210, 214, 220, 255), label);
        }

        // --- The caption ------------------------------------------------------
        if (caption) {
            drawList->AddText(ImVec2(boxMin.x + pad.x, labelY + textH + 2.0f),
                              IM_COL32(150, 156, 164, 255), caption);
        }
    }
}
