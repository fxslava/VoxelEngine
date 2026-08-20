#include "editor/panels/debugOverlays.h"

#include "core/pageIdFeedback.h"

#include <cstdio>

namespace editor::debug {

    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize) {
        ImDrawList* drawList = ImGui::GetWindowDrawList();

        const float swatch  = ImGui::GetTextLineHeight();
        const float rowStep = swatch + 3.0f;
        const ImVec2 padding(8.0f, 6.0f);

        const float labelWidth = ImGui::CalcTextSize("LOD10").x;
        const float boxWidth   = padding.x * 2.0f + swatch + 6.0f + labelWidth;
        const float boxHeight  = padding.y * 2.0f + rowStep * (core::kPageIdPaletteCascades + 1);

        const ImVec2 boxMin(imageTopLeft.x + 10.0f,
                            imageTopLeft.y + imageSize.y - boxHeight - 10.0f);
        const ImVec2 boxMax(boxMin.x + boxWidth, boxMin.y + boxHeight);

        drawList->AddRectFilled(boxMin, boxMax, IM_COL32(10, 11, 13, 200), 3.0f);

        float y = boxMin.y + padding.y;
        for (uint32_t lod = 0; lod < core::kPageIdPaletteCascades; ++lod) {
            const float* rgb = core::kPageIdCascadeColour[lod];
            const ImU32 colour = IM_COL32(static_cast<int>(rgb[0] * 255.0f),
                                          static_cast<int>(rgb[1] * 255.0f),
                                          static_cast<int>(rgb[2] * 255.0f), 255);

            drawList->AddRectFilled(ImVec2(boxMin.x + padding.x, y),
                                    ImVec2(boxMin.x + padding.x + swatch, y + swatch), colour, 2.0f);

            char label[16] = {};
            std::snprintf(label, sizeof(label), "LOD%u", lod);
            drawList->AddText(ImVec2(boxMin.x + padding.x + swatch + 6.0f, y),
                              IM_COL32(210, 214, 220, 255), label);
            y += rowStep;
        }

        // Outlined rather than filled: black is the "no page" sentinel, and a
        // filled black swatch on a near-black panel would silently drop the most
        // important row.
        drawList->AddRect(ImVec2(boxMin.x + padding.x, y),
                          ImVec2(boxMin.x + padding.x + swatch, y + swatch),
                          IM_COL32(120, 126, 134, 255), 2.0f);
        drawList->AddText(ImVec2(boxMin.x + padding.x + swatch + 6.0f, y),
                          IM_COL32(210, 214, 220, 255), "none");
    }
}
