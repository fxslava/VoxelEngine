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

    }

    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                           uint32_t maxLod, const char* caption) {
        const uint32_t cascades =
            std::clamp(maxLod, 2u, core::kPageIdPaletteCascades);

        ImDrawList* drawList = ImGui::GetWindowDrawList();

        const float textH  = ImGui::GetTextLineHeight();
        const float barH   = textH * 0.85f;
        const ImVec2 pad(10.0f, 8.0f);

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

        const float barY = boxMin.y + pad.y;
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            const float x0 = boxMin.x + pad.x + tickW * static_cast<float>(lod);
            drawList->AddRectFilled(ImVec2(x0, barY), ImVec2(x0 + tickW, barY + barH),
                                    cascadeColour(lod, cascades));
        }
        drawList->AddRect(ImVec2(boxMin.x + pad.x, barY),
                          ImVec2(boxMin.x + pad.x + barW, barY + barH),
                          IM_COL32(140, 146, 154, 190));

        const float labelY = barY + barH + 2.0f;
        for (uint32_t lod = 0; lod < cascades; ++lod) {
            char label[8] = {};
            std::snprintf(label, sizeof(label), "%u", lod);

            const float x0 = boxMin.x + pad.x + tickW * static_cast<float>(lod);
            const float w  = ImGui::CalcTextSize(label).x;
            drawList->AddText(ImVec2(x0 + (tickW - w) * 0.5f, labelY),
                              IM_COL32(210, 214, 220, 255), label);
        }

        if (caption) {
            drawList->AddText(ImVec2(boxMin.x + pad.x, labelY + textH + 2.0f),
                              IM_COL32(150, 156, 164, 255), caption);
        }
    }
}

namespace editor::debug {
    namespace {
        // Everything in front of this plane in clip space is drawable; a vertex behind it
        // has a negative w and its perspective divide flips the point through the origin.
        constexpr float kMinW = 1e-3f;

        bool projectToScreen(const DirectX::XMVECTOR& clip, const ImVec2& topLeft,
                             const ImVec2& size, ImVec2& out) {
            const float w = DirectX::XMVectorGetW(clip);
            if (w < kMinW) return false;

            const float ndcX = DirectX::XMVectorGetX(clip) / w;
            const float ndcY = DirectX::XMVectorGetY(clip) / w;

            out = ImVec2(topLeft.x + (ndcX * 0.5f + 0.5f) * size.x,
                         topLeft.y + (0.5f - ndcY * 0.5f) * size.y);
            return true;
        }

        // Clip a segment against w >= kMinW. Both the transform and w are linear along a
        // segment in homogeneous space, so the crossing is an exact lerp rather than a
        // search.
        bool clipToNear(DirectX::XMVECTOR& a, DirectX::XMVECTOR& b) {
            const float wa = DirectX::XMVectorGetW(a);
            const float wb = DirectX::XMVectorGetW(b);

            if (wa < kMinW && wb < kMinW) return false;
            if (wa >= kMinW && wb >= kMinW) return true;

            if (wa < kMinW) {
                const float t = (kMinW - wa) / (wb - wa);
                a = DirectX::XMVectorLerp(a, b, t);
            } else {
                const float t = (kMinW - wb) / (wa - wb);
                b = DirectX::XMVectorLerp(b, a, t);
            }
            return true;
        }
    }

    void drawBoxLabel(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                      const DirectX::XMMATRIX& viewProjection,
                      const DirectX::XMFLOAT3& boxMin, const DirectX::XMFLOAT3& boxMax,
                      ImU32 colour, const char* label) {
        if (imageSize.x <= 0.0f || imageSize.y <= 0.0f) return;
        if (!label || *label == 0) return;

        DirectX::XMVECTOR corners[8];
        for (int i = 0; i < 8; ++i) {
            const float x = (i & 1) ? boxMax.x : boxMin.x;
            const float y = (i & 2) ? boxMax.y : boxMin.y;
            const float z = (i & 4) ? boxMax.z : boxMin.z;
            corners[i] = DirectX::XMVector4Transform(
                DirectX::XMVectorSet(x, y, z, 1.0f), viewProjection);
        }

        static constexpr int kEdges[12][2] = {
            {0,1},{2,3},{4,5},{6,7},
            {0,2},{1,3},{4,6},{5,7},
            {0,4},{1,5},{2,6},{3,7},
        };

        // The nearest point of the box that is actually on screen. Walking the edges
        // rather than the corners is what keeps the label attached when the only visible
        // part of the box is the middle of an edge crossing the near plane.
        ImVec2 nearestOnScreen(0.0f, 0.0f);
        float  nearestW = 0.0f;
        bool   anyVisible = false;

        for (const auto& edge : kEdges) {
            DirectX::XMVECTOR a = corners[edge[0]];
            DirectX::XMVECTOR b = corners[edge[1]];
            if (!clipToNear(a, b)) continue;

            ImVec2 pa;
            if (!projectToScreen(a, imageTopLeft, imageSize, pa)) continue;

            const float w = DirectX::XMVectorGetW(a);
            if (!anyVisible || w < nearestW) {
                anyVisible = true;
                nearestW   = w;
                nearestOnScreen = pa;
            }
        }

        if (!anyVisible) return;

        ImDrawList* drawList = ImGui::GetWindowDrawList();

        const ImVec2 textSize = ImGui::CalcTextSize(label);
        const ImVec2 boxTopLeft(nearestOnScreen.x + 10.0f, nearestOnScreen.y - textSize.y - 6.0f);
        const ImVec2 boxBottomRight(boxTopLeft.x + textSize.x + 10.0f,
                                    boxTopLeft.y + textSize.y + 6.0f);

        drawList->AddRectFilled(boxTopLeft, boxBottomRight, IM_COL32(10, 11, 13, 205), 3.0f);
        drawList->AddRect(boxTopLeft, boxBottomRight, colour, 3.0f);
        drawList->AddText(ImVec2(boxTopLeft.x + 5.0f, boxTopLeft.y + 3.0f),
                          IM_COL32(235, 238, 242, 255), label);
    }
}
