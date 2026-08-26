#pragma once
#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>

namespace editor::debug {
    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                           uint32_t maxLod, const char* caption);

    // The 3D cursor's LABEL, anchored to the nearest visible corner of a world-space AABB.
    //
    // THE BOX ITSELF IS NO LONGER DRAWN HERE. It is real geometry now (CursorBoxPass), so
    // that it can be depth-tested against the scene; an ImGui draw list is painted over
    // the viewport image and can only ever be always-on-top.
    //
    // The anchor is still found in HOMOGENEOUS space and clipped per edge against w, not
    // by projecting the eight corners and hoping: a corner behind the eye projects to a
    // mirrored point on the far side of the screen, and the label would follow it there.
    void drawBoxLabel(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                      const DirectX::XMMATRIX& viewProjection,
                      const DirectX::XMFLOAT3& boxMin, const DirectX::XMFLOAT3& boxMax,
                      ImU32 colour, const char* label);
}
