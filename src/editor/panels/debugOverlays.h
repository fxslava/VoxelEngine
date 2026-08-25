#pragma once
#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>

namespace editor::debug {
    void drawCascadeLegend(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                           uint32_t maxLod, const char* caption);

    // A world-space AABB drawn as a wireframe over the viewport image.
    //
    // Projected per-edge in HOMOGENEOUS space and clipped against w, not by projecting the
    // eight corners and hoping: a corner behind the eye projects to a mirrored point on the
    // far side of the screen, so a box the camera is standing inside draws as a star.
    //
    // Every edge is stroked twice, dark and wide underneath then bright and thin on top, so
    // the box stays readable against both lit rock and an unlit void.
    void drawWireBox(const ImVec2& imageTopLeft, const ImVec2& imageSize,
                     const DirectX::XMMATRIX& viewProjection,
                     const DirectX::XMFLOAT3& boxMin, const DirectX::XMFLOAT3& boxMax,
                     ImU32 colour, float thickness, const char* label);
}
