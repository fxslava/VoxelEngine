#pragma once
#include "core/grassSettings.h"
#include <imgui.h>

namespace editor {
// Draw-time controls are shared by all assignments of the built-in generator.
// Do not edit the layer or its undo history when changing the tint.
inline void drawGrassControls(renderer::GrassSettings& grass) {
    ImGui::SliderFloat("Terrain tint", &grass.terrainTint, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetItemTooltip("Mix the unlit terrain color into the blade base. 1 uses the full root sample.");
    ImGui::SliderFloat("Tint exponent", &grass.tintExponent, .1f, 12.f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetItemTooltip("Higher values keep terrain color farther up each blade.");
    ImGui::ColorEdit3("Grass color", grass.grassColor, ImGuiColorEditFlags_Float);
    ImGui::SetItemTooltip("Linear RGB before per-blade variation.");
    ImGui::SliderFloat("Brightness", &grass.brightness, 0.f, 4.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Tip color influence", &grass.grassInfluence, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Material refinement", &grass.materialRefinement, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetItemTooltip("Mix already resident terrain albedo into the voxel colormap. Zero uses only the colormap.");
    ImGui::SliderFloat("Leaf transmission", &grass.transmission, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetItemTooltip("Back lighting on two-sided blades, distribution meshes and billboards in Full mode.");
    ImGui::Checkbox("Vegetation probe lighting", &grass.gatherProbes);
    ImGui::SetItemTooltip("Sample the local indirect-light probes. Sun, moon, point lights and sky remain active when disabled.");
    if (ImGui::Button("Reset grass material")) grass = {};
}
}
