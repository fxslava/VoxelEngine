#pragma once
#include "core/alphaMapping.h"
#include <imgui.h>

namespace editor {
inline void drawAlphaMapping(core::AlphaMapping& mapping) {
    int mode=mapping.world ? 1 : 0;
    if(ImGui::Combo("Mapping",&mode,"Brush Local Space\0World Space\0")) mapping.world=(mode==1);
    ImGui::SetItemTooltip("Local follows the brush center and radius. World repeats on the dominant plane at a fixed metric scale.");
    if(mapping.world) {
        ImGui::DragFloat2("Offset",mapping.offset.data(),.02f,-100000.f,100000.f,"%.2f m",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetItemTooltip("Translation along world U and V in metres. Scale is the half-width of the tile.");
    }
}
}
