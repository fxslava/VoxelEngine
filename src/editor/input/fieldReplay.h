#pragma once
#ifdef VOXEL_DX12_ONLY
#include <imgui.h>
#include <cstdlib>

namespace editor {
// Optional route within the workspace replay. Collect actual ImGui widget
// coordinates so the check can exercise menu choices at different DPI.
struct FieldReplay {
    enum Target { Row, View, Lit, Selected, Composite, Count };
    bool enabled=std::getenv("ISOLITH_GEO_FIELD_INPUT")!=nullptr;
    ImVec2 targets[Count]{};
    void capture(Target t) {
        if(!enabled) return;
        const auto a=ImGui::GetItemRectMin(), b=ImGui::GetItemRectMax();
        targets[t]={(a.x+b.x)*.5f,(a.y+b.y)*.5f};
    }
};
inline FieldReplay& fieldReplay() {
    static FieldReplay replay;
    return replay;
}
}
#endif
