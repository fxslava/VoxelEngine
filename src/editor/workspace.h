#pragma once
#include <imgui_internal.h>

namespace editor {
enum class DetailsKind { Object, Sculpt, Field, Material, TerrainLayer };

struct Workspace {
    DetailsKind details = DetailsKind::Object, frameDetails = DetailsKind::Object;
    bool showLayers=true, showFields=true, showSculpt=true, showPaint=true;
    bool showInspection=false, captions=true;
    bool revealSculpt=false, revealPaint=false, revealInspection=false;
    bool revealDetails=false, revealLayers=false, revealFields=false;
    bool focusViewport=false;

    // Select the tab in its own dock node. SetNextWindowFocus would also
    // redirect keyboard navigation away from the image being edited.
    static void reveal(const char* name, bool& requested) {
        if(!requested) return;
        auto* panel=ImGui::FindWindowByName(name);
        if(!panel || !panel->WasActive) return;
        if(panel->DockNode && panel->DockNode->TabBar)
            panel->DockNode->TabBar->NextSelectedTabId=panel->TabId;
        else if(!panel->DockNode)
            ImGui::BringWindowToDisplayFront(panel);
        ImGui::SetWindowCollapsed(panel,false);
        requested=false;
    }
    void inspect(DetailsKind kind) {
        details=kind;
        revealDetails=true;
    }
    void brushes(bool paint, bool switching) {
        auto& open=paint ? showPaint : showSculpt;
        auto& request=paint ? revealPaint : revealSculpt;
        auto* panel=ImGui::FindWindowByName(paint ? "Paint Brushes" : "Sculpt Brushes");
        request |= switching || !open || !panel || panel->Hidden;
        open=true;
        focusViewport=true;
    }
};
}
