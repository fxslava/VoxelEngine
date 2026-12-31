#pragma once
#include <imgui_internal.h>
#include <cstdint>
#include <string>

namespace editor {
enum class PaintTool { Mask, Terrain, Colorize, Density, VegetationColor };
inline bool distributionTool(PaintTool tool) {
    return tool==PaintTool::Density || tool==PaintTool::VegetationColor;
}
inline bool colorTool(PaintTool tool) {
    return tool==PaintTool::Colorize || tool==PaintTool::VegetationColor;
}
inline const char* paintToolName(PaintTool tool) {
    switch(tool) {
        case PaintTool::Mask: return "Voxel Mask Brush";
        case PaintTool::Terrain: return "Terrain Layer Brush";
        case PaintTool::Colorize: return "Colorize Brush";
        case PaintTool::Density: return "Vegetation Density Brush";
        case PaintTool::VegetationColor: return "Vegetation Color Brush";
    }
    return "";
}
enum class DetailsKind { Object, Sculpt, Field, Material, TerrainLayer };

// This state is session-only. Layer/field are alternative views of a single
// selection. A shared mask cannot identify a unique layer without a direct pick.
struct PrimarySelection {
    uint64_t sculpt=0, layer=0, field=0;
    unsigned references=0, channel=0;
    bool locked=false;
    bool ambiguous() const { return references>1 && !layer; }
    template<class Stack>
    void linkField(const Stack& stack) {
        *this={0,0,field};
        for(const auto& row:stack.surfaces) resolve(row.id,row.field,row.channel,row.locked);
        for(const auto& row:stack.layers) resolve(row.id,row.field,row.channel,row.locked);
        for(const auto& row:stack.distributions) {
            resolve(row.id,row.field,row.channel,row.locked);
            if(row.vegetationColor!=row.field) resolve(row.id,row.vegetationColor,0,row.locked);
        }
        for(const auto& row:stack.colors) {
            resolve(row.id,row.field,0,row.locked);
            if(row.mask!=row.field) resolve(row.id,row.mask,row.channel,row.locked);
        }
    }
    void resolve(uint64_t assignment,uint64_t mask,unsigned lane,bool readOnly) {
        if(!field || mask!=field) return;
        ++references;
        if(!layer || references==1) {
            layer=assignment;
            channel=lane;
            locked=readOnly;
        }
        if(references>1) { layer=0; channel=0; locked=true; }
    }
};

struct Workspace {
    PrimarySelection selection;
    bool scrollField=false,scrollLayer=false;
    PaintTool paintTool=PaintTool::Mask;
    bool eraseAllVegetation=false;
    bool createPaintLayer=false, revealTerrainLayers=false;
    int paintLayerHistory=0;
    bool undoPaintLayer=false, redoPaintLayer=false;
    std::string paintNotice;
    // A docked tab becoming visible changes the inspected view. In split
    // layouts use focus so two visible outliners never fight over Details.
    bool inspectTab(DetailsKind kind) {
        if(kind==details || (details!=DetailsKind::TerrainLayer && details!=DetailsKind::Field)) return false;
        if(!ImGui::IsWindowAppearing() && !ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) return false;
        details=kind;
        return true;
    }
    bool selectPaintTarget=false, selectSculptTarget=false;
    void chooseSculpt(uint64_t id) {
        selection={id};
        inspect(DetailsKind::Sculpt);
    }
    void chooseField(uint64_t id) {
        selection={0,0,id};
        scrollLayer=true;
        inspect(DetailsKind::Field);
    }
    void chooseLayer(uint64_t id,uint64_t field,unsigned channel,bool locked) {
        selection={0,id,field,1,channel,locked};
        scrollField=true;
        inspect(DetailsKind::TerrainLayer);
    }
    static bool emptyClick() {
        return ImGui::IsWindowHovered() && !ImGui::IsAnyItemHovered() &&
               ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
               ImGui::GetCurrentWindow()->InnerRect.Contains(ImGui::GetMousePos());
    }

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
        if(kind==DetailsKind::Object || kind==DetailsKind::Material) selection={};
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
