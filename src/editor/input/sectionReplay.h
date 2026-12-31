#pragma once
#ifdef VOXEL_DX12_ONLY
#include <imgui.h>
#include <cstdint>
#include <fstream>

namespace editor {
class EditorRenderer;
class ViewportPanel;
class EditorCamera;

// Opt-in, editor-local ImGui replay. Locate widgets from the preceding
// frame so the route works across DPI settings and window sizes.
class SectionReplay {
public:
    bool enabled() const { return trace.is_open(); }
    bool sectionOnly() const { return enabled() && !surfaceRoute && !boxRoute && !workspaceRoute && !paintRoute && !vegetationRoute && !brushRoute && !materialRoute && !reloadRoute && !placerRoute; }
    void start();
    void enqueueBrush(ImGuiIO&);
    bool vegetationShot(uint64_t frame) const;
    void finishVegetationFrame();
    void input(uint64_t,EditorRenderer&,ViewportPanel&);
    void sample(uint64_t,const ViewportPanel&,const EditorCamera&);
    enum Widget { Toggle, Paint, LayerBrush, ColorBrush, DensityBrush, VegetationColorBrush, CreateColor, UndoColor, RedoColor,
                  FirstMask, PaintTarget, SecondMask, Sphere, Recenter, Box, InvertBox, Sculpt, Selection, Move, Rotate, Scale, Brushes, Placer, PlaceRotate, DistributionOne, DistributionTwo, DistributionThree, EraseAll, SurfaceOne, SurfaceTwo, SurfaceInspect, Count };
    void widget(Widget);
private:
    int brushFrame=0;
    bool surfaceRoute=false;
    int surfaceStart=0;
    bool layerRoute=false;
    bool brushRoute=false, materialRoute=false, reloadRoute=false;
    bool placerRoute=false,paintRoute=false,vegetationRoute=false;
    int64_t inputUs=0;
    bool awaitingPresent=false;
    bool boxRoute=false, workspaceRoute=false;
    ImVec2 anchorMouse{}, axis{};
    std::ofstream trace;
    ImVec2 targets[Count]{};
};
SectionReplay& sectionReplay();
}
#endif
