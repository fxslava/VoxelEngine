#pragma once
#ifdef VOXEL_DX12_ONLY
#include "core/fields.h"
#include "editor/brushController.h"
#include "editor/paintTools.h"
#include "editor/terrainPanel.h"
#include "editor/inspectionPick.h"
#include <future>
#include <optional>

namespace editor {
// Owns field gestures independently of terrain history. Surface picks reuse the
// sculpt sampling cache and run on one worker. Only the UI thread edits fields.
class FieldPanel {
public:
    void draw(EditorScene&, EditorCamera&, ViewportPanel&, EditorShortcuts&,
              const TerrainPanel::Factory&, bool terrainBusy);
    void shutdown();
    explicit FieldPanel(BrushController& controller):owner(controller) {}
    bool ready() const;
    bool activateMask(ViewportPanel&,core::fields::Id,unsigned);
    std::string workspaceState() const;
    void restoreWorkspace(const std::string&);
    void toggleSection(const EditorCamera&);
    void drawDetails(EditorScene&,ViewportPanel&,bool blocked);
    void drawBrushes(EditorScene&,ViewportPanel&,const EditorCamera&,bool blocked);
    bool busy() const;
    bool spherePreview() const { return sphere; }
    bool preview(compute::svo::TerrainHit&, compute::svo::TerrainDab&) const;
private:
    using Point = core::fields::Point;
    using Desc = core::fields::Desc;
    using Hit = compute::svo::TerrainHit;
    struct Ray {
        Point origin,direction;
        float range;
        InspectionPick inspection;
        core::fields::Op op;
        float radius;
    };
    struct Pick {
        compute::svo::TerrainRay state;
        Hit hit;
        InspectionPick inspection;
        std::vector<Hit> path;
        bool gap=false;
    };
    void controls(EditorScene&,ViewportPanel&,const EditorCamera&);
    void sectionControls(const Desc&,const EditorCamera&);
    void properties(EditorScene&, ViewportPanel&, const Desc&);
    void updateCapture(EditorScene&,ViewportPanel&,const EditorCamera&,const TerrainPanel::Factory&,bool blocked);
    struct Capture {
        bool hybrid=false, requested=false, both=true;
        int radius=8; // L0 voxels
        float pitch=0, thickness=1, feather=.1f;
        core::fields::Value inside{1,1,1,1};
        uint64_t edit=0, generation=0;
        Desc field;
        std::future<core::fields::HeightField> result;
    } capture;
    bool volumePaint=false, inspectMask=false;
    uint64_t inspectedRevision=0;
    core::fields::Id inspectedField=0;
    size_t overrideCount=0;
    void brushControls(const Desc&,const EditorCamera&);
    void send(EditorScene&,const Hit&);
    void cancel();
    void gestures(EditorScene&, EditorCamera&, ViewportPanel&, EditorShortcuts&, const TerrainPanel::Factory&);
    void select(ViewportPanel&,core::fields::Id);
    void syncSelection(EditorScene&,ViewportPanel&);
    PaintVisualization visualization;
    PrimarySelection remembered[int(PaintTool::VegetationColor)+1]{};
    core::fields::Id lastPrimary=0;
    core::fields::Id targetLayer=0;
    PaintTool currentTool=PaintTool::Mask;
    core::fields::Value colorValue{1.f,.25f,.08f,1.f}, maskValue{1,1,1,1};
    core::fields::Op maskOperation=core::fields::Op::Replace;
    core::fields::Op colorOperation=core::fields::Op::Replace;
    unsigned targetChannel=0;
    void history(EditorScene&,bool redo);
    void failed(const char* fallback);
    bool initialized=false, creating=false;
    std::weak_ptr<compute::svo::VoxelDataProvider> document;
    BrushController& owner;
    int& preset=owner.paint.preset;
    core::fields::Brush (&presets)[3]=owner.paint.presets;
    Desc draft;
    core::fields::Brush& brush=owner.paint.brush;
    std::string message;
    bool confirmLoss=false, sphere=false, explicitAxis=false;
    float depth=6;
    std::optional<Hit> cursor, previous;
    std::optional<Ray> queued,hover,previousRay;
    std::future<Pick> query;
    bool stamping=false;
    compute::svo::TerrainSampler sampler;
    std::weak_ptr<compute::svo::VoxelDataProvider> source;
    uint64_t generation=0, serial=0;
};
}
#endif
