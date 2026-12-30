#pragma once
#include "editor/sculptPalette.h"
#include "editor/sculptTargets.h"
#ifdef VOXEL_DX12_ONLY
#include "core/fields.h"
#endif

namespace editor {
// One owner per editor. Render panels never own activation or decide which
// family receives history. Backend transactions can outlive a button release.
class BrushController {
    using A = EditorAction;
public:
    enum class Mode { Selection, Transform, Brushes, Placer };
    enum class Family { None, Sculpt, Scalar, Color, Material, Distribution };
    enum class Phase { Idle, Armed, Suspended, Drawing, Finishing };
    enum class Event { None, Begin, Update, Complete, Cancel };
    struct Target {
        Family family;
        uint64_t id;
        bool compatible;
    };
    struct Input {
        Event event=Event::None;
        bool inverse=false, smooth=false;
    };
    SculptPalette palette;
    SculptTargets targets;
    BrushAdjustment adjustment;
    ImVec2 anchor{};
    double noticeUntil=0;
    bool available=false;
    int history=0;
    struct Preview {
        compute::svo::TerrainHit hit{};
        compute::svo::TerrainRay ray=compute::svo::TerrainRay::Pending;
        bool visible=false;
    } preview;
#ifdef VOXEL_DX12_ONLY
    struct Paint {
        core::fields::Brush brush, presets[3];
        int preset=1;
        float hardness=.5f;
        Paint() {
            presets[0].radius=presets[0].falloff=.25f;
            presets[2].radius=4.f;
            presets[2].falloff=.85f;
        }
    } paint;
#endif
    Mode mode() const { return currentMode; }
    Family family() const { return armed()?selected:Family::None; }
    Family lastBrush() const { return selected; }
    bool armed() const { return currentMode==Mode::Brushes; }
    int operation() const { return transform; }
    void selectPlacer() { deactivate(); currentMode=Mode::Placer; }
    void selectTransform(int operation) {
        deactivate();
        transform=operation;
        currentMode=Mode::Transform;
    }
    void temporarySelection(bool held) {
        if(held && currentMode!=Mode::Selection && !drawing() && !adjustment.active()) {
            const auto prior=currentMode;
            deactivate();
            restoreMode=prior;
        } else if(!held && restoreMode!=Mode::Selection) {
            if(restoreMode==Mode::Transform) selectTransform(transform);
            else if(restoreMode==Mode::Placer) selectPlacer();
            else select(selected);
        }
    }
    bool painting() const { return armed() && (selected==Family::Scalar || selected==Family::Color); }
    bool drawing() const { return phase==Phase::Drawing; }
    Phase lifecycle() const { return phase; }
    uint64_t activation() const { return epoch; }
    void select(Family next) {
        adjustment.finish(false);
        preview={};
        history=0;
        restoreMode=Mode::Selection;
        currentMode=next==Family::None?Mode::Selection:Mode::Brushes;
        if(armed()) selected=next;
        phase=armed()?Phase::Armed:Phase::Idle;
        ++epoch;
    }
    void deactivate() { select(Family::None); }
    void requestHistory(bool redo) { if(armed() && !drawing()) history=redo?1:-1; }
    int takeHistory() { const int result=history; history=0; return result; }
    void finish(bool pending=false) {
        phase=!armed()?Phase::Idle:pending?Phase::Finishing:Phase::Armed;
    }
    // A stroke is bound to the exact target at press. Navigation merely
    // creates a gap in its path. Loss of focus is cancelled by EditorShortcuts.
    Input route(EditorShortcuts& keys,Target target,bool blocked=false) {
        if(painting() && (target.family==Family::Color || target.family==Family::Scalar))
            selected=target.family;
        const bool compatible=armed() && target.family==selected && target.compatible && !blocked;
        const bool cancel=keys.consume(A::Cancel);
        const bool press=keys.consume(A::Stroke) || keys.consume(A::Invert) || keys.consume(A::TemporarySmooth);
        Input input{Event::None,keys.active(A::Invert),keys.active(A::TemporarySmooth)};
        if(cancel || !compatible || (drawing() && (target.id!=captured.id || target.family!=captured.family))) {
            if(cancel || drawing()) input.event=Event::Cancel;
            phase=!armed()?Phase::Idle:compatible?Phase::Armed:Phase::Suspended;
            preview.visible=false;
        } else if(drawing()) {
            input.event=keys.strokeDown()?Event::Update:Event::Complete;
            if(input.event==Event::Complete) finish(true);
        } else if(press && !keys.modalActive()) {
            captured=target;
            phase=Phase::Drawing;
            input.event=Event::Begin;
        } else phase=Phase::Armed;
        return input;
    }

    void adjust(EditorShortcuts& keys,BrushAdjustment::Parameter param,ImVec2 origin) {
        if(!keys.modalActive()) { adjustment.finish(false); return; }
        if(!adjustment.active()) {
            adjustment.begin(param);
            anchor=origin;
        }
        adjustment.move(keys.modalDelta());
        if(keys.consume(A::CancelModal)) adjustment.finish(false);
        else if(keys.consume(A::ConfirmModal)) adjustment.finish(true);
    }
private:
    Mode currentMode=Mode::Selection,restoreMode=Mode::Selection;
    int transform=7; // ImGuizmo translation. Verified in viewportPanel.cpp.
    Family selected=Family::Sculpt;
    Phase phase=Phase::Idle;
    uint64_t epoch=0;
    Target captured{};
};
}
