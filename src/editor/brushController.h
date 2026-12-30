#pragma once
#include "editor/sculptPalette.h"
#include "editor/sculptTargets.h"
#include <optional>
#ifdef VOXEL_DX12_ONLY
#include "core/fields.h"
#endif

namespace editor {
class EditorCamera;
class ViewportPanel;
// One owner per editor. Render panels never own activation or decide which
// family receives history. Backend transactions can outlive a button release.
class BrushManager {
    using A = EditorAction;
public:
    enum class Mode { Selection, Transform, Parameters, Placer=3 };
    enum class Family { None, Sculpt, Scalar, Color, Material, Distribution };
    enum class Phase { Idle, Armed, Suspended, Drawing, Finishing };
    // Resolve ownership before calling any manipulator. Existing owners
    // receive release and cancellation even after leaving the image.
    enum class Owner { Free, Manipulator, Brush, Camera, UI };
    static Owner pointer(bool manipulating,bool capturedBrush,bool navigating,bool ui) {
        if(manipulating) return Owner::Manipulator;
        if(capturedBrush) return Owner::Brush;
        if(navigating) return Owner::Camera;
        return ui?Owner::UI:Owner::Free;
    }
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
    using Hit=compute::svo::TerrainHit;
    using Point=compute::svo::TerrainPoint;
    // Keep the resolved hit, not just its screen projection. Late async
    // picks, changing dock extents and camera updates cannot move it.
    std::optional<Hit> worldAnchor;
    const Hit& handleCenter(const Hit& current) {
        if(!adjustment.active()) return current;
        if(!worldAnchor) worldAnchor=current;
        return *worldAnchor;
    }
    bool aim(const EditorCamera&,const ViewportPanel&,Point& eye,Point& direction) const;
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
        core::fields::Id target=0;
        bool locked=false;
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
    Mode mode() const { return heldSelection?Mode::Selection:currentMode; }
    Family family() const { return armed()?selected:Family::None; }
    bool sculptEnabled() const { return sculptOn; }
    bool paintEnabled() const { return paintOn; }
    bool armed() const { return (sculptOn || paintOn) && !heldSelection; }
    bool painting() const { return armed() && selected!=Family::Sculpt; }
    int operation() const { return transform; }
    void selectParameters() { if(canSwitch()) { deactivate(); currentMode=Mode::Parameters; } }
    void selectPlacer() { if(canSwitch()) { deactivate(); currentMode=Mode::Placer; } }
    void selectObject() { if(canSwitch()) currentMode=Mode::Selection; }
    void enterSpline() {
        if(!canSwitch()) return;
        if(currentMode==Mode::Placer || currentMode==Mode::Parameters) currentMode=Mode::Selection;
        if(sculptOn || paintOn) deactivate();
    }
    void selectTransform(int operation) {
        if(!canSwitch()) return;
        transform=operation;
        currentMode=Mode::Transform;
    }
    void temporarySelection(bool held) {
        if(canSwitch()) heldSelection=held;
    }
    bool canSwitch() const { return !drawing() && !adjustment.active() && phase!=Phase::Finishing; }
    bool drawing() const { return phase==Phase::Drawing; }
    Phase lifecycle() const { return phase; }
    uint64_t activation() const { return epoch; }
    // Both families retain settings and targets. Only the most recently
    // activated family may open the next transaction. Never transfer a drag.
    void select(Family next) {
        if(!canSwitch()) return;
        heldSelection=false;
        if(next==Family::None) sculptOn=paintOn=false;
        else {
            if(currentMode==Mode::Placer || currentMode==Mode::Parameters) currentMode=Mode::Selection;
            if(next==Family::Sculpt) sculptOn=true;
            else paintOn=true;
            selected=next;
        }
        preview={};
        history=0;
        objectHistory=false;
        phase=armed()?Phase::Armed:Phase::Idle;
        ++epoch;
    }
    void disable(bool paintFamily) {
        if(!canSwitch()) return;
        auto& enabled=paintFamily ? paintOn : sculptOn;
        if(!enabled) return;
        enabled=false;
        if((selected!=Family::Sculpt)==paintFamily)
            select(sculptOn?Family::Sculpt:paintOn?Family::Scalar:Family::None);
    }
    void deactivate() { select(Family::None); }
    bool objectHistory=false;
    void requestHistory(bool redo) { if(armed() && !drawing()) history=redo?1:-1; }
    int takeHistory() { const int result=history; history=0; return result; }
    void finish(bool pending=false) {
        phase=!armed()?Phase::Idle:pending?Phase::Finishing:Phase::Armed;
    }
    // A stroke is bound to the exact target at press. Navigation merely
    // creates a gap in its path. Loss of focus is cancelled by EditorShortcuts.
    Input route(EditorShortcuts& keys,Target target,bool blocked=false) {
        if(painting() && (target.family==Family::Color || target.family==Family::Scalar ||
                          target.family==Family::Distribution))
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
        } else if(phase==Phase::Finishing) {
            // The backend owns any queued final pick until finish().
            return input;
        } else if(press && !keys.modalActive()) {
            objectHistory=false;
            captured=target;
            phase=Phase::Drawing;
            input.event=Event::Begin;
        } else phase=Phase::Armed;
        return input;
    }

    void adjust(EditorShortcuts& keys,BrushAdjustment::Parameter param,ImVec2 origin) {
        if(!keys.modalActive()) { adjustment.finish(false); return; }
        if(!adjustment.active()) {
            worldAnchor=preview.visible && preview.ray==compute::svo::TerrainRay::Hit ?
                std::optional<Hit>(preview.hit):std::nullopt;
            adjustment.begin(param);
            anchor=origin;
        }
        adjustment.move(keys.modalDelta());
        if(keys.consume(A::CancelModal)) adjustment.finish(false);
        else if(keys.consume(A::ConfirmModal)) adjustment.finish(true);
    }
private:
    Mode currentMode=Mode::Selection;
    bool heldSelection=false,sculptOn=false,paintOn=false;
    int transform=7; // ImGuizmo translation. Verified in viewportPanel.cpp.
    Family selected=Family::Sculpt;
    Phase phase=Phase::Idle;
    uint64_t epoch=0;
    Target captured{};
};
using BrushController=BrushManager;
}
