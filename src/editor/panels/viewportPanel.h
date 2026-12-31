#pragma once
#include "editor/workspace.h"
#include "editor/brushController.h"
#include "editor/input/editorShortcuts.h"
#include "editor/panels/sectionGizmo.h"
#include "editor/panels/boxGizmo.h"
#include "editor/panels/parameterGizmo.h"
#include "core/engineContext.h"
#include "core/renderContracts.h"

#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>
#include <string>

namespace editor {
    class EditorScene;
    class TerrainContact;
    class EditorUndo;
    class SplineEditor;

    inline constexpr int kGizmoTranslate = 7;
    inline constexpr int kGizmoRotate    = 120;
    inline constexpr int kGizmoScale     = 896;

    // One trace control press. The panel decides what was asked for; EditorUI decides
    // which of the two owners -- the render manager for recording, the editor shell for
    // replay -- is told, so the toolbar never has to know either exists.
    struct TraceUiRequest {
        enum class Kind : uint8_t {
            None = 0,
            StartRecording,
            StopRecording,
            SetRecordOnStartup,
            LoadReplay,
            CloseReplay,
            SetReplayPlaying,
            SeekReplay,
            SetReplaySpeed,
        };

        Kind kind = Kind::None;

        std::string path;
        uint64_t    frame = 0;
        bool        flag  = false;
        float       speed = 1.0f;
    };

    // The 3D cursor as the viewport needs it: a world box, a colour hint and a label.
    // The viewport draws it and nothing else -- where it is and what is in it is decided
    // by whoever owns the caches.
    struct SvoCursorBox {
        bool  active = false;
        float min[3] = { 0.0f, 0.0f, 0.0f };
        float max[3] = { 0.0f, 0.0f, 0.0f };

        // 0 nothing at all | 1 drawable geometry | 2 density but no run | 3 measured empty
        uint32_t tint = 0;

        std::string label;
    };

    struct ViewportState {
        uint32_t width  = 0;
        uint32_t height = 0;
        bool hovered = false;
        bool focused = false;

        bool gizmoActive = false;

        bool isVisible() const { return width != 0 && height != 0; }

        float aspectRatio() const {
            return isVisible() ? static_cast<float>(width) / static_cast<float>(height) : 1.0f;
        }
    };

    class ViewportPanel {
    public:
        void setTerrainContact(TerrainContact& value) { contact = &value; }
        void initialize(const EditorShortcuts& shortcuts, EditorScene* editorScene, EditorUndo* undoHistory) {
            keys = &shortcuts;
            scene = editorScene;
            undo  = undoHistory;
        }

        void draw(ImTextureID sceneTexture,
                  const DirectX::XMMATRIX& view,
                  const DirectX::XMMATRIX& projection);

        const ViewportState& state() const { return viewportState; }

        bool consumeResize(uint32_t& outWidth, uint32_t& outHeight);

        bool consumeAssetDrop(std::string& outUri);

        void pickAtPointer();
        const BrushController& brushOwner() const { return *brushes; }
        void bindBrushes(BrushController& owner) { brushes=&owner; }
        bool isSculptMode() const { return brushes && brushes->armed(); }
        bool isFieldMode() const { return brushes && brushes->painting(); }
        bool sculptEnabled() const { return brushes && brushes->sculptEnabled(); }
        bool paintEnabled() const { return brushes && brushes->paintEnabled(); }
        void clearPrimary();
        void inspectWorld();
        bool prepareBrush();
        bool brushHistory() const { return isSculptMode() && !brushes->objectHistory; }
        void setSculptMode(bool enabled) {
            if(!brushes || !brushes->canSwitch()) return;
            if(enabled) {
                if(!prepareBrush()) return;
                workspace.selectSculptTarget=!sculptEnabled();
                brushes->select(BrushController::Family::Sculpt);
                workspace.brushes(false,true);
            } else brushes->disable(false);
        }
        void selectPaintTool(PaintTool tool) {
            if(!brushes || !brushes->canSwitch() || !prepareBrush()) return;
            workspace.brushes(true,!isFieldMode() || workspace.paintTool!=tool);
            workspace.selectPaintTarget=true;
            workspace.paintTool=tool;
            if(distributionTool(tool) || tool==PaintTool::Terrain) workspace.revealTerrainLayers=true;
            workspace.paintNotice.clear();
            using Family=BrushController::Family;
            brushes->select(distributionTool(tool) ? Family::Distribution : colorTool(tool) ? Family::Color : Family::Scalar);
        }
        void setFieldMode(bool enabled) {
            if(enabled) selectPaintTool(workspace.paintTool);
            else if(brushes && brushes->canSwitch()) {
                workspace.selectPaintTarget=false;
                workspace.createPaintLayer=false;
                brushes->disable(true);
            }
        }
        bool chunkDiagnostics=false;
        bool placerOpen=false, revealPlacer=false;
        Workspace workspace;
        bool& showFields = workspace.showFields;
        bool showDetails=true;
#ifdef VOXEL_DX12_ONLY
        SectionGizmo sectionGizmo;
        BoxGizmo boxGizmo;
        bool exportBox = false;
#endif

        bool canSculpt() const { return brushes && brushes->available; }
        void setSculptAvailable(bool available) { if(brushes) brushes->available = available; }
        ImVec2 imageOrigin() const { return imageTopLeft; }
        ImVec2 imageExtent() const { return imageSize; }

        using Mode = BrushController::Mode;
        Mode editMode() const { return brushes?brushes->mode():Mode::Selection; }
        ParameterGizmo parameters;
        bool manipulating() const { return gizmoWasUsing || cancellingGizmo || parameters.dragging(); }
        void switchMode(Mode mode,int operation=0);
        void temporarySelection(bool held) { if(brushes) brushes->temporarySelection(held); }
        int operation() const { return brushes?brushes->operation():kGizmoTranslate; }

        bool isLocalSpace() const { return localSpace; }
        void setLocalSpace(bool enabled) { localSpace = enabled; }

        bool snapEnabled() const { return snapping; }
        void setSnapEnabled(bool enabled) { snapping = enabled; }

        void setFlySpeed(float metresPerSecond) { flySpeed = metresPerSecond; }

        void setSplineEditor(SplineEditor* editor) { splines = editor; }
        ImVec2 splineTangentHandle() const;
        ImVec2 splineScalarHandle(unsigned index) const;

        void setManipulationEnabled(bool enabled) { manipulationEnabled = enabled; }

        renderer::ViewportRenderMode renderMode() const { return viewMode; }

        void setRenderMode(renderer::ViewportRenderMode mode) { viewMode = mode; }

        void setDebugMaxLod(uint32_t cascades) { debugMaxLod = cascades; }

        void setTraceStatus(const core::GeometryTraceStatus& status) { traceStatus = status; }

        bool consumeTraceRequest(TraceUiRequest& outRequest);

        bool isPickMode() const { return pickMode; }
        void setPickMode(bool enabled) { pickMode = enabled; }

        // NDC of the pixel the user clicked, [-1,1] with +Y up.
        bool consumePickRequest(float& outNdcX, float& outNdcY);

        // Where the last pick landed, so the crosshair stays put while the result is read.
        void setPickMarker(float ndcX, float ndcY) {
            pickMarkerX = ndcX; pickMarkerY = ndcY; pickMarkerSet = true;
        }

        void setSvoCursor(const SvoCursorBox& box) { cursorBox = box; }
        bool hasSvoCursor() const { return cursorBox.active; }

    private:
        const EditorShortcuts* keys = nullptr;
        TerrainContact* contact = nullptr;
        void drawPlaceholder(const ImVec2& topLeft, const ImVec2& size);
        void drawOverlay(const ImVec2& topLeft);
        void drawViewportToolbar();
        void drawViewModeCombo();
        void drawTraceControls();
        void drawTracePopup();
        void updatePickGesture();
        void drawPickMarker();
        void drawSvoCursor(const DirectX::XMMATRIX& view,
                           const DirectX::XMMATRIX& projection);



#ifdef ENGINE_EDITOR
        void drawGizmo(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection);
#endif

        EditorScene* scene = nullptr;

        EditorUndo* undo = nullptr;
        SplineEditor* splines = nullptr;

        bool gizmoWasUsing = false, cancellingGizmo=false;

        uint64_t gizmoTargetUuid = 0;

        ViewportState viewportState;
        bool resizePending = false;

        ImVec2 imageTopLeft{ 0.0f, 0.0f };
        ImVec2 imageSize{ 0.0f, 0.0f };


        bool localSpace = true;
        bool snapping = false;
        bool manipulationEnabled = true;

        renderer::ViewportRenderMode viewMode = renderer::ViewportRenderMode::Lit;

        uint32_t debugMaxLod = 0;

        float translateSnap = 0.25f;
        float rotateSnap    = 15.0f;
        float scaleSnap     = 0.1f;

        float flySpeed = 6.0f;

        bool dropPending = false;
        std::string droppedUri;

        BrushController* brushes=nullptr;
        core::GeometryTraceStatus traceStatus;
        TraceUiRequest            traceRequest;

        bool  pickMode = false;
        bool  pickPending = false;
        float pickNdcX = 0.0f, pickNdcY = 0.0f;

        bool  pickMarkerSet = false;
        float pickMarkerX = 0.0f, pickMarkerY = 0.0f;

        SvoCursorBox cursorBox;

        char replayPathBuffer[512] = {};
        char recordPathBuffer[512] = {};
    };
}
