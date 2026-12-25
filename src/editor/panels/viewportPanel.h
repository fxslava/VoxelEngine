#pragma once
#include "core/engineContext.h"
#include "core/renderContracts.h"

#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>
#include <string>

namespace editor {
    class EditorScene;
    class EditorUndo;

    inline constexpr int kGizmoTranslate = 7;
    inline constexpr int kGizmoRotate    = 120;
    inline constexpr int kGizmoScale     = 896;

    struct SculptBrush {
        float radius = 25.0f;

        float strength = 0.5f;

        int operation = 0;
    };

    struct SculptDabRequest {
        bool  wanted = false;
        float ndcX = 0.0f;
        float ndcY = 0.0f;
        float radius = 0.0f;

        float strength = 0.0f;
        int operation = 0;
    };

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
        void initialize(EditorScene* editorScene, EditorUndo* undoHistory) {
            scene = editorScene;
            undo  = undoHistory;
        }

        void draw(ImTextureID sceneTexture,
                  const DirectX::XMMATRIX& view,
                  const DirectX::XMMATRIX& projection);

        const ViewportState& state() const { return viewportState; }

        bool consumeResize(uint32_t& outWidth, uint32_t& outHeight);

        bool consumeAssetDrop(std::string& outUri);

        bool isSculptMode() const { return sculptMode; }
        void setSculptMode(bool enabled) { sculptMode = enabled; }

        SculptBrush&       brush()       { return sculptBrush; }
        const SculptBrush& brush() const { return sculptBrush; }

        void setSculptAvailable(bool available) { sculptAvailable = available; }

        bool consumeSculptDab(SculptDabRequest& outRequest);

        void setOperation(int imGuizmoOperation) { gizmoOperation = imGuizmoOperation; }
        int  operation() const { return gizmoOperation; }

        bool isLocalSpace() const { return localSpace; }
        void setLocalSpace(bool enabled) { localSpace = enabled; }

        bool snapEnabled() const { return snapping; }
        void setSnapEnabled(bool enabled) { snapping = enabled; }

        void setFlySpeed(float metresPerSecond) { flySpeed = metresPerSecond; }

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

        void updateSculptGesture();

#ifdef ENGINE_EDITOR
        void drawGizmo(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection);
#endif

        EditorScene* scene = nullptr;

        EditorUndo* undo = nullptr;

        bool gizmoWasUsing = false;

        uint64_t gizmoTargetUuid = 0;

        ViewportState viewportState;
        bool resizePending = false;

        ImVec2 imageTopLeft{ 0.0f, 0.0f };
        ImVec2 imageSize{ 0.0f, 0.0f };

        int gizmoOperation = 7;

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

        bool sculptMode = false;
        bool sculptAvailable = false;
        SculptBrush sculptBrush;
        SculptDabRequest pendingDab;

        float sinceLastDab = 0.0f;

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
