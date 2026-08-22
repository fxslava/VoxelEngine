#pragma once
#include "core/renderContracts.h"

#include <DirectXMath.h>
#include <cstdint>
#include <imgui.h>
#include <string>

namespace editor {

    class EditorScene;
    class EditorUndo;

    // ImGuizmo's three composite operations, spelled as literals so this header
    // does not have to include ImGuizmo.h -- which drags in imgui_internal.h and
    // would put the whole ImGui internal surface in front of every translation
    // unit that merely wants the viewport's size. Each is static_assert'd
    // against the real enum in the .cpp, so the two cannot drift apart.
    inline constexpr int kGizmoTranslate = 7;     // TRANSLATE_X | _Y | _Z
    inline constexpr int kGizmoRotate    = 120;   // ROTATE_X | _Y | _Z | _SCREEN
    inline constexpr int kGizmoScale     = 896;   // SCALE_X | _Y | _Z

    // ==========================================================================
    // THE SCULPT BRUSH, as the panel sees it.
    //
    // The panel owns the PARAMETERS and the GESTURE and nothing else. It has no
    // idea what a terrain canvas is, cannot raycast, and never calls CUDA -- it
    // reports "the user is dragging at this point on the image with these
    // settings" and EditorApp, which owns the camera, turns that into a world
    // ray. That split is why the brush works without the panel including a
    // single compute header.
    // ==========================================================================
    struct SculptBrush {
        /// Metres. The rim of the falloff, not its half-width.
        float radius = 25.0f;

        /// Metres added at the centre per dab, before the sign below.
        float strength = 1.5f;

        /// Digs instead of raising. A separate flag rather than a negative
        /// strength so the magnitude survives toggling the direction -- a user
        /// who flips to Subtract and back expects the same brush.
        bool subtract = false;
    };

    /// One dab the panel is asking for, in NORMALISED DEVICE COORDINATES so the
    /// consumer does not need the image rect. x and y are both in [-1, 1] with
    /// y up, which is what an inverse projection expects.
    struct SculptDabRequest {
        bool  wanted = false;
        float ndcX = 0.0f;
        float ndcY = 0.0f;
        float radius = 0.0f;

        /// Signed: the panel has already folded `subtract` in, so the consumer
        /// applies it without re-deriving the direction.
        float strength = 0.0f;
    };

    // What the Viewport panel looked like on the frame that just ran. EditorApp
    // reads this to size the scene target and to decide who owns the mouse.
    struct ViewportState {
        uint32_t width  = 0;   // content region in pixels, 0 while collapsed
        uint32_t height = 0;
        bool hovered = false;  // pointer is over the rendered image itself
        bool focused = false;  // panel holds keyboard focus

        // True while a gizmo handle is being dragged, or merely hovered. Camera
        // navigation has to stand down for both: a click that lands on a handle
        // must not also start an orbit.
        bool gizmoActive = false;

        bool isVisible() const { return width != 0 && height != 0; }

        float aspectRatio() const {
            return isVisible() ? static_cast<float>(width) / static_cast<float>(height) : 1.0f;
        }
    };

    // ==========================================================================
    // VIEWPORT PANEL
    //
    // The rendered image, the manipulator drawn over it, and the drop target that
    // puts an asset into the world where the user aimed.
    //
    // It is the authority on the 3D resolution: whatever the content region
    // measures this frame is what the offscreen target must become. It reports
    // the change and nothing more -- reallocating a render target in the middle
    // of an ImGui frame would free the descriptor the draw list it just recorded
    // still points at, so EditorApp applies it after present.
    // ==========================================================================
    class ViewportPanel {
    public:
        void initialize(EditorScene* editorScene, EditorUndo* undoHistory) {
            scene = editorScene;
            undo  = undoHistory;
        }

        /// `view` and `projection` are the camera this frame's image was rendered
        /// with. ImGuizmo needs exactly those to place its handles on top of it.
        void draw(ImTextureID sceneTexture,
                  const DirectX::XMMATRIX& view,
                  const DirectX::XMMATRIX& projection);

        const ViewportState& state() const { return viewportState; }

        /// True exactly once after the panel's pixel size changed. The caller is
        /// expected to apply it outside the ImGui frame -- the draw data recorded
        /// this frame still references the old texture.
        bool consumeResize(uint32_t& outWidth, uint32_t& outHeight);

        /// Set when an asset was dropped onto the image; EditorApp turns it into
        /// an entity because it owns the camera the drop point is projected with.
        bool consumeAssetDrop(std::string& outUri);

        // --- sculpt tool -------------------------------------------------------
        //
        // Owned here alongside the gizmo state, and for the same reason: the
        // toolbar that sets it is drawn as an overlay on this panel.

        bool isSculptMode() const { return sculptMode; }
        void setSculptMode(bool enabled) { sculptMode = enabled; }

        SculptBrush&       brush()       { return sculptBrush; }
        const SculptBrush& brush() const { return sculptBrush; }

        /// EditorApp greys the tool out when there is no canvas to paint on. The
        /// panel cannot work that out for itself -- it would need the voxel
        /// world -- so it is told.
        void setSculptAvailable(bool available) { sculptAvailable = available; }

        /**
         * @brief Takes this frame's dab request, if the user made one.
         *
         * Consumed rather than merely read, so a caller that skips a frame does
         * not replay a stale dab into the same spot and dig twice as deep there.
         */
        bool consumeSculptDab(SculptDabRequest& outRequest);

        // --- gizmo state, owned here because the toolbar that sets it is drawn
        //     as an overlay on this panel -------------------------------------
        void setOperation(int imGuizmoOperation) { gizmoOperation = imGuizmoOperation; }
        int  operation() const { return gizmoOperation; }

        bool isLocalSpace() const { return localSpace; }
        void setLocalSpace(bool enabled) { localSpace = enabled; }

        bool snapEnabled() const { return snapping; }
        void setSnapEnabled(bool enabled) { snapping = enabled; }

        /// Current fly speed, shown in the overlay. The wheel changes it and
        /// nothing else would tell the user it had moved.
        void setFlySpeed(float metresPerSecond) { flySpeed = metresPerSecond; }

        /// Play mode turns this off: while the simulation owns every transform,
        /// a manipulator would be fighting Jolt for the same matrix and the drag
        /// would be overwritten on the next step.
        void setManipulationEnabled(bool enabled) { manipulationEnabled = enabled; }

        // --- view mode ---------------------------------------------------------
        //
        // Owned here for the same reason the gizmo state is: the selector that
        // sets it is drawn as an overlay on this panel. EditorApp reads it every
        // frame and republishes it to the renderer, which is what puts it in
        // front of the render graph -- the panel itself knows nothing about
        // passes or pipelines.
        renderer::ViewportRenderMode renderMode() const { return viewMode; }

        void setRenderMode(renderer::ViewportRenderMode mode) { viewMode = mode; }

        /// Cascades the live chain runs, for the thermogradient legend the
        /// cascade views draw over the image. The panel cannot work it out for
        /// itself -- it would need the voxel world -- so it is told, exactly as
        /// setSculptAvailable() is.
        void setDebugMaxLod(uint32_t cascades) { debugMaxLod = cascades; }

    private:
        void drawPlaceholder(const ImVec2& topLeft, const ImVec2& size);
        void drawOverlay(const ImVec2& topLeft);
        void drawViewportToolbar();
        void drawViewModeCombo();

        /// Reads the drag and fills `pendingDab`. Also draws the brush ring, so
        /// the cursor shows what it is about to do.
        void updateSculptGesture();

#ifdef ENGINE_EDITOR
        void drawGizmo(const DirectX::XMMATRIX& view, const DirectX::XMMATRIX& projection);
#endif

        EditorScene* scene = nullptr;

        // A gizmo drag is one edit, not one per frame -- so the manipulator has
        // to tell the history where the gesture starts and ends. See drawGizmo().
        EditorUndo* undo = nullptr;

        // True while ImGuizmo held a handle on the previous frame. The false ->
        // true edge opens the undo transaction and true -> false closes it;
        // ImGuizmo has no callback for either, so the edge is what there is.
        bool gizmoWasUsing = false;

        // The stable id the in-flight manipulation belongs to. Held so that a
        // selection change mid-drag closes the transaction against the entity it
        // was opened on rather than against whatever is selected now.
        uint64_t gizmoTargetUuid = 0;

        ViewportState viewportState;
        bool resizePending = false;

        // Screen-space rect of the image, recomputed every frame. ImGuizmo needs
        // it, and so does projecting a drop point back into the world.
        ImVec2 imageTopLeft{ 0.0f, 0.0f };
        ImVec2 imageSize{ 0.0f, 0.0f };

        // ImGuizmo::TRANSLATE, held as an int so this header does not have to
        // include ImGuizmo.h -- which pulls in the whole ImGui internal surface.
        int gizmoOperation = 7;   // ImGuizmo::TRANSLATE; static_assert'd in the .cpp

        // Local by default. World mode discards the object's orientation before
        // building the handles, so a rotated object gets rings on the world axes
        // that do not line up with anything visible on it -- correct, but not what
        // you reach for when you want to spin the thing you are looking at.
        bool localSpace = true;
        bool snapping = false;
        bool manipulationEnabled = true;

        // Lit by default: the viewport opens showing the shipping pipeline, and
        // a debug channel is something the user has to ask for.
        renderer::ViewportRenderMode viewMode = renderer::ViewportRenderMode::Lit;

        /// Published by EditorUI each frame. Zero until a voxel world is up, at
        /// which point the legend falls back to the palette's full length.
        uint32_t debugMaxLod = 0;

        float translateSnap = 0.25f;
        float rotateSnap    = 15.0f;   // degrees
        float scaleSnap     = 0.1f;

        float flySpeed = 6.0f;

        bool dropPending = false;
        std::string droppedUri;

        // --- sculpt ------------------------------------------------------------
        bool sculptMode = false;
        bool sculptAvailable = false;
        SculptBrush sculptBrush;
        SculptDabRequest pendingDab;

        /// Seconds since the last dab was emitted. The brush is THROTTLED rather
        /// than one-dab-per-frame: dabs accumulate, so at 300 fps an unthrottled
        /// drag would dig five times deeper than the same gesture at 60 fps and
        /// the tool would feel different on different machines.
        float sinceLastDab = 0.0f;
    };
}
