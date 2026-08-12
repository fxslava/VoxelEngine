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

    private:
        void drawPlaceholder(const ImVec2& topLeft, const ImVec2& size);
        void drawOverlay(const ImVec2& topLeft);
        void drawViewportToolbar();
        void drawViewModeCombo();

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

        float translateSnap = 0.25f;
        float rotateSnap    = 15.0f;   // degrees
        float scaleSnap     = 0.1f;

        float flySpeed = 6.0f;

        bool dropPending = false;
        std::string droppedUri;
    };
}
