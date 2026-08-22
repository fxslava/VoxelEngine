#include "editor/panels/viewportPanel.h"

#include "editor/commands/editorUndo.h"
#include "compute/svo/csgTree.h"
#include "editor/editorScene.h"
#include "editor/panels/assetBrowser.h"
#include "scene/transform.h"
#include "editor/panels/debugOverlays.h"

#include <ImGuizmo.h>

#include <cmath>
#include <cstdio>

using namespace DirectX;

namespace editor {

    namespace {

        // ====================================================================
        // THE CSG FRAME
        //
        // On an entity carrying VoxelNodeComponent, core::transform is the LOCAL
        // transform, expressed in its parent operator's frame. Every other
        // entity's is world. That reinterpretation is stated in
        // sceneComponents.h and honoured by the tree, the compiler and the
        // kernel -- and it was NOT honoured here, which is the whole of the
        // gizmo drift.
        //
        // The manipulator draws and edits in world space, so a CSG node needs
        // its composed matrix on the way in and the inverse composition on the
        // way out. Both are below, and both go through CsgTree rather than
        // walking the slots here: the tree is the one writer of composed
        // transforms, and a second implementation of the cascade is a second
        // thing that can be a frame stale.
        // ====================================================================

        /// The frame `entity`'s authored transform is expressed in: its parent's
        /// composed object-to-world, or identity when it is a root or not a CSG
        /// node at all.
        ///
        /// Identity for a non-node is not a special case being tolerated -- it
        /// is the correct answer. A mesh entity's transform IS world, which is
        /// the same thing as being local to an identity parent, so both kinds of
        /// entity go through one path below.
        XMMATRIX parentFrameOf(const EditorScene& scene, entt::entity entity) {
            if (!scene.registry().all_of<core::VoxelNodeComponent>(entity)) {
                return XMMatrixIdentity();
            }

            const uint64_t uuid = scene.uuidOf(entity);
            if (uuid == 0) return XMMatrixIdentity();

            const uint64_t parent = scene.csgTree().parentOf(uuid);
            if (parent == 0) return XMMatrixIdentity();

            const auto* resolved = scene.csgTree().globalTransform(parent);
            if (!resolved || resolved->singular) return XMMatrixIdentity();

            return compute::svo::affineToMatrix(resolved->objectToWorld);
        }

    } // namespace

    // The literals in the header, checked against the real enum. They are
    // spelled out there to keep ImGuizmo.h -- which drags in imgui_internal.h --
    // out of every translation unit that merely wants the viewport's size.
    static_assert(kGizmoTranslate == ImGuizmo::TRANSLATE, "ImGuizmo::TRANSLATE changed; update kGizmoTranslate");
    static_assert(kGizmoRotate    == ImGuizmo::ROTATE,    "ImGuizmo::ROTATE changed; update kGizmoRotate");
    static_assert(kGizmoScale     == ImGuizmo::SCALE,     "ImGuizmo::SCALE changed; update kGizmoScale");

#ifdef ENGINE_EDITOR
    // ==========================================================================
    // HANDEDNESS
    //
    // ImGuizmo is written against the right-handed convention -- the camera looks
    // down -Z in view space -- and this engine is left-handed throughout
    // (XMMatrixPerspectiveFovLH, and a view matrix whose third basis row is the
    // forward axis). Feeding it the engine's matrices unchanged puts one specific
    // quantity the wrong way round:
    //
    //     ComputeContext():  mCameraDir = inverse(view).v.dir
    //
    // that is, the third row of the inverse view matrix. Right-handed, that row
    // points from the scene *back toward* the camera. Left-handed it points the
    // other way, into the scene.
    //
    // Which matters because ImGui has no depth buffer, so ImGuizmo resolves the
    // rotation rings' occlusion analytically: DrawRotationGizmo() draws each ring
    // as a *half* circle, and picks which half from mCameraDir rotated into model
    // space --
    //
    //     angleStart = atan2(viewDir[(4-axis)%3], viewDir[(3-axis)%3]) - pi/2
    //
    // -- then sweeps pi radians from there. A flipped mCameraDir shifts angleStart
    // by exactly pi, so the arc drawn is the far half of the ring instead of the
    // near half. That is the "inside-out" ring: the back of the torus is painted
    // over the front, because the front is the half that was never drawn.
    //
    // The fix is a similarity transform through S = diag(1, 1, -1, 1), the matrix
    // that mirrors view space along Z and so maps one handedness onto the other:
    //
    //     V_rh = V_lh * S     (negates the third COLUMN of the view matrix)
    //     P_rh = S * P_lh     (negates the third ROW of the projection matrix)
    //
    // Both are needed, and applying either alone would be a bug rather than half a
    // fix. S is an involution (S * S = I), so the pair leaves the product intact:
    //
    //     V_rh * P_rh = V_lh * S * S * P_lh = V_lh * P_lh
    //
    // and mViewProjection -- hence mMVP, every worldToPos() call, the screen-space
    // scale factor and the whole hit-test -- is bit-for-bit what it was. Nothing
    // moves on screen. What does change is the part ImGuizmo derives from the view
    // matrix *alone*: inverse(V_rh) = S * inverse(V_lh) negates that third row, so
    // mCameraDir now points scene-to-camera, and the rings pick the near half.
    //
    // The camera's right, up and eye position come out of rows 0, 1 and 3 and are
    // untouched, which is exactly right -- only the forward axis was ever wrong.
    //
    // Negating the projection row also flips the sign of w in ImGuizmo's own
    // reverse-Z probe, so mReversed lands on the same value a genuine RH
    // projection produces and the picking ray is unprojected the way upstream
    // tested it.
    // ==========================================================================
    static void toRightHanded(XMFLOAT4X4& view, XMFLOAT4X4& projection) {
        // V * S -- third column.
        view._13 = -view._13;
        view._23 = -view._23;
        view._33 = -view._33;
        view._43 = -view._43;

        // S * P -- third row.
        projection._31 = -projection._31;
        projection._32 = -projection._32;
        projection._33 = -projection._33;
        projection._34 = -projection._34;
    }
#endif // ENGINE_EDITOR

    // ==========================================================================
    // FRAME
    //
    // Zero padding on the window makes the image go edge to edge; the size is
    // floored to whole pixels because a fractional content region would make the
    // target thrash by one pixel as the user drags a splitter.
    // ==========================================================================
    void ViewportPanel::draw(ImTextureID sceneTexture,
                             const XMMATRIX& view,
                             const XMMATRIX& projection) {
        viewportState.hovered = false;
        viewportState.focused = false;
        viewportState.gizmoActive = false;

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        const bool visible = ImGui::Begin("Viewport", nullptr,
                                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (visible) {
            // Read before anything is drawn: the toolbar below gates its keyboard
            // shortcuts on it, and taking it at the end of the function would
            // leave those a frame behind the click that focused the panel.
            viewportState.focused = ImGui::IsWindowFocused();

            const ImVec2 available = ImGui::GetContentRegionAvail();
            const uint32_t width  = available.x > 1.0f ? static_cast<uint32_t>(available.x) : 0u;
            const uint32_t height = available.y > 1.0f ? static_cast<uint32_t>(available.y) : 0u;

            if (width != viewportState.width || height != viewportState.height) {
                viewportState.width  = width;
                viewportState.height = height;
                resizePending = (width != 0 && height != 0);
            }

            imageTopLeft = ImGui::GetCursorScreenPos();
            imageSize    = ImVec2(static_cast<float>(width), static_cast<float>(height));

            if (viewportState.isVisible()) {
                if (sceneTexture != 0) {
                    ImGui::Image(sceneTexture, imageSize);
                } else {
                    // Never ImGui::Image() with a null id: the DX12 backend binds
                    // the value straight through as a descriptor table, and a
                    // null table is a GPU fault, not a blank rectangle.
                    drawPlaceholder(imageTopLeft, imageSize);
                    ImGui::Dummy(imageSize);
                }

                viewportState.hovered = ImGui::IsItemHovered();

                // Dropping an asset onto the image is the most direct way to
                // place one. The URI is recorded rather than acted on: turning it
                // into a world position needs the camera, which lives a layer up.
                if (ImGui::BeginDragDropTarget()) {
                    const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(kAssetDragDropId);
                    if (payload && payload->Data != nullptr && payload->DataSize > 0) {
                        droppedUri  = static_cast<const char*>(payload->Data);
                        dropPending = true;
                    }
                    ImGui::EndDragDropTarget();
                }

                drawOverlay(imageTopLeft);

                // The two cascade views share one colour language, so they
                // share one key. Spike Holes paints only its SPIKE tiles from
                // the ramp -- the other outcomes are muted on purpose -- which
                // is what the caption says.
                if (viewMode == renderer::ViewportRenderMode::PageLod) {
                    debug::drawCascadeLegend(imageTopLeft, imageSize, debugMaxLod,
                                             "cascade requested   |   black = no page");
                } else if (viewMode == renderer::ViewportRenderMode::SpikeHoles) {
                    debug::drawCascadeLegend(imageTopLeft, imageSize, debugMaxLod,
                                             "spike cascade   |   black = sky, muted = resident");
                }

                // Toolbar before the manipulator, so a mode change applies on the
                // frame it is clicked rather than the next one -- and so that the
                // toolbar's controls are already submitted when ImGuizmo tests
                // CanActivate(), which refuses to grab a handle while an ImGui
                // item is hovered. Clicking "Rotate" therefore cannot also grab
                // whatever handle happens to sit under the button.
                drawViewportToolbar();

#ifdef ENGINE_EDITOR
                drawGizmo(view, projection);
#else
                // No manipulator without the authoring surface, so the camera
                // this frame was rendered with has no second reader.
                (void)view;
                (void)projection;
#endif

                // AFTER the manipulator, because it stands down when a gizmo
                // handle is engaged and viewportState.gizmoActive is not known
                // until drawGizmo() has run. Reading it beforehand would let a
                // click that grabs a translate handle also dig a hole under it.
                updateSculptGesture();
            }
        } else if (viewportState.width != 0 || viewportState.height != 0) {
            // Collapsed or tabbed away: stop claiming a size so the caller does
            // not keep a target alive for a panel nobody can see.
            viewportState.width  = 0;
            viewportState.height = 0;
        }

        ImGui::End();
    }

    bool ViewportPanel::consumeResize(uint32_t& outWidth, uint32_t& outHeight) {
        if (!resizePending) return false;

        resizePending = false;
        outWidth  = viewportState.width;
        outHeight = viewportState.height;
        return true;
    }

    bool ViewportPanel::consumeAssetDrop(std::string& outUri) {
        if (!dropPending) return false;

        dropPending = false;
        outUri = droppedUri;
        droppedUri.clear();
        return true;
    }

    bool ViewportPanel::consumeSculptDab(SculptDabRequest& outRequest) {
        if (!pendingDab.wanted) return false;

        outRequest = pendingDab;
        pendingDab = SculptDabRequest{};
        return true;
    }

    // ==========================================================================
    // THE SCULPT GESTURE
    //
    // Reads the drag and turns it into at most one dab per throttle interval.
    //
    // WHY THROTTLED RATHER THAN ONE DAB PER FRAME
    //
    // TerrainCanvas::sculpt() ACCUMULATES: each dab adds its falloff into the
    // persistent delta, which is what makes a held brush deepen the way a user
    // expects. That also means the depth reached by a gesture is proportional to
    // how many dabs it emitted -- so at 300 fps an unthrottled drag digs five
    // times deeper than the identical gesture at 60 fps, and the tool has a
    // different feel on every machine. Fixing the rate in SECONDS makes the
    // stroke a function of how long the user held the button, which is the thing
    // they are actually controlling.
    //
    // The ring is drawn in screen space at a fixed pixel radius rather than
    // projected from the brush's world radius. Projecting it properly needs the
    // hit point, which lives on the other side of a GPU raycast this panel
    // deliberately cannot do -- and a ring that is merely indicative is better
    // than a panel that has to know about CUDA to draw a circle.
    // ==========================================================================
    void ViewportPanel::updateSculptGesture() {
        if (!sculptMode || !sculptAvailable) return;
        if (!viewportState.hovered) return;

        // A gizmo handle under the cursor wins. Sculpting and manipulating are
        // both left-drag gestures, and the manipulator was there first.
        if (viewportState.gizmoActive) return;

        const ImGuiIO& io = ImGui::GetIO();

        // The ring follows the cursor whether or not the button is down, so the
        // tool is legible before it is used.
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImU32 ringColour = sculptBrush.subtract ? IM_COL32(235, 130, 110, 200)
                                                      : IM_COL32(120, 200, 255, 200);
        drawList->AddCircle(io.MousePos, 34.0f, ringColour, 48, 1.6f);
        drawList->AddCircle(io.MousePos, 34.0f * 0.35f, ringColour, 32, 1.0f);

        constexpr float kDabInterval = 1.0f / 45.0f;   // seconds

        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            // Reset on release, so the NEXT press stamps immediately instead of
            // waiting out whatever remained of the interval. A brush that
            // ignores a quick click feels broken.
            sinceLastDab = kDabInterval;
            return;
        }

        sinceLastDab += io.DeltaTime;
        if (sinceLastDab < kDabInterval) return;
        sinceLastDab = 0.0f;

        if (imageSize.x <= 0.0f || imageSize.y <= 0.0f) return;

        // Image-relative pixels -> NDC, y up. The consumer unprojects this, and
        // doing the conversion here is what keeps the image rect -- which only
        // this panel knows -- out of EditorApp.
        const float px = (io.MousePos.x - imageTopLeft.x) / imageSize.x;
        const float py = (io.MousePos.y - imageTopLeft.y) / imageSize.y;

        pendingDab.wanted   = true;
        pendingDab.ndcX     = px * 2.0f - 1.0f;
        pendingDab.ndcY     = 1.0f - py * 2.0f;
        pendingDab.radius   = sculptBrush.radius;
        pendingDab.strength = sculptBrush.subtract ? -sculptBrush.strength
                                                   :  sculptBrush.strength;
    }

    // ==========================================================================
    // DECORATION
    // ==========================================================================
    void ViewportPanel::drawPlaceholder(const ImVec2& topLeft, const ImVec2& size) {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 bottomRight(topLeft.x + size.x, topLeft.y + size.y);

        drawList->AddRectFilled(topLeft, bottomRight, IM_COL32(20, 22, 26, 255));

        // A faint grid so an unbound viewport still reads as a 3D surface rather
        // than a broken panel.
        constexpr float cell = 32.0f;
        const ImU32 gridColor = IM_COL32(255, 255, 255, 8);
        for (float x = topLeft.x + cell; x < bottomRight.x; x += cell) {
            drawList->AddLine(ImVec2(x, topLeft.y), ImVec2(x, bottomRight.y), gridColor);
        }
        for (float y = topLeft.y + cell; y < bottomRight.y; y += cell) {
            drawList->AddLine(ImVec2(topLeft.x, y), ImVec2(bottomRight.x, y), gridColor);
        }

        const char* label = "No render target bound";
        const ImVec2 labelSize = ImGui::CalcTextSize(label);
        drawList->AddText(ImVec2(topLeft.x + (size.x - labelSize.x) * 0.5f,
                                 topLeft.y + (size.y - labelSize.y) * 0.5f),
                          IM_COL32(110, 116, 124, 255), label);
    }

    void ViewportPanel::drawOverlay(const ImVec2& topLeft) {
        char line[128] = {};
        std::snprintf(line, sizeof(line), "%ux%u   %.0f FPS   %.2f m/s",
                      viewportState.width, viewportState.height,
                      static_cast<double>(ImGui::GetIO().Framerate),
                      static_cast<double>(flySpeed));

        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 padding(8.0f, 4.0f);
        const ImVec2 textSize = ImGui::CalcTextSize(line);
        const ImVec2 boxMin(topLeft.x + 10.0f, topLeft.y + 10.0f);
        const ImVec2 boxMax(boxMin.x + textSize.x + padding.x * 2.0f,
                            boxMin.y + textSize.y + padding.y * 2.0f);

        drawList->AddRectFilled(boxMin, boxMax, IM_COL32(10, 11, 13, 170), 3.0f);
        drawList->AddText(ImVec2(boxMin.x + padding.x, boxMin.y + padding.y),
                          IM_COL32(190, 196, 204, 255), line);
    }

#ifdef ENGINE_EDITOR
    // ==========================================================================
    // MANIPULATOR
    //
    // DirectXMath's row-vector, row-major-storage convention is the one ImGuizmo's
    // own vector and matrix maths uses -- translation at m[3][0..2], v' = v * M --
    // so no transpose belongs anywhere in here.
    //
    // The handedness does have to be converted, though; see toRightHanded() above
    // for why and for the proof that it costs nothing on screen.
    //
    // The result is written back per operation rather than wholesale. Decomposing
    // all three channels on every frame of a translate drag would re-derive the
    // Euler triple each time, and a rotation has many equivalent triples -- the
    // inspector's numbers would flip around while the object visibly did nothing.
    // ==========================================================================
    void ViewportPanel::drawGizmo(const XMMATRIX& view, const XMMATRIX& projection) {
        // The gesture has to be closed even when the handle disappears -- the
        // selection was cleared mid-drag, Play was entered, the panel lost its
        // target. Every early return below therefore goes through this rather
        // than leaving a transaction open on the history forever.
        const auto closeGesture = [this]() {
            if (gizmoWasUsing && undo && gizmoTargetUuid != 0) {
                undo->endGesture<core::transform>(gizmoTargetUuid);
            }
            gizmoWasUsing = false;
            gizmoTargetUuid = 0;
        };

        if (!scene || !scene->hasSelection() || !manipulationEnabled) {
            closeGesture();
            return;
        }

        auto* tf = scene->registry().try_get<core::transform>(scene->selection());
        if (!tf) {
            closeGesture();
            return;
        }

        // Captured before Manipulate() writes into the matrix: on the frame a
        // drag begins this is still the pre-drag transform, which is exactly
        // what an undo has to restore.
        const core::transform beforeThisFrame = *tf;

        ImGuizmo::SetOrthographic(false);
        ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());
        ImGuizmo::SetRect(imageTopLeft.x, imageTopLeft.y, imageSize.x, imageSize.y);

        // ----------------------------------------------------------------------
        // THE MATRIX THE MANIPULATOR SEES IS THE WORLD ONE.
        //
        // It used to be tf->getMatrix() -- the authored transform, handed over
        // as though it were world. On a mesh entity those are the same matrix
        // and it was right by accident. On a CSG node in an operator's slot they
        // differ by the parent's whole composed transform, so the gizmo sat at
        // the node's local offset while the GPU drew the shape at its composed
        // one, and the two drifted further apart with every operator nested
        // above it or moved beneath it.
        //
        // `parentFrame` is the composition the tree derived. Multiplying the
        // authored local by it here, and dividing it back out below, is the
        // round trip csgBounds.h documents affineInverse() as existing for.
        // ----------------------------------------------------------------------
        const XMMATRIX parentFrame = parentFrameOf(*scene, scene->selection());

        XMFLOAT4X4 viewMatrix, projectionMatrix, model;
        XMStoreFloat4x4(&viewMatrix, view);
        XMStoreFloat4x4(&projectionMatrix, projection);
        XMStoreFloat4x4(&model, XMMatrixMultiply(tf->getMatrix(), parentFrame));

        // The model matrix is deliberately NOT converted: it is world space, which
        // both conventions share, and ImGuizmo writes the drag result back into it.
        toRightHanded(viewMatrix, projectionMatrix);

        const auto operation = static_cast<ImGuizmo::OPERATION>(gizmoOperation);

        // Scale is always local -- ImGuizmo ignores MODE for it, because scaling
        // along world axes is not expressible as a TRS the transform could hold.
        //
        // Everything else follows the toggle, which now defaults to local. In
        // WORLD mode ImGuizmo reduces the model matrix to its translation
        // (ComputeContext), so the rotation rings are drawn -- and hit-tested --
        // on the world axes with the object's own orientation discarded. That is
        // correct behaviour for a world-space manipulator, but on a rotated
        // object the rings visibly disagree with the mesh, and aiming at the axis
        // you can see misses the ring that is actually there.
        const ImGuizmo::MODE mode =
            (localSpace || operation == ImGuizmo::SCALE) ? ImGuizmo::LOCAL : ImGuizmo::WORLD;

        float snapValues[3] = {};
        if (snapping) {
            const float step = (operation == ImGuizmo::ROTATE) ? rotateSnap
                             : (operation == ImGuizmo::SCALE)  ? scaleSnap
                                                               : translateSnap;
            snapValues[0] = snapValues[1] = snapValues[2] = step;
        }

        const bool manipulated = ImGuizmo::Manipulate(
            &viewMatrix._11,
            &projectionMatrix._11,
            operation,
            mode,
            &model._11,
            nullptr,
            snapping ? snapValues : nullptr);

        // Reported whether or not anything moved: merely hovering a handle has to
        // suppress the camera, or the click that grabs an arrow also starts an
        // orbit.
        viewportState.gizmoActive = ImGuizmo::IsOver() || ImGuizmo::IsUsing();

        // ----------------------------------------------------------------------
        // ONE DRAG, ONE UNDO ENTRY
        //
        // ImGuizmo reports a new matrix on every frame a handle is held, exactly
        // as a Dear ImGui slider reports a new value -- and for the same reason,
        // recording each of them would make Ctrl+Z replay the drag frame by
        // frame instead of undoing it. So the transaction is opened on the edge
        // where IsUsing() first goes true, carrying the transform as it was
        // *before* Manipulate() ran this frame, and closed on the edge back to
        // false, where the history reads off where the drag ended.
        //
        // ImGuizmo offers no callbacks for either edge; tracking IsUsing()
        // across frames is what there is.
        // ----------------------------------------------------------------------
        const bool usingNow = ImGuizmo::IsUsing();

        if (usingNow && !gizmoWasUsing && undo) {
            gizmoTargetUuid = undo->uuidOf(scene->selection());
            if (gizmoTargetUuid != 0) {
                const char* label = (gizmoOperation == kGizmoRotate) ? "Rotate"
                                  : (gizmoOperation == kGizmoScale)  ? "Scale"
                                                                     : "Move";
                undo->beginGesture<core::transform>(gizmoTargetUuid, beforeThisFrame, label);
            }
        } else if (!usingNow && gizmoWasUsing) {
            closeGesture();
        }

        gizmoWasUsing = usingNow;

        if (!manipulated) return;

        // ----------------------------------------------------------------------
        // WORLD BACK TO LOCAL.
        //
        //     newLocal = newWorld * inverse(parentFrame)
        //
        // Row-vector convention, so the parent's inverse goes on the RIGHT --
        // the mirror of the multiply above. On a root or a non-node the parent
        // frame is identity and this is the identity operation, which is why
        // there is no branch here: the case that used to be the only case is
        // now the degenerate one.
        XMVECTOR parentDeterminant{};
        const XMMATRIX parentInverse = XMMatrixInverse(&parentDeterminant, parentFrame);

        if (XMVectorGetX(XMVectorAbs(parentDeterminant)) < 1e-12f) {
            // A parent operator scaled flat on some axis. The node still has a
            // position but no invertible frame to express it in, so the drag is
            // dropped rather than resolved into NaNs -- which would propagate
            // into the bounds and out to every chunk the node touches.
            return;
        }

        const XMMATRIX localMatrix = XMMatrixMultiply(XMLoadFloat4x4(&model), parentInverse);

        XMVECTOR scale, rotation, translation;
        if (!XMMatrixDecompose(&scale, &rotation, &translation, localMatrix)) {
            // Only reachable if the matrix became singular, which a gizmo drag
            // can do by scaling an axis to zero. Dropping the frame leaves the
            // last good transform in place rather than writing NaNs into it.
            return;
        }

        switch (operation) {
        case ImGuizmo::ROTATE:
            // Not ImGuizmo::DecomposeMatrixToComponents: that helper composes as
            // Rx * Ry * Rz, while core::transform is Rz * Rx * Ry. Going through
            // the transform's own inverse is what keeps the two in agreement.
            tf->setRotationFromQuaternion(rotation);
            break;
        case ImGuizmo::SCALE:
            XMStoreFloat3(&tf->scale, scale);
            break;
        default:
            XMStoreFloat3(&tf->position, translation);
            break;
        }

        tf->currentMatrix = tf->getMatrix();
        scene->markDirty();
    }

#endif // ENGINE_EDITOR

    // ==========================================================================
    // VIEWPORT TOOLBAR
    //
    // Drawn as a child window pinned inside the image rather than as a separate
    // dock panel, so the controls are where the hands already are. It has to be a
    // real ImGui window and not a draw-list overlay: these are buttons, and they
    // must take the click away from the viewport underneath them -- otherwise
    // pressing "Rotate" would also start an orbit.
    //
    // The view mode selector leads the row, and deliberately sits OUTSIDE the
    // ENGINE_EDITOR guard that wraps the manipulator: what the viewport draws is
    // not an authoring gesture, and a build without ImGuizmo should still be able
    // to inspect its own G-buffer.
    // ==========================================================================
    void ViewportPanel::drawViewportToolbar() {
        ImGui::SetCursorScreenPos(ImVec2(imageTopLeft.x + 10.0f, imageTopLeft.y + 40.0f));

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.04f, 0.045f, 0.05f, 0.78f));

        const float buttonHeight = ImGui::GetFrameHeight();
        const bool open = ImGui::BeginChild("##viewportToolbar",
                                            ImVec2(0.0f, buttonHeight + 12.0f),
                                            ImGuiChildFlags_AutoResizeX | ImGuiChildFlags_Border,
                                            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (open) {
            drawViewModeCombo();

#ifdef ENGINE_EDITOR
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();

            const auto modeButton = [this](const char* label, int operation, const char* tooltip) {
                const bool active = (gizmoOperation == operation);
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                }
                if (ImGui::Button(label)) {
                    gizmoOperation = operation;
                }
                if (active) ImGui::PopStyleColor();

                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tooltip);
                ImGui::SameLine();
            };

            modeButton("Move",   kGizmoTranslate, "Translate  (W)");
            modeButton("Rotate", kGizmoRotate,    "Rotate  (E)");
            modeButton("Scale",  kGizmoScale,     "Scale  (R)");

            ImGui::TextDisabled("|");
            ImGui::SameLine();

            // Scale is meaningless in world space -- ImGuizmo ignores the flag and
            // always manipulates local axes -- so the toggle is disabled there
            // rather than silently doing nothing.
            ImGui::BeginDisabled(gizmoOperation == kGizmoScale);
            if (ImGui::Button(localSpace ? "Local" : "World")) {
                localSpace = !localSpace;
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Manipulate in local or world axes  (X)");

            ImGui::SameLine();
            ImGui::Checkbox("Snap", &snapping);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Snap to increments  (V)");

            // --- Sculpt ---------------------------------------------------
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();

            // Disabled rather than hidden when there is no canvas. A tool that
            // vanishes leaves the user wondering whether the build has it; one
            // that is greyed out with a reason attached answers the question.
            ImGui::BeginDisabled(!sculptAvailable);

            if (sculptMode) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
            }
            if (ImGui::Button("Sculpt")) {
                sculptMode = !sculptMode;
            }
            if (sculptMode) ImGui::PopStyleColor();

            ImGui::EndDisabled();

            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(sculptAvailable
                    ? "Sculpt the terrain canvas. Left-drag raises, Subtract digs."
                    : "No terrain canvas in this world -- nothing to sculpt.");
            }

            if (sculptMode && sculptAvailable) {
                ImGui::SameLine();
                ImGui::SetNextItemWidth(110.0f);
                ImGui::DragFloat("##brushRadius", &sculptBrush.radius,
                                 0.5f, 1.0f, 500.0f, "R %.0f m");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Brush radius, metres");

                ImGui::SameLine();
                ImGui::SetNextItemWidth(110.0f);
                ImGui::DragFloat("##brushStrength", &sculptBrush.strength,
                                 0.05f, 0.05f, 40.0f, "S %.2f m");
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Metres per dab at the centre. Dabs accumulate "
                                      "while the button is held.");
                }

                ImGui::SameLine();
                if (ImGui::Button(sculptBrush.subtract ? "Subtract" : "Add")) {
                    sculptBrush.subtract = !sculptBrush.subtract;
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Raise or lower the ground");
            }

            // The W/E/R keys used to be tested here, with their own copy of the
            // "not while typing, not while flying" gate. They are entries in
            // EditorShortcuts' table now: the gate is stated once, applies to
            // every viewport-scoped binding rather than to the three that
            // remembered it, and the answer to "what is bound to R?" is in one
            // file.
#endif // ENGINE_EDITOR
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    // ==========================================================================
    // VIEW MODE
    //
    // The engine's own enum drives the combo directly -- the labels come from
    // kViewportRenderModeNames, which lives next to the enum in renderContracts.h
    // precisely so a mode added there cannot be missing here.
    //
    // The width is pinned because the entries have very different lengths, and a
    // combo that resized itself between "Lit" and "Wireframe" would shuffle the
    // gizmo buttons sideways every time the mode changed.
    // ==========================================================================
    void ViewportPanel::drawViewModeCombo() {
        const auto current = static_cast<size_t>(viewMode);
        const char* label = renderer::kViewportRenderModeNames[current];

        ImGui::SetNextItemWidth(110.0f);
        if (ImGui::BeginCombo("##viewMode", label)) {
            for (size_t i = 0; i < static_cast<size_t>(renderer::ViewportRenderMode::Count); ++i) {
                const bool selected = (i == current);
                if (ImGui::Selectable(renderer::kViewportRenderModeNames[i], selected)) {
                    viewMode = static_cast<renderer::ViewportRenderMode>(i);
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("View mode: lit, wireframe, or a single G-buffer channel");
        }
    }
}
