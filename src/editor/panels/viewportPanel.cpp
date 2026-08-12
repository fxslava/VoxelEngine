#include "editor/panels/viewportPanel.h"

#include "editor/editorScene.h"
#include "editor/panels/assetBrowser.h"
#include "scene/transform.h"

#include <ImGuizmo.h>

#include <cmath>
#include <cstdio>

using namespace DirectX;

namespace editor {

    // ImGuizmo's composite operations, asserted against the header's default so
    // the two cannot drift apart. They are spelled as literals there to keep
    // ImGuizmo.h -- which drags in imgui_internal.h -- out of every translation
    // unit that merely wants the viewport's size.
    static_assert(ImGuizmo::TRANSLATE == 7, "ImGuizmo::TRANSLATE changed; update ViewportPanel::gizmoOperation's default");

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

#ifdef ENGINE_EDITOR
                // Toolbar before the manipulator, so a mode change applies on the
                // frame it is clicked rather than the next one -- and so that the
                // toolbar's buttons are already submitted when ImGuizmo tests
                // CanActivate(), which refuses to grab a handle while an ImGui
                // item is hovered. Clicking "Rotate" therefore cannot also grab
                // whatever handle happens to sit under the button.
                drawGizmoToolbar();

                drawGizmo(view, projection);
#else
                // No manipulator without the authoring surface, so the camera
                // this frame was rendered with has no second reader.
                (void)view;
                (void)projection;
#endif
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
        if (!scene || !scene->hasSelection() || !manipulationEnabled) return;

        auto* tf = scene->registry().try_get<core::transform>(scene->selection());
        if (!tf) return;

        ImGuizmo::SetOrthographic(false);
        ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());
        ImGuizmo::SetRect(imageTopLeft.x, imageTopLeft.y, imageSize.x, imageSize.y);

        XMFLOAT4X4 viewMatrix, projectionMatrix, model;
        XMStoreFloat4x4(&viewMatrix, view);
        XMStoreFloat4x4(&projectionMatrix, projection);
        XMStoreFloat4x4(&model, tf->getMatrix());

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

        if (!manipulated) return;

        XMVECTOR scale, rotation, translation;
        if (!XMMatrixDecompose(&scale, &rotation, &translation, XMLoadFloat4x4(&model))) {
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

    // ==========================================================================
    // GIZMO TOOLBAR
    //
    // Drawn as a child window pinned inside the image rather than as a separate
    // dock panel, so the mode is where the hands already are. It has to be a real
    // ImGui window and not a draw-list overlay: these are buttons, and they must
    // take the click away from the viewport underneath them -- otherwise pressing
    // "Rotate" would also start an orbit.
    // ==========================================================================
    void ViewportPanel::drawGizmoToolbar() {
        constexpr int kTranslate = ImGuizmo::TRANSLATE;
        constexpr int kRotate    = ImGuizmo::ROTATE;
        constexpr int kScale     = ImGuizmo::SCALE;

        ImGui::SetCursorScreenPos(ImVec2(imageTopLeft.x + 10.0f, imageTopLeft.y + 40.0f));

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.04f, 0.045f, 0.05f, 0.78f));

        const float buttonHeight = ImGui::GetFrameHeight();
        const bool open = ImGui::BeginChild("##gizmoToolbar",
                                            ImVec2(0.0f, buttonHeight + 12.0f),
                                            ImGuiChildFlags_AutoResizeX | ImGuiChildFlags_Border,
                                            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar();

        if (open) {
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

            modeButton("Move",   kTranslate, "Translate  (W)");
            modeButton("Rotate", kRotate,    "Rotate  (E)");
            modeButton("Scale",  kScale,     "Scale  (R)");

            ImGui::TextDisabled("|");
            ImGui::SameLine();

            // Scale is meaningless in world space -- ImGuizmo ignores the flag and
            // always manipulates local axes -- so the toggle is disabled there
            // rather than silently doing nothing.
            ImGui::BeginDisabled(gizmoOperation == kScale);
            if (ImGui::Button(localSpace ? "Local" : "World")) {
                localSpace = !localSpace;
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Manipulate in local or world axes");

            ImGui::SameLine();
            ImGui::Checkbox("Snap", &snapping);
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();

        // Keyboard shortcuts, only while the panel has focus and no text field is
        // taking the keys -- and never while the right button is held, because
        // that is fly mode and W/E are movement then, not gizmo modes. Same rule
        // Unity uses, and without it flying forward silently switches the
        // manipulator out from under the user.
        if (viewportState.focused &&
            !ImGui::GetIO().WantTextInput &&
            !ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
            if (ImGui::IsKeyPressed(ImGuiKey_W)) gizmoOperation = kTranslate;
            if (ImGui::IsKeyPressed(ImGuiKey_E)) gizmoOperation = kRotate;
            if (ImGui::IsKeyPressed(ImGuiKey_R)) gizmoOperation = kScale;
        }
    }
#endif // ENGINE_EDITOR
}
