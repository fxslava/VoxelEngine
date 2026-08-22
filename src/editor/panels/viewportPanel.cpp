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

    }

    static_assert(kGizmoTranslate == ImGuizmo::TRANSLATE, "ImGuizmo::TRANSLATE changed; update kGizmoTranslate");
    static_assert(kGizmoRotate    == ImGuizmo::ROTATE,    "ImGuizmo::ROTATE changed; update kGizmoRotate");
    static_assert(kGizmoScale     == ImGuizmo::SCALE,     "ImGuizmo::SCALE changed; update kGizmoScale");

#ifdef ENGINE_EDITOR

    static void toRightHanded(XMFLOAT4X4& view, XMFLOAT4X4& projection) {
        view._13 = -view._13;
        view._23 = -view._23;
        view._33 = -view._33;
        view._43 = -view._43;

        projection._31 = -projection._31;
        projection._32 = -projection._32;
        projection._33 = -projection._33;
        projection._34 = -projection._34;
    }
#endif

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
                    drawPlaceholder(imageTopLeft, imageSize);
                    ImGui::Dummy(imageSize);
                }

                viewportState.hovered = ImGui::IsItemHovered();

                if (ImGui::BeginDragDropTarget()) {
                    const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(kAssetDragDropId);
                    if (payload && payload->Data != nullptr && payload->DataSize > 0) {
                        droppedUri  = static_cast<const char*>(payload->Data);
                        dropPending = true;
                    }
                    ImGui::EndDragDropTarget();
                }

                drawOverlay(imageTopLeft);

                if (viewMode == renderer::ViewportRenderMode::PageLod) {
                    debug::drawCascadeLegend(imageTopLeft, imageSize, debugMaxLod,
                                             "cascade requested   |   black = no page");
                } else if (viewMode == renderer::ViewportRenderMode::SpikeHoles) {
                    debug::drawCascadeLegend(imageTopLeft, imageSize, debugMaxLod,
                                             "spike cascade   |   black = sky, muted = resident");
                }

                drawViewportToolbar();

#ifdef ENGINE_EDITOR
                drawGizmo(view, projection);
#else

                (void)view;
                (void)projection;
#endif

                updateSculptGesture();
            }
        } else if (viewportState.width != 0 || viewportState.height != 0) {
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

    void ViewportPanel::updateSculptGesture() {
        if (!sculptMode || !sculptAvailable) return;
        if (!viewportState.hovered) return;

        if (viewportState.gizmoActive) return;

        const ImGuiIO& io = ImGui::GetIO();

        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImU32 ringColour = sculptBrush.subtract ? IM_COL32(235, 130, 110, 200)
                                                      : IM_COL32(120, 200, 255, 200);
        drawList->AddCircle(io.MousePos, 34.0f, ringColour, 48, 1.6f);
        drawList->AddCircle(io.MousePos, 34.0f * 0.35f, ringColour, 32, 1.0f);

        constexpr float kDabInterval = 1.0f / 45.0f;

        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            sinceLastDab = kDabInterval;
            return;
        }

        sinceLastDab += io.DeltaTime;
        if (sinceLastDab < kDabInterval) return;
        sinceLastDab = 0.0f;

        if (imageSize.x <= 0.0f || imageSize.y <= 0.0f) return;

        const float px = (io.MousePos.x - imageTopLeft.x) / imageSize.x;
        const float py = (io.MousePos.y - imageTopLeft.y) / imageSize.y;

        pendingDab.wanted   = true;
        pendingDab.ndcX     = px * 2.0f - 1.0f;
        pendingDab.ndcY     = 1.0f - py * 2.0f;
        pendingDab.radius   = sculptBrush.radius;
        pendingDab.strength = sculptBrush.subtract ? -sculptBrush.strength
                                                   :  sculptBrush.strength;
    }

    void ViewportPanel::drawPlaceholder(const ImVec2& topLeft, const ImVec2& size) {
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImVec2 bottomRight(topLeft.x + size.x, topLeft.y + size.y);

        drawList->AddRectFilled(topLeft, bottomRight, IM_COL32(20, 22, 26, 255));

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

    void ViewportPanel::drawGizmo(const XMMATRIX& view, const XMMATRIX& projection) {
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

        const core::transform beforeThisFrame = *tf;

        ImGuizmo::SetOrthographic(false);
        ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());
        ImGuizmo::SetRect(imageTopLeft.x, imageTopLeft.y, imageSize.x, imageSize.y);

        const XMMATRIX parentFrame = parentFrameOf(*scene, scene->selection());

        XMFLOAT4X4 viewMatrix, projectionMatrix, model;
        XMStoreFloat4x4(&viewMatrix, view);
        XMStoreFloat4x4(&projectionMatrix, projection);
        XMStoreFloat4x4(&model, XMMatrixMultiply(tf->getMatrix(), parentFrame));

        toRightHanded(viewMatrix, projectionMatrix);

        const auto operation = static_cast<ImGuizmo::OPERATION>(gizmoOperation);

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

        viewportState.gizmoActive = ImGuizmo::IsOver() || ImGuizmo::IsUsing();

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

        XMVECTOR parentDeterminant{};
        const XMMATRIX parentInverse = XMMatrixInverse(&parentDeterminant, parentFrame);

        if (XMVectorGetX(XMVectorAbs(parentDeterminant)) < 1e-12f) {
            return;
        }

        const XMMATRIX localMatrix = XMMatrixMultiply(XMLoadFloat4x4(&model), parentInverse);

        XMVECTOR scale, rotation, translation;
        if (!XMMatrixDecompose(&scale, &rotation, &translation, localMatrix)) {
            return;
        }

        switch (operation) {
        case ImGuizmo::ROTATE:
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

#endif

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

            ImGui::BeginDisabled(gizmoOperation == kGizmoScale);
            if (ImGui::Button(localSpace ? "Local" : "World")) {
                localSpace = !localSpace;
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Manipulate in local or world axes  (X)");

            ImGui::SameLine();
            ImGui::Checkbox("Snap", &snapping);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Snap to increments  (V)");

            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();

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

#endif
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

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
