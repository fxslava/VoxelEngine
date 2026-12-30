#include "editor/panels/viewportPanel.h"
#include "editor/input/fieldReplay.h"

#include "editor/commands/editorUndo.h"
#include "compute/svo/csgTree.h"
#include "editor/editorScene.h"
#include "editor/fileDialog.h"
#include "editor/terrainContact.h"
#include "editor/input/cameraPreference.h"
#include "editor/panels/assetBrowser.h"
#include "scene/transform.h"
#include "editor/panels/debugOverlays.h"
#include "editor/panels/modelSelection.h"
#include "editor/panels/splineEditor.h"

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

                viewportState.hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_NoNavOverride);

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
                }

                drawViewportToolbar();

#ifdef ENGINE_EDITOR
                if (!pickMode && scene && scene->hasSelection()) {
                    scene->refreshCsgTree();
                    drawModelSelection(*scene,view*projection,imageTopLeft,imageSize);
                }
                if(editMode()==Mode::Parameters && !parameters.dragging() && scene && brushes) {
                    if(!scene->hasSelection()) brushes->selectObject();
                    else if(splines && scene->registry().all_of<core::VoxelSplineComponent>(scene->selection())) {
                        brushes->selectObject();
                        splines->editSelected();
                    }
                }
                if (splines) {
                    // Own the release/cancel frame as well, including Escape.
                    viewportState.gizmoActive = splines->dragging();
                    if (pickMode || !manipulationEnabled) splines->finish();
                    else splines->overlay(view * projection, imageTopLeft, imageSize, viewportState.hovered,
                                          snapping?translateSnap:0.f,snapping?rotateSnap:0.f);
                }
#ifdef VOXEL_DX12_ONLY
                if(scene && undo && (editMode()==Mode::Parameters || parameters.dragging())) {
                    if(pickMode || !manipulationEnabled) parameters.cancel(*scene);
                    else viewportState.gizmoActive |= parameters.draw(*scene,*undo,view*projection,
                        imageTopLeft,imageSize,viewportState.hovered && !sectionGizmo.dragging() &&
                        !boxGizmo.dragging() && brushes && brushes->canSwitch() &&
                        !(keys && (keys->strokeDown() || keys->modalActive())),
                        localSpace,snapping?translateSnap:0.f);
                }
                const auto& inspection=core::fields::overlay();
                const bool canInspect=!pickMode && !manipulating() && !viewportState.gizmoActive && !(splines && splines->active()) &&
                    scene && !scene->fileBusy();
                const bool allow=viewportState.hovered && !(keys && (keys->strokeDown() || keys->modalActive())) &&
                    (!brushes || brushes->canSwitch());
                if (inspection.box.enabled && canInspect)
                    viewportState.gizmoActive |= boxGizmo.draw(view,projection,imageTopLeft,imageSize,
                                                              allow && !sectionGizmo.dragging(),
                                                              inspection.section ? sectionGizmo.direction() : ImVec2{});
                else boxGizmo.reset();
                if (inspection.section && canInspect)
                    viewportState.gizmoActive |= sectionGizmo.draw(view,projection,imageTopLeft,imageSize,
                                                                  allow && !viewportState.gizmoActive);
                else sectionGizmo.reset();
#endif
                // A captured spline must keep receiving Manipulate every frame,
                // including mouse-up. Only competing owners skip this pass.
                if (!viewportState.gizmoActive || (splines && splines->dragging()))
                    drawGizmo(view, projection);
#else

                (void)view;
                (void)projection;
#endif


                updatePickGesture();
                drawPickMarker();
                drawSvoCursor(view, projection);
            }
        } else if (viewportState.width != 0 || viewportState.height != 0) {
            viewportState.width  = 0;
            viewportState.height = 0;
        }

#ifdef VOXEL_DX12_ONLY
        if (!viewportState.isVisible()) { sectionGizmo.reset(); boxGizmo.reset(); }
#endif
#ifdef ENGINE_EDITOR
        if(!viewportState.isVisible()) {
            if(scene && undo && parameters.dragging()) {
                // A tab switch can hide the image mid-gesture. Keep the
                // original projection until the button is released.
                scene->refreshCsgTree();
                parameters.draw(*scene,*undo,view*projection,imageTopLeft,{0,0},false,localSpace,0);
            }
            if(splines && splines->dragging()) splines->cancelDrag();
            if(gizmoWasUsing) {
                if(undo && gizmoTargetUuid)
                    undo->cancelInteraction(EditorUndo::interactionKey<core::transform>(gizmoTargetUuid));
                gizmoWasUsing=false;
                gizmoTargetUuid=0;
                ImGuizmo::Enable(false);
                ImGuizmo::Enable(true);
            }
        }
#endif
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

    bool ViewportPanel::consumeTraceRequest(TraceUiRequest& outRequest) {
        if (traceRequest.kind == TraceUiRequest::Kind::None) return false;

        outRequest   = traceRequest;
        traceRequest = TraceUiRequest{};
        return true;
    }

    bool ViewportPanel::consumePickRequest(float& outNdcX, float& outNdcY) {
        if (!pickPending) return false;

        pickPending = false;
        outNdcX = pickNdcX;
        outNdcY = pickNdcY;
        return true;
    }

    void ViewportPanel::updatePickGesture() {
        if (!pickMode || !viewportState.hovered || viewportState.gizmoActive) return;
        if (imageSize.x <= 0.0f || imageSize.y <= 0.0f) return;

        const ImGuiIO& io = ImGui::GetIO();

        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImU32 colour = IM_COL32(255, 210, 90, 220);
        drawList->AddLine(ImVec2(io.MousePos.x - 12.0f, io.MousePos.y),
                          ImVec2(io.MousePos.x + 12.0f, io.MousePos.y), colour, 1.2f);
        drawList->AddLine(ImVec2(io.MousePos.x, io.MousePos.y - 12.0f),
                          ImVec2(io.MousePos.x, io.MousePos.y + 12.0f), colour, 1.2f);
    }

    void ViewportPanel::pickAtPointer() {
        if (!pickMode || !viewportState.hovered || !viewportState.isVisible()) return;
        const auto& io = ImGui::GetIO();

        // Pixel centre of the pixel under the cursor, matching the CLI path exactly -- a
        // pick that named the pixel corner would fire a different ray to --pick-pixel.
        const float px = std::floor(io.MousePos.x - imageTopLeft.x) + 0.5f;
        const float py = std::floor(io.MousePos.y - imageTopLeft.y) + 0.5f;

        pickNdcX = (px / imageSize.x) * 2.0f - 1.0f;
        pickNdcY = 1.0f - (py / imageSize.y) * 2.0f;
        pickPending = true;

        setPickMarker(pickNdcX, pickNdcY);
    }

    void ViewportPanel::drawSvoCursor(const XMMATRIX& view, const XMMATRIX& projection) {
        if (!cursorBox.active) return;

        // 1 has geometry, 2 has density but nothing drawable, 3 measured empty, 0 nothing.
        static constexpr ImU32 kTints[4] = {
            IM_COL32(235, 90,  90,  255),
            IM_COL32(110, 235, 130, 255),
            IM_COL32(255, 195, 80,  255),
            IM_COL32(150, 155, 165, 255),
        };
        const ImU32 colour = kTints[cursorBox.tint < 4 ? cursorBox.tint : 0];

        // Only the label. The wireframe is drawn by CursorBoxPass, inside the image, where
        // the depth buffer can hide the edges the scene is standing in front of.
        debug::drawBoxLabel(imageTopLeft, imageSize,
                            XMMatrixMultiply(view, projection),
                            XMFLOAT3(cursorBox.min[0], cursorBox.min[1], cursorBox.min[2]),
                            XMFLOAT3(cursorBox.max[0], cursorBox.max[1], cursorBox.max[2]),
                            colour, cursorBox.label.c_str());
    }

    void ViewportPanel::drawPickMarker() {
        if (!pickMarkerSet || imageSize.x <= 0.0f || imageSize.y <= 0.0f) return;

        const float x = imageTopLeft.x + (pickMarkerX * 0.5f + 0.5f) * imageSize.x;
        const float y = imageTopLeft.y + (0.5f - pickMarkerY * 0.5f) * imageSize.y;

        ImDrawList* drawList = ImGui::GetWindowDrawList();
        drawList->AddCircle(ImVec2(x, y), 9.0f, IM_COL32(255, 80, 80, 235), 24, 2.0f);
        drawList->AddCircleFilled(ImVec2(x, y), 2.5f, IM_COL32(255, 80, 80, 255));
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

        // A badge, not a line in the box above: forgetting a trace is recording costs a
        // multi-gigabyte file, and forgetting a replay owns the camera reads as the
        // viewport ignoring the mouse.
        char badge[128] = {};
        ImU32 badgeColour = 0;

        if (traceStatus.recording) {
            std::snprintf(badge, sizeof(badge), "REC  %llu frames",
                          static_cast<unsigned long long>(traceStatus.framesWritten));
            badgeColour = IM_COL32(196, 54, 54, 210);
        } else if (traceStatus.replayLoaded && traceStatus.replayHasCamera) {
            std::snprintf(badge, sizeof(badge), "REPLAY  %llu / %llu%s",
                          static_cast<unsigned long long>(traceStatus.replayFrame + 1),
                          static_cast<unsigned long long>(traceStatus.replayFrames),
                          traceStatus.replayPlaying ? "" : "  (paused)");
            badgeColour = IM_COL32(52, 106, 168, 210);
        }

        if (badgeColour == 0) return;

        const ImVec2 badgeSize = ImGui::CalcTextSize(badge);
        const ImVec2 badgeMin(boxMax.x + 8.0f, boxMin.y);
        const ImVec2 badgeMax(badgeMin.x + badgeSize.x + padding.x * 2.0f,
                              badgeMin.y + badgeSize.y + padding.y * 2.0f);

        drawList->AddRectFilled(badgeMin, badgeMax, badgeColour, 3.0f);
        drawList->AddText(ImVec2(badgeMin.x + padding.x, badgeMin.y + padding.y),
                          IM_COL32(245, 245, 245, 255), badge);
    }

    ImVec2 ViewportPanel::splineTangentHandle() const {
        return splines ? splines->tangentHandle() : ImVec2{};
    }

    ImVec2 ViewportPanel::splineScalarHandle(unsigned index) const {
        return splines ? splines->scalarHandle(index) : ImVec2{};
    }

#ifdef ENGINE_EDITOR

    bool ViewportPanel::prepareBrush() {
        if(manipulating() || (splines && splines->dragging())) return false;
#ifdef VOXEL_DX12_ONLY
        if(boxGizmo.dragging() || sectionGizmo.dragging()) return false;
#endif
        if(splines && splines->active()) splines->finish();
        pickMode=false;
        return true;
    }

    void ViewportPanel::inspectWorld() {
        workspace.inspect(DetailsKind::Object);
#ifdef VOXEL_DX12_ONLY
        core::fields::overlay().selected=0;
#endif
    }

    void ViewportPanel::clearPrimary() {
        if(brushes && !brushes->canSwitch()) return;
        if(!prepareBrush()) return;
        const auto& choice=workspace.selection;
        if(brushes) {
            if(choice.sculpt && choice.sculpt==brushes->targets.get(brushes->palette.voxel).id)
                brushes->disable(false);
#ifdef VOXEL_DX12_ONLY
            if(brushes->painting() || (choice.field && choice.field==brushes->paint.target)) {
                setFieldMode(false);
                brushes->paint.target=0;
            }
#endif
            brushes->selectObject();
        }
        if(scene) scene->clearSelection();
        inspectWorld();
    }

    void ViewportPanel::switchMode(Mode mode,int op) {
        if(!brushes || !brushes->canSwitch() || manipulating() || (keys && (keys->strokeDown() || keys->modalActive()))) return;
#ifdef VOXEL_DX12_ONLY
        if(sectionGizmo.dragging() || boxGizmo.dragging()) return;
#endif
        if(splines && splines->dragging()) return;
        if(splines) splines->finish();
        pickMode=false;
        if(mode==Mode::Parameters) {
            if(!scene || !scene->hasSelection() || scene->locked(scene->selection())) {
                if(scene) scene->setDiagnostic("Select an unlocked procedural shape to edit its parameters.");
                return;
            }
            scene->refreshCsgTree();
            const auto* node=scene->csgTree().find(scene->uuidOf(scene->selection()));
            if(!node || !node->isPrimitive || !node->effectiveEnabled) {
                scene->setDiagnostic("Select the enabled shape inside its layer in the World Outliner.");
                return;
            }
            brushes->selectParameters();
            inspectWorld();
            showDetails=true;
        } else if(mode==Mode::Placer) {
            brushes->selectPlacer();
            revealPlacer=placerOpen=true;
        } else if(mode==Mode::Transform) {
            brushes->selectTransform(op);
        } else {
            brushes->selectObject();
        }
        workspace.focusViewport=true;
    }

    void ViewportPanel::drawGizmo(const XMMATRIX& view, const XMMATRIX& projection) {
        const auto closeGesture = [this]() {
            if (gizmoWasUsing && undo && gizmoTargetUuid != 0) {
                undo->endGesture<core::transform>(gizmoTargetUuid);
            }
            gizmoWasUsing = false;
            gizmoTargetUuid = 0;
        };

        const auto& io=ImGui::GetIO();
        if(gizmoWasUsing && (io.AppFocusLost || ImGui::IsKeyPressed(ImGuiKey_Escape,false))) {
            if(undo && gizmoTargetUuid)
                undo->cancelInteraction(EditorUndo::interactionKey<core::transform>(gizmoTargetUuid));
            gizmoTargetUuid=0;
            gizmoWasUsing=false;
            cancellingGizmo=true;
            ImGuizmo::Enable(false);
            ImGuizmo::Enable(true);
        }
        if(cancellingGizmo) {
            cancellingGizmo=io.MouseDown[0];
            viewportState.gizmoActive=true;
            return;
        }
        using Owner=BrushManager::Owner;
        const auto owner=BrushManager::pointer(gizmoWasUsing || (splines && splines->dragging()),
            (keys && (keys->strokeDown() || keys->modalActive())) || (brushes && !brushes->canSwitch()),
            io.MouseDown[1] || io.MouseDown[2],
            io.AppFocusLost || io.WantTextInput || ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup) ||
            (io.MouseDown[0] && (!viewportState.hovered || !ImGui::IsMouseClicked(0))));
        if(owner!=Owner::Free && owner!=Owner::Manipulator) return;
        if ((editMode()!=Mode::Transform && !(splines && splines->active())) ||
            pickMode || !scene || !scene->hasSelection() || !manipulationEnabled ||
            scene->fileBusy() || scene->locked(scene->selection())) {
            closeGesture();
            return;
        }

        ImGuizmo::SetOrthographic(false);
        ImGuizmo::SetDrawlist(ImGui::GetWindowDrawList());
        ImGuizmo::SetRect(imageTopLeft.x, imageTopLeft.y, imageSize.x, imageSize.y);
        XMFLOAT4X4 viewMatrix, projectionMatrix;
        XMStoreFloat4x4(&viewMatrix, view);
        XMStoreFloat4x4(&projectionMatrix, projection);
        toRightHanded(viewMatrix, projectionMatrix);

        if (splines && splines->active()) {
            closeGesture();
            splines->translate(viewMatrix, projectionMatrix, viewportState.hovered, localSpace,
                               snapping ? translateSnap : 0.f);
            viewportState.gizmoActive |= splines->dragging();
            return;
        }

        // A modified selection click must also work over a coincident axis
        // handle. Resolve the current bindings before ImGuizmo takes the drag.
        if (!gizmoWasUsing && !isSculptMode() && viewportState.hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            const auto chord=ImGuiKey_MouseLeft | ImGui::GetIO().KeyMods;
            for (auto id : {"Model.Toggle","Model.Cycle"}) {
                const auto* cmd=keys->find(id);
                if (cmd && std::find(cmd->bindings.begin(),cmd->bindings.end(),chord)!=cmd->bindings.end()) return;
            }
        }
        const auto id=scene->uuidOf(scene->selection());
        const auto& tree=scene->csgTree();
        if (const auto* node=tree.find(id); node && (!node->effectiveEnabled || node->isLayer)) {
            closeGesture();
            return;
        }
        if (gizmoWasUsing && id!=gizmoTargetUuid) closeGesture();
        auto* tf = scene->registry().try_get<core::transform>(scene->selection());
        if (!tf) {
            closeGesture();
            return;
        }

        const core::transform beforeThisFrame = *tf;

        const XMMATRIX parentFrame = parentFrameOf(*scene, scene->selection());

        XMFLOAT4X4 model;
        const auto* resolved=tree.globalTransform(id);
        const auto world=resolved ? compute::svo::affineToMatrix(resolved->objectToWorld)
                                  : XMMatrixMultiply(tf->getMatrix(),parentFrame);
        XMStoreFloat4x4(&model,world);

        const int gizmoOperation=this->operation();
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

        viewportState.gizmoActive = gizmoWasUsing || ImGuizmo::IsUsing() ||
            (io.MouseDown[0] && ImGuizmo::IsOver());

        const bool usingNow = ImGuizmo::IsUsing();

        if (usingNow && !gizmoWasUsing && undo) {
            if(brushes) brushes->objectHistory=true;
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
        if (operation==ImGuizmo::TRANSLATE) {
            translation=localMatrix.r[3];
        } else if (!XMMatrixDecompose(&scale, &rotation, &translation, localMatrix)) {
            scene->setDiagnostic("This transform would require shear. Try rotating the parent or using uniform scale.");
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

    static void drawCameraLightButton(const char* shortcut) {
        const float h = ImGui::GetFrameHeight();
        const auto origin = ImGui::GetCursorScreenPos();
        const auto point = [=](float x, float y) {
            return ImVec2(origin.x + h*x, origin.y + h*y);
        };
        if (ImGui::Button("##cameraLight", {1.38f*h,h})) toggleCameraLight();
        const char* names[] = {"Off", "Camera Fill Light", "Directional Flashlight", "Automatic Cave Light"};
        const auto mode = gCameraLight.mode;
        auto* pen = ImGui::GetWindowDrawList();
        const auto tint = mode ? IM_COL32(255,215,132,255) : IM_COL32(188,196,208,255);
        pen->AddRectFilled(point(.17f,.36f), point(.57f,.64f), tint, .05f*h);
        pen->AddQuadFilled(point(.54f,.36f), point(.74f,.22f), point(.74f,.78f), point(.54f,.64f), tint);
        for (int i = -1; i <= 1; ++i)
            pen->AddLine(point(.87f,.5f+.13f*i), point(1.19f,.5f+.26f*i), tint, 1.5f);
        if (!mode) pen->AddLine(point(.27f,.87f), point(1.05f,.13f), tint, 1.6f);
        ImGui::SetItemTooltip("Camera light    %s\n%s\nRight-click to choose a mode%s",
            *shortcut ? shortcut : "Unbound", names[mode],
            cameraLightSaveFailed ? "\nPreference could not be saved." : "");
        if (ImGui::BeginPopupContextItem("CameraLightMode")) {
            for (int i=0; i<4; ++i) {
                if (ImGui::MenuItem(names[i], nullptr, i == mode)) {
                    gCameraLight.mode = i;
                    persistCameraLight();
                }
            }
            ImGui::EndPopup();
        }
    }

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
            if (keys) {
                ImGui::SameLine();
                drawCameraLightButton(keys->labelFor(EditorAction::ToggleCameraLight));
            }
            if (contact) {
                ImGui::SameLine();
                contact->drawButton(keys->labelFor(EditorAction::ToggleTerrainContact));
            }

#ifdef ENGINE_EDITOR
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();

            ImGui::BeginDisabled(manipulating() || (brushes && !brushes->canSwitch()));
            if (splines && manipulationEnabled && splines->toolbar()) {
                if(splines->active()) inspectWorld();
                if(brushes) brushes->enterSpline();
                pickMode=false;
            }
            ImGui::EndDisabled();
#ifndef VOXEL_DX12_ONLY
            const auto modeButton = [this](const char* label, int operation, const char* tooltip, EditorAction action) {
                const bool active = (!splines || !splines->active()) && editMode()==Mode::Transform && this->operation()==operation;
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                }
                if (ImGui::Button(label)) {
                    if (splines) splines->finish();
                    switchMode(Mode::Transform,operation);
                }
                if (active) ImGui::PopStyleColor();

                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s    %s", tooltip, keys->labelFor(action));
                ImGui::SameLine();
            };

            modeButton("Move",   kGizmoTranslate, "Translate", EditorAction::GizmoTranslate);
            modeButton("Rotate", kGizmoRotate,    "Rotate", EditorAction::GizmoRotate);
            modeButton("Scale",  kGizmoScale,     "Scale", EditorAction::GizmoScale);

            ImGui::TextDisabled("|");
            ImGui::SameLine();
#endif
            if(editMode()==Mode::Transform || editMode()==Mode::Parameters || (splines && splines->active())) {
            ImGui::BeginDisabled(editMode()==Mode::Transform && this->operation() == kGizmoScale && !(splines && splines->active()));
            if (ImGui::Button(localSpace ? "Local" : "World")) {
                localSpace = !localSpace;
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Manipulate in local or world axes    %s", keys->labelFor(EditorAction::ToggleGizmoSpace));

            ImGui::SameLine();
            ImGui::Checkbox("Snap", &snapping);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Snap to increments    %s", keys->labelFor(EditorAction::ToggleSnap));
            }

#ifndef VOXEL_DX12_ONLY
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();

            ImGui::BeginDisabled(!canSculpt());

            const bool activeBrush = isSculptMode() && !isFieldMode();
            if (activeBrush) {
                ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(241,113,30,255));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, IM_COL32(255,156,80,255));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, IM_COL32(241,113,30,255));
                ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(22,20,19,255));
            }
            if (ImGui::Button("Sculpt")) {
                setSculptMode(!activeBrush);
            }
            if (activeBrush) ImGui::PopStyleColor(4);

            ImGui::EndDisabled();

            if (ImGui::IsItemHovered()) {
                if (canSculpt())
                    ImGui::SetTooltip("Activate sculpt    %s\nApply brush    %s", keys->labelFor(EditorAction::Activate),
                                      keys->labelFor(EditorAction::Stroke));
                else ImGui::SetTooltip("The authoring cache is unavailable.");
            }
#endif
#endif
            if (!kProceduralEditor) drawTraceControls();
        }

        if (ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem)) viewportState.hovered = false;
        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    void ViewportPanel::drawTraceControls() {
        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        ImGui::BeginDisabled(!traceStatus.available);

        if (traceStatus.recording) {
            ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.62f, 0.19f, 0.19f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.72f, 0.24f, 0.24f, 1.0f));
        }

        if (ImGui::Button(traceStatus.recording ? "Stop Rec" : "Record")) {
            traceRequest = TraceUiRequest{};
            traceRequest.kind = traceStatus.recording ? TraceUiRequest::Kind::StopRecording
                                                      : TraceUiRequest::Kind::StartRecording;
            traceRequest.path = recordPathBuffer;
        }

        if (traceStatus.recording) ImGui::PopStyleColor(2);

        ImGui::EndDisabled();

        // AllowWhenDisabled throughout: the tooltip on a greyed-out control is the only
        // thing that says WHY it is greyed out, which is the reason it is there.
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (!traceStatus.available) {
                ImGui::SetTooltip("No voxel world -- there is no geometry to trace.");
            } else if (traceStatus.recording) {
                ImGui::SetTooltip("Recording to\n%s\n%llu frame(s) written.\n\n"
                                  "Every frame writes the camera, the needed set and both\n"
                                  "queues; a frame that reported a hole also writes the whole\n"
                                  "record table, which is most of the file.",
                                  traceStatus.recordPath.c_str(),
                                  static_cast<unsigned long long>(traceStatus.framesWritten));
            } else {
                ImGui::SetTooltip("Record a geometry trace. Turns hole tracing on for the\n"
                                  "session -- the forensics a replay reads are accumulated\n"
                                  "under it, so a trace taken without it records no reason\n"
                                  "for any hole.\n\nRoughly 27 MB per 900 frames on a large scene.");
            }
        }

        ImGui::SameLine();

        const bool canReplay = traceStatus.replayLoaded && traceStatus.replayHasCamera;

        ImGui::BeginDisabled(!canReplay);
        if (traceStatus.replayPlaying) {
            ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.20f, 0.41f, 0.66f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.26f, 0.48f, 0.74f, 1.0f));
        }

        if (ImGui::Button(traceStatus.replayPlaying ? "Pause" : "Replay")) {
            traceRequest = TraceUiRequest{};
            traceRequest.kind = TraceUiRequest::Kind::SetReplayPlaying;
            traceRequest.flag = !traceStatus.replayPlaying;
        }

        if (traceStatus.replayPlaying) ImGui::PopStyleColor(2);

        ImGui::EndDisabled();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (!traceStatus.replayLoaded) {
                ImGui::SetTooltip("No trace loaded. Open one from the Trace menu to the right.");
            } else if (!traceStatus.replayHasCamera) {
                ImGui::SetTooltip("This trace predates the recorded camera pose, so it can be\n"
                                  "inspected but not flown. Record a new one.");
            } else {
                ImGui::SetTooltip("Fly the recorded route. The replay drives the camera and\n"
                                  "nothing else -- the cache you watch filling is this\n"
                                  "session's, answering the vantages the recorded one answered.");
            }
        }

        ImGui::SameLine();
        if (ImGui::Button("Trace")) ImGui::OpenPopup("##tracePopup");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Trace file, replay scrubber, and record-on-startup");

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        if (pickMode) {
            ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.62f, 0.50f, 0.16f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.72f, 0.58f, 0.20f, 1.0f));
        }
        if (ImGui::Button("Pick")) {
            pickMode = !pickMode;
            // Two click-to-act modes over the same image would fight for the same button.
            if (pickMode && brushes) brushes->deactivate();
        }
        if (pickMode) ImGui::PopStyleColor(2);

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Pick a pixel    %s\n\n"
                              "Tool A reads the rasterized PageID there; Tool B marches the\n"
                              "SVO along the ray through it and reports every chunk box it\n"
                              "crosses. Results land in the Picker panel (Window > Picker).", keys->labelFor(EditorAction::Pick));
        }

        drawTracePopup();
    }

    void ViewportPanel::drawTracePopup() {
        if (!ImGui::BeginPopup("##tracePopup")) return;

        ImGui::SeparatorText("Record");

        if (!traceStatus.available) {
            ImGui::TextDisabled("No voxel world -- there is no geometry to trace.");
        }

        ImGui::SetNextItemWidth(340.0f);
        ImGui::InputTextWithHint("##recordPath", "(auto-named under the trace directory)",
                                 recordPathBuffer, sizeof(recordPathBuffer));

        ImGui::SameLine();
        if (ImGui::Button("Save as...##record")) {
            const std::string picked = saveFileDialog(
                ImGui::GetMainViewport()->PlatformHandleRaw,
                "Record Geometry Trace",
                "Geometry trace\0*.trace\0All files\0*.*\0",
                "trace",
                std::string("geometry.trace"));

            if (!picked.empty()) {
                std::snprintf(recordPathBuffer, sizeof(recordPathBuffer), "%s", picked.c_str());
            }
        }

        if (!traceStatus.directory.empty()) {
            ImGui::TextDisabled("Auto-named traces go to  %s", traceStatus.directory.c_str());
        }

        bool recordOnStartup = traceStatus.recordOnStartup;
        if (ImGui::Checkbox("Record from startup", &recordOnStartup)) {
            traceRequest = TraceUiRequest{};
            traceRequest.kind = TraceUiRequest::Kind::SetRecordOnStartup;
            traceRequest.flag = recordOnStartup;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Persisted in engineConfig.json, because the frames worth\n"
                              "recording are the ones before a button could be pressed --\n"
                              "the cold cache filling for the first time.\n\n"
                              "Takes effect on the next editor start. --trace-geometry on\n"
                              "the command line overrides it.");
        }

        ImGui::SeparatorText("Replay");

        ImGui::SetNextItemWidth(340.0f);
        ImGui::InputTextWithHint("##replayPath", "path to a .trace file",
                                 replayPathBuffer, sizeof(replayPathBuffer));

        ImGui::SameLine();
        if (ImGui::Button("Open...##replay")) {
            const std::string picked = openFileDialog(
                ImGui::GetMainViewport()->PlatformHandleRaw,
                "Open Geometry Trace",
                "Geometry trace\0*.trace\0All files\0*.*\0");

            if (!picked.empty()) {
                std::snprintf(replayPathBuffer, sizeof(replayPathBuffer), "%s", picked.c_str());
            }
        }

        ImGui::BeginDisabled(replayPathBuffer[0] == '\0');
        if (ImGui::Button("Load")) {
            traceRequest = TraceUiRequest{};
            traceRequest.kind = TraceUiRequest::Kind::LoadReplay;
            traceRequest.path = replayPathBuffer;
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        ImGui::BeginDisabled(!traceStatus.replayLoaded);
        if (ImGui::Button("Close")) {
            traceRequest = TraceUiRequest{};
            traceRequest.kind = TraceUiRequest::Kind::CloseReplay;
        }
        ImGui::EndDisabled();

        if (!traceStatus.replayError.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.45f, 0.35f, 1.0f));
            ImGui::TextWrapped("%s", traceStatus.replayError.c_str());
            ImGui::PopStyleColor();
        }

        if (traceStatus.replayLoaded) {
            ImGui::TextDisabled("%s", traceStatus.replayPath.c_str());

            int frame = static_cast<int>(traceStatus.replayFrame);
            const int last = traceStatus.replayFrames > 0
                           ? static_cast<int>(traceStatus.replayFrames - 1) : 0;

            ImGui::SetNextItemWidth(-1.0f);
            if (ImGui::SliderInt("##replayScrub", &frame, 0, last, "frame %d")) {
                traceRequest = TraceUiRequest{};
                traceRequest.kind  = TraceUiRequest::Kind::SeekReplay;
                traceRequest.frame = static_cast<uint64_t>(frame < 0 ? 0 : frame);
            }

            float speed = traceStatus.replaySpeed;
            ImGui::SetNextItemWidth(200.0f);
            if (ImGui::SliderFloat("Speed", &speed, 0.05f, 16.0f, "%.2fx",
                                   ImGuiSliderFlags_Logarithmic)) {
                traceRequest = TraceUiRequest{};
                traceRequest.kind  = TraceUiRequest::Kind::SetReplaySpeed;
                traceRequest.speed = speed;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Traced frames per editor frame. Below 1x a frame is held\n"
                                  "for several, which is how you watch one vantage settle.");
            }

            // The recorded frame's own numbers, so the live cache can be read against what
            // the recording measured at the same vantage.
            ImGui::SeparatorText("At this traced frame");
            ImGui::Text("needed %u    add %u    evict %u",
                        traceStatus.replayNeeded, traceStatus.replayAdditions,
                        traceStatus.replayEvictions);

            if (traceStatus.replayDrawHoles > 0 || traceStatus.replayVistaHoles > 0) {
                ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1.0f),
                                   "recorded holes: draw %u, vista %u",
                                   traceStatus.replayDrawHoles, traceStatus.replayVistaHoles);
            } else {
                ImGui::TextDisabled("recorded holes: none");
            }
        }

        ImGui::EndPopup();
    }

    void ViewportPanel::drawViewModeCombo() {
        const auto current = static_cast<size_t>(viewMode);
        const char* label = renderer::kViewportRenderModeNames[current];

        bool overlayActive=false;
#ifdef VOXEL_DX12_ONLY
        using core::fields::Visualization;
        auto& fields=core::fields::overlay();
        const auto mode=fields.visualization();
        overlayActive=mode!=Visualization::Lit;
        constexpr const char* fieldModes[]={"Selected Voxel Field","Composite Voxel Fields"};
        if(overlayActive) label=fieldModes[mode==Visualization::Selected ? 0 : 1];
#endif
        // The active paint tool owns the visualization until painting ends.
        ImGui::BeginDisabled(isFieldMode());
        ImGui::SetNextItemWidth(overlayActive ? 185.f : 110.f);
        if (ImGui::BeginCombo("##viewMode", label, ImGuiComboFlags_HeightLarge)) {
            ImGui::Checkbox("Chunk representations",&chunkDiagnostics);
            ImGui::SetItemTooltip("Show nearby authored height and voxel columns. Protected columns require voxel sculpting.");
            ImGui::Separator();
            for (size_t i = 0; i < static_cast<size_t>(renderer::ViewportRenderMode::Count); ++i) {
                if (kProceduralEditor && renderer::isPageFeedbackMode(static_cast<renderer::ViewportRenderMode>(i))) continue;
                const bool selected = !overlayActive && (i == current);
                if (ImGui::Selectable(renderer::kViewportRenderModeNames[i], selected)) {
                    viewMode = static_cast<renderer::ViewportRenderMode>(i);
#ifdef VOXEL_DX12_ONLY
                    fields.visualize(Visualization::Lit);
#endif
                }
                if (selected) ImGui::SetItemDefaultFocus();
#ifdef VOXEL_DX12_ONLY
                if (i==size_t(renderer::ViewportRenderMode::Lit)) {
                    fieldReplay().capture(FieldReplay::Lit);
                    for(int j=0;j<2;++j) {
                        auto choice=j ? Visualization::Composite : Visualization::Selected;
                        if(ImGui::Selectable(fieldModes[j],mode==choice)) {
                            viewMode=renderer::ViewportRenderMode::Lit;
                            fields.visualize(choice);
                        }
                        if(j) ImGui::SetItemTooltip("Advanced diagnostic. Superimposes all visible fields, including unrelated masks.");
                        fieldReplay().capture(j ? FieldReplay::Composite : FieldReplay::Selected);
                        if(mode==choice) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::Separator();
                }
#endif
            }
            ImGui::EndCombo();
        }
#ifdef VOXEL_DX12_ONLY
        fieldReplay().capture(FieldReplay::View);
#endif
        ImGui::EndDisabled();
        if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s",isFieldMode() ? "Leave painting to change viewport diagnostics." :
                "Lit clears field diagnostics without changing the selection or cut.");
    }
}
