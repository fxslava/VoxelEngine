#include "editor/panels/sceneHierarchy.h"

#include "editor/editorScene.h"
#include "editor/panels/assetBrowser.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include <imgui.h>

#include <cstring>
#include <filesystem>
#include <string>

using namespace DirectX;

namespace {

    constexpr float kRadToDeg = 57.2957795f;
    constexpr float kDegToRad = 0.01745329252f;

    // Reads the Content Browser's payload if one is being dropped. Returns an
    // empty string otherwise. The payload is a null-terminated URI, so it is
    // taken as a C string rather than by size -- SetDragDropPayload was given
    // size() + 1 for exactly this.
    std::string acceptAssetPayload() {
        const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(editor::kAssetDragDropId);
        if (!payload || payload->Data == nullptr || payload->DataSize <= 0) return {};

        return std::string(static_cast<const char*>(payload->Data));
    }

    std::string nameFromUri(const std::string& uri) {
        return std::filesystem::path(uri).stem().string();
    }
}

namespace editor {

    // ==========================================================================
    // OUTLINER
    // ==========================================================================
    void SceneHierarchy::drawOutliner(bool* open) {
        if (!ImGui::Begin("World Outliner", open)) {
            ImGui::End();
            return;
        }

        if (!scene) {
            ImGui::TextDisabled("No scene bound.");
            ImGui::End();
            return;
        }

        // --- toolbar ----------------------------------------------------------
        if (ImGui::Button("Add Empty")) {
            const entt::entity entity = scene->createEmpty("Empty", { 0.0f, 0.0f, 0.0f });
            scene->select(entity);
        }
        ImGui::SameLine();

        ImGui::BeginDisabled(!scene->hasSelection());
        if (ImGui::Button("Duplicate")) {
            const entt::entity copy = scene->duplicate(scene->selection());
            if (copy != entt::null) scene->select(copy);
        }
        ImGui::SameLine();
        if (ImGui::Button("Delete")) {
            pendingDestroy = scene->selection();
        }
        ImGui::EndDisabled();

        ImGui::Separator();

        // --- list -------------------------------------------------------------
        const entt::registry& world = scene->registry();

        size_t count = 0;
        for (const entt::entity entity : world.view<entt::entity>()) {
            drawEntityRow(entity);
            ++count;
        }

        if (count == 0) {
            ImGui::TextDisabled("Scene is empty.");
            ImGui::Spacing();
            ImGui::TextWrapped("Drag a mesh here from the Content Browser, or double-click one there, "
                               "to place it in the world.");
        }

        // One invisible item over whatever space is left below the last row. It
        // carries both behaviours the empty area needs -- a drop lands an asset,
        // a click clears the selection -- and because it is a real item, neither
        // has to be reconstructed from hover tests against the window rect.
        const ImVec2 remaining = ImGui::GetContentRegionAvail();
        if (remaining.x > 0.0f && remaining.y > 0.0f) {
            ImGui::InvisibleButton("##emptySpace", remaining);

            if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
                scene->clearSelection();
            }
            if (ImGui::BeginDragDropTarget()) {
                acceptAssetDrop(/*onWindow*/ true);
                ImGui::EndDragDropTarget();
            }
        }

        if (ImGui::IsWindowFocused() && ImGui::IsKeyPressed(ImGuiKey_Delete) && scene->hasSelection()) {
            pendingDestroy = scene->selection();
        }
        if (ImGui::IsWindowFocused() && ImGui::IsKeyPressed(ImGuiKey_F) && scene->hasSelection()) {
            focusRequested = true;
        }

        ImGui::End();

        // Destruction is deferred to here, past every ImGui call that named the
        // entity this frame.
        if (pendingDestroy != entt::null) {
            scene->destroyEntity(pendingDestroy);
            pendingDestroy = entt::null;
        }
    }

    void SceneHierarchy::drawEntityRow(entt::entity entity) {
        ImGui::PushID(static_cast<int>(entt::to_integral(entity)));

        if (renaming == entity) {
            ImGui::SetNextItemWidth(-1.0f);

            // Focus has to be requested every frame the field is open: clicking
            // the row that spawned it steals focus back on the very next one.
            if (!ImGui::IsAnyItemActive()) ImGui::SetKeyboardFocusHere();

            const bool committed = ImGui::InputText("##rename", renameBuffer, sizeof(renameBuffer),
                                                    ImGuiInputTextFlags_EnterReturnsTrue);

            // Enter commits, and so does clicking away -- that is what every
            // outliner does. Escape does not, and needs no branch here: ImGui
            // restores the field's original text before deactivating it, so
            // IsItemDeactivatedAfterEdit() is false on that path.
            if (committed || ImGui::IsItemDeactivatedAfterEdit()) {
                if (renameBuffer[0] != '\0') {
                    scene->registry().emplace_or_replace<core::NameComponent>(
                        entity, core::NameComponent{ renameBuffer });
                    scene->markDirty();
                }
                renaming = entt::null;
            } else if (ImGui::IsItemDeactivated()) {
                renaming = entt::null;
            }

            ImGui::PopID();
            return;
        }

        const bool selected = (scene->selection() == entity);
        const std::string label = scene->displayName(entity);

        if (ImGui::Selectable(label.c_str(), selected)) {
            scene->select(entity);
        }

        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            focusRequested = true;
        }

        if (ImGui::BeginDragDropTarget()) {
            acceptAssetDrop(/*onWindow*/ false);
            ImGui::EndDragDropTarget();
        }

        drawContextMenu(entity);

        // A muted tag for what the entity is, so a list of a dozen "Entity 7"s
        // is still readable before anyone renames them.
        const entt::registry& world = scene->registry();
        const char* tag = nullptr;
        if (world.all_of<core::MeshAssetComponent>(entity))       tag = "mesh";
        else if (world.all_of<core::PointLightComponent>(entity)) tag = "light";

        if (tag) {
            ImGui::SameLine();
            const float rightAligned = ImGui::GetContentRegionMax().x - ImGui::CalcTextSize(tag).x;
            if (rightAligned > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(rightAligned);
            ImGui::TextDisabled("%s", tag);
        }

        ImGui::PopID();
    }

    void SceneHierarchy::drawContextMenu(entt::entity entity) {
        if (!ImGui::BeginPopupContextItem("##entityContext")) return;

        scene->select(entity);

        if (ImGui::MenuItem("Rename")) {
            renaming = entity;

            const std::string current = scene->displayName(entity);
            const size_t length = (current.size() < sizeof(renameBuffer) - 1)
                                ? current.size() : sizeof(renameBuffer) - 1;
            std::memcpy(renameBuffer, current.data(), length);
            renameBuffer[length] = '\0';
        }

        if (ImGui::MenuItem("Duplicate")) {
            const entt::entity copy = scene->duplicate(entity);
            if (copy != entt::null) scene->select(copy);
        }

        if (ImGui::MenuItem("Focus", "F")) {
            focusRequested = true;
        }

        ImGui::Separator();

        if (ImGui::MenuItem("Delete", "Del")) {
            pendingDestroy = entity;
        }

        ImGui::EndPopup();
    }

    bool SceneHierarchy::acceptAssetDrop(bool /*onWindow*/) {
        const std::string uri = acceptAssetPayload();
        if (uri.empty()) return false;

        const entt::entity entity = scene->instantiateMesh(uri, nameFromUri(uri), { 0.0f, 0.0f, 0.0f });
        scene->select(entity);
        return true;
    }

    bool SceneHierarchy::consumeFocusRequest() {
        if (!focusRequested) return false;

        focusRequested = false;
        return true;
    }

    // ==========================================================================
    // INSPECTOR
    //
    // Edits components in place. There is no apply step: EditorScene holds the
    // registry the renderer reads, so a drag lands on the next frame -- the same
    // contract the Viewport Settings panel already has with the grid.
    // ==========================================================================
    void SceneHierarchy::drawInspector(bool* open) {
        if (!ImGui::Begin("Details", open)) {
            ImGui::End();
            return;
        }

        if (!scene || !scene->hasSelection()) {
            ImGui::TextDisabled("Nothing selected.");
            ImGui::End();
            return;
        }

        const entt::entity entity = scene->selection();

        ImGui::TextUnformatted(scene->displayName(entity).c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("(id %u)", static_cast<uint32_t>(entt::to_entity(entity)));
        ImGui::Separator();

        drawTransformSection(entity);
        drawMeshSection(entity);
        drawRigidBodySection(entity);

        ImGui::End();
    }

    void SceneHierarchy::drawTransformSection(entt::entity entity) {
        auto* tf = scene->registry().try_get<core::transform>(entity);
        if (!tf) return;

        if (!ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) return;

        bool edited = false;
        edited |= ImGui::DragFloat3("Position", &tf->position.x, 0.05f, 0.0f, 0.0f, "%.3f");

        // Rotation is stored in radians and shown in degrees, because that is
        // what an artist types. The conversion is done here rather than in the
        // component so nothing downstream has to know which unit it holds.
        XMFLOAT3 degrees{ tf->rotation.x * kRadToDeg,
                          tf->rotation.y * kRadToDeg,
                          tf->rotation.z * kRadToDeg };

        if (ImGui::DragFloat3("Rotation", &degrees.x, 0.5f, 0.0f, 0.0f, "%.2f deg")) {
            tf->rotation = { degrees.x * kDegToRad, degrees.y * kDegToRad, degrees.z * kDegToRad };
            edited = true;
        }

        edited |= ImGui::DragFloat3("Scale", &tf->scale.x, 0.01f, 0.0f, 0.0f, "%.3f");

        if (ImGui::Button("Reset", ImVec2(-1.0f, 0.0f))) {
            tf->position = { 0.0f, 0.0f, 0.0f };
            tf->rotation = { 0.0f, 0.0f, 0.0f };
            tf->scale    = { 1.0f, 1.0f, 1.0f };
            edited = true;
        }

        if (edited) {
            tf->currentMatrix = tf->getMatrix();
            scene->markDirty();
        }
    }

    void SceneHierarchy::drawMeshSection(entt::entity entity) {
        auto* authored = scene->registry().try_get<core::MeshAssetComponent>(entity);
        if (!authored) return;

        if (!ImGui::CollapsingHeader("Mesh", ImGuiTreeNodeFlags_DefaultOpen)) return;

        ImGui::TextDisabled("Asset");
        ImGui::TextWrapped("%s", authored->meshUri.c_str());

        const auto* mesh = scene->registry().try_get<core::MeshComponent>(entity);
        if (mesh && mesh->indexCount != 0) {
            ImGui::TextDisabled("%u indices", mesh->indexCount);
        } else {
            ImGui::TextDisabled("Loading...");
        }

        ImGui::Spacing();

        bool edited = false;
        edited |= ImGui::ColorEdit4("Base colour", &authored->baseColor.x);
        edited |= ImGui::SliderFloat("Roughness", &authored->roughness, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Metallic",  &authored->metallic,  0.0f, 1.0f, "%.2f");

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawRigidBodySection(entt::entity entity) {
        entt::registry& world = scene->registry();
        auto* body = world.try_get<core::RigidBodyComponent>(entity);

        if (!body) {
            if (ImGui::Button("Add Rigid Body", ImVec2(-1.0f, 0.0f))) {
                world.emplace<core::RigidBodyComponent>(entity, core::RigidBodyComponent{});
                scene->markDirty();
            }
            return;
        }

        if (!ImGui::CollapsingHeader("Rigid Body", ImGuiTreeNodeFlags_DefaultOpen)) return;

        bool edited = false;

        const char* shapeNames[] = { "Box", "Sphere", "Capsule" };
        int shape = static_cast<int>(body->shape);
        if (ImGui::Combo("Shape", &shape, shapeNames, IM_ARRAYSIZE(shapeNames))) {
            body->shape = static_cast<core::ColliderShape>(shape);
            edited = true;
        }

        edited |= ImGui::Checkbox("Static", &body->isStatic);
        ImGui::SameLine();
        edited |= ImGui::Checkbox("Fit to mesh", &body->autoFitCollider);

        // The manual extents are meaningless while the collider is derived from
        // the mesh AABB, so they are disabled rather than hidden -- keeping them
        // visible shows what Play will overwrite.
        ImGui::BeginDisabled(body->autoFitCollider);
        switch (body->shape) {
        case core::ColliderShape::Box:
            edited |= ImGui::DragFloat3("Half extents", &body->halfExtents.x, 0.01f, 0.001f, 1000.0f, "%.3f");
            break;
        case core::ColliderShape::Sphere:
            edited |= ImGui::DragFloat("Radius", &body->radius, 0.01f, 0.001f, 1000.0f, "%.3f");
            break;
        case core::ColliderShape::Capsule:
            edited |= ImGui::DragFloat("Radius", &body->radius, 0.01f, 0.001f, 1000.0f, "%.3f");
            edited |= ImGui::DragFloat("Half height", &body->halfHeight, 0.01f, 0.001f, 1000.0f, "%.3f");
            break;
        }
        ImGui::EndDisabled();

        ImGui::BeginDisabled(body->isStatic);
        edited |= ImGui::DragFloat("Mass", &body->mass, 0.1f, 0.0f, 100000.0f, "%.2f kg");
        if (body->mass <= 0.0f) {
            ImGui::SameLine();
            ImGui::TextDisabled("(from volume)");
        }
        edited |= ImGui::DragFloat("Gravity factor", &body->gravityFactor, 0.01f, -4.0f, 4.0f, "%.2f");
        ImGui::EndDisabled();

        edited |= ImGui::SliderFloat("Friction", &body->friction, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Restitution", &body->restitution, 0.0f, 1.0f, "%.2f");

        ImGui::Spacing();
        if (ImGui::Button("Remove Rigid Body", ImVec2(-1.0f, 0.0f))) {
            world.remove<core::RigidBodyComponent>(entity);
            edited = true;
        }

        if (edited) scene->markDirty();
    }
}
