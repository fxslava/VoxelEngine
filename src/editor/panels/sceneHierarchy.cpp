#include "editor/panels/sceneHierarchy.h"

#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "core/engineContext.h"
#include "editor/editorScene.h"
#include "editor/panels/assetBrowser.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"

#include "core/logger.h"

#include <imgui.h>

#include <cctype>
#include <cmath>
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

    // Case-insensitive, because the extension comes from a file name the user
    // chose and ".Mat" is the same asset as ".mat".
    bool hasExtension(const std::string& uri, const std::string& extension) {
        std::string found = std::filesystem::path(uri).extension().string();
        if (found.size() != extension.size()) return false;

        for (size_t i = 0; i < found.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(found[i])) !=
                std::tolower(static_cast<unsigned char>(extension[i]))) {
                return false;
            }
        }
        return true;
    }

    // Last two path components, or the whole thing when it is short. A material
    // URI is "file://assets/materials/brass.mat" and the row it goes in is a
    // couple of hundred pixels wide; the leading directories are the part nobody
    // is reading, and the full URI is one hover away in the tooltip.
    std::string shortenUri(const std::string& uri) {
        if (uri.size() <= 34) return uri;

        const std::filesystem::path path(uri);
        const std::filesystem::path parent = path.parent_path().filename();

        return ".../" + (parent.empty() ? std::string()
                                        : parent.generic_string() + "/")
                      + path.filename().generic_string();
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
        // A menu rather than one button per type: everything that can be created
        // without an asset behind it belongs here, and the list only grows.
        if (ImGui::Button("Add Object")) {
            ImGui::OpenPopup("##addObject");
        }
        drawAddObjectMenu();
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

    // ==========================================================================
    // ADD OBJECT
    //
    // Types that exist without an asset behind them. Anything with geometry to
    // stream comes in through the Content Browser instead, which is why there is
    // no "Add Mesh" here -- there would be nothing to put in it.
    // ==========================================================================
    void SceneHierarchy::drawAddObjectMenu() {
        if (!ImGui::BeginPopup("##addObject")) return;

        if (ImGui::MenuItem("Empty")) {
            scene->select(scene->createEmpty("Empty", { 0.0f, 0.0f, 0.0f }));
        }

        ImGui::Separator();

        // Disabled rather than hidden when there is no voxel world: the entity
        // would be created and serialised correctly, but nothing would ever
        // dispatch it, and a rock that silently does nothing is worse than one
        // the menu explains it cannot make.
        const bool voxelsAvailable = (context && context->cmdApplyRock != nullptr);

        ImGui::BeginDisabled(!voxelsAvailable);
        if (ImGui::MenuItem("Procedural Rock")) {
            // At the origin like every other Add: the Content Browser places at
            // the camera pivot because a double-click there is aimed at the view,
            // while this menu is aimed at the scene.
            scene->select(scene->instantiateRock("Rock", { 0.0f, 0.0f, 0.0f }));
        }
        ImGui::EndDisabled();

        if (!voxelsAvailable && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Voxel editing is unavailable: CUDA is not running, "
                              "or the world has no terrain to edit.");
        }

        ImGui::EndPopup();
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
        else if (world.all_of<core::VoxelRockComponent>(entity))  tag = "rock";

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
        drawVoxelRockSection(entity);
        drawMaterialSection(entity);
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

        // The surface used to be edited here, from MeshAssetComponent's four
        // legacy fields. It now lives in the Material section below, which can
        // express texture maps and can be shared between entities as a .mat.
        // Those fields are still written to the file, and are what a scene
        // authored before materials existed is migrated from on load.
    }

    // ==========================================================================
    // VOXEL ROCK
    //
    // Every widget here is an edit to the world, not to a preview of one: the
    // component is the authored state and EditorVoxelWorld re-stamps the density
    // field the moment any of these values differs from what it last wrote.
    // There is no Apply button for the same reason the Transform section has
    // none -- the scene *is* the document.
    //
    // The widgets themselves do not dispatch. They only move the component, and
    // the reconciliation at the end of the frame notices. That is what lets the
    // gizmo, this panel and a loaded scene file all drive the same one path
    // rather than three that have to agree.
    // ==========================================================================
    void SceneHierarchy::drawVoxelRockSection(entt::entity entity) {
        auto* rock = scene->registry().try_get<core::VoxelRockComponent>(entity);
        if (!rock) return;

        if (!ImGui::CollapsingHeader("Voxel Rock", ImGuiTreeNodeFlags_DefaultOpen)) return;

        bool edited = false;

        // Radius is in metres before core::transform::scale, which the Transform
        // section above owns. Both reach the same kernel; keeping them apart is
        // what lets a rock be stretched into a ridge without its noise stretching
        // with it.
        edited |= ImGui::DragFloat("Radius", &rock->radius, 0.1f, 0.1f, 200.0f, "%.2f m");
        edited |= ImGui::SliderFloat("Ridge Amplitude", &rock->ridgeAmplitude, 0.0f, 1.0f);
        edited |= ImGui::SliderFloat("Noise Frequency", &rock->noiseFrequency, 0.01f, 3.0f,
                                     "%.3f cyc/m");
        edited |= ImGui::SliderFloat("Warp Strength", &rock->warpStrength, 0.0f, 10.0f, "%.2f m");

        int octaves = static_cast<int>(rock->octaves);
        if (ImGui::SliderInt("Octaves", &octaves, 1, 8)) {
            rock->octaves = static_cast<uint32_t>(octaves);
            edited = true;
        }

        edited |= ImGui::SliderFloat("Blend Radius", &rock->blendRadius, 0.0f, 8.0f, "%.2f m");
        if (rock->blendRadius > 0.0f && ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Smooth-union distance into the surface underneath.\n"
                              "0 leaves a hard crease where the two meet.");
        }

        ImGui::Separator();

        int seed = static_cast<int>(rock->seed);
        if (ImGui::InputInt("Seed", &seed)) {
            rock->seed = static_cast<uint32_t>(seed < 0 ? 0 : seed);
            edited = true;
        }

        if (ImGui::Button("Randomise", ImVec2(-1.0f, 0.0f))) {
            // Numerical Recipes' LCG. Any full-period generator would do; what
            // matters is that consecutive presses do not land on neighbouring
            // seeds, which the noise hash would turn into similar rocks.
            rock->seed = rock->seed * 1664525u + 1013904223u;
            edited = true;
        }

        // The reach, spelled out. It is the number that decides how many chunks
        // an edit rewrites, and it is not `radius` -- which surprises everyone
        // exactly once, so the panel says it rather than leaving it to be
        // rediscovered.
        const float reach = std::abs(rock->radius) * (1.0f + std::abs(rock->ridgeAmplitude))
                          + std::abs(rock->warpStrength);
        ImGui::TextDisabled("Reaches %.2f m from centre, before scale.", reach);

        if (edited) {
            scene->markDirty();
        }
    }

    // ==========================================================================
    // MATERIAL
    //
    // Two states, and the panel is explicit about which one it is in, because
    // the consequence of an edit differs completely between them:
    //
    //   * Referencing a .mat -- the sliders move the shared asset, so every
    //     entity using it moves too, and the change is in memory until Save.
    //   * Inline -- the sliders move this entity and nothing else, and the edit
    //     is saved with the scene.
    //
    // Assigning a .mat is a drop on the source row; Detach copies the resolved
    // values back inline, which is the only way to make a per-entity tweak
    // without writing through to something another entity is using.
    // ==========================================================================
    void SceneHierarchy::drawMaterialSection(entt::entity entity) {
        entt::registry& world = scene->registry();
        auto* component = world.try_get<core::MaterialAssetComponent>(entity);

        if (!component) {
            if (ImGui::Button("Add Material", ImVec2(-1.0f, 0.0f))) {
                world.emplace<core::MaterialAssetComponent>(entity, core::MaterialAssetComponent{});
                scene->markDirty();
            }
            return;
        }

        if (!ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) return;

        const bool referencesAsset = !component->materialUri.empty();

        // --- source ----------------------------------------------------------
        ImGui::TextDisabled("Source");

        const std::string sourceLabel = referencesAsset
                                      ? shortenUri(component->materialUri)
                                      : std::string("Inline (this entity only)");

        ImGui::Button(sourceLabel.c_str(), ImVec2(-1.0f, 0.0f));

        if (ImGui::BeginDragDropTarget()) {
            const std::string dropped = acceptAssetPayload();
            if (!dropped.empty()) {
                if (hasExtension(dropped, ".mat")) {
                    component->materialUri = dropped;
                    if (materials) materials->requestTextures(*component);
                    scene->markDirty();
                } else {
                    // A texture dropped on the source row is unambiguous enough
                    // to act on -- there is only one map anyone means by "drop
                    // this image on the material" -- but it is an edit, so it
                    // detaches first for the same reason every other edit does.
                    if (referencesAsset && materials) {
                        component->inlineMaterial = materials->resolve(*component);
                        component->materialUri.clear();
                    }
                    component->inlineMaterial.albedoUri = dropped;
                    if (assets) assets->loadTextureAsync(dropped);
                    scene->markDirty();
                }
            }
            ImGui::EndDragDropTarget();
        }

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s\n\nDrop a .mat here to use it, or a texture to set the base colour map.",
                              referencesAsset ? component->materialUri.c_str()
                                              : "This entity owns its material outright.");
        }

        // Whichever half is live is the one every widget below edits. For a
        // referenced asset that is the library's cached copy, deliberately
        // shared with every other entity naming the same URI.
        core::MaterialAsset* material = &component->inlineMaterial;
        if (referencesAsset && materials) {
            if (core::MaterialAsset* shared = materials->edit(component->materialUri)) {
                material = shared;
            } else {
                // The file is missing. resolve() falls back to the inline values
                // for rendering, so editing them here is consistent with what is
                // on screen -- and the warning says why they are not the asset's.
                ImGui::TextColored(ImVec4(0.86f, 0.36f, 0.34f, 1.0f),
                                   "Material file could not be read.");
            }
        }

        if (referencesAsset) {
            if (ImGui::Button("Detach")) {
                component->inlineMaterial = *material;
                component->materialUri.clear();
                scene->markDirty();

                // Repointed immediately, not left until next frame: the widgets
                // below are still to be drawn this frame, and they must not be
                // bound to the shared asset the user has just stopped using.
                material = &component->inlineMaterial;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Copy these values onto this entity so they can be edited "
                                  "without changing every other user of the asset.");
            }

            ImGui::SameLine();
            if (ImGui::Button("Save Asset") && materials) {
                if (materials->save(component->materialUri, *material)) {
                    LOG_INFO("[Editor] Saved material '{}'.", component->materialUri);
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Write the values below back to the .mat file. "
                                  "Until then they are only in memory.");
            }
        }

        ImGui::Spacing();

        // --- maps -------------------------------------------------------------
        ImGui::TextDisabled("Maps");

        bool edited = false;
        edited |= drawTextureSlot("Albedo", material->albedoUri,
                                  "Base colour. Multiplied by the tint below.");
        edited |= drawTextureSlot("Normal", material->normalUri,
                                  "Tangent-space normal map.");
        edited |= drawTextureSlot("Roughness", material->roughnessUri,
                                  "Packed metallic-roughness: roughness in G, metallic in B "
                                  "(the glTF convention).");

        ImGui::Spacing();

        // --- factors ------------------------------------------------------------
        ImGui::TextDisabled("Factors");

        edited |= ImGui::ColorEdit4("Base colour", &material->baseColor.x);
        edited |= ImGui::ColorEdit3("Emissive", &material->emissive.x);
        edited |= ImGui::SliderFloat("Roughness", &material->roughness, 0.0f, 1.0f, "%.2f");
        edited |= ImGui::SliderFloat("Metallic",  &material->metallic,  0.0f, 1.0f, "%.2f");

        if (edited) {
            // Only an inline edit dirties the scene: a change to a shared asset
            // belongs to the .mat file, and marking the *scene* unsaved over it
            // would point the user at the wrong Save button.
            if (!referencesAsset) scene->markDirty();
        }
    }

    bool SceneHierarchy::drawTextureSlot(const char* label, std::string& uri, const char* tooltip) {
        ImGui::PushID(label);

        bool changed = false;

        // Reserved so the clear button has somewhere to sit that does not move
        // as the panel is resized.
        const float clearWidth = ImGui::GetFrameHeight();
        const float spacing    = ImGui::GetStyle().ItemInnerSpacing.x;

        const std::string value = uri.empty() ? std::string("Drop a texture") : shortenUri(uri);
        ImGui::Button(value.c_str(), ImVec2(-(clearWidth + spacing), 0.0f));

        if (ImGui::BeginDragDropTarget()) {
            const std::string dropped = acceptAssetPayload();

            // .mat is rejected here rather than silently accepted as a path: a
            // material is not a texture, and assigning one to a map slot would
            // produce a load failure the user would have to go and read a log to
            // understand.
            if (!dropped.empty() && !hasExtension(dropped, ".mat")) {
                uri = dropped;
                if (assets) assets->loadTextureAsync(uri);
                changed = true;
            }
            ImGui::EndDragDropTarget();
        }

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s\n\n%s", tooltip, uri.empty() ? "(none)" : uri.c_str());
        }

        ImGui::SameLine(0.0f, spacing);
        ImGui::BeginDisabled(uri.empty());
        if (ImGui::Button("x", ImVec2(clearWidth, 0.0f))) {
            uri.clear();
            changed = true;
        }
        ImGui::EndDisabled();

        ImGui::SameLine(0.0f, spacing);
        ImGui::TextUnformatted(label);

        ImGui::PopID();
        return changed;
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
