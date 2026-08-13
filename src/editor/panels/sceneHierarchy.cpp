#include "editor/panels/sceneHierarchy.h"

#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "core/engineContext.h"
#include "editor/commands/editorUndo.h"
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
#include <iterator>
#include <string>

using namespace DirectX;

namespace {

    constexpr float kRadToDeg = 57.2957795f;
    constexpr float kDegToRad = 0.01745329252f;

    // Scale bounds for the Transform section. The lower one exists so the model
    // matrix can never become singular; the upper one is a sanity rail, not a
    // physical limit.
    constexpr float kMinScale = 0.001f;
    constexpr float kMaxScale = 1000.0f;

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
        // Cleared up front so a collapsed or closed outliner reports no focus
        // rather than whatever it last reported: every early return below skips
        // the assignment at the bottom, and a stale `true` would leave F and
        // Escape live over a window that is not on screen.
        outlinerFocused = false;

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
            duplicateWithUndo(scene->selection());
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

        // Delete and F used to be tested right here, with their own copy of the
        // "is this window focused" gate. They are entries in EditorShortcuts'
        // table now -- Delete globally, F under the Scene scope, which covers
        // this list as well as the Viewport -- so the answer to "what is bound
        // to F?" is in one file and two panels cannot both claim a key.
        //
        // What this window still owns is whether it is the one being typed into,
        // which is what the Scene scope is gated on.
        outlinerFocused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

        ImGui::End();

        // Destruction is deferred to here, past every ImGui call that named the
        // entity this frame.
        if (pendingDestroy != entt::null) {
            destroyWithUndo(pendingDestroy);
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
            const entt::entity created = scene->createEmpty("Empty", { 0.0f, 0.0f, 0.0f });
            scene->select(created);

            // After the entity exists, never before: the record is a
            // serialisation of the live entity, so there has to be one.
            if (undo) undo->recordCreate(created, "Create Empty");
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
            const entt::entity created = scene->instantiateRock("Rock", { 0.0f, 0.0f, 0.0f });
            scene->select(created);

            // Undoing this destroys the entity, and EditorVoxelWorld::syncRocks()
            // sees a rock it had stamped disappear from the registry and clears
            // its footprint out of the density field on the same frame. The
            // history never touches the voxel world itself -- see iEditorCommand.h.
            if (undo) undo->recordCreate(created, "Create Rock");
        }

        // Gated on the same capability as the rock -- it is the same dispatch
        // path -- but listed separately because it is used for something else
        // entirely: this is the shape you place when you are debugging the voxel
        // pipeline rather than authoring a scene.
        if (ImGui::MenuItem("Analytic Sphere")) {
            const entt::entity created = scene->instantiateSphere("Sphere", { 0.0f, 0.0f, 0.0f });
            scene->select(created);
            if (undo) undo->recordCreate(created, "Create Sphere");
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("An exact sphere SDF, with no noise.\n"
                              "Ground truth for spotting meshing seams and normal artefacts.");
        }

        // The subtractive one. Same dispatch path and the same capability gate,
        // listed third because it is the only primitive that REMOVES density --
        // and the only one that turns 2.5D canvas into real 3D voxels.
        if (ImGui::MenuItem("Cave (subtractive)")) {
            const entt::entity created = scene->instantiateCave("Cave", { 0.0f, 0.0f, 0.0f });
            scene->select(created);
            if (undo) undo->recordCreate(created, "Create Cave");
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Carves a void out of the density beneath it.\n"
                              "Invisible until dragged into ground -- subtracting\n"
                              "from air leaves air.");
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
                    entt::registry& world = scene->registry();

                    // Captured before the write, and recorded as a finished edit
                    // rather than a tracked interaction: the field's press and
                    // release bracket the *typing*, and one rename is one entry
                    // however many keystrokes went into it.
                    const auto* existing = world.try_get<core::NameComponent>(entity);
                    const core::NameComponent before = existing ? *existing : core::NameComponent{};
                    const core::NameComponent after{ renameBuffer };

                    world.emplace_or_replace<core::NameComponent>(entity, after);
                    scene->markDirty();

                    if (undo) undo->recordChange(entity, before, after, "Rename");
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
            duplicateWithUndo(entity);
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

        if (undo) undo->recordCreate(entity, "Place Asset");
        return true;
    }

    // ==========================================================================
    // THE TWO EDITS THAT ARE NOT COMPONENT VALUES
    //
    // Creating and destroying an entity cannot go through ComponentEditScope --
    // there is no component to bracket and no widget to watch. They go through
    // EntityLifetimeCommand instead, which records the entity the way a save
    // would, UUID included, so an undone delete comes back as the *same* object
    // to the voxel world and to every later command in the history.
    //
    // Both are methods rather than inline code at each call site because the
    // ordering is easy to get wrong in one direction only: the record has to be
    // taken while the entity still exists.
    // ==========================================================================
    void SceneHierarchy::destroyWithUndo(entt::entity entity) {
        if (!scene || !scene->registry().valid(entity)) return;

        if (undo) undo->recordDestroy(entity, "Delete");
        scene->destroyEntity(entity);
    }

    entt::entity SceneHierarchy::duplicateWithUndo(entt::entity entity) {
        if (!scene) return entt::null;

        const entt::entity copy = scene->duplicate(entity);
        if (copy == entt::null) return entt::null;

        scene->select(copy);
        if (undo) undo->recordCreate(copy, "Duplicate");
        return copy;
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
        drawVoxelSphereSection(entity);
        drawVoxelCaveSection(entity);
        drawMaterialSection(entity);
        drawRigidBodySection(entity);

        ImGui::End();
    }

    void SceneHierarchy::drawTransformSection(entt::entity entity) {
        auto* tf = scene->registry().try_get<core::transform>(entity);
        if (!tf) return;

        if (!ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) return;

        // Opened before the first widget runs, so the value it captures is the
        // one this frame's drag will have started from. track() after each
        // widget reads that widget's grab and release; the entry only reaches
        // the history on the release, so a drag across sixty frames is one
        // Ctrl+Z rather than sixty.
        auto edit = undo->trackComponent(entity, *tf, "Transform");

        bool edited = false;
        edited |= ImGui::DragFloat3("Position", &tf->position.x, 0.05f, 0.0f, 0.0f, "%.3f");
        edit.track();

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
        edit.track();

        // Position and rotation above are deliberately unbounded -- a scene is
        // world-sized and an angle wraps -- but scale is not. A zero on any axis
        // makes the model matrix singular, which is exactly the case
        // XMMatrixDecompose refuses in ViewportPanel::drawGizmo(): the gizmo then
        // silently stops responding, with nothing on screen to say why. Clamping
        // to a lower bound is what stops the inspector expressing a transform the
        // manipulator cannot read back.
        edited |= ImGui::DragFloat3("Scale", &tf->scale.x, 0.01f,
                                    kMinScale, kMaxScale, "%.3f",
                                    ImGuiSliderFlags_AlwaysClamp);
        edit.track();

        if (ImGui::Button("Reset", ImVec2(-1.0f, 0.0f))) {
            tf->position = { 0.0f, 0.0f, 0.0f };
            tf->rotation = { 0.0f, 0.0f, 0.0f };
            tf->scale    = { 1.0f, 1.0f, 1.0f };
            edited = true;

            // A button has no grab and release for track() to bracket, so the
            // edit is recorded outright. It is a single discrete change, which
            // is what commitNow() is for.
            tf->currentMatrix = tf->getMatrix();
            edit.commitNow();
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

        // See drawTransformSection() for what this bracketing does. It matters
        // more here than anywhere else in the inspector: every one of these
        // sliders re-stamps the rock into the density field on the frame it
        // moves, so an ungrouped drag would leave the history holding a hundred
        // entries, each of which would re-dispatch a CUDA kernel when walked
        // back.
        auto edit = undo->trackComponent(entity, *rock, "Rock Shape");

        bool edited = false;

        // ----------------------------------------------------------------------
        // EVERY WIDGET BELOW IS A BOUNDED SLIDER, IN WORLD UNITS
        //
        // Radius used to be a DragFloat, which is why it read as "a slider with
        // no handle": a drag field has no grab to show, it is a number you scrub.
        // It is a Slider now, with kRockRadiusMin/Max as its range, so the handle
        // says at a glance where in the usable range the rock sits.
        //
        // AlwaysClamp on all of them is load-bearing rather than defensive. These
        // values leave the panel and become a dispatch footprint:
        // rockWorldBounds() derives the affected chunk box from radius,
        // ridgeAmplitude and warpStrength together, and a Ctrl+click typing a
        // radius of 10000 asks the modifier to rewrite the entire page pool. The
        // range is the contract, so the widget enforces it rather than trusting
        // the field.
        //
        // Radius is logarithmic because the useful range spans three orders of
        // magnitude -- a pebble and a cliff face are both rocks -- and a linear
        // grab would put everything under a metre in the first two pixels.
        // ----------------------------------------------------------------------
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        // Radius is in metres before core::transform::scale, which the Transform
        // section above owns. Both reach the same kernel; keeping them apart is
        // what lets a rock be stretched into a ridge without its noise stretching
        // with it.
        edited |= ImGui::SliderFloat("Radius", &rock->radius,
                                     core::kRockRadiusMin, core::kRockRadiusMax, "%.2f m",
                                     kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Base sphere radius in metres, before the entity's scale.");
        }

        edited |= ImGui::SliderFloat("Ridge Amplitude", &rock->ridgeAmplitude,
                                     core::kRockRidgeMin, core::kRockRidgeMax, "%.2f x radius", kClamp);
        edit.track();
        edited |= ImGui::SliderFloat("Noise Frequency", &rock->noiseFrequency,
                                     core::kRockFrequencyMin, core::kRockFrequencyMax, "%.3f cyc/m", kClamp);
        edit.track();
        edited |= ImGui::SliderFloat("Warp Strength", &rock->warpStrength,
                                     core::kRockWarpMin, core::kRockWarpMax, "%.2f m", kClamp);
        edit.track();

        int octaves = static_cast<int>(rock->octaves);
        if (ImGui::SliderInt("Octaves", &octaves,
                             core::kRockOctavesMin, core::kRockOctavesMax, "%d", kClamp)) {
            rock->octaves = static_cast<uint32_t>(octaves);
            edited = true;
        }
        edit.track();

        // Was a bare "Blend Radius" slider; it is now the Smoothing control
        // inside the CSG block, gated on a mode that says whether it is read.
        edited |= drawCsgControls(rock->blendMode, rock->blendRadius, rock->layerOrder,
                                  core::kRockBlendMin, core::kRockBlendMax);
        edit.track();

        ImGui::Separator();

        // InputInt commits on Enter or on losing focus, and ImGui reports that
        // through the same IsItemDeactivatedAfterEdit() a slider release does --
        // so it needs no special handling here, only the same track().
        int seed = static_cast<int>(rock->seed);
        if (ImGui::InputInt("Seed", &seed)) {
            rock->seed = static_cast<uint32_t>(seed < 0 ? 0 : seed);
            edited = true;
        }
        edit.track();

        if (ImGui::Button("Randomise", ImVec2(-1.0f, 0.0f))) {
            // Numerical Recipes' LCG. Any full-period generator would do; what
            // matters is that consecutive presses do not land on neighbouring
            // seeds, which the noise hash would turn into similar rocks.
            rock->seed = rock->seed * 1664525u + 1013904223u;
            edited = true;
            edit.commitNow();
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
    // ==========================================================================
    // ANALYTIC SPHERE
    //
    // The same three-part shape as the rock section above -- undo bracketing,
    // clamped widgets, markDirty() at the end -- over a component with almost
    // nothing in it. The commentary here is only about what differs.
    // ==========================================================================
    void SceneHierarchy::drawVoxelSphereSection(entt::entity entity) {
        auto* sphere = scene->registry().try_get<core::VoxelSphereComponent>(entity);
        if (!sphere) return;

        if (!ImGui::CollapsingHeader("Voxel Sphere", ImGuiTreeNodeFlags_DefaultOpen)) return;

        // Same grouping as the rock: one drag is one history entry, not one per
        // frame the mouse moved. See drawVoxelRockSection().
        auto edit = undo->trackComponent(entity, *sphere, "Sphere Shape");

        bool edited = false;

        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        // Logarithmic for the same reason the rock's is: the range spans from
        // sub-voxel to a hundred metres, and the interesting debugging cases are
        // clustered at the bottom of it -- a sphere near the voxel size is where
        // the mesher's behaviour is worth watching.
        edited |= ImGui::SliderFloat("Radius", &sphere->radius,
                                     core::kSphereRadiusMin, core::kSphereRadiusMax, "%.3f m",
                                     kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Exact sphere radius in metres, before the entity's scale.\n"
                              "The surface is |p - c| - r with no displacement of any kind.");
        }

        // DragFloat3 rather than sliders: unlike the radius there is no useful
        // "range" to show a handle within, and the reason to touch this field at
        // all is usually to type an exact number that puts the surface on a
        // chunk boundary.
        edited |= ImGui::DragFloat3("Centre Offset", &sphere->centreOffset.x, 0.01f,
                                    -core::kSphereOffsetLimit, core::kSphereOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Centre in local metres, applied before the transform.\n"
                              "Use it to park the surface across a chunk plane on purpose.");
        }

        // The CSG block replaces what used to be a bare "Blend Radius" slider.
        // The slider is still here -- as Smoothing, inside the block -- but it is
        // now gated on a mode that says whether anything reads it.
        //
        // Worth repeating the sphere's standing warning: every mode but Union
        // bends the result away from the analytic |p - c| - r that makes this
        // shape a measuring instrument. Leave it on Union while debugging.
        edited |= drawCsgControls(sphere->blendMode, sphere->blendRadius, sphere->layerOrder,
                                  core::kSphereBlendMin, core::kSphereBlendMax);
        edit.track();

        // The reach, as the rock section prints it -- but here it is just the
        // radius, which is the entire point of the shape. Saying so where the
        // rock says something more complicated is what makes the contrast
        // visible at the moment someone is comparing the two.
        ImGui::TextDisabled("Reaches %.3f m from centre, before scale.", std::abs(sphere->radius));

        if (edited) {
            scene->markDirty();
        }
    }

    // ==========================================================================
    // CSG CONTROLS
    //
    // Shared by the rock, the sphere and the cave. Three things, and the third
    // is the one people miss:
    //
    //   Blend mode    which CSG operator composites this shape into the field.
    //   Smoothing     the fillet width -- greyed out, not hidden, when the mode
    //                 does not read it. Hiding it would make the row jump as the
    //                 combo changes and leave the user unsure whether the value
    //                 was kept; greying it says "still there, not in play".
    //   Stack order   WHEN this shape is evaluated relative to the others.
    //
    // Stack order matters as much as the operator and is far less obvious. CSG
    // is not commutative: a cave subtracted before a boulder is unioned is a
    // solid boulder, and the same two the other way round is a boulder with a
    // hole in it. Without a control for this the user can author both shapes
    // correctly and get whichever result the evaluation order happened to give.
    // ==========================================================================
    bool SceneHierarchy::drawCsgControls(core::VoxelBlendMode& blendMode,
                                         float& blendRadius,
                                         int32_t& layerOrder,
                                         float smoothMin,
                                         float smoothMax) {
        bool edited = false;

        int current = static_cast<int>(blendMode);
        if (ImGui::Combo("Blend Mode", &current,
                         core::kVoxelBlendModeNames,
                         static_cast<int>(core::VoxelBlendMode::Count))) {
            // Through the clamping converter rather than a raw cast. ImGui
            // cannot return an out-of-range index from a Combo it was handed the
            // count for, but this value reaches a switch in a kernel and the
            // cost of saying so is one call.
            blendMode = core::toVoxelBlendMode(static_cast<uint32_t>(current));
            edited = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How this shape combines with the density already there.\n"
                              "Union adds, Subtract carves, Intersect keeps only the overlap.\n"
                              "Intersect clears everything the shape does not cover, within\n"
                              "the chunks it reaches.");
        }

        // The smoothing width. Disabled on the hard operators, which do not read
        // it -- a live slider that changes nothing is worse than no slider.
        const bool smooth = core::voxelBlendModeIsSmooth(blendMode);

        ImGui::BeginDisabled(!smooth);
        edited |= ImGui::SliderFloat("Smoothing", &blendRadius, smoothMin, smoothMax,
                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(smooth
                ? "Fillet width where this shape meets the surface beneath it."
                : "Only read by the Smooth blend modes. The value is kept, not\n"
                  "cleared, so switching back to Smooth restores it.");
        }

        edited |= ImGui::DragInt("Stack Order", &layerOrder, 0.1f, -999, 999);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Lower evaluates FIRST, so a higher number carves into\n"
                              "what is below it. CSG is order-dependent: a cave cut\n"
                              "before a boulder is unioned is a solid boulder.\n\n"
                              "Ties break on the entity's stable id, so two shapes at\n"
                              "the same order still evaluate the same way every run.");
        }

        return edited;
    }

    // ==========================================================================
    // CAVE
    //
    // The subtractive modifier, and the one whose blend mode is worth checking
    // first when a cave has stopped being a hole: it defaults to SmoothSubtract
    // but is not restricted to it, and a cave set to Union is a boulder.
    // ==========================================================================
    void SceneHierarchy::drawVoxelCaveSection(entt::entity entity) {
        auto* cave = scene->registry().try_get<core::VoxelCaveComponent>(entity);
        if (!cave) return;

        if (!ImGui::CollapsingHeader("Voxel Cave", ImGuiTreeNodeFlags_DefaultOpen)) return;

        // One drag is one history entry, not one per frame the mouse moved --
        // the same bracketing the rock and sphere sections use.
        auto edit = undo->trackComponent(entity, *cave, "Cave Shape");

        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &cave->radius,
                                     core::kCaveRadiusMin, core::kCaveRadiusMax, "%.3f m",
                                     kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Void radius in metres, before the entity's scale.\n"
                              "A non-uniform scale stretches it into a tunnel.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &cave->centreOffset.x, 0.01f,
                                    -core::kCaveOffsetLimit, core::kCaveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        edited |= drawCsgControls(cave->blendMode, cave->blendRadius, cave->layerOrder,
                                  core::kCaveBlendMin, core::kCaveBlendMax);
        edit.track();

        // The cost of the shape, in the resource it actually spends. A cave is
        // the only thing that promotes 2.5D canvas to real voxels, and the page
        // pool is what runs out -- so saying how many chunks this one claims is
        // more useful here than restating its radius.
        ImGui::TextDisabled("Promotes the macro-chunks its bounds cover to 3D voxels.");

        if (edited) {
            scene->markDirty();
        }
    }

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

        // ----------------------------------------------------------------------
        // UNDO COVERS THE INLINE CASE AND DELIBERATELY NOT THE SHARED ONE
        //
        // When this entity owns its material, the widgets below edit its
        // MaterialAssetComponent and an undo is a component value like any
        // other. When it references a .mat, they edit the library's cached copy
        // of a *file* -- shared with every other entity naming that URI, and
        // saved through its own button. Reverting that from the scene's history
        // would silently move objects the user has not selected, and would
        // disagree with a .mat on disk that was never written.
        //
        // Editing a shared material is therefore outside this history, which is
        // the same line the dirty flag below already draws.
        // ----------------------------------------------------------------------
        const bool trackUndo = !referencesAsset;
        auto edit = undo->trackComponent(entity, *component, "Material");
        const auto trackIfInline = [&]() { if (trackUndo) edit.track(); };

        // --- maps -------------------------------------------------------------
        ImGui::TextDisabled("Maps");

        bool edited = false;
        edited |= drawTextureSlot("Albedo", material->albedoUri,
                                  "Base colour. Multiplied by the tint below.");
        edited |= drawTextureSlot("Normal", material->normalUri,
                                  "Tangent-space normal map.");
        edited |= drawTextureSlot("Metal-Rough", material->roughnessUri,
                                  "One packed map feeding both scalars. Which channel each of "
                                  "them reads is set below -- glTF packs roughness in G and "
                                  "metallic in B, an ORM map adds occlusion in R.");

        // The routing, indented under the map it applies to and disabled without
        // one: the combos do nothing at all while the slot is empty, and a live
        // widget that cannot affect the picture is worse than a greyed one.
        ImGui::BeginDisabled(material->roughnessUri.empty());
        ImGui::Indent();

        edited |= drawChannelCombo("Roughness channel", material->roughnessChannel,
                                   "Channel of the packed map multiplied into Roughness below. "
                                   "G for a glTF metallic-roughness map.");
        trackIfInline();
        edited |= drawChannelCombo("Metallic channel", material->metallicChannel,
                                   "Channel of the packed map multiplied into Metallic below. "
                                   "B for a glTF metallic-roughness map.");
        trackIfInline();

        ImGui::Unindent();
        ImGui::EndDisabled();

        ImGui::Spacing();

        // --- factors ------------------------------------------------------------
        ImGui::TextDisabled("Factors");

        edited |= ImGui::ColorEdit4("Base colour", &material->baseColor.x);
        trackIfInline();
        edited |= ImGui::ColorEdit3("Emissive", &material->emissive.x);
        trackIfInline();
        edited |= ImGui::SliderFloat("Roughness", &material->roughness, 0.0f, 1.0f, "%.2f");
        trackIfInline();
        edited |= ImGui::SliderFloat("Metallic",  &material->metallic,  0.0f, 1.0f, "%.2f");
        trackIfInline();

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

    bool SceneHierarchy::drawChannelCombo(const char* label, core::TextureChannel& channel,
                                          const char* tooltip) {
        ImGui::PushID(label);

        // Sized to the four one-letter options rather than to the panel: this is
        // a four-way choice, and a combo stretched across the inspector reads as
        // though it might hold a texture name.
        const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
        ImGui::SetNextItemWidth(ImGui::GetFrameHeight() * 2.5f);

        // Round-tripped through int because that is what ImGui::Combo writes, and
        // through toTextureChannel() on the way back so the component can only
        // ever hold a value the enum names -- the same clamp the serialiser
        // applies to a hand-edited file.
        int current = static_cast<int>(channel);
        bool changed = false;

        if (ImGui::Combo("##channel", &current,
                         core::kTextureChannelNames,
                         static_cast<int>(std::size(core::kTextureChannelNames)))) {
            channel = core::toTextureChannel(static_cast<uint32_t>(current));
            changed = true;
        }

        // AllowWhenDisabled, because the greyed case is exactly the one that needs
        // explaining: the combo is inert until a packed map is assigned, and the
        // tooltip is where that is said.
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("%s", tooltip);
        }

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
                const core::RigidBodyComponent added{};
                world.emplace<core::RigidBodyComponent>(entity, added);
                scene->markDirty();

                // The mirror of Remove below, and the same command class with
                // the sense flipped -- so undo takes the body away again and
                // redo puts it back, rather than both adding it.
                if (undo) undo->recordAddition<core::RigidBodyComponent>(entity, added, "Add Rigid Body");
            }
            return;
        }

        if (!ImGui::CollapsingHeader("Rigid Body", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *body, "Rigid Body");
        bool edited = false;

        // A combo and a checkbox change on the click that closes them, with no
        // drag in between -- but ImGui still reports the activate/deactivate
        // pair, so track() covers them exactly as it covers a slider. There is
        // no third case to remember.
        const char* shapeNames[] = { "Box", "Sphere", "Capsule" };
        int shape = static_cast<int>(body->shape);
        if (ImGui::Combo("Shape", &shape, shapeNames, IM_ARRAYSIZE(shapeNames))) {
            body->shape = static_cast<core::ColliderShape>(shape);
            edited = true;
        }
        edit.track();

        edited |= ImGui::Checkbox("Static", &body->isStatic);
        edit.track();
        ImGui::SameLine();
        edited |= ImGui::Checkbox("Fit to mesh", &body->autoFitCollider);
        edit.track();

        // The manual extents are meaningless while the collider is derived from
        // the mesh AABB, so they are disabled rather than hidden -- keeping them
        // visible shows what Play will overwrite.
        ImGui::BeginDisabled(body->autoFitCollider);
        switch (body->shape) {
        case core::ColliderShape::Box:
            edited |= ImGui::DragFloat3("Half extents", &body->halfExtents.x, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            break;
        case core::ColliderShape::Sphere:
            edited |= ImGui::DragFloat("Radius", &body->radius, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            break;
        case core::ColliderShape::Capsule:
            edited |= ImGui::DragFloat("Radius", &body->radius, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            edited |= ImGui::DragFloat("Half height", &body->halfHeight, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            break;
        }
        ImGui::EndDisabled();

        ImGui::BeginDisabled(body->isStatic);
        edited |= ImGui::DragFloat("Mass", &body->mass, 0.1f, 0.0f, 100000.0f, "%.2f kg");
        edit.track();
        if (body->mass <= 0.0f) {
            ImGui::SameLine();
            ImGui::TextDisabled("(from volume)");
        }
        edited |= ImGui::DragFloat("Gravity factor", &body->gravityFactor, 0.01f, -4.0f, 4.0f, "%.2f");
        edit.track();
        ImGui::EndDisabled();

        edited |= ImGui::SliderFloat("Friction", &body->friction, 0.0f, 1.0f, "%.2f");
        edit.track();
        edited |= ImGui::SliderFloat("Restitution", &body->restitution, 0.0f, 1.0f, "%.2f");
        edit.track();

        ImGui::Spacing();
        if (ImGui::Button("Remove Rigid Body", ImVec2(-1.0f, 0.0f))) {
            // A presence command, not a value one, and the difference is visible
            // the moment anyone presses Ctrl+Y. ComponentValueCommand::apply() is
            // an emplace_or_replace, so recording this as a value edit would give
            // it an undo that correctly puts the body back and a redo that puts
            // it back a second time instead of removing it.
            //
            // Recorded before the removal, because the record carries the
            // component's value and there is nothing to copy afterwards.
            if (undo) {
                undo->recordRemoval<core::RigidBodyComponent>(entity, *body, "Remove Rigid Body");
            }

            world.remove<core::RigidBodyComponent>(entity);
            edited = true;
        }

        if (edited) scene->markDirty();
    }
}
