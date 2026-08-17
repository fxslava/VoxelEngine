#include "editor/panels/sceneHierarchy.h"

#include "editor/thumbnailCache.h"

#include <algorithm>

#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "compute/svo/csgTree.h"
#include "core/engineContext.h"
#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/panels/assetBrowser.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/sceneSerializer.h"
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

    // A short glyph per operator, so a deep tree reads at a glance rather than
    // by comparing five words that all start with "S". ASCII rather than the
    // set-theory symbols the design sketches with: the editor's font atlas is
    // the default one, and a missing glyph draws as a box.
    const char* blendModeGlyph(core::VoxelBlendMode mode) {
        switch (mode) {
        case core::VoxelBlendMode::Union:          return "(+)";
        case core::VoxelBlendMode::Subtract:       return "(-)";
        case core::VoxelBlendMode::Intersect:      return "(&)";
        case core::VoxelBlendMode::SmoothUnion:    return "(~+)";
        case core::VoxelBlendMode::SmoothSubtract: return "(~-)";
        default:                                   return "(?)";
        }
    }

    // ------------------------------------------------------------------------
    // THE DRAG PAYLOAD
    //
    // A UUID, not an entt::entity and not a pointer. The drag survives across
    // frames and the drop is handled after the walk that started it, by which
    // point a handle may name a different object -- and ImGui copies the payload
    // bytes, so anything with a lifetime would be a dangling one.
    //
    // Deliberately a different id from kAssetDragDropId: the outliner is a drop
    // target for both, and one id would let a .gltf land in an operand slot.
    // ------------------------------------------------------------------------
    constexpr const char* kCsgNodeDragDropId = "DND_CSG_NODE";

    // Green accepts, red refuses. Drawn instead of ImGui's default rectangle,
    // which says only "something can land here" and not whether it may -- and
    // "may" is the whole question when the drop could form a cycle.
    constexpr ImU32 kDropLegalColour   = IM_COL32(120, 200, 120, 255);
    constexpr ImU32 kDropRefusedColour = IM_COL32(220,  90,  90, 255);

    const char* primitiveKindName(core::VoxelPrimitiveKind kind) {
        const auto index = static_cast<size_t>(kind);
        return (index < static_cast<size_t>(core::VoxelPrimitiveKind::Count))
             ? core::kVoxelPrimitiveKindNames[index]
             : "shape";
    }
}

namespace editor {

    // Both out of line, so the unique_ptr to a forward-declared CsgTree only
    // needs the definition in this one translation unit.
    SceneHierarchy::SceneHierarchy() = default;

    SceneHierarchy::~SceneHierarchy() = default;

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

        // ====================================================================
        // NO TOOLBAR.
        //
        // Add Object, Duplicate and Delete used to sit in a row of buttons
        // across the top. Two of the three acted on the SELECTION, which meant a
        // permanently visible control that is disabled most of the time and,
        // when it is not, is nowhere near the row it acts on -- the user picks a
        // row, travels to the top of the panel, and reads a label to confirm
        // what it will hit. Every outliner worth copying puts those on the row
        // itself.
        //
        // They are all in the right-click menus now: on a row for the things
        // that act on a row, and on empty space for creation. See
        // drawEmptySpaceContextMenu().
        // ====================================================================

        // The tree's derived state, taken once and read by every row below.
        // Rebuilding per row would let a reparent performed halfway through the
        // walk change the list ImGui is already submitting.
        scene->refreshCsgTree();
        csgTree = &scene->csgTree();

        drawCsgSection();

        // --- list -------------------------------------------------------------
        const entt::registry& world = scene->registry();

        size_t count = 0;
        for (const entt::entity entity : world.view<entt::entity>()) {
            // A CSG node's row belongs to the section above. Drawing it here as
            // well would give it two rows -- two places to select it from, two
            // context menus, and a reparent whose source row is ambiguous.
            if (isCsgNode(entity)) {
                ++count;
                continue;
            }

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

            // Right-clicking the empty area is CREATION, which is the only
            // outliner action with no row to hang off. Registered on the
            // invisible item rather than on the window, so it cannot fire on top
            // of a row's own menu.
            ImGui::OpenPopupOnItemClick("##emptySpaceMenu", ImGuiPopupFlags_MouseButtonRight);
        }

        drawEmptySpaceContextMenu();

        // F2 renames the selection, which is what every outliner in every DCC
        // binds it to. Tested against the WINDOW rather than globally: F2 in the
        // viewport is not a rename, and the panel that owns the list is the one
        // allowed to claim the key.
        if (outlinerFocused && scene->hasSelection() && renaming == entt::null &&
            ImGui::IsKeyPressed(ImGuiKey_F2, /*repeat*/ false)) {
            beginRename(scene->selection());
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

        // ...and so is a reparent, for the same reason plus one: the move edits
        // two operator components, so performing it mid-walk would leave the
        // remaining rows drawn from a tree snapshot that no longer describes the
        // registry.
        if (pendingReparent.node != 0) {
            if (undo) {
                undo->reparentCsgNode(pendingReparent.node,
                                      pendingReparent.parent,
                                      pendingReparent.slot);
            }
            pendingReparent = PendingReparent{};
        }

        // A layer reorder, which rewrites layerOrder across the whole stack.
        // Before the create below for the same reason the reparent is: both are
        // structural, and the create is the one that invalidates the most.
        if (pendingReorder.layer != 0) {
            applyLayerReorder(pendingReorder.layer, pendingReorder.insert);
            pendingReorder = PendingReorder{};
        }

        // Create-and-assign, last, because it does both of the above: it adds an
        // entity AND writes a slot. Deferring it is what keeps the tree snapshot
        // every row above was drawn from valid for the whole of the walk.
        if (pendingCreate.active) {
            // At the origin, like every other Add. The node is about to be given
            // a place in the expression, which is the position that matters --
            // and its transform is LOCAL to the operator adopting it, so an
            // origin-relative offset would put it somewhere the user did not
            // click.
            const entt::entity created = pendingCreate.isOperator
                ? scene->instantiateCsgOperator(
                      pendingCreate.operatorMode,
                      core::kVoxelBlendModeNames[static_cast<size_t>(pendingCreate.operatorMode)],
                      { 0.0f, 0.0f, 0.0f })
                : scene->instantiateCsgPrimitive(
                      pendingCreate.primitiveKind,
                      core::kVoxelPrimitiveKindNames[static_cast<size_t>(pendingCreate.primitiveKind)],
                      { 0.0f, 0.0f, 0.0f });

            if (created != entt::null) {
                if (undo) {
                    undo->recordCreateInSlot(created, pendingCreate.parent, pendingCreate.slot,
                                             "Create CSG Node");
                } else {
                    // No history in this host. The assignment still has to
                    // happen, or the node is created loose and the click did
                    // something other than what it said.
                    const entt::entity parent = scene->findByUUID(pendingCreate.parent);
                    entt::registry& registry = scene->registry();

                    if (parent != entt::null && registry.valid(parent)) {
                        if (auto* op = registry.try_get<core::VoxelOperatorComponent>(parent)) {
                            const uint64_t uuid = scene->uuidOf(created);
                            (pendingCreate.slot == 0 ? op->operandA : op->operandB) = uuid;
                        }
                    }
                }
                scene->select(created);
            }

            pendingCreate = PendingCreate{};
        }
    }

    // ==========================================================================
    // CREATION
    //
    // Reached by right-clicking empty space in the outliner -- there is no
    // toolbar button any more, see drawOutliner(). Types that exist without an
    // asset behind them; anything with geometry to stream comes in through the
    // Content Browser, which is why there is no "Add Mesh" here.
    // ==========================================================================
    void SceneHierarchy::drawEmptySpaceContextMenu() {
        if (!ImGui::BeginPopup("##emptySpaceMenu")) return;

        drawAddObjectMenu();

        ImGui::EndPopup();
    }

    void SceneHierarchy::drawAddObjectMenu() {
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
        // dispatch it, and a shape that silently does nothing is worse than one
        // the menu explains it cannot make.
        const bool voxelsAvailable = (context && context->cmdApplyRock != nullptr);

        ImGui::BeginDisabled(!voxelsAvailable);

        // The CSG roster, INLINE rather than behind a "CSG Node" submenu. It
        // used to be nested below three flat-stack modifiers, which put the
        // things this editor is actually for one level deeper than the things it
        // is migrating away from.
        drawAddCsgMenu();

        ImGui::EndDisabled();

        if (!voxelsAvailable && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Voxel editing is unavailable: CUDA is not running.");
        }
    }

    // ==========================================================================
    // THE CSG ROSTER
    //
    // ---- WHAT IS NOT HERE ANY MORE -------------------------------------------
    //
    // "Analytic Sphere" is gone. It was a flat-stack modifier that drew an exact
    // sphere SDF, which is precisely what the CSG Sphere primitive is -- two menu
    // entries, two dispatch paths and two inspectors for one shape, distinguished
    // only by which era of the engine had made it. The CSG one is the survivor:
    // it can go in an operator slot, and the other could not.
    //
    // ---- AUTO-WRAPPING -------------------------------------------------------
    //
    // Everything created HERE lands at the root, and a root gets wrapped in a
    // Procedural Layer on the way. An AST node has no blend mode, so a primitive
    // sitting loose at the root has nothing to say about how it meets the world;
    // wrapping it means the first thing a user makes is already something they
    // can turn into a carve, reorder or mute as a unit.
    //
    // Creation into a SLOT does not wrap -- see drawCsgSlotCreateMenu(). A node
    // in a slot is part of an expression that already has a layer above it, and
    // a compositor in the middle of a tree is a category error.
    // ==========================================================================
    void SceneHierarchy::drawAddCsgMenu() {
        // Creates `node`, wraps it in a layer, selects it, and records the pair
        // as ONE history entry. The selection lands on the NODE rather than the
        // layer: the node is what the user asked for and what the gizmo should
        // grab, and the layer is scaffolding they can click when they want it.
        const auto createWrapped = [&](entt::entity node, const char* label) {
            if (node == entt::null) return;

            const entt::entity layer = scene->wrapInProceduralLayer(node);
            scene->select(node);

            if (!undo) return;

            if (layer == entt::null) undo->recordCreate(node, label);
            else                     undo->recordCreateWrapped(node, layer, label);
        };

        // --- the pure primitives ---------------------------------------------
        //
        // Rock is deliberately NOT in this list. It is a CSG primitive like any
        // other and evaluates through the same interpreter, but it is the only
        // one whose surface is noise rather than a closed form -- five extra
        // parameters, a seed, and a shape you tune rather than specify. Mixed in
        // with Sphere and Box it is the loudest entry in a menu of exact shapes.
        for (uint32_t index = 0; index < static_cast<uint32_t>(core::VoxelPrimitiveKind::Count); ++index) {
            const auto kind = core::toVoxelPrimitiveKind(index);
            if (kind == core::VoxelPrimitiveKind::Rock) continue;

            if (ImGui::MenuItem(core::kVoxelPrimitiveKindNames[index])) {
                createWrapped(scene->instantiateCsgPrimitive(
                                  kind, core::kVoxelPrimitiveKindNames[index], { 0.0f, 0.0f, 0.0f }),
                              "Create CSG Primitive");
            }
        }

        ImGui::Separator();

        // --- operators --------------------------------------------------------
        //
        // An operator is what makes the tree a tree: a scene full of primitives
        // with nothing joining them is the flat stack with extra steps.
        if (ImGui::BeginMenu("Operator")) {
            static constexpr struct { core::VoxelBlendMode mode; const char* tooltip; } kOperators[] = {
                { core::VoxelBlendMode::Union,
                  "Keeps everything either operand covers." },
                { core::VoxelBlendMode::Subtract,
                  "Carves B out of A. B can never enlarge the result --\n"
                  "a chunk that misses A misses the whole node." },
                { core::VoxelBlendMode::Intersect,
                  "Keeps only what BOTH operands cover.\n\n"
                  "Powerful and easy to use catastrophically: an intersect\n"
                  "near the root deletes almost everything." },
                { core::VoxelBlendMode::SmoothUnion,
                  "Union with a fillet of width Smoothing where the two meet." },
                { core::VoxelBlendMode::SmoothSubtract,
                  "Subtract with a fillet. What makes a cave mouth read as\n"
                  "a cave rather than as a drilled hole." },
            };

            for (const auto& entry : kOperators) {
                const char* label = core::kVoxelBlendModeNames[static_cast<size_t>(entry.mode)];

                if (ImGui::MenuItem(label)) {
                    createWrapped(scene->instantiateCsgOperator(entry.mode, label, { 0.0f, 0.0f, 0.0f }),
                                  "Create CSG Operator");
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", entry.tooltip);
            }
            ImGui::EndMenu();
        }

        // --- the noisy one, in its own category -------------------------------
        if (ImGui::BeginMenu("Procedural")) {
            if (ImGui::MenuItem("Rock")) {
                createWrapped(scene->instantiateCsgPrimitive(
                                  core::VoxelPrimitiveKind::Rock, "Rock", { 0.0f, 0.0f, 0.0f }),
                              "Create Procedural Rock");
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("A sphere displaced by ridged multi-fractal noise.\n"
                                  "Tuned rather than specified -- amplitude, frequency,\n"
                                  "warp, octaves and a seed.");
            }
            ImGui::EndMenu();
        }

        ImGui::Separator();

        // --- the base substrate ----------------------------------------------
        //
        // A singleton, so the item is disabled once it exists rather than hidden:
        // hiding it would leave a user who is looking for terrain with nothing to
        // find and no explanation.
        const bool haveCanvas = scene->terrainCanvasNode() != entt::null;

        ImGui::BeginDisabled(haveCanvas);
        if (ImGui::MenuItem("Terrain Canvas")) {
            // NOT wrapped. The canvas is the base substrate -- layer zero by
            // construction -- and has no blend mode because there is nothing
            // beneath it to blend with. Putting it in a procedural layer would
            // be claiming otherwise.
            const entt::entity created = scene->ensureTerrainCanvasNode();
            scene->select(created);
            if (undo) undo->recordCreate(created, "Promote Terrain Canvas");
        }
        ImGui::EndDisabled();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip(haveCanvas
                ? "The scene already has a canvas node."
                : "Promotes the terrain to a node in the tree, so it can be\n"
                  "turned off or used as an operand -- Subtract the canvas\n"
                  "from a sphere to bite the ground out of it.");
        }

        // --- what is left of the flat stack -----------------------------------
        //
        // Tucked away rather than deleted. These dispatch through the legacy
        // per-modifier path, not through the tree, and they exist so a scene
        // authored before the AST can still be extended in the terms it was
        // written in. Nothing new should be built out of them -- the CSG
        // primitives above do everything these do and compose as well.
        ImGui::Separator();

        if (ImGui::BeginMenu("Legacy (flat stack)")) {
            if (ImGui::MenuItem("Procedural Rock")) {
                const entt::entity created = scene->instantiateRock("Rock", { 0.0f, 0.0f, 0.0f });
                scene->select(created);
                if (undo) undo->recordCreate(created, "Create Rock");
            }

            if (ImGui::MenuItem("Cave (subtractive)")) {
                const entt::entity created = scene->instantiateCave("Cave", { 0.0f, 0.0f, 0.0f });
                scene->select(created);
                if (undo) undo->recordCreate(created, "Create Cave");
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Carves a void out of the density beneath it.\n"
                                  "Invisible until dragged into ground -- subtracting\n"
                                  "from air leaves air.");
            }
            ImGui::EndMenu();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Modifiers on the pre-AST dispatch path. Kept so an older\n"
                              "scene can still be extended; use the CSG primitives above\n"
                              "for anything new.");
        }
    }

    // ==========================================================================
    // THE CSG TREE VIEW
    //
    // The outliner's second mode, and the first place in this editor where a
    // row's position carries meaning. In the flat list a row's index says
    // nothing; here, a row's INDENTATION is the expression -- which operand of
    // which operator this shape is -- and its slot label is the difference
    // between Subtract(A,B) and Subtract(B,A).
    //
    // Consequently the rows are driven off CsgTree rather than off the registry.
    // The registry knows which entities carry which components; only the tree
    // knows the order, the parentage and which slot each child sits in, and
    // re-deriving any of that per row would be a second implementation for the
    // first to disagree with.
    // ==========================================================================
    bool SceneHierarchy::isCsgNode(entt::entity entity) const {
        return scene && scene->registry().all_of<core::VoxelNodeComponent>(entity);
    }

    // ==========================================================================
    // DRAG AND DROP
    //
    // The tree is built by dragging, so these two functions are the feature. Two
    // properties they have to hold, and the second is the one that is easy to
    // get wrong:
    //
    //   1. A drop must not be able to form a cycle. canParent() answers that in
    //      O(depth), which is cheap enough to call per hovered row per frame.
    //   2. An illegal drop must be VISIBLY illegal while the mouse is still
    //      down. Accepting it and then refusing on release leaves the user with
    //      a drag that did nothing and no statement of why, which reads as the
    //      editor having dropped the input.
    //
    // ImGuiDragDropFlags_AcceptBeforeDelivery is what buys (2): the payload is
    // returned while hovering, so the legality test runs every frame of the drag
    // and only a legal target is ever delivered.
    // ==========================================================================
    // ==========================================================================
    // REORDERING THE STACK
    //
    // layerOrder decides which layer composites first, and for Subtract and
    // Intersect that is not a preference -- "caves carve rock" and "rock fills
    // caves" are different worlds. It was authorable only as a number in the
    // Inspector, which is an odd way to express "put this one above that one".
    // ==========================================================================
    void SceneHierarchy::drawLayerReorderGap(int insertIndex) {
        // A full-width, deliberately thin strip. Thin because it sits between
        // two rows that are themselves drop targets meaning something else, and
        // a fat gap would steal drops aimed at the row.
        const float width = ImGui::GetContentRegionAvail().x;
        if (width <= 0.0f) return;

        const ImVec2 cursor = ImGui::GetCursorScreenPos();

        ImGui::PushID(insertIndex);
        ImGui::InvisibleButton("##layerGap", ImVec2(width, 5.0f));
        ImGui::PopID();

        if (!ImGui::BeginDragDropTarget()) return;

        // AcceptBeforeDelivery so the line can be drawn while the pointer is
        // merely over the gap; the drop itself is taken on IsDelivery().
        const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(
            kCsgNodeDragDropId,
            ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);

        if (payload && payload->Data) {
            uint64_t dragged = 0;
            std::memcpy(&dragged, payload->Data, sizeof(dragged));

            // ONLY A PROCEDURAL LAYER HAS A POSITION IN THE STACK. Dropping a
            // primitive here would be asking to order something that has no
            // order -- so the line simply does not appear, and the drag falls
            // through to whatever else is under the pointer.
            const compute::svo::CsgNode* node = csgTree->find(dragged);
            const bool reorderable = node && node->isProceduralLayer;

            if (reorderable) {
                // The insertion line, drawn where the layer would land. An
                // accent colour rather than the drop-target rectangle: a
                // rectangle says "into this", and this is "between these".
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(cursor.x, cursor.y + 2.0f),
                    ImVec2(cursor.x + width, cursor.y + 2.0f),
                    ImGui::GetColorU32(ImVec4(0.35f, 0.72f, 0.42f, 1.0f)), 2.5f);

                if (payload->IsDelivery()) {
                    pendingReorder = PendingReorder{ dragged, insertIndex };
                }
            }
        }

        ImGui::EndDragDropTarget();
    }

    void SceneHierarchy::applyLayerReorder(uint64_t layer, int insertIndex) {
        if (!scene || layer == 0) return;

        // Refreshed first. This runs at the end of the frame, after the deferred
        // reparent above may already have restructured the registry -- and
        // renumbering against a stack that no longer exists would write orders
        // onto the wrong layers. The two cannot both fire from one drag, but
        // "cannot happen today" is not a thing to leave load-bearing.
        scene->refreshCsgTree();
        csgTree = &scene->csgTree();

        entt::registry& world = scene->registry();

        // The stack as it stands, procedural layers only. Taken from the TREE
        // rather than from a registry view, because the tree is what defines the
        // order the compiler folds them in -- and reordering against a different
        // sequence from the one on screen is how a drag lands somewhere the user
        // did not aim.
        std::vector<uint64_t> order;
        for (const uint64_t uuid : csgTree->layerStack()) {
            const compute::svo::CsgNode* node = csgTree->find(uuid);
            if (node && node->isProceduralLayer) order.push_back(uuid);
        }

        const auto found = std::find(order.begin(), order.end(), layer);
        if (found == order.end()) return;

        const int from = static_cast<int>(std::distance(order.begin(), found));

        // Removing before inserting shifts every later index down by one, so a
        // drop BELOW the dragged layer's own position has to compensate. Without
        // this, dragging a layer one place down does nothing at all -- the
        // classic off-by-one of every list reorder.
        int to = insertIndex;
        if (to > from) --to;

        to = std::clamp(to, 0, static_cast<int>(order.size()) - 1);
        if (to == from) return;

        order.erase(found);
        order.insert(order.begin() + to, layer);

        // --- renumber densely -------------------------------------------------
        //
        // 0..N-1 over the whole stack rather than picking a value between two
        // neighbours. Fractional or gapped orders drift toward collisions after
        // enough drags, and a collision is resolved by UUID -- which is random,
        // so two layers would swap for no reason the user could see.
        std::vector<EditorUndo::BatchEntry<core::ProceduralLayerComponent>> edits;
        edits.reserve(order.size());

        for (size_t i = 0; i < order.size(); ++i) {
            const entt::entity entity = scene->findByUUID(order[i]);
            if (entity == entt::null) continue;

            auto* component = world.try_get<core::ProceduralLayerComponent>(entity);
            if (!component) continue;

            const int32_t next = static_cast<int32_t>(i);
            if (component->layerOrder == next) continue;   // unmoved; nothing to record

            EditorUndo::BatchEntry<core::ProceduralLayerComponent> edit;
            edit.uuid   = order[i];
            edit.before = *component;

            component->layerOrder = next;
            edit.after = *component;

            edits.push_back(edit);
        }

        if (edits.empty()) return;

        if (undo) undo->recordBatchChange(edits, "Reorder Layer");
        scene->markDirty();
    }

    void SceneHierarchy::csgDragSource(uint64_t uuid, const char* label) {
        if (uuid == 0) return;

        if (!ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceNoDisableHover)) return;

        // By value. ImGui memcpy's the payload and hands it back at the drop,
        // which may be several frames later and after the registry has changed.
        ImGui::SetDragDropPayload(kCsgNodeDragDropId, &uuid, sizeof(uuid));

        // The tooltip is the whole of the drag's feedback until a target is
        // hovered, so it names what is moving rather than showing a generic
        // marker.
        ImGui::TextUnformatted(label);

        ImGui::EndDragDropSource();
    }

    void SceneHierarchy::csgDropTarget(uint64_t parentUuid, int slot) {
        if (!csgTree || parentUuid == 0) return;
        if (!ImGui::BeginDragDropTarget()) return;

        // AcceptNoDrawDefaultRect as well, because the rectangle is drawn below
        // in a colour that carries the verdict.
        const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(
            kCsgNodeDragDropId,
            ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);

        if (payload && payload->Data != nullptr && payload->DataSize == sizeof(uint64_t)) {
            uint64_t dragged = 0;
            std::memcpy(&dragged, payload->Data, sizeof(dragged));

            const compute::svo::CsgNode* target = csgTree->find(parentUuid);

            // -1 means "wherever there is room", which is what dropping onto an
            // operator's own row asks for. A is tried first, so a half-built
            // Subtract fills its minuend before its subtrahend -- the order the
            // rows are read in.
            int resolvedSlot = slot;
            if (target && target->isOperator && resolvedSlot < 0) {
                if (target->operandA == 0)      resolvedSlot = 0;
                else if (target->operandB == 0) resolvedSlot = 1;
            }

            // Every reason a drop can be refused, in one expression:
            //   * the target has no such slot (it is not an operator, or both of
            //     its slots are full and none was named),
            //   * the node is already sitting there, so the move is a no-op that
            //     would still cost a history entry,
            //   * canParent() says it would put a node inside its own subtree or
            //     push the tree past the depth cap.
            const bool haveSlot = target && target->isOperator
                               && resolvedSlot >= 0 && resolvedSlot <= 1;

            const bool alreadyThere = haveSlot
                && ((resolvedSlot == 0 ? target->operandA : target->operandB) == dragged);

            const bool legal = haveSlot && !alreadyThere
                            && csgTree->canParent(dragged, parentUuid);

            ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                                                legal ? kDropLegalColour : kDropRefusedColour,
                                                0.0f, 0, 2.0f);

            if (!legal) {
                // Said in words as well as in colour. A refused drop onto a
                // descendant is the case a user will hit while learning the
                // tree, and "it went red" is not an explanation.
                ImGui::BeginTooltip();
                if (!haveSlot)          ImGui::TextUnformatted("Both operands are full - drop on a slot row to replace one.");
                else if (alreadyThere)  ImGui::TextUnformatted("Already in this slot.");
                else                    ImGui::TextUnformatted("A node cannot be placed inside its own subtree.");
                ImGui::EndTooltip();
            }

            if (legal && payload->IsDelivery()) {
                pendingReparent = PendingReparent{ dragged, parentUuid, resolvedSlot };
            }
        }

        ImGui::EndDragDropTarget();
    }

    void SceneHierarchy::drawCsgSection() {
        if (!csgTree) return;

        const bool haveNodes = csgTree->nodeCount() != 0 || !csgTree->rejected().empty();
        if (!haveNodes) return;

        if (!ImGui::CollapsingHeader("CSG Tree", ImGuiTreeNodeFlags_DefaultOpen)) return;

        // ====================================================================
        // THE TREE'S OWN METRICS, for the length of this section only.
        //
        // Three changes, and each is doing one job:
        //
        //   IndentSpacing   wider than the default. Indentation IS the
        //                   expression here -- which operand of which operator a
        //                   shape is -- so it has to survive being scanned down
        //                   a column at a glance rather than being measured.
        //   ItemSpacing.y   a little air between rows. Every row now carries a
        //                   rendered icon at text height, and icons packed at
        //                   the default two pixels read as a contact sheet.
        //   FramePadding.y  the same air inside the eye toggle, so the checkbox
        //                   stays vertically centred against the taller row
        //                   instead of pinning itself to the top.
        //
        // Scoped rather than global: the flat entity list below is a list, not a
        // tree, and does not want any of this.
        // ====================================================================
        const ImGuiStyle& style = ImGui::GetStyle();

        ImGui::PushStyleVar(ImGuiStyleVar_IndentSpacing, style.IndentSpacing * 1.35f);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                            ImVec2(style.ItemSpacing.x, style.ItemSpacing.y + 3.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(style.FramePadding.x, style.FramePadding.y + 1.0f));

        // THE LAYER STACK, not roots(). The two have identical membership and
        // different meanings: roots() is "whatever has no parent", in id order,
        // and this is the order the compiler actually folds them in -- substrate
        // first, then each procedural layer at its authored position.
        //
        // Showing the id order instead would put a carve layer above the thing
        // it carves as often as not, which is a picture of an expression the
        // engine is not evaluating.
        // A gap above every procedural layer and one below the last, so every
        // position in the stack is reachable. The substrate gets none: it is
        // layer zero by construction and there is no position above it.
        int layerIndex = 0;

        for (const uint64_t rootUuid : csgTree->layerStack()) {
            const compute::svo::CsgNode* root = csgTree->find(rootUuid);
            if (!root) continue;

            if (root->isProceduralLayer) drawLayerReorderGap(layerIndex++);

            drawCsgNodeRow(*root);
        }

        if (layerIndex > 0) drawLayerReorderGap(layerIndex);

        ImGui::PopStyleVar(3);

        // Nodes no root reaches: a cycle in the slots, or a subtree past the
        // depth cap. Shown rather than silently dropped -- they are still in the
        // scene file, and a node that has vanished from the outliner with no
        // explanation is worse than one labelled as unreachable.
        if (!csgTree->rejected().empty()) {
            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.86f, 0.36f, 0.34f, 1.0f),
                               "%zu node(s) unreachable", csgTree->rejected().size());
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("These sit in a cycle of operand slots, or below the\n"
                                  "%d-level depth cap. They compile to empty and produce\n"
                                  "no geometry.", core::kMaxCsgDepth);
            }
        }

        ImGui::Separator();
    }

    // ==========================================================================
    // THE ROW ICON
    //
    // WHY A RENDER AND NOT A GLYPH. The Outliner's job is to let someone find a
    // shape in a tree of twenty of them, and the fastest way to recognise a
    // capsule is to see a capsule. A font icon would need a character that
    // already means "capsule" -- there is not one -- and a text tag makes every
    // row the same shape, which is what the right-hand column is already for.
    //
    // It goes through ThumbnailCache rather than a second renderer, so the
    // budget, the two-renders-per-frame throttle and the descriptor lifetime are
    // the ones the Content Browser has already had to get right. The meshes are
    // procedural and always resident (SystemAssetFactory), so unlike an asset
    // preview these appear within a frame or two of the panel opening and never
    // wait on I/O.
    // ==========================================================================
    void SceneHierarchy::drawCsgNodeIcon(const compute::svo::CsgNode& node) {
        // ====================================================================
        // SIZE
        //
        // Matched to the text line height, this came out at roughly thirteen
        // pixels -- enough to say "there is a picture here" and not enough to
        // say what of, which is the entire job.
        //
        // 1.6x line height lands at 22-24 px at the default font and scales with
        // it, so the icons stay proportionate if the editor font changes rather
        // than being pinned to a magic 24. The rows were already given extra
        // vertical spacing when the tree got its own metrics (see
        // drawCsgSection), so this costs no additional row height.
        // ====================================================================
        const float size = ImGui::GetTextLineHeight() * 1.6f;

        const char* uri = nullptr;

        if (node.isProceduralLayer)  uri = "sys://meshes/layer";
        else if (node.isOperator)    uri = "sys://meshes/operator";
        else if (node.isLayer)       uri = "sys://meshes/terrain";
        else if (node.isPrimitive) {
            switch (node.kind) {
            case core::VoxelPrimitiveKind::Sphere:   uri = "sys://meshes/sphere";   break;
            case core::VoxelPrimitiveKind::Box:      uri = "sys://meshes/cube";     break;
            case core::VoxelPrimitiveKind::Cylinder: uri = "sys://meshes/cylinder"; break;
            case core::VoxelPrimitiveKind::Capsule:  uri = "sys://meshes/capsule";  break;

            // The rock has no icon mesh of its own: a noisy blob at this size is
            // a sphere with worse edges, and generating one would spend a
            // bindless slot to be indistinguishable.
            case core::VoxelPrimitiveKind::Rock:     uri = "sys://meshes/sphere";   break;

            case core::VoxelPrimitiveKind::Count:
            default: break;
            }
        }

        // `hovered` is false throughout. It is what licenses a STREAMING LOAD in
        // the Content Browser, and these meshes are procedural and already
        // resident -- asking would only invite a file read for a URI with no
        // file behind it.
        const ImTextureID icon = (thumbnails && uri)
                               ? thumbnails->request(uri, ThumbnailKind::Mesh, /*hovered*/ false)
                               : 0;

        // The icon is now taller than a line of text, so the row's baseline has
        // to be nudged down by half the difference or the label rides along the
        // icon's top edge.
        const float textOffset = (size - ImGui::GetTextLineHeight()) * 0.5f;

        if (icon) ImGui::Image(icon, ImVec2(size, size));
        else      ImGui::Dummy(ImVec2(size, size));   // reserved, so nothing reflows

        ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
        if (textOffset > 0.0f) {
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + textOffset);
        }
    }

    void SceneHierarchy::drawCsgNodeRow(const compute::svo::CsgNode& node) {
        ImGui::PushID(static_cast<int>(entt::to_integral(node.entity)));

        // The rename field replaces the whole row while it is open, exactly as
        // it does in the flat list. Returning here skips the icon, the eye and
        // the drag handlers, which is what stops a click aimed at the text field
        // from starting a drag of the node it belongs to.
        if (drawInlineRename(node.entity)) {
            ImGui::PopID();
            return;
        }

        entt::registry& world = scene->registry();

        // --- the eye toggle ---------------------------------------------------
        //
        // `enabled` mutes the whole subtree without unparenting it: a muted node
        // compiles to EMPTY, which costs nothing. Hiding a branch is therefore a
        // recompile rather than a deallocation, and reversible in one click.
        if (auto* nodeComponent = world.try_get<core::VoxelNodeComponent>(node.entity)) {
            bool enabled = nodeComponent->enabled;
            if (ImGui::Checkbox("##enabled", &enabled)) {
                const core::VoxelNodeComponent before = *nodeComponent;
                nodeComponent->enabled = enabled;

                if (undo) undo->recordChange(node.entity, before, *nodeComponent, "Toggle CSG Node");
                scene->markDirty();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Mutes this node and everything under it.\n"
                                  "The subtree stays in the scene and compiles to nothing.");
            }
            ImGui::SameLine();
        }

        // --- the icon ---------------------------------------------------------
        drawCsgNodeIcon(node);

        // --- the label --------------------------------------------------------
        std::string label;

        // The slot this node occupies, first, because it is the part that is not
        // recoverable from the name: two children of a Subtract look identical
        // and mean opposite things.
        //
        // A procedural layer has ONE slot, so there is no A to distinguish from
        // a B and the letter would be noise -- worse than noise, it would imply
        // a second slot that does not exist.
        const compute::svo::CsgNode* parentNode =
            node.parent != 0 ? csgTree->find(node.parent) : nullptr;
        const bool parentIsLayer = parentNode && parentNode->isProceduralLayer;

        if (!parentIsLayer) {
            if (node.slot == 0)      label += "A: ";
            else if (node.slot == 1) label += "B: ";
        }

        label += scene->displayName(node.entity);

        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow
                                 | ImGuiTreeNodeFlags_SpanAvailWidth
                                 | ImGuiTreeNodeFlags_DefaultOpen;

        if (scene->selection() == node.entity) flags |= ImGuiTreeNodeFlags_Selected;

        // Only an operator has children. Everything else is a leaf -- including
        // a layer, which reads voxels rather than evaluating a shape but is a
        // leaf in exactly the same sense.
        // An operator has two slots and a procedural layer has one. Everything
        // else is a leaf -- including a substrate layer, which reads a
        // heightfield rather than evaluating a shape but is a leaf in exactly
        // the same sense.
        const bool hasChildren = node.isOperator || node.isProceduralLayer;
        if (!hasChildren) flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;

        // A muted node is greyed, ancestors included: effectiveEnabled is the
        // one that has the parent chain folded in, so a child of a muted
        // operator reads as muted even though its own flag is set.
        if (!node.effectiveEnabled) ImGui::PushStyleVar(ImGuiStyleVar_Alpha, 0.5f);

        const bool open = ImGui::TreeNodeEx("##row", flags, "%s", label.c_str());

        if (!node.effectiveEnabled) ImGui::PopStyleVar();

        if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
            scene->select(node.entity);
        }
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            focusRequested = true;
        }

        // --- drag and drop ----------------------------------------------------
        //
        // Every node is a source: a subtree moves by its root, and the children
        // come along because the children ARE its slots' contents.
        csgDragSource(node.uuid, label.c_str());

        // ...and what it means to drop ONTO this row depends on what the row is,
        // which is the one piece of policy here:
        //
        //   an operator  -> adopt into its first empty slot. The useful and
        //                   discoverable action, and the reason an operator is a
        //                   target at all.
        //   a leaf in a  -> REPLACE it. The evicted node becomes a root rather
        //   slot           than being deleted, so a mis-drop costs one drag back.
        //
        // Splitting on isOperator rather than offering both keeps the gesture
        // unambiguous: there is exactly one thing a drop on a given row can do.
        if (hasChildren) {
            csgDropTarget(node.uuid, /*slot*/ -1);
        } else if (node.parent != 0) {
            csgDropTarget(node.parent, node.slot);
        }

        drawCsgContextMenu(node);

        // --- the right-hand tag -----------------------------------------------
        //
        // What this node IS, and for an operator which operator it applies. The
        // glyph rather than the word, because at this indentation the name would
        // wrap and the operator is the one thing worth reading down a column.
        {
            std::string tag;
            if (node.isProceduralLayer) {
                // The blend GLYPH, same as an operator's, because it is the same
                // question -- how does this meet what is beneath it -- and a
                // user scanning the column should not have to know that one of
                // them is spelled differently.
                tag = std::string("layer ") + blendModeGlyph(node.op);
                if (core::voxelBlendModeIsSmooth(node.op)) {
                    tag += " k=" + std::to_string(node.blendRadius).substr(0, 4);
                }
            } else if (node.isOperator) {
                tag = blendModeGlyph(node.op);
                if (core::voxelBlendModeIsSmooth(node.op)) {
                    tag += " k=" + std::to_string(node.blendRadius).substr(0, 4);
                }
            } else if (node.isLayer) {
                tag = "base";
            } else if (node.isPrimitive) {
                tag = primitiveKindName(node.kind);
            } else {
                // A node component with no shape and no operator. Legal, inert,
                // and worth naming: it is what an "Empty" looks like after
                // someone has made it part of the tree.
                tag = "no shape";
            }

            ImGui::SameLine();
            const float rightAligned = ImGui::GetContentRegionMax().x - ImGui::CalcTextSize(tag.c_str()).x;
            if (rightAligned > ImGui::GetCursorPosX()) ImGui::SetCursorPosX(rightAligned);
            ImGui::TextDisabled("%s", tag.c_str());
        }

        // A hand-edited scene can carry a non-uniform scale on an operator,
        // which the tree clamps rather than refuses. Said out loud, because the
        // clamp changes the shape of everything underneath and the inspector
        // will show the authored value rather than the used one.
        if (node.scaleWasClamped) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.86f, 0.36f, 0.34f, 1.0f), "!");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Operators are restricted to uniform scale: a non-uniform one\n"
                                  "above a rotated child composes to a matrix with shear, which\n"
                                  "a position/rotation/scale triple cannot express.\n\n"
                                  "The largest axis is being used for all three.");
            }
        }

        if (open && hasChildren) {
            // Both slots for an operator, one for a layer -- always, filled or
            // not. An empty slot is drawn rather than omitted because a
            // half-built expression should not look like a complete one.
            const int slotCount = node.isOperator ? 2 : 1;
            const uint64_t operands[2] = {
                node.isOperator ? node.operandA : node.layerContent,
                node.operandB
            };

            for (int slot = 0; slot < slotCount; ++slot) {
                const compute::svo::CsgNode* child =
                    operands[slot] != 0 ? csgTree->find(operands[slot]) : nullptr;

                if (child) drawCsgNodeRow(*child);
                else       drawCsgEmptySlotRow(node.uuid, slot);
            }
            ImGui::TreePop();
        }

        ImGui::PopID();
    }

    // ==========================================================================
    // THE EMPTY SLOT
    //
    // Where a tree is actually built, so it carries all three ways to fill one:
    //
    //   drop      drag an existing node onto it
    //   click     open the create menu and make a new node directly here
    //   menu      put the current selection here
    //
    // The click path is the one that makes authoring fast. Building
    // Subtract(Union(A,B), C) by creating four entities at the origin and then
    // dragging each into place is twelve gestures; created straight into the
    // slot it is four, and the tree is never in a state where a half-made node
    // is sitting loose at the world origin waiting to be filed.
    // ==========================================================================
    void SceneHierarchy::drawCsgEmptySlotRow(uint64_t parentUuid, int slot) {
        ImGui::PushID(slot);

        // A real row rather than a gap. An operator's arity is fixed at two, and
        // showing only the filled half would make a half-built expression look
        // like a complete one -- which for Subtract is the difference between
        // "carves nothing yet" and "carves everything".
        const compute::svo::CsgNode* parent = csgTree->find(parentUuid);
        const bool intoLayer = parent && parent->isProceduralLayer;

        // "Content" for a layer's single slot; "A"/"B" for an operator's pair.
        const char* slotName = intoLayer ? "Content" : (slot == 0 ? "A" : "B");

        ImGui::TreeNodeEx("##emptySlot",
                          ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen
                          | ImGuiTreeNodeFlags_SpanAvailWidth,
                          "%s: (empty)  +", slotName);

        // A LEFT click opens the same menu the right button does. Unusual, and
        // deliberate: an empty slot has no selection to make and no state to
        // toggle, so a plain click on it has exactly one sensible meaning, and
        // making the user find the context menu to discover that is a step for
        // nothing. The trailing "+" in the label is what advertises it.
        if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
            ImGui::OpenPopup("##slotMenu");
        }

        csgDropTarget(parentUuid, slot);

        const uint64_t selected = scene->hasSelection() ? scene->uuidOf(scene->selection()) : 0;
        const bool canFill = selected != 0 && csgTree->canParent(selected, parentUuid);

        // One popup for both buttons. OpenPopupOnItemClick registers the right
        // button; the left is opened by hand above, and both land here.
        ImGui::OpenPopupOnItemClick("##slotMenu", ImGuiPopupFlags_MouseButtonRight);

        if (ImGui::BeginPopup("##slotMenu")) {
            if (intoLayer) ImGui::TextDisabled("Layer content");
            else           ImGui::TextDisabled("Operand %s", slot == 0 ? "A" : "B");
            ImGui::Separator();

            drawCsgSlotCreateMenu(parentUuid, slot);

            ImGui::Separator();

            ImGui::BeginDisabled(!canFill);
            if (ImGui::MenuItem("Put Selection Here")) {
                pendingReparent = PendingReparent{ selected, parentUuid, slot };
            }
            ImGui::EndDisabled();

            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && !canFill) {
                // Named rather than merely greyed, because the three reasons are
                // genuinely different and only one of them is the user's mistake.
                ImGui::SetTooltip("Select a CSG node first. A node cannot be put inside\n"
                                  "its own subtree, and the tree is capped at %d levels.",
                                  core::kMaxCsgDepth);
            }

            ImGui::EndPopup();
        } else if (ImGui::IsItemHovered()) {
            // Suppressed while the popup is up, or it draws over its own menu.
            ImGui::SetTooltip("Empty operand -- compiles as empty space, so the operator\n"
                              "is inert rather than an error.\n\n"
                              "Click to create a node here, or drag one in.");
        }

        ImGui::PopID();
    }

    void SceneHierarchy::drawCsgSlotCreateMenu(uint64_t parentUuid, int slot) {
        const auto queue = [&](bool isOperator,
                               core::VoxelPrimitiveKind kind,
                               core::VoxelBlendMode mode) {
            pendingCreate = PendingCreate{};
            pendingCreate.parent        = parentUuid;
            pendingCreate.slot          = slot;
            pendingCreate.active        = true;
            pendingCreate.isOperator    = isOperator;
            pendingCreate.primitiveKind = kind;
            pendingCreate.operatorMode  = mode;
        };

        // Primitives first. They are what a slot most often wants -- an operator
        // dropped into an operand slot is a deepening of the expression, which
        // is the rarer and more deliberate act.
        for (uint32_t index = 0; index < static_cast<uint32_t>(core::VoxelPrimitiveKind::Count); ++index) {
            const auto kind = core::toVoxelPrimitiveKind(index);

            if (ImGui::MenuItem(core::kVoxelPrimitiveKindNames[index])) {
                queue(/*isOperator*/ false, kind, core::VoxelBlendMode::Union);
            }
        }

        ImGui::Separator();

        if (ImGui::BeginMenu("Operator")) {
            for (uint32_t index = 0; index < static_cast<uint32_t>(core::VoxelBlendMode::Count); ++index) {
                const auto mode = core::toVoxelBlendMode(index);

                if (ImGui::MenuItem(core::kVoxelBlendModeNames[index])) {
                    queue(/*isOperator*/ true, core::VoxelPrimitiveKind::Sphere, mode);
                }
            }
            ImGui::EndMenu();
        }
    }

    void SceneHierarchy::drawCsgContextMenu(const compute::svo::CsgNode& node) {
        if (!ImGui::BeginPopupContextItem("##csgContext")) return;

        scene->select(node.entity);

        if (ImGui::MenuItem("Rename", "F2")) {
            beginRename(node.entity);
        }

        // Duplicate and Delete live HERE now rather than in a toolbar across the
        // top of the panel. Both act on a row, so both belong on the row: the
        // toolbar versions acted on the selection from a fixed position, which
        // meant reading a label to find out what they were about to hit.
        //
        // The copy lands as a ROOT, not beside this node in its parent's other
        // slot -- a slot already holds something, and evicting it to make room
        // for a duplicate is not what "duplicate" means.
        if (ImGui::MenuItem("Duplicate", "Ctrl+D")) {
            duplicateWithUndo(node.entity);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Copies this node alone, as a root. Its slots' contents are\n"
                              "not copied -- they are separate entities, and the copy would\n"
                              "be claiming nodes that already have a parent.");
        }

        if (ImGui::MenuItem("Focus", "F")) {
            focusRequested = true;
        }

        // --- structure --------------------------------------------------------
        ImGui::Separator();

        ImGui::BeginDisabled(node.parent == 0);
        if (ImGui::MenuItem("Unparent to Root")) {
            // Slot 0 is ignored when the new parent is 0; passing it keeps the
            // one entry point for every move rather than a second path that
            // clears a slot directly and forgets to record it.
            pendingReparent = PendingReparent{ node.uuid, 0, 0 };
        }
        ImGui::EndDisabled();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Takes this node out of its operator and makes it a root,\n"
                              "carrying its own subtree with it.");
        }

        // --- voxelize ---------------------------------------------------------
        //
        // ══ THIS WAS "Freeze to Static Layer...", DISABLED SINCE SHIFT 6 ══════
        //
        // The old item's plan was to evaluate a subtree into A LAYER'S OWN PAGE
        // POOL -- a second, permanent VRAM allocation per frozen layer, which is
        // why it was described as the largest single memory commitment in the
        // engine and never built.
        //
        // Shift 22 makes that pool unnecessary. The migration writes into the L1
        // arena that already exists, and ordinary memory pressure compresses it
        // into L2 as 4x4x4 sectors -- so a voxelized layer costs COMPRESSED HOST
        // RAM proportional to what it covers (~2 KB a chunk, §0.12.5) instead of
        // 32 KiB of VRAM per chunk held forever. The action that could not be
        // afforded became the action the streaming architecture is for.
        //
        // ⚠️ THE DIALOG'S REASON FOR EXISTING SURVIVES UNCHANGED. It is still the
        // largest thing the user can ask for and it is still irreversible, so the
        // estimate goes in front of them BEFORE anything runs. What changed is the
        // number, not the principle.
        //
        // ⚠️ AND IT IS STILL OFFERED ON ROOTS ONLY. Voxelizing an operand would
        // migrate half an expression: the operand's density would become explicit
        // while its parent kept composing it, so the parent would blend against a
        // decoded copy of what it used to evaluate -- a difference that is
        // invisible until the primitives are destroyed and the parent is left
        // composing against nothing.
        ImGui::Separator();

        const bool isRoot = (node.parent == 0);

        ImGui::BeginDisabled(!isRoot);
        if (ImGui::MenuItem("Voxelize Procedural Layer...")) {
            pendingVoxelize = node.uuid;
        }
        ImGui::EndDisabled();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip(isRoot
                ? "Converts this layer from live CSG maths into explicit voxel\n"
                  "density, compressed into the L2 sector cache at every LOD.\n\n"
                  "Runs over several seconds while the editor keeps drawing, and\n"
                  "the picture does not change while it does -- the density it\n"
                  "writes is exactly what the CSG was already producing.\n\n"
                  "CANNOT BE UNDONE: the primitives are destroyed at the end, and\n"
                  "density -> AST is not invertible. You will be shown the RAM\n"
                  "this will cost before anything runs."
                : "Only a ROOT layer can be voxelized. Migrating an operand would\n"
                  "leave its parent composing against a decoded copy of what it\n"
                  "used to evaluate -- and against nothing at all once the\n"
                  "primitives are destroyed.");
        }

        ImGui::Separator();

        if (ImGui::MenuItem("Delete", "Del")) {
            // The subtree is NOT deleted with it. Its children simply become
            // roots on the next rebuild, because their slots' owner is gone --
            // which is recoverable, where cascading the delete would silently
            // take geometry the user could not see from this row.
            pendingDestroy = node.entity;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Deletes this node only. Anything in its slots becomes a root.");
        }

        ImGui::EndPopup();
    }

    // ==========================================================================
    // RENAMING
    //
    // One field, shared by the flat list and the CSG tree. It used to be written
    // out inside drawEntityRow(), which is why a CSG row's "Rename" menu item set
    // `renaming` and then nothing happened: no row in that section ever looked at
    // it. Extracting it is what makes the menu item true.
    // ==========================================================================
    void SceneHierarchy::beginRename(entt::entity entity) {
        renaming = entity;

        const std::string current = scene->displayName(entity);
        const size_t length = (current.size() < sizeof(renameBuffer) - 1)
                            ? current.size() : sizeof(renameBuffer) - 1;

        std::memcpy(renameBuffer, current.data(), length);
        renameBuffer[length] = '\0';
    }

    bool SceneHierarchy::drawInlineRename(entt::entity entity) {
        if (renaming != entity) return false;

        ImGui::SetNextItemWidth(-1.0f);

        // Focus has to be requested every frame the field is open: clicking the
        // row that spawned it steals focus back on the very next one.
        if (!ImGui::IsAnyItemActive()) ImGui::SetKeyboardFocusHere();

        const bool committed = ImGui::InputText("##rename", renameBuffer, sizeof(renameBuffer),
                                                ImGuiInputTextFlags_EnterReturnsTrue);

        // Enter commits, and so does clicking away -- that is what every outliner
        // does. Escape does not, and needs no branch here: ImGui restores the
        // field's original text before deactivating it, so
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

        return true;
    }

    void SceneHierarchy::drawEntityRow(entt::entity entity) {
        ImGui::PushID(static_cast<int>(entt::to_integral(entity)));

        if (drawInlineRename(entity)) {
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

        if (ImGui::MenuItem("Rename", "F2")) {
            beginRename(entity);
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

        // Through the tree-aware path, always. A CSG node's operands are separate
        // entities named by UUID out of its slots, so destroying just this one
        // leaves them behind as ROOTS -- which the evaluator composites into the
        // world by an implicit Union. The user deletes a sphere and the sphere
        // stays, now blending with anything dragged near it. See
        // EditorScene::CsgDeletion.
        //
        // Non-CSG entities take the same call and come out as a set of one, so
        // there is no second path for the Outliner to pick between.
        if (undo) {
            undo->recordDestroyTree(entity, "Delete");
            return;
        }
        scene->destroyEntityTree(entity);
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

        // Refreshed again rather than reused from drawOutliner(). The two windows
        // are submitted independently and in whichever order the dock layout
        // dictates, and the outliner applies a deferred reparent at the END of
        // its own draw -- so a shared snapshot would be a frame stale exactly
        // when it had just changed. It is a few linear passes over tens of
        // nodes; the correctness is worth more than the microsecond.
        scene->refreshCsgTree();
        csgTree = &scene->csgTree();

        // ====================================================================
        // THE NAME, AT THE TOP, EDITABLE.
        //
        // It used to be static text, which meant renaming was reachable only by
        // finding the row in the Outliner and opening its context menu -- from a
        // panel whose entire job is editing the properties of the thing you have
        // selected, and whose first line was the one property you could not
        // touch.
        //
        // A live InputText over the component rather than a buffer plus a commit
        // step: the field IS the name, and ComponentEditScope brackets the
        // typing into one history entry the same way it brackets a slider drag.
        // ====================================================================
        {
            auto& name = scene->registry().get_or_emplace<core::NameComponent>(
                entity, core::NameComponent{ scene->displayName(entity) });

            char buffer[128];
            const size_t length = (name.name.size() < sizeof(buffer) - 1)
                                ? name.name.size() : sizeof(buffer) - 1;
            std::memcpy(buffer, name.name.data(), length);
            buffer[length] = '\0';

            auto edit = undo->trackComponent(entity, name, "Rename");

            ImGui::SetNextItemWidth(-64.0f);
            if (ImGui::InputText("##name", buffer, sizeof(buffer))) {
                // An empty name is refused rather than stored: displayName()
                // would fall back to something else and the field would appear
                // to reject the keystroke that emptied it.
                if (buffer[0] != '\0') {
                    name.name = buffer;
                    scene->markDirty();
                }
            }
            edit.track();

            ImGui::SameLine();
            ImGui::TextDisabled("(id %u)", static_cast<uint32_t>(entt::to_entity(entity)));
        }
        ImGui::Separator();

        drawTransformSection(entity);
        drawMeshSection(entity);

        // The tree sections first among the voxel ones: on a CSG node they are
        // what the row was selected for, and the shape below is a parameter of
        // the node rather than the other way round.
        drawVoxelNodeSection(entity);
        drawProceduralLayerSection(entity);
        drawVoxelOperatorSection(entity);
        drawVoxelLayerSection(entity);
        drawVoxelPrimitiveSection(entity);

        drawVoxelRockSection(entity);
        drawVoxelSphereSection(entity);
        drawVoxelCaveSection(entity);
        drawVoxelBoxSection(entity);
        drawVoxelCylinderSection(entity);
        drawVoxelCapsuleSection(entity);
        drawMaterialSection(entity);
        drawRigidBodySection(entity);

        ImGui::End();
    }

    void SceneHierarchy::drawTransformSection(entt::entity entity) {
        auto* tf = scene->registry().try_get<core::transform>(entity);
        if (!tf) return;

        if (!ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) return;

        entt::registry& world = scene->registry();

        // ON A CSG NODE THIS IS THE LOCAL TRANSFORM, in its parent operator's
        // frame -- not the world one. Said in the panel rather than left to be
        // inferred, because it is the same three widgets showing a different
        // space, and a position of (0,0,0) on a child of a translated operator
        // is not the origin.
        //
        // The reinterpretation is scoped to CSG nodes. A mesh entity's transform
        // is still world, and nothing in the renderer, the physics or the gizmo
        // changes for anything that is not a node.
        const bool isNode     = world.all_of<core::VoxelNodeComponent>(entity);
        const bool isOperator = world.all_of<core::VoxelOperatorComponent>(entity);

        if (isNode) {
            const bool parented = isCsgNode(entity) && csgTree && csgTree->parentOf(
                scene->uuidOf(entity)) != 0;

            ImGui::TextDisabled(parented ? "Local, in the parent operator's frame"
                                         : "Local (this node is a root, so local is world)");
        }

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
        // ----------------------------------------------------------------------
        // AN OPERATOR GETS ONE SCALE FIELD, NOT THREE.
        //
        // TRS composed with TRS is not TRS: a non-uniform scale above a rotated
        // child produces a matrix with SHEAR, and (position, rotation, scale)
        // has nowhere to put it. The gizmo has to decompose a composed world
        // transform back into this triple, so shear anywhere in the tree is a
        // child that is silently the wrong shape.
        //
        // Rather than detect it and refuse, the possibility is removed here.
        // It costs no expressive power: non-uniform stretching is what
        // PRIMITIVES are for -- it is literally how a tunnel is authored, by
        // scaling an ellipsoid -- and a primitive is a leaf, so its non-uniform
        // scale never has a rotated child beneath it to shear.
        //
        // CsgTree clamps the same constraint on load, because a .scene file is
        // user-editable text and this widget is not the only way in.
        // ----------------------------------------------------------------------
        if (isOperator) {
            float uniform = tf->scale.x;
            if (ImGui::DragFloat("Scale", &uniform, 0.01f, kMinScale, kMaxScale, "%.3f",
                                 ImGuiSliderFlags_AlwaysClamp)) {
                tf->scale = { uniform, uniform, uniform };
                edited = true;
            }
            edit.track();

            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Operators scale uniformly. A non-uniform scale above a\n"
                                  "rotated child composes to a matrix with shear, which the\n"
                                  "gizmo cannot decompose back into a transform.\n\n"
                                  "Stretch the primitives underneath instead.");
            }
        } else {
            edited |= ImGui::DragFloat3("Scale", &tf->scale.x, 0.01f,
                                        kMinScale, kMaxScale, "%.3f",
                                        ImGuiSliderFlags_AlwaysClamp);
            edit.track();
        }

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
        // ONLY ON THE FLAT PATH. On a tree node these three fields are dead
        // storage -- the blend lives on the Procedural Layer above it and the
        // order lives on the layer stack -- and showing them would offer an
        // edit that changes nothing, which is worse than showing nothing.
        if (!isCsgNode(entity)) {
            edited |= drawCsgControls(rock->blendMode, rock->blendRadius, rock->layerOrder,
                                      core::kRockBlendMin, core::kRockBlendMax);
            edit.track();
        }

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
        // ONLY ON THE FLAT PATH. On a tree node these three fields are dead
        // storage -- the blend lives on the Procedural Layer above it and the
        // order lives on the layer stack -- and showing them would offer an
        // edit that changes nothing, which is worse than showing nothing.
        if (!isCsgNode(entity)) {
            edited |= drawCsgControls(sphere->blendMode, sphere->blendRadius, sphere->layerOrder,
                                      core::kSphereBlendMin, core::kSphereBlendMax);
            edit.track();
        }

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

        // ====================================================================
        // A TREE NODE HAS NO BLEND MODE AND NO STACK ORDER.
        //
        // Both belong to the OPERATOR above the shape now -- that is the
        // separation of form and operation the tree exists for, and the reason a
        // primitive can no longer be inherently subtractive. The fields are
        // still on the component, because a scene that has not been migrated
        // still dispatches from them, but on a node they are dead storage.
        //
        // Shown-and-disabled rather than hidden, with the explanation attached:
        // a user who set a cave's mode yesterday and finds the control gone
        // today needs to be told where it went, not left to conclude the feature
        // was removed.
        // ====================================================================
        const bool isNode = scene->hasSelection()
                         && scene->registry().all_of<core::VoxelNodeComponent>(scene->selection());

        if (isNode) {
            ImGui::TextDisabled("Operator and order come from the CSG tree.");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("This shape is an operand. Which operator combines it, how wide\n"
                                  "the fillet is, and when it evaluates are properties of the node\n"
                                  "above it -- edit them there, or on the root join if this shape\n"
                                  "is itself a root.");
            }
        }

        ImGui::BeginDisabled(isNode);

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

        ImGui::EndDisabled();

        // Belt as well as braces. A disabled widget cannot report an edit, so
        // this changes nothing today -- and it means a later refactor that
        // re-enables the controls still cannot write through them on a node.
        return isNode ? false : edited;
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

        // ONLY ON THE FLAT PATH. On a tree node these three fields are dead
        // storage -- the blend lives on the Procedural Layer above it and the
        // order lives on the layer stack -- and showing them would offer an
        // edit that changes nothing, which is worse than showing nothing.
        if (!isCsgNode(entity)) {
            edited |= drawCsgControls(cave->blendMode, cave->blendRadius, cave->layerOrder,
                                      core::kCaveBlendMin, core::kCaveBlendMax);
            edit.track();
        }

        // The cost of the shape, in the resource it actually spends. A cave is
        // the only thing that promotes 2.5D canvas to real voxels, and the page
        // pool is what runs out -- so saying how many chunks this one claims is
        // more useful here than restating its radius.
        ImGui::TextDisabled("Promotes the macro-chunks its bounds cover to 3D voxels.");

        if (edited) {
            scene->markDirty();
        }
    }

    // ==========================================================================
    // THE CSG NODE SECTIONS
    //
    // Four small sections rather than one, matching how the components split:
    // membership, the operator, the leaf's kind, and the layer. An entity
    // carries the node component plus exactly one of the other three, so at most
    // two of these ever draw at once.
    // ==========================================================================
    void SceneHierarchy::drawVoxelNodeSection(entt::entity entity) {
        auto* node = scene->registry().try_get<core::VoxelNodeComponent>(entity);
        if (!node) return;

        if (!ImGui::CollapsingHeader("CSG Node", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *node, "CSG Node");
        bool edited = false;

        edited |= ImGui::Checkbox("Enabled", &node->enabled);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Mutes this node and its whole subtree. A muted node compiles\n"
                              "to empty space, so hiding a branch costs nothing at all.");
        }

        // THERE IS NO ROOT JOIN SECTION, and its absence is the point. Root
        // Order, Root Operator and Root Smoothing used to sit here and were the
        // one part of the tree that could not be seen in the Outliner: three
        // roots whose rows looked identical could be a union, a carve and an
        // intersection depending on a combo box in this panel. Roots are now
        // implicitly unioned, and anything else is an operator node -- a row
        // with an indent, which is a thing you can look at.
        const uint64_t uuid = scene->uuidOf(entity);

        // --- what the tree derived from it ------------------------------------
        //
        // Read-only, and worth showing: these are the numbers the pruning and
        // the dirty rects are decided by, and they are not visible anywhere else.
        if (csgTree) {
            if (const compute::svo::CsgNode* resolved = csgTree->find(uuid)) {
                ImGui::Spacing();
                ImGui::TextDisabled("Derived");
                ImGui::TextDisabled("Depth %d, %s", resolved->depth,
                                    resolved->parent == 0 ? "root" :
                                    (resolved->slot == 0 ? "in slot A" : "in slot B"));

                const auto solid = csgTree->solidBounds(uuid);
                if (solid.isEmpty()) {
                    ImGui::TextDisabled("Bounds: empty (compiles to nothing)");
                } else {
                    ImGui::TextDisabled("Bounds: %.1f x %.1f x %.1f m",
                                        solid.max.x - solid.min.x,
                                        solid.max.y - solid.min.y,
                                        solid.max.z - solid.min.z);
                }

                // The influence box is the solid one plus the reach of the
                // operator ABOVE this node. Shown as the difference rather than
                // as a second set of numbers, because the difference is the
                // whole of what it says: how far past its own surface this node
                // can still bend its parent's result.
                const auto influence = csgTree->influenceBounds(uuid);
                if (!influence.isEmpty() && !solid.isEmpty()) {
                    const float reach = solid.min.x - influence.min.x;
                    if (reach > 0.0f) {
                        ImGui::TextDisabled("Influence reaches %.2f m further (smooth join)", reach);
                    }
                }
            }
        }

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelOperatorSection(entt::entity entity) {
        auto* op = scene->registry().try_get<core::VoxelOperatorComponent>(entity);
        if (!op) return;

        if (!ImGui::CollapsingHeader("CSG Operator", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *op, "CSG Operator");
        bool edited = false;

        int current = static_cast<int>(op->op);
        if (ImGui::Combo("Operator", &current,
                         core::kVoxelBlendModeNames,
                         static_cast<int>(core::VoxelBlendMode::Count))) {
            op->op = core::toVoxelBlendMode(static_cast<uint32_t>(current));
            edited = true;
        }
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How the two operands combine. Order matters for Subtract:\n"
                              "A is what is carved, B is what carves it.");
        }

        // The fillet width, greyed rather than hidden on the hard operators --
        // the value is kept, so switching back to a smooth mode restores it.
        const bool smooth = core::voxelBlendModeIsSmooth(op->op);

        ImGui::BeginDisabled(!smooth);
        edited |= ImGui::SliderFloat("Smoothing", &op->blendRadius, 0.0f, 8.0f,
                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
        edit.track();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip(smooth
                ? "Fillet width where the two operands meet. It lives on the JOIN\n"
                  "rather than on either shape, because two shapes cannot disagree\n"
                  "about how wide the blend between them is.\n\n"
                  "It also widens both operands' influence boxes by this much, so a\n"
                  "large value costs chunks."
                : "Only read by the Smooth operators. The value is kept, not cleared.");
        }

        // --- the slots --------------------------------------------------------
        //
        // Read-only here. The place to change them is the outliner, where the
        // move can be shown as what it is -- a node leaving one slot and
        // arriving in another -- rather than as two id fields that can be typed
        // into an inconsistent state.
        ImGui::Spacing();
        ImGui::TextDisabled("Operands");

        const auto slotLabel = [&](uint64_t operand) -> std::string {
            if (operand == 0) return "(empty)";

            const entt::entity child = scene->findByUUID(operand);
            return (child == entt::null) ? "(missing)" : scene->displayName(child);
        };

        ImGui::TextDisabled("A: %s", slotLabel(op->operandA).c_str());
        ImGui::TextDisabled("B: %s", slotLabel(op->operandB).c_str());

        if (op->operandA == 0 || op->operandB == 0) {
            ImGui::TextDisabled("An empty operand compiles as empty space.");
        }

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelPrimitiveSection(entt::entity entity) {
        auto* primitive = scene->registry().try_get<core::VoxelPrimitiveComponent>(entity);
        if (!primitive) return;

        if (!ImGui::CollapsingHeader("CSG Primitive", ImGuiTreeNodeFlags_DefaultOpen)) return;

        // The kind is shown, not edited. Changing it would have to add the new
        // shape component and remove the old one -- a presence edit on two
        // components, which is a different command from a value edit, and a
        // conversion nobody has asked for. Delete and re-add instead.
        ImGui::TextDisabled("Shape: %s", primitiveKindName(primitive->kind));
        ImGui::TextWrapped("A leaf may be scaled non-uniformly -- stretching a sphere into a "
                           "tunnel is how the engine has always authored one. Only operators "
                           "are constrained to uniform scale.");
    }

    // ==========================================================================
    // THE PROCEDURAL LAYER
    //
    // The ONE inspector section in the voxel world with a blend mode on it. An
    // operator's mode says how its two operands combine; this says how a whole
    // evaluated tree meets everything beneath it in the stack. Two different
    // edges, and the reason the shapes themselves carry neither.
    // ==========================================================================
    void SceneHierarchy::drawProceduralLayerSection(entt::entity entity) {
        auto* layer = scene->registry().try_get<core::ProceduralLayerComponent>(entity);
        if (!layer) return;

        if (!ImGui::CollapsingHeader("Procedural Layer", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *layer, "Procedural Layer");
        bool edited = false;

        int current = static_cast<int>(layer->blendMode);
        if (ImGui::Combo("Blend", &current,
                         core::kVoxelBlendModeNames,
                         static_cast<int>(core::VoxelBlendMode::Count))) {
            layer->blendMode = core::toVoxelBlendMode(static_cast<uint32_t>(current));
            edited = true;
        }
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How everything in this layer meets the world beneath it.\n\n"
                              "Subtract makes the whole layer a carve -- the natural thing\n"
                              "to want from a cave system, and the reason this lives on the\n"
                              "layer rather than on each shape inside it.");
        }

        // Greyed rather than hidden on the hard modes: the value is kept, so
        // switching back to a smooth one restores it.
        const bool smooth = core::voxelBlendModeIsSmooth(layer->blendMode);

        ImGui::BeginDisabled(!smooth);
        edited |= ImGui::SliderFloat("Smoothing", &layer->blendRadius, 0.0f, 8.0f,
                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
        edit.track();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip(smooth
                ? "Fillet width where this layer meets what is beneath it.\n\n"
                  "It widens the layer's influence box by this much, so a large\n"
                  "value costs chunks."
                : "Only read by the Smooth modes. The value is kept, not cleared.");
        }

        edited |= ImGui::DragInt("Order", &layer->layerOrder, 0.1f);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Lower composites first. Subtract and Intersect are\n"
                              "order-dependent -- which layer carves which is exactly\n"
                              "this number -- so it is authored rather than left to the\n"
                              "entity ids.\n\n"
                              "The base canvas is beneath every value, including this one.");
        }

        // --- the content ------------------------------------------------------
        //
        // Read-only here. The place to change it is the outliner, where the move
        // can be shown as what it is.
        ImGui::Spacing();
        ImGui::TextDisabled("Content");

        if (layer->content == 0) {
            ImGui::TextDisabled("(empty -- this layer compiles to nothing)");
        } else {
            const entt::entity child = scene->findByUUID(layer->content);
            ImGui::TextDisabled("%s", child == entt::null ? "(missing)"
                                                          : scene->displayName(child).c_str());
        }

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelLayerSection(entt::entity entity) {
        auto* layer = scene->registry().try_get<core::VoxelLayerComponent>(entity);
        if (!layer) return;

        if (!ImGui::CollapsingHeader("Voxel Layer", ImGuiTreeNodeFlags_DefaultOpen)) return;

        // ====================================================================
        // NO BLEND SETTINGS HERE, AND THE LABEL IS WHY.
        //
        // This is the base substrate: layer zero, by construction rather than
        // by an order field. There is nothing beneath it, so "how does it meet
        // what is beneath it" has no answer -- and a greyed-out blend combo
        // would be claiming the question is merely unavailable rather than
        // meaningless.
        //
        // Everything that composites ONTO it is a ProceduralLayerComponent,
        // which is the one place in the voxel world a blend mode lives.
        // ====================================================================
        ImGui::TextColored(ImVec4(0.55f, 0.72f, 0.95f, 1.0f), "Base Canvas");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The bottom of the world. It has no blend mode because there\n"
                              "is nothing beneath it to blend with -- procedural layers\n"
                              "composite on top of this.");
        }

        const size_t source = static_cast<size_t>(layer->source);
        ImGui::TextDisabled("Source: %s",
                            source < static_cast<size_t>(core::VoxelLayerSource::Count)
                                ? core::kVoxelLayerSourceNames[source] : "unknown");

        if (layer->source == core::VoxelLayerSource::Canvas) {
            ImGui::TextWrapped("The terrain canvas as a node in the tree. It samples the "
                               "heightfield rather than stored voxels, so it has no memory "
                               "cost of its own and no transform -- moving the ground means "
                               "editing the canvas, not this entity.");
            ImGui::Spacing();
            ImGui::TextWrapped("Disable it to turn the terrain off. Put it in an operator's B "
                               "slot under a Subtract to bite the ground out of a shape.");
            return;
        }

        // A frozen layer, which nothing produces yet. The fields are shown so
        // that a scene authored by a later build is legible in this one rather
        // than appearing to have an empty component.
        ImGui::TextDisabled("Band: %.3f m", layer->bandMetres);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The layer's own quantisation half-width, chosen when it was\n"
                              "frozen. A wider band trades near-surface precision for reach,\n"
                              "which is what a parent smooth operator needs -- and the\n"
                              "near-surface precision that matters is the mesher's, which\n"
                              "reads the composited field rather than this layer.");
        }

        ImGui::TextDisabled("LOD mask: 0x%X", layer->lodMask);
        ImGui::TextDisabled("Content generation: %llu",
                            static_cast<unsigned long long>(layer->contentGeneration));

        ImGui::Spacing();
        ImGui::TextWrapped("A frozen layer is world-locked: freezing collapses the transform "
                           "into the data. Moving it means re-freezing from the source subtree.");
    }

    // ==========================================================================
    // THE NEW PRIMITIVES
    //
    // The same three-part shape as the rock and sphere sections -- undo
    // bracketing, clamped widgets, markDirty() at the end -- over three exact
    // SDFs. No blend mode and no stack order on any of them: those are
    // properties of the operator above the shape now, which is the whole point
    // of the split.
    // ==========================================================================
    void SceneHierarchy::drawVoxelBoxSection(entt::entity entity) {
        auto* box = scene->registry().try_get<core::VoxelBoxComponent>(entity);
        if (!box) return;

        if (!ImGui::CollapsingHeader("Voxel Box", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *box, "Box Shape");
        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::DragFloat3("Extents", &box->extents.x, 0.05f,
                                    core::kBoxExtentMin, core::kBoxExtentMax, "%.3f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Half the box's span on each axis, in local metres before the\n"
                              "entity's scale. The box is twice this in each direction.");
        }

        edited |= ImGui::SliderFloat("Corner Radius", &box->cornerRadius,
                                     core::kBoxCornerMin, core::kBoxCornerMax, "%.2f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Rounds the corners and the edges. Note it INFLATES the box\n"
                              "rather than chamfering it, so the shape grows by this much\n"
                              "in every direction.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &box->centreOffset.x, 0.01f,
                                    -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelCylinderSection(entt::entity entity) {
        auto* cylinder = scene->registry().try_get<core::VoxelCylinderComponent>(entity);
        if (!cylinder) return;

        if (!ImGui::CollapsingHeader("Voxel Cylinder", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *cylinder, "Cylinder Shape");
        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &cylinder->radius,
                                     core::kCylinderRadiusMin, core::kCylinderRadiusMax,
                                     "%.3f m", kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();

        edited |= ImGui::SliderFloat("Height", &cylinder->height,
                                     core::kCylinderHeightMin, core::kCylinderHeightMax,
                                     "%.3f m", kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Half the span along the entity's local +Y, which is the\n"
                              "engine's up axis. Rotate the entity to lay it on its side.");
        }

        edited |= ImGui::SliderFloat("Corner Radius", &cylinder->cornerRadius, 0.0f, 25.0f,
                                     "%.2f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Rounds the rim where the cap meets the wall.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &cylinder->centreOffset.x, 0.01f,
                                    -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelCapsuleSection(entt::entity entity) {
        auto* capsule = scene->registry().try_get<core::VoxelCapsuleComponent>(entity);
        if (!capsule) return;

        if (!ImGui::CollapsingHeader("Voxel Capsule", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *capsule, "Capsule Shape");
        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &capsule->radius,
                                     core::kCapsuleRadiusMin, core::kCapsuleRadiusMax,
                                     "%.3f m", kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();

        edited |= ImGui::SliderFloat("Height", &capsule->height,
                                     core::kCapsuleHeightMin, core::kCapsuleHeightMax,
                                     "%.3f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Half the SEGMENT length, not counting the caps -- so the whole\n"
                              "capsule is 2 x (this + radius) long, and a half height of zero\n"
                              "is a sphere rather than a degenerate shape.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &capsule->centreOffset.x, 0.01f,
                                    -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        if (edited) scene->markDirty();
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
