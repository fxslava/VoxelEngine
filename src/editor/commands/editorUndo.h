#pragma once
#include "editor/commands/commandHistory.h"
#include "editor/commands/editorCommands.h"

#include <entt/entt.hpp>
#include <imgui.h>

#include <cstdint>
#include <memory>
#include <string>

namespace editor {

    class EditorScene;
    template <typename Component> class ComponentEditScope;

    // ==========================================================================
    // EDITOR UNDO
    //
    // The face the panels see. CommandHistory holds the stacks; this holds the
    // one thing the stacks must not know about -- what a Dear ImGui widget is
    // doing right now.
    //
    // THE PROBLEM IT SOLVES
    //
    // An immediate-mode slider reports a new value on every frame it is dragged.
    // Recording each of those is a history that takes sixty presses of Ctrl+Z to
    // walk back one gesture, which is not undo, it is a replay. What the user
    // means by "one edit" is the whole gesture: press, drag, release.
    //
    // ImGui already draws that boundary. IsItemActivated() is the frame the
    // widget is grabbed, and IsItemDeactivatedAfterEdit() is the frame it is
    // released having actually changed something. So one command is created on
    // the first, carrying the value from *before* the widget ran that frame, and
    // completed on the second by reading back where the drag ended up.
    //
    // AT MOST ONE INTERACTION IS LIVE
    //
    // Because ImGui has at most one active item. That is not an assumption this
    // code makes for convenience, it is a property of the library, and it is
    // what lets the pending command be a single pointer rather than a map.
    //
    // WHAT IT DOES NOT DO
    //
    // It does not touch the voxel world. A command puts component values back;
    // EditorVoxelWorld::syncRocks() sees they differ from what it last stamped
    // and re-issues the clear-and-restamp on the same frame, through the one
    // path every other rock edit takes. See iEditorCommand.h.
    // ==========================================================================
    class EditorUndo {
    public:
        void initialize(EditorScene* editorScene) { scene = editorScene; }

        // --- the stacks --------------------------------------------------------
        bool undo();
        bool redo();

        bool canUndo() const { return history.canUndo(); }
        bool canRedo() const { return history.canRedo(); }

        /// "Move Rock" / "Rock Shape" / ... for the Edit menu. Null when empty.
        const char* undoName() const { return history.undoName(); }
        const char* redoName() const { return history.redoName(); }

        /// Drops everything, including any interaction in flight. Called when
        /// the document is replaced by a *different* one -- New and Open --
        /// because every entry then describes entities that are not in the scene
        /// at all.
        ///
        /// Leaving Play is deliberately not one of those. It rebuilds the
        /// registry from a snapshot, so every handle changes, but the UUIDs come
        /// back with it and the document is restored to exactly the state the
        /// history was recorded against. Commands address entities by UUID for
        /// this reason (see iEditorCommand.h), so the stacks stay coherent and
        /// clearing them would discard an authoring session for a round trip
        /// that changed nothing.
        void clear();

        size_t depth() const { return history.undoDepth(); }

        // --- recording ---------------------------------------------------------

        /// A component edit that happened in one shot, with no press/release
        /// pair: a button, a menu item, a drop.
        template <typename Component>
        void recordChange(entt::entity entity,
                          const Component& before,
                          const Component& after,
                          const char* label) {
            recordChangeById<Component>(uuidOf(entity), before, after, label);
        }

        /// The same, for a caller that already holds the stable id -- which is
        /// what a ComponentEditScope has.
        template <typename Component>
        void recordChangeById(uint64_t uuid,
                              const Component& before,
                              const Component& after,
                              const char* label) {
            if (uuid == 0) return;

            history.push(std::make_unique<ComponentValueCommand<Component>>(
                             label, uuid, before, after),
                         /*allowMerge*/ false);
        }

        /// A component that has just been added, and one that is about to be
        /// removed. Separate from recordChange() because a value command's
        /// apply() is an emplace_or_replace: it can express "put this back" but
        /// not "take this away", so recording a removal as a value edit gives it
        /// an undo that works and a redo that re-adds instead of removing.
        ///
        /// `value` is the component as it stands. Call recordAddition() after
        /// the add and recordRemoval() BEFORE the remove -- in both cases at the
        /// point where the component exists to be copied.
        template <typename Component>
        void recordAddition(entt::entity entity, const Component& value, const char* label) {
            recordPresence<Component>(entity, value, label,
                                      ComponentPresenceCommand<Component>::Sense::Add);
        }

        template <typename Component>
        void recordRemoval(entt::entity entity, const Component& value, const char* label) {
            recordPresence<Component>(entity, value, label,
                                      ComponentPresenceCommand<Component>::Sense::Remove);
        }

        /// An entity that has just been created. Call after creating it.
        void recordCreate(entt::entity entity, const char* label);

        /**
         * @brief Destroys @p entity together with everything the CSG expression
         *        would otherwise orphan, as ONE history entry.
         *
         * Unlike every other record* here, this PERFORMS the deletion -- for the
         * same reason reparentCsgNode() performs its move: the set spans several
         * entities plus a slot write on one that survives, and doing it here is
         * what stops a caller from getting the order wrong.
         *
         * Undo brings the whole subtree back with its original UUIDs and
         * restores the slot that named it, so the expression is the one the user
         * had rather than a pile of loose roots.
         */
        void recordDestroyTree(entt::entity entity, const char* label);

        /**
         * @brief Moves a CSG node into an operator's slot, or out to a root,
         *        and records it as ONE history entry.
         *
         * Unlike every other record* above, this one PERFORMS the edit rather
         * than merely recording an edit the caller has already made: the move
         * touches two operators on two entities, and doing it here is what stops
         * a caller from getting the clear-then-set order wrong. See
         * ReparentCsgNodeCommand for why the two halves cannot be separate
         * entries.
         *
         * @return true when the move happened.
         */
        bool reparentCsgNode(uint64_t node, uint64_t newParent, int newSlot);

        /**
         * @brief Records an entity that has just been created AND drops it into
         *        an operator's slot, as ONE history entry.
         *
         * Call after creating the entity and before anything else touches the
         * parent: the slot assignment is performed here.
         *
         * One entry rather than two because the two edits have no meaning apart.
         * A create-into-slot that undid in halves would leave a node the user
         * never asked for sitting loose at the world origin, needing a second
         * Ctrl+Z to remove -- see CsgCompositeCommand.
         *
         * Falls back to recording the creation alone if the slot cannot be
         * filled, so a failed assignment still leaves an undoable create rather
         * than an entity the history has never heard of.
         */
        void recordCreateInSlot(entt::entity created, uint64_t parent, int slot, const char* label);

        /**
         * @brief Records a node and the procedural layer wrapping it as ONE
         *        history entry.
         *
         * The auto-wrap path: creating a CSG node at the root makes two
         * entities, and the layer exists only to hold the node. Recording them
         * separately would mean the first Ctrl+Z after "add a sphere" leaves an
         * empty layer behind -- an object the user never asked for, needing a
         * second Ctrl+Z to be rid of.
         *
         * The layer must ALREADY name the node in its `content` slot; this only
         * records. Order matters on revert: the steps are reverted in reverse,
         * so the node is captured second and destroyed first, leaving no moment
         * where a layer points at an entity that is gone.
         */
        void recordCreateWrapped(entt::entity node, entt::entity layer, const char* label);

        /// One entry in a batch edit: the entity's stable id, and the component
        /// on either side of the change.
        template <typename Component>
        struct BatchEntry {
            uint64_t  uuid = 0;
            Component before;
            Component after;
        };

        /**
         * @brief Several component-value edits, already applied, as ONE history
         *        entry.
         *
         * For an edit whose unit is a SET of entities rather than one. Dragging
         * a layer up the stack renumbers every layer it passed, and recording
         * those separately would mean one Ctrl+Z put the dragged layer back and
         * left the others renumbered around a gap -- a state the document was
         * never in, reached by undoing exactly once.
         *
         * Entries whose before and after are identical are dropped rather than
         * recorded, so a drag that changed nothing costs no history at all.
         */
        template <typename Component>
        void recordBatchChange(const std::vector<BatchEntry<Component>>& entries,
                               const char* label) {
            std::vector<std::unique_ptr<IEditorCommand>> steps;
            uint64_t primary = 0;

            for (const BatchEntry<Component>& entry : entries) {
                if (entry.uuid == 0) continue;
                if (primary == 0) primary = entry.uuid;

                steps.push_back(std::make_unique<ComponentValueCommand<Component>>(
                    label, entry.uuid, entry.before, entry.after));
            }

            if (steps.empty()) return;

            history.push(std::make_unique<CsgCompositeCommand>(label, primary, std::move(steps)),
                         /*allowMerge*/ false);
        }

        // --- interaction tracking ---------------------------------------------

        /// Opens a scope around a run of widgets that all edit one component of
        /// one entity. See ComponentEditScope below for the call shape.
        ///
        /// `live` must be the component the widgets are about to write into: its
        /// value at this point is the pre-edit value for the frame, which is
        /// exactly what a drag starting this frame has to be undone to.
        template <typename Component>
        ComponentEditScope<Component> trackComponent(entt::entity entity,
                                                     const Component& live,
                                                     const char* label);

        // --- gestures ----------------------------------------------------------
        //
        // The same press/release grouping ComponentEditScope applies to sliders,
        // for a caller whose "widget" is not an ImGui item: the manipulator.
        // ImGuizmo reports a new matrix every frame a handle is held and offers
        // no callbacks for the grab and the release, so ViewportPanel detects
        // those edges itself and calls these.

        /// Opens a transaction carrying the component as it was before the drag.
        /// Starting one while another is live abandons the older one.
        template <typename Component>
        void beginGesture(uint64_t uuid, const Component& before, const char* label) {
            if (uuid == 0) return;
            beginInteraction(interactionKey<Component>(uuid),
                             std::make_unique<ComponentValueCommand<Component>>(
                                 label, uuid, before, before));
        }

        /// Closes it, reading the document for where the drag ended up. Silently
        /// does nothing when no matching transaction is open, so a caller may
        /// call it defensively on every path that could end a gesture.
        template <typename Component>
        void endGesture(uint64_t uuid) {
            if (uuid == 0) return;
            endInteraction(interactionKey<Component>(uuid));
        }

        /// Entity identity mixed with the component's type id, so two
        /// interactions on the same entity -- its transform and its rock
        /// parameters -- are told apart. entt's type ids are process-stable,
        /// which is all this needs: a key never outlives the gesture it names.
        template <typename Component>
        static uint64_t interactionKey(uint64_t uuid) {
            const uint64_t typeId = static_cast<uint64_t>(entt::type_hash<Component>::value());
            return uuid ^ (typeId + 0x9e3779b97f4a7c15ull + (uuid << 6) + (uuid >> 2));
        }

        // Called by ComponentEditScope and by the gesture helpers above.
        void beginInteraction(uint64_t key, std::unique_ptr<IEditorCommand> command);
        void endInteraction(uint64_t key);
        bool isInteracting(uint64_t key) const { return pending && pendingKey == key; }

        /// Identity of `entity`, or 0. Exposed because the scopes need it.
        uint64_t uuidOf(entt::entity entity) const;

    private:
        CommandContext context();

        /// Puts the selection on the entity an undo or redo just touched, so the
        /// user can see what the press did. Clears a stale selection when the
        /// entity is the one that was removed.
        void selectTarget(uint64_t uuid);

        template <typename Component>
        void recordPresence(entt::entity entity, const Component& value, const char* label,
                            typename ComponentPresenceCommand<Component>::Sense sense) {
            const uint64_t uuid = uuidOf(entity);
            if (uuid == 0) return;

            history.push(std::make_unique<ComponentPresenceCommand<Component>>(
                             label, sense, uuid, value),
                         /*allowMerge*/ false);
        }

        EditorScene* scene = nullptr;
        CommandHistory history;

        // The command built when a widget was grabbed, waiting for the release
        // that will complete it. Keyed by entity and component type so that
        // grabbing a different widget mid-gesture -- which happens when the
        // selection changes under an active drag -- abandons the old one rather
        // than completing it against the wrong target.
        std::unique_ptr<IEditorCommand> pending;
        uint64_t pendingKey = 0;
    };

    // ==========================================================================
    // COMPONENT EDIT SCOPE
    //
    // Used like this, in a panel:
    //
    //     auto edit = undo->trackComponent(entity, *rock, "Rock Shape");
    //     edited |= ImGui::SliderFloat("Radius", &rock->radius, ...);  edit.track();
    //     edited |= ImGui::SliderFloat("Octaves", &rock->octaves, ...); edit.track();
    //     if (ImGui::Button("Randomise")) { rock->seed = ...; edit.commitNow(); }
    //
    // track() reads the ImGui state of the item that was just submitted, so it
    // has to come immediately after the widget and before anything else that
    // could submit one. commitNow() is for edits with no press/release pair.
    //
    // The scope is constructed before the widgets run, which is the whole trick:
    // `before` is then the value as of the start of the frame, and on the frame
    // a drag begins that is the value the drag started from.
    // ==========================================================================
    template <typename Component>
    class ComponentEditScope {
    public:
        ComponentEditScope(EditorUndo* owner, uint64_t entityUuid,
                           const Component* liveValue, const char* editLabel)
            : undo(owner), uuid(entityUuid), live(liveValue), label(editLabel)
            , before(liveValue ? *liveValue : Component{}) {}

        /// Reads the just-submitted widget's activation state.
        void track() {
            if (!undo || uuid == 0) return;

            if (ImGui::IsItemActivated()) {
                undo->beginInteraction(key(), std::make_unique<ComponentValueCommand<Component>>(
                                                  label, uuid, before, before));
            }
            if (ImGui::IsItemDeactivatedAfterEdit()) {
                undo->endInteraction(key());
            }
        }

        /// Records an edit that had no press/release pair to bracket it.
        void commitNow() {
            if (!undo || uuid == 0 || !live) return;
            undo->recordChangeById<Component>(uuid, before, *live, label);
        }

    private:
        uint64_t key() const { return EditorUndo::interactionKey<Component>(uuid); }

        EditorUndo* undo = nullptr;
        uint64_t uuid = 0;
        const Component* live = nullptr;
        const char* label = "Edit";
        Component before{};
    };

    template <typename Component>
    ComponentEditScope<Component> EditorUndo::trackComponent(entt::entity entity,
                                                             const Component& live,
                                                             const char* label) {
        return ComponentEditScope<Component>(this, uuidOf(entity), &live, label);
    }
}
