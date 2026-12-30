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

    class EditorUndo {
    public:
        void initialize(EditorScene* editorScene) { scene = editorScene; }

        bool undo();
        bool redo();

        bool canUndo() const { return history.canUndo(); }
        bool canRedo() const { return history.canRedo(); }

        const char* undoName() const { return history.undoName(); }
        const char* redoName() const { return history.redoName(); }

        void clear();
        // Synchronous group. The caller must not yield to interactive editing.
        void beginGroup();
        bool finishGroup(const std::string& label, bool commit);
        size_t groupSize() const { return stepsInGroup.size(); }
        void recordApplied(std::unique_ptr<IEditorCommand> command) { recordStep(std::move(command)); }

        size_t depth() const { return history.undoDepth(); }

        template <typename Component>
        void recordChange(entt::entity entity,
                          const Component& before,
                          const Component& after,
                          const char* label) {
            recordChangeById<Component>(uuidOf(entity), before, after, label);
        }

        template <typename Component>
        void recordChangeById(uint64_t uuid,
                              const Component& before,
                              const Component& after,
                              const char* label) {
            if (uuid == 0) return;

            recordStep(std::make_unique<ComponentValueCommand<Component>>(
                             label, uuid, before, after),
                          false);
        }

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

        void recordCreate(entt::entity entity, const char* label);

        void recordDestroyTree(entt::entity entity, const char* label);

        entt::entity groupSelection(const std::string& name="Group");
        entt::entity duplicateTree(entt::entity root);
        bool reparentCsgNode(uint64_t node, uint64_t newParent, int newSlot);

        void recordCreateInSlot(entt::entity created, uint64_t parent, int slot, const char* label);

        void recordCreateWrapped(entt::entity node, entt::entity layer, const char* label);

        template <typename Component>
        struct BatchEntry {
            uint64_t  uuid = 0;
            Component before;
            Component after;
        };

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

            recordStep(std::make_unique<CsgCompositeCommand>(label, primary, std::move(steps)),
                          false);
        }

        template <typename Component>
        ComponentEditScope<Component> trackComponent(entt::entity entity,
                                                     const Component& live,
                                                     const char* label);

        template <typename Component>
        void beginGesture(uint64_t uuid, const Component& before, const char* label) {
            if (uuid == 0) return;
            beginInteraction(interactionKey<Component>(uuid),
                             std::make_unique<ComponentValueCommand<Component>>(
                                 label, uuid, before, before));
        }

        template <typename Component>
        void endGesture(uint64_t uuid) {
            if (uuid == 0) return;
            endInteraction(interactionKey<Component>(uuid));
        }

        template <typename Component>
        static uint64_t interactionKey(uint64_t uuid) {
            const uint64_t typeId = static_cast<uint64_t>(entt::type_hash<Component>::value());
            return uuid ^ (typeId + 0x9e3779b97f4a7c15ull + (uuid << 6) + (uuid >> 2));
        }

        void beginInteraction(uint64_t key, std::unique_ptr<IEditorCommand> command);
        void endInteraction(uint64_t key);
        void cancelInteraction(uint64_t key);
        bool isInteracting(uint64_t key) const { return pending && pendingKey == key; }

        uint64_t uuidOf(entt::entity entity) const;

    private:
        CommandContext context();

        void selectTarget(uint64_t uuid);

        template <typename Component>
        void recordPresence(entt::entity entity, const Component& value, const char* label,
                            typename ComponentPresenceCommand<Component>::Sense sense) {
            const uint64_t uuid = uuidOf(entity);
            if (uuid == 0) return;

            recordStep(std::make_unique<ComponentPresenceCommand<Component>>(
                             label, sense, uuid, value),
                          false);
        }

        EditorScene* scene = nullptr;
        CommandHistory history;
        bool grouping = false;
        std::vector<std::unique_ptr<IEditorCommand>> stepsInGroup;
        void recordStep(std::unique_ptr<IEditorCommand> command, bool merge = false);

        std::unique_ptr<IEditorCommand> pending;
        uint64_t pendingKey = 0;
    };

    template <typename Component>
    class ComponentEditScope {
    public:
        ComponentEditScope(EditorUndo* owner, uint64_t entityUuid,
                           const Component* liveValue, const char* editLabel)
            : undo(owner), uuid(entityUuid), live(liveValue), label(editLabel)
            , before(liveValue ? *liveValue : Component{}) {}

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
