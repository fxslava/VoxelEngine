#pragma once
#include <imgui.h>

#include <array>
#include <cstddef>
#include <vector>

namespace editor {
    enum class EditorAction {
        None = 0,
        NewScene,
        OpenScene,
        SaveScene,
        SaveSceneAs,
        Undo,
        Redo,
        DeleteSelection,
        DuplicateSelection,
        FocusSelection,
        ClearSelection,
        GizmoTranslate,
        GizmoRotate,
        GizmoScale,
        ToggleGizmoSpace,
        ToggleSnap,
        TogglePlay,

        Count
    };

    enum class ShortcutScope {
        Global,
        Viewport,

        Scene
    };

    struct ShortcutBinding {
        EditorAction action = EditorAction::None;
        ImGuiKeyChord chord = ImGuiKey_None;
        ShortcutScope scope = ShortcutScope::Global;

        const char* label = "";
    };

    class EditorShortcuts {
    public:
        EditorShortcuts();

        void poll(bool viewportFocused, bool outlinerFocused, bool editingEnabled);

        bool consume(EditorAction action);

        bool isTriggered(EditorAction action) const;

        const char* labelFor(EditorAction action) const;

        void clear();

        const std::vector<ShortcutBinding>& table() const { return bindings; }

    private:
        std::vector<ShortcutBinding> bindings;
        std::array<bool, static_cast<size_t>(EditorAction::Count)> triggered{};
    };
}
