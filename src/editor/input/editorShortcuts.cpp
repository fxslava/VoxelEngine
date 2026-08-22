#include "editor/input/editorShortcuts.h"

namespace editor {
    EditorShortcuts::EditorShortcuts() {
        bindings = {
            { EditorAction::NewScene,     ImGuiMod_Ctrl | ImGuiKey_N,                   ShortcutScope::Global,   "Ctrl+N" },
            { EditorAction::OpenScene,    ImGuiMod_Ctrl | ImGuiKey_O,                   ShortcutScope::Global,   "Ctrl+O" },
            { EditorAction::SaveScene,    ImGuiMod_Ctrl | ImGuiKey_S,                   ShortcutScope::Global,   "Ctrl+S" },
            { EditorAction::SaveSceneAs,  ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_S,  ShortcutScope::Global,   "Ctrl+Shift+S" },
            { EditorAction::Undo,         ImGuiMod_Ctrl | ImGuiKey_Z,                   ShortcutScope::Global,   "Ctrl+Z" },
            { EditorAction::Redo,         ImGuiMod_Ctrl | ImGuiKey_Y,                   ShortcutScope::Global,   "Ctrl+Y" },
            { EditorAction::Redo,         ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z,  ShortcutScope::Global,   "Ctrl+Shift+Z" },
            { EditorAction::DuplicateSelection, ImGuiMod_Ctrl | ImGuiKey_D,             ShortcutScope::Global,   "Ctrl+D" },
            { EditorAction::DeleteSelection,    ImGuiKey_Delete,                        ShortcutScope::Global,   "Del" },
            { EditorAction::FocusSelection,     ImGuiKey_F,                             ShortcutScope::Scene,    "F" },
            { EditorAction::ClearSelection,     ImGuiKey_Escape,                        ShortcutScope::Scene,    "Esc" },
            { EditorAction::GizmoTranslate,     ImGuiKey_W,                             ShortcutScope::Viewport, "W" },
            { EditorAction::GizmoRotate,        ImGuiKey_E,                             ShortcutScope::Viewport, "E" },
            { EditorAction::GizmoScale,         ImGuiKey_R,                             ShortcutScope::Viewport, "R" },
            { EditorAction::ToggleGizmoSpace,   ImGuiKey_X,                             ShortcutScope::Viewport, "X" },
            { EditorAction::ToggleSnap,         ImGuiKey_V,                             ShortcutScope::Viewport, "V" },
            { EditorAction::TogglePlay,   ImGuiMod_Ctrl | ImGuiKey_P,                   ShortcutScope::Global,   "Ctrl+P" },
        };
    }

    void EditorShortcuts::poll(bool viewportFocused, bool outlinerFocused, bool editingEnabled) {
        triggered.fill(false);

        const ImGuiIO& io = ImGui::GetIO();

        const bool bareKeysLive = !io.WantTextInput
                               && !ImGui::IsMouseDown(ImGuiMouseButton_Right);

        const bool viewportKeysLive = viewportFocused && bareKeysLive;
        const bool sceneKeysLive    = (viewportFocused || outlinerFocused) && bareKeysLive;

        for (const ShortcutBinding& binding : bindings) {
            if (binding.action == EditorAction::None) continue;

            if (!editingEnabled && binding.action != EditorAction::TogglePlay) continue;

            bool fired = false;

            switch (binding.scope) {
            case ShortcutScope::Global:
                fired = ImGui::Shortcut(binding.chord, ImGuiInputFlags_RouteGlobal);
                break;

            case ShortcutScope::Viewport:
                fired = viewportKeysLive && ImGui::IsKeyChordPressed(binding.chord);
                break;

            case ShortcutScope::Scene:
                fired = sceneKeysLive && ImGui::IsKeyChordPressed(binding.chord);
                break;
            }

            if (fired) {
                triggered[static_cast<size_t>(binding.action)] = true;
            }
        }
    }

    bool EditorShortcuts::consume(EditorAction action) {
        const size_t index = static_cast<size_t>(action);
        if (index >= triggered.size() || !triggered[index]) return false;

        triggered[index] = false;
        return true;
    }

    bool EditorShortcuts::isTriggered(EditorAction action) const {
        const size_t index = static_cast<size_t>(action);
        return index < triggered.size() && triggered[index];
    }

    const char* EditorShortcuts::labelFor(EditorAction action) const {
        for (const ShortcutBinding& binding : bindings) {
            if (binding.action == action) return binding.label;
        }
        return "";
    }

    void EditorShortcuts::clear() {
        triggered.fill(false);
    }
}
