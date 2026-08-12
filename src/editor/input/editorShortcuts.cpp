#include "editor/input/editorShortcuts.h"

namespace editor {

    // ==========================================================================
    // THE BINDINGS
    //
    // Chosen to match what a user arriving from Unity or Unreal already has in
    // their hands, because a tool that invents its own keys is a tool nobody
    // stops thinking about:
    //
    //   Ctrl+Z / Ctrl+Y      undo, redo    (Ctrl+Shift+Z is bound to redo too --
    //                                       it is what half the industry uses,
    //                                       and there is no cost to accepting
    //                                       both)
    //   Ctrl+N / O / S       new, open, save
    //   Ctrl+Shift+S         save as
    //   Ctrl+D               duplicate
    //   Delete               delete
    //   F                    frame the selection            (viewport / outliner)
    //   Escape               clear the selection            (viewport / outliner)
    //   W / E / R            translate, rotate, scale       (viewport only)
    //   X                    toggle local/world axes        (viewport only)
    //   V                    toggle snapping                (viewport only)
    //   Ctrl+P               play / stop
    //
    // Redo has two entries and that is deliberate rather than an oversight: an
    // action may be reached from more than one chord, and the first entry is
    // what labelFor() reports.
    // ==========================================================================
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

        // Bare letters are only commands when a scene surface owns the keyboard
        // and is not flying. The right button is fly mode -- W and E are movement
        // then, and switching the manipulator out from under a user who is
        // flying forward is the bug this gate exists to prevent.
        const bool bareKeysLive = !io.WantTextInput
                               && !ImGui::IsMouseDown(ImGuiMouseButton_Right);

        const bool viewportKeysLive = viewportFocused && bareKeysLive;
        const bool sceneKeysLive    = (viewportFocused || outlinerFocused) && bareKeysLive;

        for (const ShortcutBinding& binding : bindings) {
            if (binding.action == EditorAction::None) continue;

            // Play mode owns every transform in the scene. An edit made there
            // would be overwritten by the next physics step, and one that
            // survived would be silently discarded by Stop -- so the whole table
            // stands down except the transport that gets the user out again.
            if (!editingEnabled && binding.action != EditorAction::TogglePlay) continue;

            bool fired = false;

            switch (binding.scope) {
            case ShortcutScope::Global:
                // RouteGlobal rather than a raw key test, so ImGui's own routing
                // arbitrates: an active text field or a popup holds the route
                // and these do not fire underneath it. That is what makes
                // Ctrl+Z inside the outliner's rename box undo the typing rather
                // than the last scene edit.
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
