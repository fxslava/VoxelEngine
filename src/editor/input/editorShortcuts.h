#pragma once
#include <imgui.h>

#include <array>
#include <cstddef>
#include <vector>

namespace editor {

    // ==========================================================================
    // WHAT A KEYSTROKE MEANS
    //
    // Named intents rather than keys. Everything downstream -- the menu bar, the
    // toolbar, EditorApp's frame -- asks for the *action*, so a rebinding is a
    // change to the table in the .cpp and to nothing else, and the menu can show
    // the current chord next to the item without knowing what it is.
    // ==========================================================================
    enum class EditorAction {
        None = 0,

        // Document
        NewScene,
        OpenScene,
        SaveScene,
        SaveSceneAs,

        // History
        Undo,
        Redo,

        // Selection
        DeleteSelection,
        DuplicateSelection,
        FocusSelection,
        ClearSelection,

        // Manipulator
        GizmoTranslate,
        GizmoRotate,
        GizmoScale,
        ToggleGizmoSpace,
        ToggleSnap,

        // Transport
        TogglePlay,

        Count
    };

    // Where a binding is allowed to fire. The distinction exists because some of
    // these shortcuts are bare letters, and a bare letter must not be a command
    // while the pointer is somewhere a letter could mean something else.
    enum class ShortcutScope {
        /// Anywhere in the editor, subject to ImGui's own routing: a focused text
        /// field owns the keyboard and these do not fire underneath it.
        Global,

        /// Only while the Viewport panel holds focus, and never while the right
        /// mouse button is down -- that is fly mode, where W and E are movement.
        Viewport,

        /// While either surface that shows the scene holds focus -- the Viewport
        /// or the outliner -- under the same no-typing, no-flying gate.
        ///
        /// This is what "F frames the selection" needs and what the manipulator
        /// modes must NOT have. W over the outliner is a letter someone may be
        /// about to type into a rename field; F over the outliner is the command
        /// every DCC tool binds it to, on the list as much as in the view.
        Scene
    };

    struct ShortcutBinding {
        EditorAction action = EditorAction::None;
        ImGuiKeyChord chord = ImGuiKey_None;
        ShortcutScope scope = ShortcutScope::Global;

        /// Shown beside the menu item. Written out rather than derived so the
        /// menu never disagrees with the table.
        const char* label = "";
    };

    // ==========================================================================
    // EDITOR SHORTCUTS
    //
    // One table, polled once a frame, in one place.
    //
    // This replaces what the editor did before, which was to test keys wherever
    // they happened to be needed: W/E/R inside the Viewport panel's toolbar, F
    // inside the outliner, and nothing at all for Ctrl+Z. That arrangement has
    // no way to express precedence -- two panels could claim the same key and
    // neither would know -- and no way to answer "what is bound to F?" without
    // grepping. A table can do both.
    //
    // The scopes carry the whole policy:
    //
    //   * Global chords go through ImGui::Shortcut() with RouteGlobal, so the
    //     library's own routing decides them. A window with an active text field
    //     owns the route, which is why Ctrl+Z in a rename box undoes the typing
    //     rather than the last scene edit -- correct, and not something this
    //     code has to special-case.
    //   * Viewport and Scene chords are bare letters and are gated here: the
    //     panel must have focus, no text field may be taking input, and the
    //     right button must not be held. They differ only in which panels count
    //     as focused.
    //
    // POLLING ONCE AND CONSUMING
    //
    // poll() latches which actions fired this frame; consume() takes one and
    // clears it. Latching rather than calling through immediately is what lets
    // the menu bar, the panels and EditorApp all ask about the same keystroke in
    // whatever order they are drawn, and what stops one keystroke being handled
    // twice.
    // ==========================================================================
    class EditorShortcuts {
    public:
        EditorShortcuts();

        /// Evaluates the whole table. Call once per frame, after the UI has been
        /// submitted -- panel focus has to be this frame's, not last frame's.
        ///
        /// `editingEnabled` is false in Play mode, where the scene is the
        /// simulation's rather than the user's: everything except the transport
        /// is suppressed rather than each caller remembering to check the mode.
        void poll(bool viewportFocused, bool outlinerFocused, bool editingEnabled);

        /// True once for the frame in which `action` fired. Clears it, so two
        /// readers cannot both act on one keystroke.
        bool consume(EditorAction action);

        /// True without clearing. For a menu item that wants to highlight.
        bool isTriggered(EditorAction action) const;

        /// "Ctrl+Z". Empty string for an unbound action, never null, so it can
        /// go straight into ImGui::MenuItem().
        const char* labelFor(EditorAction action) const;

        /// Forgets everything latched this frame. Used when a modal takes over.
        void clear();

        const std::vector<ShortcutBinding>& table() const { return bindings; }

    private:
        std::vector<ShortcutBinding> bindings;
        std::array<bool, static_cast<size_t>(EditorAction::Count)> triggered{};
    };
}
