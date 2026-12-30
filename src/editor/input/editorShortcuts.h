#pragma once
#include <imgui.h>
#include <array>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace editor {
// Local handles for the built-in consumers. Only Command::id is persisted.
enum class EditorAction {
    None, NewScene, OpenScene, SaveScene, SaveSceneAs, Undo, Redo,
    DeleteSelection, DuplicateSelection, Rename, FocusSelection, ClearSelection,
    GizmoTranslate, GizmoRotate, GizmoScale, ToggleGizmoSpace, ToggleSnap, TogglePlay,
    Activate, ActivatePaint, SelectBrush1, SelectBrush2, SelectBrush3, SelectBrush4, SelectBrush5,
    SelectBrush6, SelectBrush7, SelectBrush8, SelectBrush9, PreviousBrush, NextBrush,
    AdjustRadius, AdjustStrength, AdjustHardness, IncreaseRadius, DecreaseRadius,
    IncreaseStrength, DecreaseStrength, WheelRadius, WheelStrength, Stroke, Invert,
    TemporarySmooth, ToggleRepresentation, ToggleNormalLock, CycleNormalMode, Cancel,
    ConfirmModal, CancelModal, CursorLeft, CursorRight, CursorUp, CursorDown,
    CursorForward, CursorBack, Pick, Settings, Fullscreen, ToggleTerrainContact, ToggleCameraLight,
    SelectObject, ToggleObject, CycleObject,
    SplineEdit, SplinePoint, SplineTogglePoint, SplineInsert, SplineDelete,
    SplineClose, SplineReverse, SplineSurface, SplineFinish, SelectMode, TemporarySelection,
#ifdef VOXEL_DX12_ONLY
    Placer, Place, PlacerLarger, PlacerSmaller, PlacerWheel,
#endif
    Count
};
enum class ShortcutScope { Global, Scene, Outliner, Viewport, Sculpt, Tool, Modal };
enum class Interaction { Press, Release, Toggle, Continuous, Temporary, Modal, Repeat };

struct EditorContext {
    bool editing = true, viewport = false, hovered = false, outliner = false;
    bool sculpt = false, brushReady = true, busy = false, sculptAvailable = true;
    bool paintAvailable = true;
    bool hasSelection = true, canUndo = true, canRedo = true, canPlay = true;
    bool captured = false, navigating = false, focusLost = false, picking = false;
    std::string tool;
    uint64_t frame = 0;
};

struct InputFrame {
    std::vector<ImGuiKeyChord> pressed, repeated;
    std::vector<ImGuiKey> down;
    int modifiers = 0;
    float wheel = 0, movement = 0;
    bool held(ImGuiKey key) const;
};
struct EditorInputManager {
    static InputFrame sample(EditorContext& context, bool dragging = false);
    struct Flight { float right, up, forward; bool fast; };
    static Flight flight();
};

struct Command {
    std::string id, name, category;
    ShortcutScope scope;
    Interaction interaction;
    std::vector<ImGuiKeyChord> defaults, bindings;
    std::function<bool(const EditorContext&)> available;
    std::function<void(float)> execute;
    std::string tool;
    EditorAction action = EditorAction::None;
    std::string display;
    // Optional lifecycle callbacks for tools with state outside the editor.
    // finish(false) withdraws a preview or temporary override on loss of focus.
    std::function<void(float)> move;
    std::function<void(bool)> finish;
};

struct ContextResolver {
    // Negative means ineligible. A higher rank shadows a more general shortcut.
    static int rank(const Command&, const EditorContext&, bool modal);
};

class CommandRegistry {
public:
    bool registerCommand(Command);
    static std::string label(ImGuiKeyChord);
    static bool validChord(ImGuiKeyChord);
    static bool canBind(const Command&, ImGuiKeyChord);
    static bool overlaps(const Command&, const Command&);
    const std::vector<Command>& table() const { return commands; }
    const Command* find(const std::string& id) const;
protected:
    std::vector<Command> commands;
};

// Owns one editor session. Both backends use this same dispatch path.
class EditorShortcuts : public CommandRegistry {
public:
    EditorShortcuts();
    EditorShortcuts(const EditorShortcuts&) = delete;
    EditorShortcuts& operator=(const EditorShortcuts&) = delete;
    bool invoke(EditorAction, const EditorContext&);
    EditorContext poll(EditorContext context);
    uint64_t pressId() const { return lastPress; }
    void dispatch(const InputFrame&, const EditorContext&);
    bool consume(EditorAction);
    bool isTriggered(EditorAction) const;
    float value(EditorAction a) const { return size_t(a) < count ? values[size_t(a)] : 0; }
    bool active(EditorAction a) const { return size_t(a) < count && heldActions[size_t(a)]; }
    const char* labelFor(EditorAction) const;
    bool strokeDown() const { return strokeKey != ImGuiKey_None; }
    bool modalActive() const { return modalIndex < commands.size(); }
    EditorAction modal() const { return modalActive() ? commands[modalIndex].action : EditorAction::None; }
    float modalDelta() const { return movement; }
    void abortModal();
    bool blocksNavigation() const { return blockCamera; }
    bool wheelConsumed() const { return usedWheel; }
    void clear();

    static ImGuiKeyChord parseLabel(const std::string&);
    static const char* scopeName(ShortcutScope);
    static std::vector<ImGuiKeyChord> pressedChords();
    void refreshLabels();
    bool assign(size_t index, ImGuiKeyChord chord, int replaceIndex = -1, bool reassign = false);
    std::vector<size_t> conflicts(size_t index, ImGuiKeyChord chord) const;

    bool drawSettings(bool& open, const std::filesystem::path& profile,
                      const std::function<void()>& graphics = {});
    bool loadProfile(const std::filesystem::path&);
    bool saveProfile(const std::filesystem::path&);
    static std::filesystem::path userProfilePath();
    const std::string& profileMessage() const { return profileStatus; }

private:
    void emit(EditorAction, float);
    const Command* resolve(ImGuiKeyChord, const EditorContext&) const;

    static constexpr size_t count = size_t(EditorAction::Count);
    std::array<bool, count> triggered{}, heldActions{};
    std::array<float, count> values{};
    struct Held { size_t index; ImGuiKeyChord chord; };
    std::vector<Held> held;
    uint64_t lastPress = 0;
    ImGuiKey strokeKey = ImGuiKey_None;
    void endHeld();
    size_t modalIndex = size_t(-1);
    bool finishing = false, blockCamera = false, usedWheel = false;
    float movement = 0;

    std::string profileStatus;
    bool profileError = false;
    struct SettingsState {
        char search[128]{};
        std::string category, capturing;
        int index = -1;
        ImGuiKeyChord pending = 0;
    } settings;
};
}
