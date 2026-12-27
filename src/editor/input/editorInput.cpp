#include "editor/input/editorShortcuts.h"
#include <imgui_internal.h>
#include <algorithm>
#include <string_view>

namespace editor {
namespace {
using Key = ImGuiKeyChord;
using S = ShortcutScope;

struct Modifier { int flag; std::string_view prefix; };
constexpr Modifier modifiers[] = {
    {ImGuiMod_Ctrl, "Ctrl+"}, {ImGuiMod_Shift, "Shift+"},
    {ImGuiMod_Alt, "Alt+"}, {ImGuiMod_Super, "Super+"}
};

const char* keyName(ImGuiKey key) {
    switch (key) {
    case ImGuiKey_MouseLeft: return "LMB";
    case ImGuiKey_MouseRight: return "RMB";
    case ImGuiKey_MouseMiddle: return "MMB";
    case ImGuiKey_MouseWheelY: return "Wheel";
    case ImGuiKey_LeftBracket: return "[";
    case ImGuiKey_RightBracket: return "]";
    case ImGuiKey_Period: return ".";
    case ImGuiKey_Comma: return ",";
    default: return ImGui::GetKeyName(key);
    }
}
}

bool InputFrame::held(ImGuiKey key) const {
    return std::find(down.begin(), down.end(), key) != down.end();
}

InputFrame EditorInputManager::sample(EditorContext& context, bool dragging) {
    const auto& io = ImGui::GetIO();
    context.focusLost |= io.AppFocusLost;
    // A non-interactive Image receives its window's move ID during a
    // left drag, including in a dock. That ID belongs to the viewport,
    // unlike a slider, text field, gizmo or another window's drag.
    const auto* owner = GImGui->ActiveIdWindow;
    const bool imageDrag = context.viewport && (context.hovered || dragging) && owner &&
                           owner == ImGui::FindWindowByName("Viewport") &&
                           GImGui->ActiveId == owner->MoveId;
    context.captured |= io.WantTextInput || (ImGui::IsAnyItemActive() && !imageDrag) ||
                        ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) ||
                        (io.NavVisible && ImGui::IsAnyItemFocused() && !context.viewport && !context.outliner);
    context.navigating |= io.MouseDown[1] || io.MouseDown[2];
    InputFrame frame;
    frame.modifiers = io.KeyMods;
    frame.wheel = io.MouseWheel;
    frame.movement = io.MouseDelta.x;
    for (int k = ImGuiKey_NamedKey_BEGIN; k <= ImGuiKey_MouseWheelY; ++k) {
        const auto key = ImGuiKey(k);
        if (!CommandRegistry::validChord(k)) continue;
        const auto& data = *ImGui::GetKeyData(key);
        if (key == ImGuiKey_MouseWheelY) {
            if (frame.wheel != 0) frame.pressed.push_back(k | io.KeyMods);
        } else if (data.Down) {
            frame.down.push_back(key);
            if (data.DownDuration == 0.f) frame.pressed.push_back(k | io.KeyMods);
            else if (ImGui::IsKeyPressed(key, true)) frame.repeated.push_back(k | io.KeyMods);
        }
    }
    return frame;
}

EditorInputManager::Flight EditorInputManager::flight() {
    auto axis = [](ImGuiKey a, ImGuiKey b) { return float(ImGui::IsKeyDown(a)) - float(ImGui::IsKeyDown(b)); };
    return {axis(ImGuiKey_D, ImGuiKey_A), axis(ImGuiKey_E, ImGuiKey_Q),
            axis(ImGuiKey_W, ImGuiKey_S), ImGui::GetIO().KeyShift};
}

std::vector<Key> EditorShortcuts::pressedChords() {
    EditorContext context;
    return EditorInputManager::sample(context).pressed;
}

bool CommandRegistry::validChord(Key chord) {
    const int k = chord & ~ImGuiMod_Mask_;
    return (k >= ImGuiKey_Tab && k <= ImGuiKey_AppForward &&
            (k < ImGuiKey_LeftCtrl || k > ImGuiKey_RightSuper)) ||
           (k >= ImGuiKey_MouseLeft && k <= ImGuiKey_MouseX2) || k == ImGuiKey_MouseWheelY;
}
bool CommandRegistry::canBind(const Command& cmd, Key chord) {
    if (!validChord(chord) || chord == (ImGuiMod_Alt | ImGuiKey_F4)) return false;
    const auto k = chord & ~ImGuiMod_Mask_;
    if (cmd.scope == S::Modal) return !(chord & ImGuiMod_Mask_) && k != ImGuiKey_MouseWheelY;
    if (cmd.action == EditorAction::Invert && chord == (ImGuiMod_Alt | ImGuiKey_MouseLeft)) return true;
    if (k == ImGuiKey_MouseRight || k == ImGuiKey_MouseMiddle ||
        (k >= ImGuiKey_MouseLeft && (chord & ImGuiMod_Alt))) return false;
    if (k >= ImGuiKey_MouseLeft && cmd.scope == S::Outliner) return false;
    if (k == ImGuiKey_MouseWheelY)
        return cmd.interaction == Interaction::Press || cmd.interaction == Interaction::Repeat;
    return true;
}

std::string CommandRegistry::label(Key chord) {
    if (!validChord(chord)) return {};
    std::string name;
    for (auto mod : modifiers) if (chord & mod.flag) name += mod.prefix;
    return name + keyName(ImGuiKey(chord & ~ImGuiMod_Mask_));
}
Key EditorShortcuts::parseLabel(const std::string& value) {
    std::string_view rest(value);
    int mods = 0;
    for (auto mod : modifiers) {
        if (rest.substr(0, mod.prefix.size()) == mod.prefix) {
            mods |= mod.flag;
            rest.remove_prefix(mod.prefix.size());
        }
    }
    for (int k = ImGuiKey_NamedKey_BEGIN; k <= ImGuiKey_MouseWheelY; ++k)
        if (validChord(k) && rest == keyName(ImGuiKey(k))) return k | mods;
    return 0;
}
const char* EditorShortcuts::scopeName(S scope) {
    switch (scope) {
    case S::Global: return "Global";
    case S::Scene: return "Scene";
    case S::Viewport: return "Viewport";
    case S::Sculpt: return "Sculpt";
    case S::Outliner: return "Outliner";
    case S::Tool: return "Tool";
    case S::Modal: return "Modal";
    }
    return "";
}

void EditorShortcuts::refreshLabels() {
    for (auto& cmd : commands) {
        cmd.display.clear();
        for (auto chord : cmd.bindings) {
            if (!cmd.display.empty()) cmd.display += " / ";
            cmd.display += label(chord);
        }
    }
}

bool CommandRegistry::overlaps(const Command& a, const Command& b) {
    return a.scope == b.scope && (a.scope != S::Tool || a.tool == b.tool);
}
std::vector<size_t> EditorShortcuts::conflicts(size_t index, Key chord) const {
    std::vector<size_t> collisions;
    if (index >= commands.size()) return collisions;
    for (size_t j = 0; j < commands.size(); ++j) {
        if (j == index || !overlaps(commands[index], commands[j])) continue;
        const auto& row = commands[j].bindings;
        if (std::find(row.begin(), row.end(), chord) != row.end()) collisions.push_back(j);
    }
    return collisions;
}
bool EditorShortcuts::assign(size_t index, Key chord, int replaceIndex, bool reassign) {
    if (index >= commands.size() || !canBind(commands[index], chord)) return false;
    auto& row = commands[index].bindings;
    if (replaceIndex < -1 || replaceIndex >= int(row.size()) ||
        std::find(row.begin(), row.end(), chord) != row.end()) return false;
    const auto others = conflicts(index, chord);
    if (!others.empty() && !reassign) return false;
    for (auto i : others)
        if (commands[i].scope == S::Modal && commands[i].bindings.size() == 1) return false;
    if (replaceIndex == -1) row.push_back(chord);
    else row[replaceIndex] = chord;
    for (auto i : others) {
        auto& old = commands[i].bindings;
        old.erase(std::remove(old.begin(), old.end(), chord), old.end());
    }
    refreshLabels();
    clear();
    return true;
}
}
