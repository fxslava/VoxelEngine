#pragma once
#include "editor/input/editorShortcuts.h"
#include "compute/svo/terrainAuthoring.h"
#include <cmath>

namespace editor::shortcutReplay {
// Validation only. Feed the Win32 backend's ImGui queue for this editor,
// without moving the system pointer or sending input to another window.
inline void enqueue(ImGuiIO& io, int f, ImVec2& point) {
    io.AddKeyEvent(ImGuiKey_B, f == 17);
    io.AddKeyEvent(ImGuiKey_Tab, f == 21);
    io.AddKeyEvent(ImGuiKey_5, f == 25);
    io.AddKeyEvent(ImGuiKey_F, f == 34 || f == 55 || f == 74);
    io.AddKeyEvent(ImGuiKey_Escape, f == 48 || f == 108);
    io.AddKeyEvent(ImGuiMod_Shift, (f >= 53 && f <= 56) || (f >= 103 && f <= 106));
    io.AddKeyEvent(ImGuiMod_Ctrl, (f >= 72 && f <= 75) || (f >= 96 && f <= 100) || (f >= 116 && f <= 120));
    io.AddKeyEvent(ImGuiKey_Comma, f == 118);
    io.AddMouseButtonEvent(1, f == 64);
    if (f >= 40 && f <= 49) point.x += 96;
    if (f >= 59 && f <= 65) point.x -= 48;
    if (f >= 80 && f <= 91) point.x += 80;
    io.AddMousePosEvent(point.x, point.y);
    // Focus, confirm hardness, then start a single stroke with two
    // different temporary overrides. Escape withdraws the whole stroke.
    io.AddMouseButtonEvent(0, f == 10 || f == 90 || (f >= 98 && f <= 110));
}

inline bool check(int frame, const EditorShortcuts& keys, const std::string& tool, bool busy,
                  const compute::svo::TerrainDab& dab) {
    using A = EditorAction;
    if (tool != "Sculpt.Inflate") return false;
    switch (frame) {
    case 44: return keys.modal() == A::AdjustRadius && std::abs(dab.radius - 10.f) < .001f;
    case 60: return keys.modal() == A::AdjustStrength && dab.radius == 5.f && std::abs(dab.strength - .707107f) < .001f;
    case 84: return keys.modal() == A::AdjustHardness && dab.strength == 1.f && std::abs(dab.hardness - .65f) < .001f;
    case 94: return !keys.modalActive() && !keys.strokeDown() && !busy && std::abs(dab.hardness - .65f) < .001f;
    case 99: return busy && keys.strokeDown() && keys.active(A::Invert);
    case 105: return busy && keys.strokeDown() && keys.active(A::TemporarySmooth);
    default: return !keys.modalActive() && !keys.strokeDown() && !busy;
    }
}
}
