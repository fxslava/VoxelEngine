#pragma once
#include <imgui.h>
#include <string_view>

namespace editor {
// Relative time is measured in input ticks, including ticks without a hit.
// These events enter the normal ImGui queue and command resolver.
struct StrokeReplay {
    std::string_view route;
    int tick = 0;
    bool gap() const { return tick >= 73 && tick < 78; }
    bool sky() const {
        return gap() && (route == "mixed" || route == "release" || route == "escape" ||
                         route == "moving" || route=="vista" || route=="docked" || route=="live" || route=="hit" || route == "height" || route == "cut");
    }
    bool down() const {
        if (route == "idle" || tick < 0) return false;
        if (route == "click" || route=="pending-click" || route=="burst") return tick == 0;
        if (route == "double") return tick == 0 || (tick >= 2 && tick < 12);
        if (route == "release" || route=="outside-release") return tick < 76;
        return tick < 110;
    }
    bool smooth() const {
        if (route == "shift") return tick >= -2 && tick < 110;
        if (route == "vista" || route == "direct" || route == "click" || route == "double") return false;
        return (tick >= 32 && tick < 55) || (tick >= 85 && tick < 95);
    }
    void enqueue(ImGuiIO& io, ImVec2 point) const {
        if(route=="vista") io.AddKeyEvent(ImGuiKey_RightBracket, tick==35);
        io.AddKeyEvent(ImGuiKey_B, tick == -22);
        io.AddKeyEvent(ImGuiKey_9, tick == -16 && route != "height");
        io.AddKeyEvent(ImGuiKey_3, tick == -12 && route == "direct");
        const bool cycle=route=="hit" && (tick==-10 || tick==-6);
        io.AddKeyEvent(ImGuiKey_N, cycle || (tick == -8 && route == "live"));
        io.AddKeyEvent(ImGuiKey_Escape, route == "escape" && tick == 75);
        io.AddKeyEvent(ImGuiMod_Alt, route == "cut" && tick >= 55 && tick < 110);
        io.AddKeyEvent(ImGuiMod_Shift, cycle || smooth());
        const bool history=route!="escape" && route!="idle" && route!="pending-click";
        io.AddKeyEvent(ImGuiMod_Ctrl, history && (tick == 156 || tick == 201));
        io.AddKeyEvent(ImGuiKey_Z, history && tick == 156);
        io.AddKeyEvent(ImGuiKey_Y, history && tick == 201);
        io.AddMousePosEvent(point.x, point.y);
        io.AddMouseButtonEvent(1, route == "navigation" && tick >= -6 && tick <= -3);
        // Initial viewport focus before activating Sculpt.
        io.AddMouseButtonEvent(0, tick == -29 || down());
        if (route=="burst" && tick==0) io.AddMouseButtonEvent(0,false);
    }
};
}
