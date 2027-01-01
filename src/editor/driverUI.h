#pragma once

#include "editor/driveTypes.h"
#include <functional>
#include <imgui.h>

namespace editor {
class EditorCamera;

// Per-editor presentation state only. The runtime owns the clock, vehicle and
// collision bridge. The view and tools can continue updating while it waits.
class DriverUI {
public:
    bool visible = false;
    bool replayKeys = false;
    void sceneSpawn(const DriveSettings& settings) {
        terrainSpawn=settings.spawn;
        terrainYaw=settings.yaw;
    }
    void viewport(ImVec2 origin, ImVec2 extent, bool hovered) {
        topLeft = origin;
        size = extent;
        overImage = hovered;
    }
    DriveAction draw(DriveSettings&, const DriveFrame&, const EditorCamera&);
    physics::DriveInput input();
    using Clip = std::function<physics::Double3(physics::Double3, physics::Double3)>;
    void camera(EditorCamera&, const DriveFrame&, float dt, const Clip&);
    void reset(bool capture=true);
    bool captured() const { return hasMouse; }
    bool wantsDebug() const { return debug.grid || debug.readiness || debug.geometry; }
    bool wantsTriangles() const { return debug.geometry; }

    static constexpr DriveAction shortcut(ImGuiKeyChord chord, bool running, bool paused) {
        using A = DriveAction;
        if (!running) {
            if (chord == ImGuiKey_F5) return A::Play;
            if (chord == (ImGuiMod_Alt | ImGuiKey_S)) return A::Simulate;
            return A::None;
        }
        switch (chord) {
        case ImGuiKey_F9: return A::Pause; // F6 remains the terrain capsule
        case ImGuiKey_F7: return paused ? A::Step : A::None;
        case ImGuiKey_F8: return A::Eject;
        case ImGuiMod_Shift | ImGuiKey_F5: return A::Stop;
        case ImGuiMod_Ctrl | ImGuiKey_F5: return A::Restart;
        default: return A::None;
        }
    }

private:
    struct Overlays {
        bool geometry=false, bounds=false, contacts=false, normals=false, travel=false;
        bool forces=false, centre=false, interest=false, grid=false, readiness=false;
    } debug;
    physics::Double3 terrainSpawn=DriveSettings{}.spawn;
    float terrainYaw=0;
    ImVec2 topLeft{}, size{};
    bool interactive=true, overImage=false, hasMouse=false, smooth=false;
    int cameraMode=0;
    float orbit=0, elevation=0, heading=0, pitch=0, distance=6;
    void diagnostics(DriveSettings&, const DriveFrame&, const EditorCamera&, DriveAction&);
    void overlay(const DriveSettings&, const DriveFrame&, const EditorCamera&) const;
};
}
