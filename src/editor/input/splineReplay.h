#pragma once
#include "editor/editorScene.h"
#include "editor/input/splineGesture.h"
#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace editor {
// Opt-in input probe. Only this process's ImGui event queue receives input.
// Coordinates are normalized to the actual docked image, independent of DPI.
struct SplineReplay {
    static ImVec2 cursor(int frame, ImVec2 origin, ImVec2 size) {
        const float u = frame<29 ? .28f : (frame>=34 && frame<44 ? .72f : .50f);
        const float t = std::clamp((frame-48)/18.f,0.f,1.f);
        const float v = u==.50f ? .50f-.15f*t : .62f;
        return {origin.x+size.x*u,origin.y+size.y*v};
    }
    static void enqueue(ImGuiIO& io, int f, ImVec2 point) {
        if (f>=SplineGesture::setup) return SplineGesture{f}.enqueue(io,point);
        io.AddMousePosEvent(point.x,point.y);
        io.AddKeyEvent(ImGuiKey_K,f==16);
        io.AddKeyEvent(ImGuiKey_S,f==21);
        io.AddMouseButtonEvent(0,f==26 || f==31 || f==36 || (f>=48 && f<=66));
        io.AddKeyEvent(ImGuiMod_Ctrl,(f>=73 && f<=75) || (f>=81 && f<=83) || (f>=118 && f<=120));
        io.AddKeyEvent(ImGuiKey_Z,f==74 || f==119);
        io.AddKeyEvent(ImGuiKey_Y,f==82);
        io.AddKeyEvent(ImGuiKey_C,f==91 || f==105);
        io.AddKeyEvent(ImGuiMod_Shift,f==21 || (f>=97 && f<=99));
        io.AddKeyEvent(ImGuiKey_R,f==98);
        io.AddKeyEvent(ImGuiKey_Delete,f==112);
        io.AddKeyEvent(ImGuiKey_Enter,f==128);
    }

    DirectX::XMFLOAT3 start{}, middle{}, moved{}, end{};
    uint64_t owner = 0;
    unsigned samples = 0;
    bool check(int f, const EditorScene& scene, bool editing, bool dragging) {
        if (f<19) return true;
        if (f<40) return editing;
        if (!scene.hasSelection()) return false;
        auto* path = scene.registry().try_get<core::VoxelSplineComponent>(scene.selection());
        if (!path) return false;
        auto& pts = path->points;
        auto same = [](const auto& a, const auto& b) {
            return std::hypot(a.x-b.x,a.y-b.y,a.z-b.z)<.001f;
        };
        if (f==40) {
            if (pts.size()!=3) return false;
            owner = scene.uuidOf(scene.selection());
            start = pts.front().position;
            middle = moved = pts[1].position;
            end = pts.back().position;
            if (same(start,end)) return false;
        }
        if (owner!=scene.uuidOf(scene.selection())) return false;
        if (f>=50 && f<=66) {
            if (pts.size()!=3 || !dragging) return false;
            if (!same(pts[1].position,moved)) ++samples;
            moved = pts[1].position;
        }
        switch (f) {
        case 70: return !dragging && samples>=15 && !same(moved,middle);
        case 78: return pts.size()==3 && same(pts[1].position,middle);
        case 86: return pts.size()==3 && same(pts[1].position,moved);
        case 94: return path->closed;
        case 101: return pts.size()==3 && same(pts.front().position,end) && same(pts.back().position,start);
        case 108: return !path->closed;
        case 115: return pts.size()==2;
        case 123: return pts.size()==3 && same(pts[1].position,moved);
        case 131: return !editing && !dragging;
        default: return true;
        }
    }
};
}
