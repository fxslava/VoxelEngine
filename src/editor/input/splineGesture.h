#pragma once
#include <imgui.h>
#include <algorithm>

namespace editor {
// Continues the placement replay in the same viewport. Every operation uses
// the normal command registry, ImGuizmo and editor undo stack.
struct SplineGesture {
    enum Axis { X=1, Y=2, Z=4 };
    enum Kind { Point, Center, Snap, Cancel, Width, Height, Roll, Tangent, Multi, Stress };
    struct Trial { int axes; bool local; Kind kind = Point; };
    static constexpr Trial trials[] = {
        {X,false,Point}, {Y,false,Point}, {Z,false,Point},
        {X|Y,false,Point}, {X|Z,false,Point}, {Y|Z,false,Point},
        {X,true,Point}, {Y,true,Point}, {Z,true,Point},
        {X|Y,true,Point}, {X|Z,true,Point}, {Y|Z,true,Point},
        {X|Y|Z,false,Center}, {X,false,Snap}, {Y,true,Cancel},
        {0,false,Width}, {0,false,Height}, {0,false,Roll},
        {X,true,Tangent}, {X|Z,false,Multi}, {X,false,Stress}
    };
    static constexpr int setup = 132;
    static constexpr int begin = setup+24, period = 18, extra = 48;
    static constexpr int count = sizeof(trials)/sizeof(*trials);
    static constexpr int end = begin+period*count+extra;
    int frame;
    int index() const { return std::clamp((frame-begin)/period,0,count-1); }
    Trial trial() const { return trials[index()]; }
    int tick() const { return frame-begin-index()*period; }
    int release() const { return trial().kind==Stress ? 11+extra : 11; }

    void enqueue(ImGuiIO& io, ImVec2 point) const {
        const int t=tick(), r=release();
        const int init=frame-setup;
        const bool running=frame>=begin;
        const bool cancel=running && trial().kind==Cancel;
        const bool multi=running && trial().kind==Multi;
        const bool pick=multi || (running && trial().kind==Tangent);
        io.AddMousePosEvent(point.x,point.y);
        io.AddKeyEvent(ImGuiKey_K,init==3);
        io.AddKeyEvent(ImGuiMod_Shift,init>=9 && init<=11);
        io.AddKeyEvent(ImGuiMod_Ctrl,(init>=14 && init<=20) || (multi && t<=2) ||
            (running && !cancel && t>=r+2 && t<=r+4));
        io.AddKeyEvent(ImGuiKey_Z,init==15 || init==19 || (running && !cancel && t==r+3));
        io.AddKeyEvent(ImGuiKey_Y,init==17);
        io.AddKeyEvent(ImGuiKey_Escape,cancel && t==r);
        io.AddMouseButtonEvent(0,init==6 || init==10 || (pick && t==1) ||
            (running && t>=6 && (t<r || (cancel && t==r))));
    }
};
}
