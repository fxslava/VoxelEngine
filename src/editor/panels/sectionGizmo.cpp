#ifdef VOXEL_DX12_ONLY
#include "editor/panels/sectionGizmo.h"
#include "editor/editorCamera.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace editor {
using namespace DirectX;
namespace {
using core::fields::Point;
Point xyz(FXMVECTOR v) {
    return {XMVectorGetX(v),XMVectorGetY(v),XMVectorGetZ(v)};
}
float dot(ImVec2 a,ImVec2 b) { return a.x*b.x+a.y*b.y; }
ImVec2 along(ImVec2 p,ImVec2 d,float t) { return {p.x+t*d.x,p.y+t*d.y}; }
ImVec2 delta(ImVec2 p,ImVec2 q) { return {p.x-q.x,p.y-q.y}; }
}

void SectionGizmo::recenter(const EditorCamera& camera,bool chooseAxis) {
    auto& section=core::fields::overlay();
    const auto basis=XMMatrixInverse(nullptr,camera.getViewMatrix());
    const auto eye=xyz(basis.r[3]), forward=xyz(basis.r[2]);
    // Start facing the user. An explicitly chosen axis is preserved, even
    // edge-on. The proxy handle then provides translation until they turn.
    if(chooseAxis) {
        section.axis=0;
        for(int i=1;i<3;++i)
            if(std::abs(forward[i])>std::abs(forward[section.axis])) section.axis=i;
    }
    const auto axis=section.axis;
    const float distance=std::clamp(std::clamp(camera.getFocusDistance(),2.f,24.f),
                                    camera.getNearPlane(),camera.getFarPlane());
    section.plane=eye[axis]+distance*forward[axis];
    section.keepPositive=forward[axis]>=0;
}

bool SectionGizmo::draw(const XMMATRIX& view,const XMMATRIX& projection,
                        ImVec2 origin,ImVec2 size,bool interactive) {
    auto& section=core::fields::overlay();
    const auto& io=ImGui::GetIO();
    const ImVec2 center{origin.x+size.x*.5f,origin.y+size.y*.5f};
    const float half=std::clamp(.12f*std::min(size.x,size.y),26.f,54.f);
    if(!held) {
        handle.axis=section.axis;
        const int axis=handle.axis;
        const auto basis=XMMatrixInverse(nullptr,view);
        const auto eye=xyz(basis.r[3]), forward=xyz(basis.r[2]);
        const float z=std::abs(forward[axis])<1.e-5f ? -1.f : (section.plane-eye[axis])/forward[axis];
        // A parallel, behind-camera or near-singular hit gets a screen-space
        // proxy. Its world reference still lies on the actual section.
        handle.proxy=!(z>.05f && std::isfinite(z));
        const float depth=handle.proxy ? 12.f : z;
        for(int i=0;i<3;++i) handle.anchor[i]=eye[i]+forward[i]*depth;
        handle.anchor[axis]=section.plane;
        const float fx=size.x*.5f*XMVectorGetX(projection.r[0]);
        const float fy=size.y*.5f*XMVectorGetY(projection.r[1]);
        const ImVec2 projected{fx*XMVectorGetX(view.r[axis]),-fy*XMVectorGetY(view.r[axis])};
        const float span=std::sqrt(dot(projected,projected));
        // A normal viewed end-on has no unique screen direction. Use a
        // vertical depth slider, keeping world motion along the normal.
        handle.endOn=span<fy*.1f;
        handle.direction=handle.endOn ? ImVec2{0,forward[axis]>=0 ? -1.f : 1.f}
                                      : ImVec2{projected.x/span,projected.y/span};
        handle.metresPerPixel=depth/(handle.endOn ? fy : std::max(span,fy*.25f));
        current=handle.anchor;
    }

    const auto mouse=io.MousePos;
    const auto u=handle.direction;
    const float t=std::clamp(dot(delta(mouse,center),u),-half,half);
    const auto gap=delta(mouse,along(center,u,t));
    const bool hovered=interactive && !io.WantTextInput && !io.MouseDown[1] && !io.MouseDown[2] &&
        (!io.MouseDown[0] || ImGui::IsMouseClicked(0)) && dot(gap,gap)<11.f*11.f;
    if(hovered && ImGui::IsMouseClicked(0)) {
        held=true;
        cancelled=false;
        handle.mouse=mouse;
    }

    ImVec2 pivot=center;
    const bool capture=held || hovered;
    if(held) {
        // Absolute displacement from the press, never the previous frame.
        // Freeze both transverse coordinates and the one-dimensional scale.
        cancelled|=ImGui::IsKeyPressed(ImGuiKey_Escape,false) || io.AppFocusLost;
        const float pixels=cancelled || !ImGui::IsMousePosValid(&mouse)
            ? 0.f : dot(delta(mouse,handle.mouse),u);
        current=handle.anchor;
        current[handle.axis]+=pixels*handle.metresPerPixel;
        section.plane=current[handle.axis];
        if(!handle.proxy) {
            const auto v=XMVectorSet(current[0],current[1],current[2],1);
            const auto clip=XMVector4Transform(v,view*projection);
            const float w=XMVectorGetW(clip);
            if(w>.05f) {
                pivot.x+=size.x*.5f*XMVectorGetX(clip)/w;
                pivot.y-=size.y*.5f*XMVectorGetY(clip)/w;
            }
        }
        if(handle.proxy) pivot=along(center,u,pixels);
        if(!io.MouseDown[0] || io.AppFocusLost) held=false;
    }

    if(capture) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    auto* ink=ImGui::GetWindowDrawList();
    const ImVec2 v{-u.y,u.x};
    constexpr ImU32 dark=IM_COL32(11,22,32,232);
    const ImU32 hue=held ? IM_COL32(255,176,59,255) : hovered ? IM_COL32_WHITE : IM_COL32(89,226,240,255);
    ink->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
    ink->AddLine(along(pivot,u,-half),along(pivot,u,half),dark,7);
    ink->AddLine(along(pivot,u,-half),along(pivot,u,half),hue,2.5f);
    for(float side:{-1.f,1.f}) {
        const auto base=along(pivot,u,(half-12)*side);
        const auto tip=along(pivot,u,half*side);
        ink->AddTriangleFilled(along(tip,u,side*3),along(base,v,9),along(base,v,-9),dark);
        ink->AddTriangleFilled(tip,along(base,v,6),along(base,v,-6),hue);
    }
    ink->AddCircleFilled(pivot,10,dark);
    ink->AddCircle(pivot,7,hue,24,2.5f);
    if(capture) ink->AddCircleFilled(pivot,4,hue);
    char label[80];
    const auto axis="XYZ"[handle.axis];
    const char* mode=handle.proxy ? "  off ray" : handle.endOn ? "  depth" : "";
    if(capture) std::snprintf(label,sizeof(label),"%c   %.3f m%s",axis,section.plane,mode);
    else std::snprintf(label,sizeof(label),"%c%s",axis,mode);
    const auto text=ImGui::CalcTextSize(label);
    const auto tag=along(pivot,u,half+8);
    const ImVec2 a{tag.x-((1-u.x)*.5f)*(text.x+12),tag.y-((1-u.y)*.5f)*(text.y+8)};
    ink->AddRectFilled(a,{a.x+text.x+12,a.y+text.y+8},dark,5);
    ink->AddText({a.x+6,a.y+4},hue,label);
    ink->PopClipRect();
    return capture;
}
}
#endif
