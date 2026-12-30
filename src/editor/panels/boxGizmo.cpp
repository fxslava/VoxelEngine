#ifdef VOXEL_DX12_ONLY
#include "editor/panels/boxGizmo.h"
#include "editor/editorCamera.h"
#include "editor/modelQuery.h"
#include "editor/input/sectionReplay.h"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdio>

namespace editor {
namespace {
using namespace DirectX;
using core::fields::Point;
using core::fields::WorldBounds;
using core::fields::overlay;
constexpr float minimumSize=.02f;
constexpr ImU32 teal=IM_COL32(97,224,205,225);
constexpr ImU32 orange=IM_COL32(255,176,59,255);
constexpr ImU32 dark=IM_COL32(9,24,32,220);
constexpr const char* names[]={"-X","+X","-Y","+Y","-Z","+Z"};

float coord(const WorldBounds& b,int i) { return (i%2 ? b.hi : b.lo)[i/2]; }
bool valid(const WorldBounds& b) {
    for(int k=0;k<3;++k)
        if(!(b.hi[k]>b.lo[k]) || !std::isfinite(b.hi[k]-b.lo[k])) return false;
    return true;
}
void resize(WorldBounds& b,int i,float value) {
    if(!std::isfinite(value)) return;
    const int k=i/2;
    const float limit=coord(b,i^1);
    // Always retain one representable interval, including far from the origin.
    const float step=std::max(minimumSize,std::abs(limit)*FLT_EPSILON);
    const float next=i%2 ? std::max(value,limit+step) : std::min(value,limit-step);
    if(std::isfinite(next-limit)) (i%2 ? b.hi : b.lo)[k]=next;
}
void place(const EditorCamera& camera,bool initial) {
    const auto eye=XMMatrixInverse(nullptr,camera.getViewMatrix());
    const float distance=std::clamp(camera.getFocusDistance(),8.f,32.f);
    const auto p=XMVectorMultiplyAdd(eye.r[2],XMVectorReplicate(distance),eye.r[3]);
    const Point focus{XMVectorGetX(p),XMVectorGetY(p),XMVectorGetZ(p)};
    auto& box=overlay().box;
    WorldBounds bounds;
    for(int k=0;k<3;++k) {
        const float half=initial ? .205f*distance : .5f*(box.bounds.hi[k]-box.bounds.lo[k]);
        bounds.lo[k]=focus[k]-half;
        bounds.hi[k]=focus[k]+half;
    }
    if(valid(bounds)) box.bounds=bounds;
    if(initial) box.inverted=false;
}
ImVec2 delta(ImVec2 a,ImVec2 b) { return {a.x-b.x,a.y-b.y}; }
float dot(ImVec2 a,ImVec2 b) { return a.x*b.x+a.y*b.y; }
ImVec2 shift(ImVec2 p,ImVec2 d,float t) { return {p.x+t*d.x,p.y+t*d.y}; }
}

void BoxGizmo::toggle(const EditorCamera& camera) {
    reset();
    auto& box=overlay().box;
    if(!box.enabled && !valid(box.bounds)) {
        place(camera,true);
        pendingFocus=true;
    }
    box.enabled=!box.enabled && valid(box.bounds);
}

void BoxGizmo::focusTerrain(EditorScene& scene,ModelQuery& query,const EditorCamera& camera) {
    if(!pendingFocus) return;
    pendingFocus=false;
    const auto fallback=overlay().box;
    if(!fallback.enabled || query.busy() || dragging()) return;
    query.begin(scene,camera,0,0,[this,fallback,serial=placement](const modeling::Ray& ray) {
        auto& box=overlay().box;
        if(ray.result!=compute::svo::TerrainRay::Hit || serial!=placement || dragging() ||
           !box.enabled || box.inverted!=fallback.inverted || box.bounds.lo!=fallback.bounds.lo ||
           box.bounds.hi!=fallback.bounds.hi) return;
        const auto& p=ray.point;
        const float distance=std::hypot(p.x-ray.origin.x,p.y-ray.origin.y,p.z-ray.origin.z);
        const float half=std::clamp(.205f*distance,1.5f,48.f);
        // Keep the first hit slightly above center to include subsurface
        // geometry without losing the visible surface at a grazing angle.
        const WorldBounds bounds{{p.x-half,p.y-1.2f*half,p.z-half},
                                 {p.x+half,p.y+.8f*half,p.z+half}};
        if(valid(bounds)) box.bounds=bounds;
    },true,true);
}

void BoxGizmo::controls(const EditorCamera& camera) {
    auto& box=overlay().box;
    auto& b=box.bounds;
    ImGui::BeginDisabled(dragging());
    bool enabled=box.enabled;
    if(ImGui::Checkbox("Isolation Box",&enabled)) toggle(camera);
    ImGui::SetItemTooltip("Clip to a world-space box. Drag a face center or edit its coordinates below.");
    if(box.enabled) {
        ImGui::SameLine();
        ImGui::Checkbox("Keep outside",&box.inverted);
        sectionReplay().widget(SectionReplay::InvertBox);
        ImGui::SetItemTooltip("Remove the inside of the box from view.");
        ImGui::TextDisabled("World bounds in metres");
        if(ImGui::BeginTable("Coordinates",4,ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableSetupColumn("",ImGuiTableColumnFlags_WidthFixed,14.f);
            ImGui::TableSetupColumn("Min");
            ImGui::TableSetupColumn("Max");
            ImGui::TableSetupColumn("Size");
            ImGui::TableHeadersRow();
            for(int k=0;k<3;++k) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::Text("%c","XYZ"[k]);
                for(int j=0;j<3;++j) {
                    ImGui::TableSetColumnIndex(j+1);
                    ImGui::PushID(3*k+j);
                    ImGui::SetNextItemWidth(-1);
                    float value=j==2 ? b.hi[k]-b.lo[k] : coord(b,2*k+j);
                    if(ImGui::DragFloat("##coordinate",&value,.025f,0,0,"%.3f"))
                        resize(b,2*k+std::min(j,1),j==2 ? b.lo[k]+value : value);
                    ImGui::SetItemTooltip("Ctrl-click to type. Size keeps the minimum face fixed.");
                    ImGui::PopID();
                }
            }
            ImGui::EndTable();
        }
        if(ImGui::Button("Recenter")) { ++placement; place(camera,false); }
        ImGui::SetItemTooltip("Move to camera focus without resizing.");
        ImGui::SameLine();
        if(ImGui::Button("Reset box")) { ++placement; place(camera,true); pendingFocus=true; }
        ImGui::SetItemTooltip("Restore a camera-sized box and keep its interior.");
        ImGui::TextWrapped("Drag a face dot along its axis. Esc cancels the drag.");
    }
    ImGui::EndDisabled();
}

bool BoxGizmo::draw(const DirectX::XMMATRIX& view,const DirectX::XMMATRIX& projection,
                    ImVec2 origin,ImVec2 size,bool interactive,ImVec2 sectionAxis) {
    auto& b=overlay().box.bounds;
    const auto vp=view*projection;
    constexpr float front=.05f;
    const float fx=.5f*size.x,fy=.5f*size.y;
    auto clip=[&](Point p){return XMVector4Transform(XMVectorSet(p[0],p[1],p[2],1),vp);};
    auto screen=[&](FXMVECTOR p) {
        return ImVec2{origin.x+fx*(1+XMVectorGetX(p)/XMVectorGetW(p)),
                      origin.y+fy*(1-XMVectorGetY(p)/XMVectorGetW(p))};
    };
    auto project=[&] {
        Point center;
        for(int k=0;k<3;++k) center[k]=.5f*b.hi[k]+.5f*b.lo[k];
        for(int i=0;i<6;++i) {
            auto& g=grips[i];
            g={};
            const int axis=i/2;
            Point face=center;
            face[axis]=coord(b,i);
            const auto v=clip(face);
            const float w=XMVectorGetW(v);
            if(!(w>front)) continue;
            g.target=g.center=screen(v);
            // Perspective derivative with respect to the one movable coordinate.
            const auto d=vp.r[axis];
            const float dw=XMVectorGetW(d);
            const ImVec2 tangent{fx*(XMVectorGetX(d)-XMVectorGetX(v)*dw/w),
                                 -fy*(XMVectorGetY(d)-XMVectorGetY(v)*dw/w)};
            const float span=std::sqrt(dot(tangent,tangent));
            const float scale=fy*XMVectorGetY(projection.r[1]);
            g.depth=span<.10f*scale;
            g.direction=g.depth ? ImVec2{0,dw<0 ? 1.f : -1.f} : ImVec2{tangent.x/span,tangent.y/span};
            g.metresPerPixel=w/(g.depth ? scale : std::max(span,.2f*scale));
        }
        // A camera can align any two projected faces, especially after
        // resizing. Preserve exact centers and offset only overlapping hit
        // targets. Reserve the existing section handle's center line too.
        const float half=std::clamp(.12f*std::min(size.x,size.y),26.f,54.f);
        for(int i=0;i<6;++i) {
            auto& g=grips[i];
            if(!g.metresPerPixel) continue;
            auto available=[&](ImVec2 candidate) {
                if(dot(sectionAxis,sectionAxis)>.5f) {
                    const auto p=delta(candidate,{origin.x+fx,origin.y+fy});
                    const auto gap=shift(p,sectionAxis,-std::clamp(dot(p,sectionAxis),-half,half));
                    if(dot(gap,gap)<24*24) return false;
                }
                for(int j=0;j<i;++j) {
                    if(!grips[j].metresPerPixel) continue;
                    const auto gap=delta(candidate,grips[j].target);
                    if(dot(gap,gap)<24*24) return false;
                }
                return true;
            };
            if(available(g.target)) continue;
            constexpr ImVec2 offsets[]={{-27,0},{27,0},{0,-27},{0,27},
                                        {-27,27},{27,27},{-27,-27},{27,-27}};
            for(auto offset:offsets) {
                const auto p=shift(g.center,offset,1.f);
                if(available(p)) { g.target=p; break; }
            }
        }
    };
    project();
    const auto& io=ImGui::GetIO();
    const auto mouse=io.MousePos;
    int hover=-1;
    float nearest=11.f*11.f;
    if(!dragging() && interactive && !io.WantTextInput && !io.MouseDown[1] && !io.MouseDown[2] &&
       (!io.MouseDown[0] || ImGui::IsMouseClicked(0))) {
        for(int i=0;i<6;++i) {
            const auto diff=delta(mouse,grips[i].target);
            const float r=dot(diff,diff);
            if(grips[i].metresPerPixel && r<nearest) { hover=i; nearest=r; }
        }
        if(hover>=0 && ImGui::IsMouseClicked(0)) {
            ++placement;
            held=hover;
            press=mouse;
            captured=grips[held];
            start=b;
            cancelled=false;
        }
    }
    const int active=dragging() ? held : hover;
    if(dragging()) {
        cancelled|=ImGui::IsKeyPressed(ImGuiKey_Escape,false) || io.AppFocusLost;
        const float pixels=cancelled || !ImGui::IsMousePosValid(&mouse) ? 0.f :
            dot(delta(mouse,press),captured.direction);
        b=start;
        if(pixels!=0) resize(b,held,coord(start,held)+pixels*captured.metresPerPixel);
        project();
        if(!io.MouseDown[0] || io.AppFocusLost) held=-1;
    }
    auto* pen=ImGui::GetWindowDrawList();
    pen->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
    const auto hue=dragging() ? orange : IM_COL32_WHITE;
    XMVECTOR corners[8];
    for(int i=0;i<8;++i)
        corners[i]=clip({coord(b,i&1),coord(b,2+((i>>1)&1)),coord(b,4+((i>>2)&1))});
    for(int k=0;k<3;++k) for(int i=0;i<8;++i) if(!(i&(1<<k))) {
        auto a=corners[i],c=corners[i|(1<<k)];
        float wa=XMVectorGetW(a),wc=XMVectorGetW(c);
        if(wa<front && wc<front) continue;
        if(wa<front) a=XMVectorLerp(a,c,(front-wa)/(wc-wa));
        else if(wc<front) c=XMVectorLerp(a,c,(front-wa)/(wc-wa));
        const bool highlight=active>=0 && k!=active/2 && ((i>>(active/2))&1)==active%2;
        pen->AddLine(screen(a),screen(c),dark,highlight ? 4.f : 2.5f);
        pen->AddLine(screen(a),screen(c),highlight ? hue : teal,highlight ? 2.3f : 1.f);
    }
    for(int i=0;i<6;++i) {
        const auto& g=grips[i];
        if(!g.metresPerPixel) continue;
        const auto p=g.target;
        const auto ink=active==i ? hue : teal;
        if(p.x!=g.center.x || p.y!=g.center.y) {
            pen->AddLine(g.center,p,ink,1.3f);
            pen->AddCircleFilled(g.center,2,ink);
        }
        pen->AddCircleFilled(p,8,dark);
        pen->AddCircle(p,6,ink,20,1.8f);
        pen->AddCircleFilled(p,active==i ? 4.f : 2.f,ink);
    }
    if(active>=0) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        const auto& g=dragging() ? captured : grips[active];
        const ImVec2 p=grips[active].metresPerPixel ? grips[active].target : mouse;
        for(float sign:{-1.f,1.f}) pen->AddLine(shift(p,g.direction,9*sign),shift(p,g.direction,22*sign),hue,2);
        char label[80];
        std::snprintf(label,sizeof(label),"%s   %.3f m%s",names[active],coord(b,active),g.depth?"   depth":"");
        const auto extent=ImGui::CalcTextSize(label);
        const auto x=std::min(p.x+18,origin.x+size.x-extent.x-14),y=std::max(p.y-35,origin.y+4);
        pen->AddRectFilled({x,y},{x+extent.x+12,y+extent.y+6},dark,4);
        pen->AddText({x+6,y+3},hue,label);
    }
    pen->PopClipRect();
    return active>=0;
}
}
#endif
