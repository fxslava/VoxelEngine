#include "editor/panels/parameterGizmo.h"
#include "editor/panels/primitiveHandles.h"
#include "editor/commands/editorUndo.h"
#include "compute/svo/csgTree.h"
#include "geometry/mesh.h"
#include <optional>
#include <cfloat>

namespace editor {
using namespace DirectX;
namespace {
using namespace parameter;
template<class T> std::optional<Value> read(entt::registry& r,entt::entity e) {
    if(const auto* value=r.try_get<T>(e)) return *value;
    return {};
}
std::optional<Value> snapshot(EditorScene& scene,const compute::svo::CsgNode& node,Bounds& mesh) {
    const auto entity=node.entity;
    auto& r=scene.registry();
    using K=core::VoxelPrimitiveKind;
    switch(node.kind) {
        case K::Sphere:
            if(r.all_of<core::VoxelCaveComponent>(entity)) return read<core::VoxelCaveComponent>(r,entity);
            return read<core::VoxelSphereComponent>(r,entity);
        case K::Box: return read<core::VoxelBoxComponent>(r,entity);
        case K::Cylinder: return read<core::VoxelCylinderComponent>(r,entity);
        case K::Capsule: return read<core::VoxelCapsuleComponent>(r,entity);
        case K::Rock: return read<core::VoxelRockComponent>(r,entity);
        case K::Torus: return read<core::VoxelTorusComponent>(r,entity);
        case K::Cone:
        case K::TruncatedCone: return read<core::VoxelConeComponent>(r,entity);
        case K::Mesh:
            if(auto binding=r.try_get<core::VoxelMeshComponent>(entity); binding && binding->mesh) {
                const auto lo=binding->mesh->minimum, hi=binding->mesh->maximum;
                mesh={mul(add(lo,hi),.5f),add(hi,mul(lo,-1))};
                return read<core::transform>(r,entity);
            }
            return {};
        default: return {}; // SplineEditor owns the path, tangent and profile tools.
    }
}
void publish(EditorScene& scene,entt::entity target,const Value& next) {
    std::visit([&](const auto& s) {
        using T=std::decay_t<decltype(s)>;
        if(auto* live=scene.registry().try_get<T>(target)) {
            if(!different(*live,next)) return;
            if constexpr(std::is_same_v<T,core::transform>) {
                live->position=s.position;
                live->scale=s.scale;
                live->currentMatrix=live->getMatrix();
            } else *live=s;
            scene.markDirty();
        }
    },next);
}
ImU32 hue(const Handle& h) {
    if(h.kind==Kind::Profile) return IM_COL32(240,128,232,255);
    if(h.kind==Kind::Edge) return IM_COL32(81,226,236,255);
    if(h.kind==Kind::Corner) return IM_COL32(255,195,73,255);
    if(h.kind==Kind::Point) return IM_COL32(237,239,245,255);
    return h.axes.x ? IM_COL32(255,111,91,255) :
           h.axes.y ? IM_COL32(131,234,105,255) : IM_COL32(95,162,255,255);
}
void marker(ImDrawList* pen,const Handle& h,ImVec2 p,bool hot,bool active) {
    const auto color=active?IM_COL32(255,204,46,255):hot?IM_COL32_WHITE:hue(h);
    const float radius=(h.kind==Kind::Edge?3.4f:4.7f)+(active?2.f:hot?1.f:0.f);
    if(hot || active) pen->AddCircle(p,radius+4,color,20,1.5f);
    auto paint=[&](float r,ImU32 col) {
        if(h.kind==Kind::Face || h.kind==Kind::Corner) pen->AddRectFilled({p.x-r,p.y-r},{p.x+r,p.y+r},col,1);
        else if(h.kind==Kind::Profile) pen->AddQuadFilled({p.x,p.y-r},{p.x+r,p.y},{p.x,p.y+r},{p.x-r,p.y},col);
        else pen->AddCircleFilled(p,r,col,16);
    };
    paint(radius+1.7f,IM_COL32(13,20,29,240));
    paint(radius,color);
}
void feedback(const Value& value,Bounds mesh,const Handle& h) {
    ImGui::BeginTooltip();
    ImGui::TextColored({.99f,.84f,.5f,1},"%s",h.label);
    if(h.field==Field::Bounds) {
        Vec size{};
        if(const auto* box=std::get_if<core::VoxelBoxComponent>(&value)) size=box->extents;
        else {
            const auto s=std::get<core::transform>(value).scale;
            size={std::abs(s.x)*mesh.size.x,std::abs(s.y)*mesh.size.y,std::abs(s.z)*mesh.size.z};
        }
        ImGui::Text("%.3f  x  %.3f  x  %.3f m",size.x,size.y,size.z);
        ImGui::TextDisabled("Shift symmetric    Ctrl uniform");
    } else if(h.field==Field::Center) ImGui::Text("%.3f   %.3f   %.3f m",h.local.x,h.local.y,h.local.z);
    else {
        ImGui::Text("%.3f %s",h.value,h.field==Field::Ridge || h.field==Field::Warp?"":"m");
        if(h.field==Field::Height) ImGui::TextDisabled("Shift symmetric");
    }
    ImGui::EndTooltip();
}
}

struct ParameterGizmo::Drag {
    parameter::Handle handle;
    parameter::Projection frame;
    parameter::Value start;
    ImVec2 press{};
    bool local=true;
    float step=0;
};

void ParameterGizmo::cancel(EditorScene& scene) {
    if(drag) {
        const auto e=scene.findByUUID(drag->handle.owner);
        if(e!=entt::null) publish(scene,e,drag->start);
        drag.reset();
        waitForRelease=ImGui::IsMouseDown(0);
    }
}

bool ParameterGizmo::draw(EditorScene& scene,EditorUndo& undo,FXMMATRIX vp,
                          ImVec2 origin,ImVec2 size,bool hover,bool local,float step) {
    using namespace parameter;
    probe={};
    const auto& io=ImGui::GetIO();
    if(waitForRelease) {
        waitForRelease=io.MouseDown[0];
        return true;
    }
    const auto id=scene.hasSelection()?scene.uuidOf(scene.selection()):0;
    const auto* node=scene.csgTree().find(id);
    const auto* resolved=node?scene.csgTree().globalTransform(id):nullptr;
    const auto abort=[&]() { const bool held=bool(drag); cancel(scene); return held; };
    if(!node || !node->isPrimitive || !node->effectiveEnabled || !node->shape.valid ||
       !resolved || resolved->singular || scene.locked(node->entity) || scene.fileBusy()) return abort();
    if(drag && (io.AppFocusLost || ImGui::IsKeyPressed(ImGuiKey_Escape,false) ||
        drag->handle.owner!=id)) return abort();
    Bounds mesh{};
    auto value=snapshot(scene,*node,mesh);
    if(!value || (drag && value->index()!=drag->start.index())) return abort();
    Projection frame{};
    frame.origin={origin.x,origin.y};
    frame.size={size.x,size.y};
    auto world=compute::svo::affineToMatrix(resolved->objectToWorld);
    XMStoreFloat4x4(&frame.objectToWorld,world);
    XMStoreFloat4x4(&frame.worldToObject,compute::svo::affineToMatrix(resolved->worldToObject));
    XMStoreFloat4x4(&frame.clip,world*vp);
    const bool captured=bool(drag);
    if(drag && ImGui::IsMousePosValid()) {
        const Pixel offset{io.MousePos.x-drag->press.x,io.MousePos.y-drag->press.y};
        const auto delta=drag->frame.displacement(drag->handle,offset,drag->step,drag->local);
        // Consume the latest absolute pointer once per UI frame. No staging
        // queue, terrain readback, waits or unbounded revision backlog here.
        auto next=edit(drag->start,drag->handle,{delta,io.KeyShift,io.KeyCtrl},mesh);
        if(different(*value,next)) {
            publish(scene,node->entity,next);
            value=next;
        }
    }
    const auto handles=describe(id,*value,mesh);
    const bool interactive=hover && !io.MouseDown[1] && !io.MouseDown[2] && !io.AppFocusLost &&
        !io.WantTextInput && !ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup);
    struct Candidate { const Handle* h; ImVec2 p; };
    std::vector<Candidate> visible;
    const Handle* selected=nullptr;
    float best=9.f*9.f, depth=FLT_MAX;
    for(const auto& h:handles) {
        Pixel p;
        float w;
        if(!frame.project(h.local,p,w)) continue;
        if(p.x<origin.x || p.y<origin.y || p.x>=origin.x+size.x || p.y>=origin.y+size.y) continue;
        visible.push_back({&h,{p.x,p.y}});
        if((h.kind==Kind::Face && h.index==14) ||
           (!h.index && (h.field==Field::Radius || h.field==Field::Lower || h.field==Field::Ring)))
            probe={p.x,p.y};
        if(drag) {
            if(drag->handle.matches(h)) selected=&h;
        } else if(interactive) {
            const Pixel d{io.MousePos.x-p.x,io.MousePos.y-p.y};
            const float r=dot(d,d);
            if(r<best || (r==best && w<depth)) { selected=&h; best=r; depth=w; }
        }
    }
    if(!drag && selected && ImGui::IsMouseClicked(0))
        drag=std::make_shared<Drag>(Drag{*selected,frame,*value,io.MousePos,local,step});
    // Keep the readout when a drag leaves the visible image.
    if(drag && !selected) {
        for(const auto& h:handles) if(h.matches(drag->handle)) { selected=&h; break; }
    }
    auto* pen=ImGui::GetWindowDrawList();
    pen->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
    for(const auto& item:visible) if(item.h!=selected) marker(pen,*item.h,item.p,false,false);
    if(selected) {
        for(const auto& item:visible) if(item.h==selected) {
            Pixel a;
            float w;
            if(frame.project(selected->anchor,a,w)) {
                pen->AddLine({a.x,a.y},item.p,IM_COL32(15,19,28,230),4.f);
                pen->AddLine({a.x,a.y},item.p,hue(*selected),2.f);
            }
            marker(pen,*selected,item.p,true,bool(drag));
        }
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        feedback(*value,mesh,*selected);
    }
    pen->PopClipRect();
    if(drag && !io.MouseDown[0]) {
        if(different(drag->start,*value)) std::visit([&](const auto& before) {
            using T=std::decay_t<decltype(before)>;
            // No history merging between two distinct drags.
            undo.recordChangeById(id,before,std::get<T>(*value),drag->handle.label);
        },drag->start);
        drag.reset();
    }
    return captured || bool(drag);
}
}
