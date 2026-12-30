#pragma once
#include "compute/svo/csgTree.h"
#include "geometry/mesh.h"
#include "editor/editorScene.h"
#include <imgui.h>

namespace editor {
// Draw a wire cage in resolved object coordinates. Keep the cage of a
// selected cutter visible even when the subtraction removed its whole face.
inline void drawModelSelection(const EditorScene& scene, DirectX::FXMMATRIX viewProjection,
                               ImVec2 origin, ImVec2 size) {
    using namespace DirectX;
    using Kind=core::VoxelPrimitiveKind;
    const auto& tree=scene.csgTree();
    auto* list=ImGui::GetWindowDrawList();
    list->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
    for(const auto& n : tree.nodes()) {
        if(!n.isPrimitive || !n.effectiveEnabled || !n.shape.valid) continue;
        auto* selected=&n;
        while(selected && !scene.isSelected(selected->entity)) selected=tree.find(selected->parent);
        if(!selected) continue;
        const auto* frame=tree.globalTransform(n.uuid);
        if(!frame || frame->singular) continue;
        const auto& s=n.shape;
        const auto transform=XMMatrixTranslation(s.centre[0],s.centre[1],s.centre[2])
                           * compute::svo::affineToMatrix(frame->objectToWorld) * viewProjection;
        const auto color=selected->entity==scene.selection() ? IM_COL32(255,195,66,235) : IM_COL32(103,218,250,195);
        const auto line=[&](XMFLOAT3 a,XMFLOAT3 b) {
            auto u=XMVector3Transform(XMLoadFloat3(&a),transform);
            auto v=XMVector3Transform(XMLoadFloat3(&b),transform);
            const float ua=XMVectorGetW(u), va=XMVectorGetW(v);
            constexpr float clip=.01f;
            if(ua<clip && va<clip) return;
            if(ua<clip) u=XMVectorLerp(u,v,(clip-ua)/(va-ua));
            if(va<clip) v=XMVectorLerp(v,u,(clip-va)/(ua-va));
            const auto project=[&](FXMVECTOR p) {
                return ImVec2(origin.x+size.x*.5f*(1+XMVectorGetX(p)/XMVectorGetW(p)),
                              origin.y+size.y*.5f*(1-XMVectorGetY(p)/XMVectorGetW(p)));
            };
            const auto p=project(u), q=project(v);
            list->AddLine(p,q,IM_COL32(20,18,14,145),3.f);
            list->AddLine(p,q,color,1.35f);
        };
        auto arc=[&](auto point,float angle=XM_2PI) {
            auto p=point(0.f);
            for(int i=1;i<=48;++i) {
                auto q=point(i*angle/48);
                line(p,q);
                p=q;
            }
        };
        auto ring=[&](float radius,float y) {
            if(radius>0) arc([&](float t){return XMFLOAT3{radius*std::cos(t),y,radius*std::sin(t)};});
        };
        const float h=.5f*s.height, r=s.radius;
        if(n.kind==Kind::Spline) continue; // SplineEditor draws resolved frames and the path.
        if (n.kind==Kind::Mesh) {
            const auto* asset = scene.registry().try_get<core::VoxelMeshComponent>(n.entity);
            if (!asset || !asset->mesh) continue;
            const auto lo=asset->mesh->minimum, hi=asset->mesh->maximum;
            auto corner=[&](int i) {
                return XMFLOAT3{(i&1)?hi.x:lo.x,(i&2)?hi.y:lo.y,(i&4)?hi.z:lo.z};
            };
            for(int i=0;i<8;++i) for(int bit : {1,2,4})
                if(!(i&bit)) line(corner(i),corner(i|bit));
        } else if(n.kind==Kind::Box) {
            auto corner=[&](int i) {
                return XMFLOAT3{s.extents[0]*((i&1)?.5f:-.5f),
                                s.extents[1]*((i&2)?.5f:-.5f),
                                s.extents[2]*((i&4)?.5f:-.5f)};
            };
            for(int i=0;i<8;++i) for(int bit : {1,2,4})
                if(!(i&bit)) line(corner(i),corner(i|bit));
        } else if(n.kind==Kind::Sphere || n.kind==Kind::Rock) {
            ring(r,0);
            arc([&](float t){return XMFLOAT3{r*std::cos(t),r*std::sin(t),0};});
            arc([&](float t){return XMFLOAT3{0,r*std::cos(t),r*std::sin(t)};});
        } else if(n.kind==Kind::Torus) {
            ring(r-s.upperRadius,0);
            ring(r+s.upperRadius,0);
            ring(r,s.upperRadius);
            ring(r,-s.upperRadius);
        } else {
            const float top=n.kind==Kind::Cone || n.kind==Kind::TruncatedCone ? s.upperRadius : r;
            ring(r,-h);
            ring(top,h);
            for(int i=0;i<4;++i) {
                const float x=std::cos(i*XM_PIDIV2),z=std::sin(i*XM_PIDIV2);
                line({r*x,-h,r*z},{top*x,h,top*z});
                if(n.kind==Kind::Capsule && i<2) for(float sign : {-1.f,1.f})
                    arc([&](float t){return XMFLOAT3{r*x*std::cos(t),sign*(h+r*std::sin(t)),r*z*std::cos(t)};},XM_PI);
            }
        }
    }
    list->PopClipRect();
}
}
