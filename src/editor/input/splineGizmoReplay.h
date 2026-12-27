#pragma once
#include "editor/input/splineGesture.h"
#include "editor/editorCamera.h"
#include "editor/editorScene.h"
#include "editor/commands/editorUndo.h"
#include "editor/panels/viewportPanel.h"
#include "compute/svo/csgTree.h"
#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace editor {
struct SplineGizmoReplay {
    using Step = SplineGesture;
    using Path = core::VoxelSplineComponent;
    using Vec = DirectX::XMFLOAT3;
    Path initial;
    uint64_t owner = 0;
    size_t depth = 0;
    DirectX::XMFLOAT4X4 transform{}, rotation{};
    ImVec2 press{}, motion{};
    float last = 0;
    int samples = 0;

    static void aim(EditorCamera& camera) {
        // Keep the eye fixed for streaming and contact. All three axes must
        // point into the view for each positive plane pad to be unobscured.
        camera.setPose(camera.getPosition(),DirectX::XM_PIDIV4,-.61548f,40.f);
    }

    void fixture(EditorScene& scene, EditorUndo& history, EditorCamera& camera) {
        using namespace DirectX;
        const auto spline=scene.selection();
        const auto group=history.groupSelection("Gizmo test");
        if (group==entt::null) return;
        scene.select(spline);
        scene.refreshCsgTree();
        auto& world=scene.registry();
        const auto id=scene.uuidOf(spline);
        const auto* node=scene.csgTree().find(id);
        const auto* layer=node ? scene.csgTree().find(node->parent) : nullptr;
        if (!layer || !layer->isProceduralLayer) return;
        aim(camera);
        auto& parent=world.get<core::transform>(group);
        parent.position=camera.getPivot();
        parent.rotation={.13f,.19f,.08f};
        parent.scale={1.22f,.72f,1.08f};
        world.get<core::transform>(layer->entity)={};
        auto& child=world.get<core::transform>(spline);
        child.position={};
        child.rotation={-.04f,.05f,.06f};
        XMStoreFloat4x4(&rotation,XMMatrixRotationQuaternion(child.getRotationQuaternion()) *
                                  XMMatrixRotationQuaternion(parent.getRotationQuaternion()));
        auto& path=world.get<Path>(spline);
        path.profile=core::SplineProfile::Ellipse;
        for (int i=0;i<3;i++) {
            path.points[i].position={12.f*(i-1),0,-9.f*(i-1)};
            path.points[i].tangent={12,0,-9};
        }
        initial=path;
        scene.markDirty();
        scene.refreshCsgTree();
        const auto* resolved=scene.csgTree().globalTransform(id);
        if (!resolved || resolved->singular) return;
        XMStoreFloat4x4(&transform,compute::svo::affineToMatrix(resolved->objectToWorld));
        owner=id;
        depth=history.depth();
    }

    ImVec2 cursor(Step step, EditorScene& scene, EditorUndo& history, EditorCamera& camera,
                  ViewportPanel& viewport) {
        using namespace DirectX;
        if (step.frame==Step::setup) fixture(scene,history,camera);
        if (!owner) return {};
        const auto size=viewport.imageExtent(), origin=viewport.imageOrigin();
        const auto projection=camera.getProjectionMatrix();
        const auto vp=camera.getViewMatrix()*projection;
        auto project=[&](FXMVECTOR p) {
            const auto v=XMVector3TransformCoord(p,vp);
            return ImVec2{origin.x+size.x*.5f*(1+XMVectorGetX(v)),
                          origin.y+size.y*.5f*(1-XMVectorGetY(v))};
        };
        const auto matrix=XMLoadFloat4x4(&transform);
        const auto center=matrix.r[3];
        const auto span=XMVector3TransformNormal(XMLoadFloat3(&initial.points[1].tangent),matrix);
        if (step.frame<Step::begin) {
            const int t=step.frame-Step::setup;
            // The object gizmo owns shortcuts while hovered. Park away
            // from its pivot until P has entered spline editing.
            if (t<=4) return {origin.x+size.x*.21f,origin.y+size.y*.68f};
            // Shift-click the first span, then undo, redo and undo the split.
            return project(t>=8 && t<=12 ? XMVectorSubtract(center,XMVectorScale(span,.5f)) : center);
        }
        const int t=step.tick();
        const auto trial=step.trial();
        const bool multi=trial.kind==Step::Multi || trial.kind==Step::Stress;
        if (t==0) {
            viewport.setLocalSpace(trial.local);
            viewport.setSnapEnabled(trial.kind==Step::Snap);
            if (trial.kind==Step::Tangent) press=viewport.splineTangentHandle();
            else if (trial.kind==Step::Multi) press=project(XMVectorAdd(center,span));
            else press=project(center);
        }
        if (t==4) {
            const auto pivot=XMVectorAdd(center,XMVectorScale(span,multi ? .5f : trial.kind==Step::Tangent ? 1.f/3 : 0));
            const auto p=project(pivot);
            if (trial.kind==Step::Center) press=p;
            else if (trial.axes) {
                const auto basis=trial.local ? XMLoadFloat4x4(&rotation) : XMMatrixIdentity();
                auto direction=XMVectorZero();
                for (int i=0;i<3;++i)
                    if (trial.axes&(1<<i)) direction=XMVectorAdd(direction,basis.r[i]);
                // Pick inside the displayed arrow or the middle of its plane
                // pad. Use the same 90 px extent, accounting for perspective.
                const float w=XMVectorGetW(XMVector3Transform(pivot,vp));
                const float extent=180.f*w/(size.x*XMVectorGetX(projection.r[0]));
                const bool plane=(trial.axes&(trial.axes-1))!=0;
                press=project(XMVectorAdd(pivot,XMVectorScale(direction,(plane?.65f:.78f)*extent)));
            } else {
                press=viewport.splineScalarHandle(unsigned(trial.kind-Step::Width));
            }
            motion={press.x-p.x,press.y-p.y};
            if (trial.kind==Step::Center) motion={70.f,36.f};
            LOG_INFO("[SplineGizmo] trial={} axes={} local={} start=({:.1f},{:.1f}) pivot=({:.1f},{:.1f})",
                step.index(),trial.axes,trial.local,press.x,press.y,p.x,p.y);
        }
        float amount=std::clamp((t-6)*.12f,0.f,.48f);
        if (trial.kind==Step::Stress && t>6)
            amount=3.8f*std::sin((std::min(t,step.release()-1)-6)*.49f);
        return {press.x+motion.x*amount,press.y+motion.y*amount};
    }

    bool check(Step step, const EditorScene& scene, const EditorUndo& history, bool editing, bool dragging) {
        using namespace DirectX;
        if (!owner || !scene.hasSelection() || scene.uuidOf(scene.selection())!=owner) return false;
        const auto* path=scene.registry().try_get<Path>(scene.selection());
        if (!path) return false;
        if (step.frame<Step::begin) {
            const int t=step.frame-Step::setup;
            if (t>=4 && !editing) return false;
            if (t==12 || t==18) return path->points.size()==4 && history.depth()==depth+1;
            if (t==16 || t==22) return path->points.size()==3 && history.depth()==depth;
            return true;
        }
        if (!editing || path->points.size()!=3) return false;
        const auto trial=step.trial();
        const int t=step.tick(), r=step.release();
        const auto& a=path->points[1];
        const auto& b=initial.points[1];
        auto delta=[](Vec p, Vec q){ return XMVectorSubtract(XMLoadFloat3(&p),XMLoadFloat3(&q)); };
        auto isZero=[](FXMVECTOR v){ return XMVectorGetX(XMVector3LengthSq(v))<1e-6f; };
        const auto shift=delta(a.position,b.position);
        const auto tangent=delta(a.tangent,b.tangent);
        const auto other=delta(path->points[2].position,initial.points[2].position);
        const bool scalar=a.width!=b.width || a.height!=b.height || a.roll!=b.roll;
        const bool restored=isZero(shift) && isZero(tangent) && isZero(other) && !scalar;
        if (!isZero(delta(path->points[0].position,initial.points[0].position))) return false;
        if (t==r+5 || (trial.kind==Step::Cancel && t==r+1))
            return restored && !dragging && history.depth()==depth;
        if (t==r+1) return !dragging && !restored && history.depth()==depth+1;
        if (t<8 || t>=r) return true;
        if (!dragging || history.depth()!=depth) return false;
        if (trial.axes==0) return isZero(shift) && isZero(tangent) && isZero(other) &&
            (a.width!=b.width)==(trial.kind==Step::Width) &&
            (a.height!=b.height)==(trial.kind==Step::Height) && (a.roll!=b.roll)==(trial.kind==Step::Roll);
        const bool multi=trial.kind==Step::Multi || trial.kind==Step::Stress;
        const bool endpoint=trial.kind==Step::Tangent;
        if (scalar || !isZero(endpoint ? shift : tangent) || !isZero(multi ? XMVectorSubtract(shift,other) : other))
            return false;
        auto d=XMVector3TransformNormal(endpoint ? tangent : shift,XMLoadFloat4x4(&transform));
        if (trial.local) d=XMVector3TransformNormal(d,XMMatrixTranspose(XMLoadFloat4x4(&rotation)));
        const float components[]={XMVectorGetX(d),XMVectorGetY(d),XMVectorGetZ(d)};
        if (t==8 || t==r-1) LOG_INFO("[SplineGizmo] delta=({:.4f},{:.4f},{:.4f})",components[0],components[1],components[2]);
        for (int i=0;i<3;++i)
            if (!std::isfinite(components[i]) || (std::abs(components[i])>.005f)!=bool(trial.axes&(1<<i)))
                return false;
        // The fixed oblique view has equal positive forward components.
        if (trial.kind==Step::Center && std::abs(components[0]+components[1]+components[2])>.005f) return false;
        if (trial.kind==Step::Snap && std::abs(std::remainder(components[0],.25f))>.001f) return false;
        if (trial.kind==Step::Stress) {
            if (std::abs(last-components[0])>.01f) ++samples;
            last=components[0];
            if (t==r-1 && samples<40) return false;
        }
        return true;
    }
};
}
