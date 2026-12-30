#pragma once
#ifdef VOXEL_DX12_ONLY
#include "editor/editorCamera.h"
#include "editor/editorRenderer.h"
#include "editor/geometryPlacement.h"
#include "editor/panels/viewportPanel.h"
#include "core/logger.h"
#include <array>
#include <cstdlib>
#include <stdexcept>

namespace editor {
// Optional fixture. The interactive route stops supplying input as soon as
// the normal editable scene exists. No shader or runtime fixtures are needed.
class ParameterReplay {
    using K=core::VoxelPrimitiveKind;
    using Vec=DirectX::XMFLOAT3;
    static constexpr std::array<K,10> kinds={K::Box,K::Sphere,K::Rock,K::Cylinder,K::Capsule,
        K::Cone,K::TruncatedCone,K::Torus,K::Mesh,K::Spline};
    std::array<uint64_t,10> ids{};
    std::array<Vec,10> positions{};
    ImVec2 start{};
    size_t depth=0;
    float initial=0,final=0;
    unsigned samples=0;
    static constexpr unsigned setup=25, begin=50, period=36, end=begin+9*period;
    static void require(bool ok,const char* operation) {
        if(!ok) throw std::runtime_error(std::string("Parameter playground failed at ")+operation);
    }
    static float measured(EditorScene& scene,K kind) {
        auto& r=scene.registry();
        auto e=scene.selection();
        switch(kind) {
            case K::Box: return r.get<core::VoxelBoxComponent>(e).extents.x;
            case K::Sphere: return r.get<core::VoxelSphereComponent>(e).radius;
            case K::Rock: return r.get<core::VoxelRockComponent>(e).radius;
            case K::Cylinder: return r.get<core::VoxelCylinderComponent>(e).radius;
            case K::Capsule: return r.get<core::VoxelCapsuleComponent>(e).radius;
            case K::Cone:
            case K::TruncatedCone: return r.get<core::VoxelConeComponent>(e).lowerRadius;
            case K::Torus: return r.get<core::VoxelTorusComponent>(e).majorRadius;
            case K::Mesh: return r.get<core::transform>(e).scale.x;
            default: return 0;
        }
    }
    static void aim(EditorCamera& camera,Vec point,float radius) {
        camera.setPose(camera.getPosition(),-.34f,.40f,25.f);
        camera.focusOn(point,radius);
    }
    void create(EditorScene& scene,EditorUndo& undo,EditorCamera& camera,ViewportPanel& view) {
        auto& r=scene.registry();
        require(scene.canAddNodes(22,true) && r.view<const core::VoxelPrimitiveComponent>().size()<=21,
                "CSG capacity");
        Vec center=camera.getPosition();
        center.z+=30;
        center.y+=6;
        auto create=[&](K kind,const char* label,Vec pos,Vec scale,bool cut=false) {
            auto e=scene.instantiateCsgPrimitive(kind,label,{});
            require(e!=entt::null,"shape");
            auto parent=scene.wrapInProceduralLayer(e);
            require(parent!=entt::null,"wrapper");
            auto& layer=r.get<core::ProceduralLayerComponent>(parent);
            layer.layerOrder=cut ? 1002 : 1001;
            if(cut) layer.blendMode=core::VoxelBlendMode::Subtract;
            auto& base=r.get<core::transform>(parent);
            base.position=pos;
            base.scale={1.08f,.95f,.94f};
            base.rotation.y=.12f;
            auto& local=r.get<core::transform>(e);
            local.rotation.y=.19f;
            local.scale=scale;
            return std::pair{e,parent};
        };
        auto slab=create(K::Box,"Playground base",{center.x,center.y-4,center.z},{1,1,1});
        r.get<core::VoxelBoxComponent>(slab.first).extents={56,2,28};
        r.get<core::transform>(slab.first).rotation={};
        r.get<core::transform>(slab.second).rotation={};
        r.get<core::ProceduralLayerComponent>(slab.second).layerOrder=1000;
        undo.recordCreateWrapped(slab.first,slab.second,"Create playground base");
        const float scales[]={.83f,.36f,.85f,.72f,.65f,.76f,.74f,.58f,.92f,.42f};
        for(unsigned i=0;i<kinds.size();++i) {
            const auto k=kinds[i];
            const auto scale=scales[i];
            const bool cut=k==K::Cylinder;
            positions[i]={center.x+(int((i+2)%5)-2)*11.f,center.y-(cut?4.f:0.f),center.z+(i<5?-7.f:7.f)};
            auto pair=create(k,cut?"Cylinder cutter":core::kVoxelPrimitiveKindNames[unsigned(k)],
                             positions[i],{scale,1.1f*scale,.88f*scale},cut);
            auto e=pair.first;
            if(k==K::Rock) r.get<core::VoxelRockComponent>(e).seed=152;
            if(k==K::Mesh) {
                geometry::Mesh mesh;
                mesh.positions={{-4,-3,-3},{4,-3,-3},{4,-3,3},{-4,-3,3},{0,4,0}};
                mesh.indices={0,1,2,0,2,3,0,4,1,1,4,2,2,4,3,3,4,0};
                geometry::MeshOptions options;
                options.solid=options.orient=true;
                geometry::MeshReport report;
                require(geometry::prepareMesh(mesh,options,report),"pyramid validation");
                auto asset=geometryLibrary(scene).add(std::move(mesh));
                r.emplace<core::VoxelMeshComponent>(e,core::VoxelMeshComponent{asset});
            }
            ids[i]=scene.uuidOf(e);
            undo.recordCreateWrapped(e,pair.second,"Create playground primitive");
        }
        scene.markDirty();
        scene.select(scene.findByUUID(ids[0]));
        view.switchMode(ViewportPanel::Mode::Parameters);
        aim(camera,center,23);
        LOG_INFO("[ParameterReplay] Playground created with {} editable kinds",kinds.size());
    }
public:
    static int mode() {
        static const auto m=[] {
            const auto* s=std::getenv("ISOLITH_PARAMETER_PLAYGROUND");
            return s && *s=='2' ? 2 : s && *s=='1' ? 1 : 0;
        }();
        return m;
    }
    static bool holdCamera(uint64_t frame) { return mode() && frame>=setup; }
    static bool exercising(uint64_t f) { return mode()==2 && f>=begin && f<end; }
    static bool capture(uint64_t frame) { return exercising(frame) && (frame-begin)%period==12; }
    void input(uint64_t f,EditorScene& scene,EditorUndo& undo,EditorCamera& camera,
               ViewportPanel& view,EditorRenderer& renderer) {
        if(mode() && f==setup) create(scene,undo,camera,view);
        if(!exercising(f)) return;
        const auto i=(f-begin)/period, t=(f-begin)%period;
        if(t==0) {
            aim(camera,positions[i],7.f);
            scene.select(scene.findByUUID(ids[i]));
            view.setSnapEnabled(false);
            view.switchMode(ViewportPanel::Mode::Parameters);
            initial=measured(scene,kinds[i]);
            depth=undo.depth();
            samples=0;
            start=view.imageOrigin();
        }
        if(t==3) {
            start=view.parameters.replayTarget();
            require(start.x!=0 || start.y!=0,"projected handle");
        }
        const float travel=std::clamp((float(t)-6.f)*2.f,0.f,28.f);
        renderer.replayMouse({start.x+travel,start.y},t>=6 && t<21);
    }
    void check(uint64_t f,EditorScene& scene,EditorUndo& undo,const ViewportPanel& view) {
        if(!exercising(f)) return;
        const auto i=(f-begin)/period, t=(f-begin)%period;
        const auto k=kinds[i];
        require(scene.hasSelection() && scene.uuidOf(scene.selection())==ids[i],"selection");
        if(t>=8 && t<21) {
            require(view.parameters.dragging() && undo.depth()==depth,"drag capture");
            if(measured(scene,k)!=initial) ++samples;
        }
        if(t==23) {
            final=measured(scene,k);
            require(samples>=8 && final!=initial && !view.parameters.dragging() && undo.depth()==depth+1,
                    "single transaction");
        }
        if(t==26) require(undo.undo() && measured(scene,k)==initial && undo.depth()==depth,"undo");
        if(t==30) {
            require(undo.redo() && measured(scene,k)==final && undo.depth()==depth+1,"redo");
            LOG_INFO("[ParameterReplay] PASS kind={} initial={} final={} previews={} depth={}",
                core::kVoxelPrimitiveKindNames[unsigned(k)],initial,final,samples,depth+1);
        }
    }
};
}
#endif
