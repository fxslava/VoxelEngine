#pragma once
#include "editor/placerGeometry.h"
#include "editor/geometryPlacement.h"
#include "editor/commands/editorUndo.h"
#include "editor/modelQuery.h"
#include "editor/panels/viewportPanel.h"
#include "editor/panels/assetBrowser.h"
#include "editor/terrainPanel.h"
#include "editor/input/sectionReplay.h"
#include "assets/assetManager.h"
#include "core/logger.h"
#include <optional>

namespace editor::placement {
class Placer {
    using Mode=ViewportPanel::Mode;
    using A=EditorAction;
    Geometry geometry;
    ::geometry::Asset embedded;
    int operation=0;
    std::shared_ptr<core::AssetHandle> handle;
    Kind kind=Kind::Box;
    std::string uri="technical://Box",name="Box";
    Settings settings{};
    Fitted fitted;
    bool refit=true,rotate=false,repeat=false,loading=false;
    float radius=2,spacing=2,orbit=-.6f,elevation=.42f,zoom=1;
    ModelQuery query;
    compute::svo::TerrainSampler sampler;
    std::weak_ptr<compute::svo::VoxelDataProvider> source;
    uint64_t edit=0,generation=0,activation=0,epoch=0;
    InspectionPick inspection{};
    std::optional<modeling::Ray> hit;
    Frame frame;
    std::optional<Frame> previous;
    std::optional<ImVec2> pressed;
    bool pinned=false;
    float startX=0,angle=0;
    std::string status;

    void cancel() {
        ++epoch;
        hit.reset(); pressed.reset(); previous.reset();
        pinned=false;
        angle=0;
    }
    void assign(const AssetEntry& asset,core::AssetManager& assets,ViewportPanel& view) {
        Kind next=Kind::Count;
        for(unsigned i=0;i<unsigned(Kind::Count);i++)
            if(i!=unsigned(Kind::Mesh) && asset.uri==std::string("technical://")+core::kVoxelPrimitiveKindNames[i])
                next=core::toVoxelPrimitiveKind(i);
        if(!asset.embedded && next==Kind::Count && asset.kind!=AssetKind::Mesh) return;
        view.switchMode(Mode::Placer);
        if(view.editMode()!=Mode::Placer) return;
        cancel();
        if(asset.uri==uri && asset.embedded==embedded && !geometry.indices.empty()) return;
        embedded=asset.embedded;
        operation=0;
        uri=asset.uri;
        name=asset.displayName;
        kind=next;
        handle.reset(); geometry={}; settings={}; zoom=1;
        refit=true;
        status.clear();
        loading=!embedded && kind==Kind::Count;
        if(embedded) geometry.mesh(embedded->positions,embedded->indices);
        else if(!loading) geometry.primitive(kind);
        else handle=assets.loadMeshAsync(uri);
    }
    void assignUri(const std::string& id,const AssetBrowser& browser,core::AssetManager& assets,ViewportPanel& view) {
        if(auto* entry=browser.find(id)) assign(*entry,assets,view);
    }
    void refresh() {
        if(loading) {
            if(handle && handle->state.load()!=core::AssetState::Failed) {
                if(handle->state.load()!=core::AssetState::Ready) return;
                geometry.mesh(handle->previewVertices,handle->previewIndices);
            }
            loading=false;
            if(geometry.indices.empty()) status="Mesh unavailable or empty";
        }
        if(refit && !geometry.indices.empty()) {
            fitted=fit(embedded?embedded->positions:handle?handle->previewVertices:geometry.vertices,settings,radius);
            refit=false;
        }
    }

    void preview(ImVec2 extent) {
        const auto origin=ImGui::GetCursorScreenPos();
        auto* draw=ImGui::GetWindowDrawList();
        const ImVec2 end{origin.x+extent.x,origin.y+extent.y};
        draw->AddRectFilled(origin,end,IM_COL32(23,29,34,255),5);
        ImGui::InvisibleButton("##orbit",extent);
        if(ImGui::IsItemActive()) {
            orbit+=ImGui::GetIO().MouseDelta.x*.012f;
            elevation=std::clamp(elevation+ImGui::GetIO().MouseDelta.y*.012f,-1.55f,1.55f);
        }
        if(ImGui::IsItemHovered()) {
            ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
            zoom=std::clamp(zoom*std::exp2(.12f*ImGui::GetIO().MouseWheel),.25f,5.f);
            if(ImGui::IsMouseDoubleClicked(0)) zoom=1;
            ImGui::SetTooltip("Drag to orbit   Wheel to zoom   Double-click to frame");
        }
        if(loading || geometry.indices.empty()) {
            draw->AddText({origin.x+10,origin.y+10},IM_COL32_WHITE,loading?"Loading mesh...":status.c_str());
            return;
        }
        const auto model=fitted.place({},0).getMatrix();
        auto lo=XMVectorZero(),hi=lo;
        for(auto& v:geometry.vertices) {
            auto pos=XMVector3TransformCoord(XMLoadFloat3(&v),model);
            lo=XMVectorMin(lo,pos); hi=XMVectorMax(hi,pos);
        }
        auto center=(lo+hi)*.5f;
        const float span=std::max(.001f,XMVectorGetX(XMVector3Length(hi-lo)));
        const auto camera=XMMatrixTranslationFromVector(-center)*XMMatrixRotationY(orbit)*
            XMMatrixRotationX(elevation)*XMMatrixTranslation(0,0,span*2);
        const float units=1.13f*span/(std::min(extent.x,extent.y)*zoom);
        const auto vp=camera*XMMatrixOrthographicLH(units*extent.x,units*extent.y,.001f,span*4);
        geometry.render(draw,origin,extent,model,vp,false);
        auto marker=point(XMVector3TransformCoord(XMVectorZero(),vp));
        const ImVec2 p{origin.x+extent.x*(.5f+.5f*marker.x),origin.y+extent.y*(.5f-.5f*marker.y)};
        draw->PushClipRect(origin,end,true);
        draw->AddCircleFilled(p,4,IM_COL32(250,176,77,255));
        draw->AddCircle(p,6,IM_COL32(13,17,21,255),0,1.5f);
        draw->AddText({origin.x+8,end.y-ImGui::GetTextLineHeight()-6},IM_COL32(150,170,182,255),"Orbit   /   Zoom");
        draw->PopClipRect();
    }

    void panel(ViewportPanel& view,AssetBrowser& browser,core::AssetManager& assets,bool blocked) {
        if(!view.placerOpen) return;
        ImGui::SetNextWindowSize({330,580},ImGuiCond_FirstUseEver);
        const bool open=ImGui::Begin("Placer",&view.placerOpen,ImGuiWindowFlags_NoFocusOnAppearing);
        if(open) {
            const bool active=view.editMode()==Mode::Placer;
            ImGui::BeginDisabled(blocked);
            if(active) ImGui::TextColored({.37f,.87f,.82f,1},"Placer active");
            else if(ImGui::Button("Activate Placer")) view.switchMode(Mode::Placer);
            ImGui::SameLine();
            ImGui::TextDisabled("Drop asset below");
            ImGui::SetNextItemWidth(-1);
            if(ImGui::BeginCombo("##asset",name.c_str())) {
                for(const auto& item:browser.entries()) {
                    if(!item.embedded && item.kind!=AssetKind::Mesh && item.uri.rfind("technical://",0)!=0) continue;
                    ImGui::PushID(item.uri.c_str());
                    if(ImGui::Selectable(item.displayName.c_str(),item.uri==uri)) assign(item,assets,view);
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            const float width=std::max(16.f,ImGui::GetContentRegionAvail().x);
            preview({width,std::clamp(width*.62f,105.f,226.f)});
            if(ImGui::BeginDragDropTarget()) {
                if(auto* p=ImGui::AcceptDragDropPayload(kAssetDragDropId))
                    assignUri(static_cast<const char*>(p->Data),browser,assets,view);
                ImGui::EndDragDropTarget();
            }
            if(embedded && embedded->solid) {
                ImGui::SetNextItemWidth(-87);
                if(ImGui::Combo("CSG",&operation,core::kVoxelBlendModeNames,int(core::VoxelBlendMode::Count))) {
                    // A cutter must straddle the hit plane to remove material.
                    settings.anchor=(operation==0 || operation==3) ? 0 : 1;
                    refit=true;
                    cancel();
                }
            }
            if(ImGui::RadioButton("Stamp",!rotate)) { rotate=false; cancel(); }
            ImGui::SameLine();
            if(ImGui::RadioButton("Place and Rotate",rotate)) { rotate=true; cancel(); }
            sectionReplay().widget(SectionReplay::PlaceRotate);
            ImGui::PushItemWidth(-87);
            constexpr auto clamp=ImGuiSliderFlags_AlwaysClamp;
            if(!rotate) {
                ImGui::Checkbox("Repeat while dragging",&repeat);
                if(repeat) ImGui::DragFloat("Spacing",&spacing,.02f,.1f,16,"%.2f radii",clamp);
            }
            ImGui::BeginDisabled(pinned);
            refit|=ImGui::DragFloat("Radius",&radius,.025f,.05f,250,"%.2f m",clamp);
            ImGui::SeparatorText("Local transform");
            refit|=ImGui::DragFloat3("Offset",&settings.offset.x,.02f,-1000,1000,"%.2f",clamp);
            ImGui::SetItemTooltip("Metres along the local frame. Y follows the surface normal.");
            refit|=ImGui::DragFloat3("Rotation",&settings.degrees.x,.5f,-360,360,"%.1f",clamp);
            refit|=ImGui::DragFloat3("Scale",&settings.scale.x,.01f,.01f,100,"%.2f",clamp);
            refit|=ImGui::DragFloat3("Pivot",&settings.pivot.x,.01f,-1,1,"%.2f",clamp);
            ImGui::SetItemTooltip("Relative to bounds. -1 is the minimum, 0 the center, +1 the maximum.");
            refit|=ImGui::Combo("Anchor",&settings.anchor,"Bottom contact\0Bounds center\0Custom pivot\0");
            if(ImGui::Button("Reset transform")) { refit=true; settings={}; zoom=1; }
            ImGui::EndDisabled();
            ImGui::PopItemWidth();
            ImGui::EndDisabled();
            ImGui::TextWrapped("%s",pinned?"Move horizontally and click to commit. Escape cancels.":
                rotate?"Click a surface to pin the placement frame.":"Click a surface to stamp. [ and ] change radius.");
            if(!status.empty()) ImGui::TextWrapped("%s",status.c_str());
        }
        ImGui::End();
    }

    void commit(EditorScene& scene,EditorUndo& undo,ViewportPanel& view) {
        if((kind!=Kind::Count || (embedded && embedded->solid)) && !scene.canAddNodes(2,true)) {
            status="DX12 node or primitive limit reached.";
            return;
        }
        const auto transform=fitted.place(frame,angle);
        if(embedded) {
            if(instantiateGeometry(scene,undo,embedded->id,transform,core::toVoxelBlendMode(operation),name)==entt::null) {
                status="Cannot place this asset in the current scene.";
                return;
            }
        } else {
            const auto e=kind==Kind::Count ? scene.instantiateMesh(uri,name,transform.position)
                                           : scene.instantiateCsgPrimitive(kind,name,transform.position);
            if(e==entt::null) return;
            scene.registry().get<core::transform>(e)=transform;
            if(kind==Kind::Rock) scene.registry().get<core::VoxelRockComponent>(e).seed=Geometry::rockSeed;
            if(kind!=Kind::Count) {
                auto root=scene.wrapInProceduralLayer(e);
                auto& order=scene.registry().get<core::ProceduralLayerComponent>(root).layerOrder;
                for(auto layer:scene.registry().view<core::ProceduralLayerComponent>()) {
                    auto existing=scene.registry().get<core::ProceduralLayerComponent>(layer).layerOrder;
                    if(layer!=root && existing>=order) order=existing==INT32_MAX?existing:existing+1;
                }
                scene.select(e);
                undo.recordCreateWrapped(e,root,"Place primitive");
            } else {
                scene.select(e);
                undo.recordCreate(e,"Place mesh");
            }
        }
        view.workspace.inspect(DetailsKind::Object);
        scene.markDirty();
        LOG_INFO("[Placer] commit {} angle={} radius={} at {} {} {}",uri,angle,radius,frame.origin.x,frame.origin.y,frame.origin.z);
        previous=frame;
        pinned=false; angle=0; hit.reset();
    }

    void ghost(const EditorCamera& camera,const ViewportPanel& view) const {
        auto vp=camera.getViewMatrix()*camera.getProjectionMatrix();
        auto* draw=ImGui::GetForegroundDrawList();
        const auto origin=view.imageOrigin(),size=view.imageExtent();
        geometry.render(draw,origin,size,fitted.place(frame,angle).getMatrix(),vp,true);
        auto center=XMLoadFloat3(&frame.origin);
        auto axes=frame.rotation();
        auto project=[&](FXMVECTOR p) {
            auto ndc=point(XMVector3TransformCoord(p,vp));
            return ImVec2{origin.x+size.x*(.5f+.5f*ndc.x),origin.y+size.y*(.5f-.5f*ndc.y)};
        };
        draw->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
        const auto color=pinned?IM_COL32(255,172,60,255):IM_COL32(98,246,234,255);
        ImVec2 points[64];
        for(unsigned i=0;i<64;i++) {
            const float a=i*XM_2PI/64;
            auto p=center+(axes.r[0]*std::cos(a)+axes.r[2]*std::sin(a))*radius;
            if(XMVectorGetW(XMVector3Transform(p,vp))<.01f) { draw->PopClipRect(); return; }
            points[i]=project(p);
        }
        draw->AddPolyline(points,64,IM_COL32(17,25,30,192),ImDrawFlags_Closed,4);
        draw->AddPolyline(points,64,color,ImDrawFlags_Closed,1.8f);
        draw->AddLine(project(center),project(center+axes.r[1]*radius*.65f),color,2);
        draw->AddCircleFilled(project(center),3,color);
        draw->PopClipRect();
    }

public:
    Placer() { geometry.primitive(kind); }
    void replayTransform(bool cut) {
        if (!embedded) throw std::runtime_error("Placer did not receive imported asset");
        operation=embedded->solid && cut ? 1 : 0;
        settings.offset.y=embedded->solid ? 0.f : 2.f;
        settings.anchor=1;
        settings.scale={1.12f,1.5f,.93f};
        settings.degrees.y=18;
        radius=4.2f;
        refit=true;
    }
    void shutdown() { query.shutdown(); sampler={}; handle.reset(); }

    void tick(EditorScene& scene,EditorUndo& undo,EditorCamera& camera,ViewportPanel& view,
              AssetBrowser& browser,std::string& outlinerDrop,core::AssetManager& assets,EditorShortcuts& keys,
              const ModelQuery::Factory& capture,bool blocked) {
        blocked|=scene.fileBusy() || view.manipulating() || keys.modalActive() || keys.strokeDown();
        if(embedded && geometryLibrary(scene).resolve(uri)!=embedded) {
            cancel();
            embedded.reset();
            geometry={};
            name="Choose an asset";
            uri.clear();
        }
        AssetEntry request;
        std::string dropped;
        if(!blocked) {
            if(!outlinerDrop.empty()) { assignUri(outlinerDrop,browser,assets,view); outlinerDrop.clear(); }
            if(browser.consumeSpawnRequest(request)) assign(request,assets,view);
            if(view.consumeAssetDrop(dropped)) assignUri(dropped,browser,assets,view);
        }
        refresh();
        panel(view,browser,assets,blocked);
        const auto& io=ImGui::GetIO();
        const auto& state=view.state();
        const auto edits=editsOf(scene.registry());
        const bool active=view.editMode()==Mode::Placer && !blocked && !io.AppFocusLost && edits;
        if(!active || geometry.indices.empty()) {
            cancel(); sampler={}; query.poll(scene,false);
            return;
        }
        if(source.lock()!=edits || edit!=scene.editVersion() || generation!=edits->contentGeneration() ||
           activation!=view.brushOwner().activation() || inspection!=InspectionPick::capture()) {
            auto last=previous;
            cancel(); sampler={};
            if(source.lock()==edits && keys.active(A::Place)) previous=last;
            source=edits; edit=scene.editVersion(); generation=edits->contentGeneration();
            activation=view.brushOwner().activation();
            inspection=InspectionPick::capture();
        }
        if(!pinned) {
            const float step=float(keys.consume(A::PlacerLarger))-float(keys.consume(A::PlacerSmaller))+keys.value(A::PlacerWheel);
            if(step!=0) { radius=std::clamp(radius*std::exp2(step/6),.05f,250.f); refit=true; }
        }
        refresh();
        const bool sampling=query.busy();
        query.poll(scene,true);
        const bool completed=sampling && !query.busy();
        const bool aiming=state.hovered && state.isVisible() && !state.gizmoActive &&
            !io.WantTextInput && !io.MouseDown[1] && !io.MouseDown[2] && !ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup);
        if(!aiming) { previous.reset(); pressed.reset(); return; }
        const bool click=keys.consume(A::Place);
        if(pinned) {
            angle=(io.MousePos.x-startX)*.012f;
            ghost(camera,view);
            if(click) commit(scene,undo,view);
            return;
        }
        if(click) pressed=io.MousePos;
        if(!keys.active(A::Place)) previous.reset();
        const auto pixel=pressed.value_or(io.MousePos);
        const auto o=view.imageOrigin(),s=view.imageExtent();
        const float x=2*(pixel.x-o.x)/s.x-1,y=1-2*(pixel.y-o.y)/s.y;
        modeling::Ray aim;
        if(!aim.aim(camera,x,y,0)) return;
        auto differs=[](const Point& a,const Point& b) {
            return XMVectorGetX(XMVector3LengthSq(XMLoadFloat3(&a)-XMLoadFloat3(&b)))>1.e-12f;
        };
        const bool exact=hit && !differs(hit->direction,aim.direction) && !differs(hit->origin,aim.origin);
        // Repeat consumes completed surface samples as they arrive. Waiting
        // for an exact match to a moving cursor would only stamp at rest.
        // Measure in the old tangent plane so placing an object does not
        // immediately stamp another one on its top at the same pointer.
        if(completed && !pressed && !rotate && repeat && previous && keys.active(A::Place) &&
           hit && hit->result==compute::svo::TerrainRay::Hit &&
           previous->tangentDistance(frame.origin)>=radius*spacing) {
            ghost(camera,view);
            commit(scene,undo,view);
            return;
        }
        if(!exact && !query.busy()) {
            query.capture=[this,&scene,capture] {
                if(!sampler) sampler=TerrainPanel::cacheSurface(scene,capture());
                return sampler;
            };
            query.begin(scene,camera,x,y,[this,token=epoch](const modeling::Ray& result) {
                if(token!=epoch) return;
                hit=result;
                if(result.result==compute::svo::TerrainRay::Hit) {
                    frame.follow(result.point,result.normal);
                    status.clear();
                } else status="No terrain under pointer.";
            },true);
        }
        if(!hit) return;
        if(hit->result!=compute::svo::TerrainRay::Hit) {
            if(exact) pressed.reset();
            return;
        }
        ghost(camera,view);
        if(!exact) return;
        if(pressed) {
            startX=pressed->x;
            pressed.reset();
            if(rotate) {
                pinned=true;
                LOG_INFO("[Placer] pinned {} {} {}",frame.origin.x,frame.origin.y,frame.origin.z);
            } else commit(scene,undo,view);
        }
    }
};
}
