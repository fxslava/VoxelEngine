#include "editor/terrainPanel.h"
#include "editor/editorCamera.h"
#include "editor/editorScene.h"
#include "editor/fileDialog.h"
#include "editor/panels/viewportPanel.h"
#include "editor/sceneEdits.h"
#include "scene/sceneSerializer.h"
#include "core/logger.h"
#include <imgui_internal.h>
#include <chrono>
#include <future>
#include <cstdio>
#include <cstring>

namespace editor {
using namespace compute::svo;
namespace {
    using Tool = TerrainTool;
    struct Choice { const char* text; Tool tool; };
    constexpr Choice tools[2][8] = {
        { { "^ Raise",Tool::Raise }, {"v Lower",Tool::Lower}, {"~ Smooth",Tool::Smooth},
          {"_ Flatten",Tool::Flatten}, {"= Level",Tool::Level}, {"* Noise",Tool::Noise},
          {"# Terrace",Tool::Terrace}, {"@ Stamp",Tool::Stamp} },
        { {"+ Add",Tool::Add}, {"- Subtract",Tool::Subtract}, {"~ Smooth",Tool::Smooth},
          {"_ Flatten",Tool::Flatten}, {"<> Inflate",Tool::Inflate}, {">< Deflate",Tool::Deflate},
          {"* Noise",Tool::Noise}, {"@ Stamp",Tool::Stamp} }
    };
    struct Ray {
        TerrainPoint origin, direction;
        float range;
        bool invert, smooth;
    };
    struct Result {
        TerrainHit hit{};
        TerrainRay ray=TerrainRay::Pending;
        bool changed=false;
        std::string message;
    };
    float distance(TerrainPoint a,TerrainPoint b) {
        const float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
        return std::sqrt(x*x+y*y+z*z);
    }
    TerrainPoint mid(TerrainPoint a,TerrainPoint b) {
        return {(a.x+b.x)*.5f,(a.y+b.y)*.5f,(a.z+b.z)*.5f};
    }

    // Nearby cursor rays revisit the same bricks. Retain up to 2 MiB of
    // private readbacks for this captured revision. One worker uses the
    // callback at a time; a new scene or edit drops the entire snapshot.
    TerrainSampler cached(TerrainSampler sample,const SceneEdits& source) {
        if(!sample) return {};
        struct Brick {
            VoxelChunkKey key{};
            uint64_t use=0;
            std::unique_ptr<uint8_t[]> payload;
        };
        struct Cache {
            uint64_t clock=0;
            std::array<Brick,64> bricks{};
        };
        return [sample=std::move(sample),source,version=source->contentGeneration(),
                cache=std::make_shared<Cache>()](VoxelChunkKey key,uint8_t* out) {
            if(version!=source->contentGeneration()) return false;
            auto* slot=&cache->bricks[0];
            for(auto& brick:cache->bricks) {
                if(brick.use && brick.key==key) {
                    std::memcpy(out,brick.payload.get(),VoxelDataProvider::pageBytes);
                    brick.use=++cache->clock;
                    return true;
                }
                if(brick.use<slot->use) slot=&brick;
            }
            if(!sample(key,out) || version!=source->contentGeneration()) return false;
            if(!slot->payload) slot->payload=std::make_unique<uint8_t[]>(VoxelDataProvider::pageBytes);
            std::memcpy(slot->payload.get(),out,VoxelDataProvider::pageBytes);
            slot->key=key;
            slot->use=++cache->clock;
            return true;
        };
    }

    // Subdivide actual viewport rays. A segment that crosses empty space or a
    // discontinuity must never stamp the straight chord between its endpoints.
    struct Path {
        VoxelEditGrid grid;
        const TerrainSampler& sample;
        TerrainProgress& progress;
        TerrainStroke stroke;
        TerrainDab brush;
        float step;
        float carry=0;

        bool trace(const Ray& r,TerrainPoint& p) {
            TerrainHit h{};
            if (progress.cancel || raycastTerrain(grid,sample,r.origin,r.direction,r.range,h)!=TerrainRay::Hit)
                return false;
            p=h.point;
            return true;
        }
        bool dab(const Ray& r,TerrainPoint p) {
            if (stroke.dabs.size()>=65536) return false;
            auto next=brush;
            next.center=p;
            next.invert^=r.invert;
            if (r.smooth) next.tool=Tool::Smooth;
            stroke.dabs.push_back(next);
            return true;
        }
        bool segment(Ray a,TerrainPoint from,Ray b,TerrainPoint to,int depth=0) {
            const float length=distance(from,to);
            if (length>step*.25f) {
                if (depth>=14) return false;
                Ray m=b;
                m.direction=mid(a.direction,b.direction);
                m.origin=mid(a.origin,b.origin);
                const auto norm=distance(m.direction,{});
                if (norm<=1.e-6f) return false;
                m.direction={m.direction.x/norm,m.direction.y/norm,m.direction.z/norm};
                TerrainPoint p;
                return trace(m,p) && segment(a,from,m,p,depth+1) && segment(m,p,b,to,depth+1);
            }
            carry+=length;
            if (carry<step) return true;
            carry-=step;
            return dab(b,to);
        }
        bool apply(TerrainStore& store,bool voxel,const std::vector<Ray>& rays) {
            TerrainPoint a;
            if (!trace(rays.front(),a) || !dab(rays.front(),a)) return false;
            for (size_t i=1;i<rays.size();++i) {
                TerrainPoint b;
                if (!trace(rays[i],b) || !segment(rays[i-1],a,rays[i],b)) return false;
                a=b;
            }
            return voxel ? sculptVoxel(store,stroke,sample,progress) : sculptHeight(store,stroke,progress);
        }
    };

    void footprint(const TerrainHit& hit, const TerrainDab& brush, bool voxel,
                   const EditorCamera& camera, const ViewportPanel& viewport) {
        using namespace DirectX;
        const auto origin=viewport.imageOrigin(),size=viewport.imageExtent();
        const auto matrix=camera.getViewMatrix()*camera.getProjectionMatrix();
        auto p=XMVectorSet(hit.point.x,hit.point.y,hit.point.z,1);
        auto n=XMVectorSet(hit.normal.x,hit.normal.y,hit.normal.z,0);
        auto normal=voxel?n:XMVectorSet(0,1,0,0);
        const auto right=XMVector3Normalize(XMVector3Orthogonal(normal));
        const auto up=XMVector3Cross(normal,right);
        auto project=[&](XMVECTOR v) {
            auto h=XMVector3TransformCoord(v,matrix);
            return ImVec2(origin.x+size.x*.5f*(1+XMVectorGetX(h)),origin.y+size.y*.5f*(1-XMVectorGetY(h)));
        };
        auto* window=ImGui::FindWindowByName("Viewport");
        if (!window) return;
        auto* draw=window->DrawList;
        draw->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
        for(float radius:{brush.radius,brush.radius*brush.hardness}) {
            if(radius<=0) continue;
            const int count=brush.square?4:64;
            for(int i=0;i<count;++i) {
                float angle=XM_2PI*i/count+(brush.square?XM_PIDIV4:0.f);
                auto v=right*std::cos(angle)+up*std::sin(angle);
                draw->PathLineTo(project(p+v*radius*(brush.square?1.414214f:1.f)));
            }
            draw->PathStroke(IM_COL32(92,225,249,230),ImDrawFlags_Closed,1.6f);
        }
        draw->AddLine(project(p),project(p+n*brush.radius*.4f),IM_COL32(255,215,100,255),2);
        draw->PopClipRect();
    }
}

struct TerrainPanel::Impl {
    std::future<Result> task;
    std::chrono::steady_clock::time_point started{};
    std::shared_ptr<TerrainProgress> progress;
    std::weak_ptr<VoxelDataProvider> source;
    TerrainSampler sampler;
    TerrainDispatch dispatch;
    uint64_t edit=0, generation=0;
    bool writing=false, recording=false, released=false, active=false, voxel=false;
    int history=0, preset=1;
    TerrainDab brush;
    float spacing=.25f;
    uint64_t layers[2]={1,2};
    int orders[2]={0,1};
    TerrainImport options;
    char path[1024]{};
    bool replace=false, focusImport=false, importTab=false;
    struct Preset {
        float radius, strength, spacing, hardness, falloff;
        bool square=false;
    };
    Preset presets[3]={{1,.25f,.25f,.8f,1},{5,1,.25f,.25f,1},{24,1,.25f,0,1}};
    std::vector<Ray> rays;
    Result preview;
    std::string status;
    Ray last{};
    bool resolved=false;

    bool busy() const { return writing || recording || released; }
    void cancel() {
        if(progress) progress->cancel=true;
        recording=released=false;
        rays.clear();
        history=0;
    }
    void poll(EditorScene& scene,const SceneEdits& current) {
        if(!task.valid() || task.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
        try {
            auto result=task.get();
            if(current && current==source.lock()) {
                if (writing) {
                    status=result.message;
                    if(result.changed) scene.markDirty();
                    LOG_INFO("[Sculpt] {} | {} fine pages, {} ancestors, {:.2f} ms",
                             status,progress->finePages,progress->ancestors,
                             std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count());
                } else {
                    preview=std::move(result);
                    resolved=true;
                }
            }
        } catch(const std::exception& e) { status=e.what(); resolved=false; }
        writing=false;
        progress.reset();
    }
    template<class Fn> void publish(const SceneEdits& current,Fn fn) {
        source=current;
        progress=std::make_shared<TerrainProgress>();
        started=std::chrono::steady_clock::now();
        resolved=false;
        task=std::async(std::launch::async,[fn=std::move(fn),p=progress,current]() mutable {
            Result r;
            r.changed=fn(current->terrain(),*p);
            if(p->cancel && !r.changed) r.message="Cancelled";
            else if (!p->message.empty()) r.message=p->message;
            else r.message=r.changed?"Published":"No change. Check the target layer and surface.";
            return r;
        });
        writing=true;
    }
    void importUI(const SceneEdits& current,const Factory& factory) {
        auto& o=options;
        ImGui::SetNextItemWidth(-80);
        ImGui::InputText("##file",path,sizeof(path));
        ImGui::SameLine();
        if(ImGui::Button("Browse")) {
            auto file=openFileDialog(nullptr,"Import heightfield","Gaea height (*.r32;*.raw;*.r16)\0*.r32;*.raw;*.r16\0All files\0*.*\0");
            if(!file.empty()) std::snprintf(path,sizeof(path),"%s",file.c_str());
        }
        ImGui::InputScalar("Width",ImGuiDataType_U32,&o.width);
        ImGui::InputScalar("Height",ImGuiDataType_U32,&o.height);
        ImGui::Checkbox("UNORM16",&o.unsigned16); ImGui::SameLine();
        ImGui::Checkbox("Big endian",&o.bigEndian);
        ImGui::Text("%s  %.0f bytes expected",o.unsigned16?"R16":"Float32",double(o.width)*o.height*(o.unsigned16?2:4));
        ImGui::Checkbox("Swap X/Z",&o.transpose);
        ImGui::SameLine(); ImGui::Checkbox("Flip X",&o.flipX);
        ImGui::SameLine(); ImGui::Checkbox("Flip Z",&o.flipZ);
        ImGui::Checkbox("Sample centers",&o.centers); ImGui::SameLine();
        ImGui::Checkbox("Nearest",&o.nearest);
        ImGui::TextDisabled("Default: endpoints, bilinear");
        ImGui::InputFloat("X origin",&o.x);
        ImGui::InputFloat("Z origin",&o.z);
        ImGui::InputFloat("Width (m)",&o.extentX);
        ImGui::InputFloat("Depth (m)",&o.extentZ);
        ImGui::InputFloat("Bottom Y",&o.bottom);
        ImGui::InputFloat("Offset Y",&o.offset);
        ImGui::InputFloat("Y scale",&o.scale);
        ImGui::TextWrapped("X %.2f to %.2f, Z %.2f to %.2f m. World Y = offset + sample x scale.",o.x,o.x+o.extentX,o.z,o.z+o.extentZ);
        ImGui::InputScalar("Layer ID",ImGuiDataType_U64,&o.layer);
        ImGui::InputInt("Order",&o.order);
        int op=int(o.op);
        ImGui::Combo("Operation",&op,"Union\0Subtract\0Intersect\0");
        o.op=TerrainOp(op);
        ImGui::Checkbox("Replace all content at target ID",&replace);
        ImGui::BeginDisabled(!replace || !*path || !o.layer || !o.width || !o.height || o.extentX<=0 || o.extentZ<=0);
        if(ImGui::Button("Import heightfield")) {
            o.path=path;
            layers[0]=o.layer;
            orders[0]=o.order;
            voxel=false;
            replace=false;
            publish(current,[in=o](TerrainStore& store,TerrainProgress& p){
                if(!importTerrain(store,in,p)) return false;
                char summary[200];
                std::snprintf(summary,sizeof(summary),"Imported layer %llu. Samples %.7g to %.7g. Y %.3f to %.3f m.",
                    static_cast<unsigned long long>(in.layer),p.minimum,p.maximum,in.offset+p.minimum*in.scale,in.offset+p.maximum*in.scale);
                p.message=summary;
                return true;
            });
        }
        ImGui::EndDisabled();
        ImGui::TextWrapped("Top projection keeps only the highest surface of the composed scene. Caves and overhangs are lost in this copy.");
        ImGui::BeginDisabled(!replace || !o.layer || o.extentX<=0 || o.extentZ<=0);
        if(ImGui::Button("Project top to height layer")) {
            try {
                auto src=factory();
                if(src) {
                    replace=false;
                    layers[0]=o.layer;
                    voxel=false;
                    publish(current,[in=o,src](TerrainStore& store,TerrainProgress& p){
                        return projectTerrain(store,in,p,src);
                    });
                } else status="Private GPU sampler unavailable";
            } catch(const std::exception& e){status=e.what();}
        }
        ImGui::EndDisabled();
    }
    void brushes() {
        if(ImGui::RadioButton("Heightfield",!voxel) && voxel) { voxel=false; brush.tool=Tool::Raise; }
        ImGui::SameLine();
        if(ImGui::RadioButton("Voxel",voxel) && !voxel) { voxel=true; brush.tool=Tool::Add; }
        ImGui::InputScalar("Target ID",ImGuiDataType_U64,&layers[voxel]);
        if(voxel) ImGui::InputInt("Order",&orders[1]);
        if(!layers[voxel] || layers[0]==layers[1])
            ImGui::TextWrapped("Choose separate nonzero height and voxel layer IDs.");
        ImGui::Separator();
        if(ImGui::BeginTable("Tools",2)) {
            for(const auto& item:tools[voxel]) {
                ImGui::TableNextColumn();
                const bool on=item.tool==brush.tool;
                if(on) ImGui::PushStyleColor(ImGuiCol_Button,ImVec4(.1f,.46f,.58f,1));
                if(ImGui::Button(item.text,{-1,0})) brush.tool=item.tool;
                if(on) ImGui::PopStyleColor();
            }
            ImGui::EndTable();
        }
        if(ImGui::Combo("Preset",&preset,"Detail\0Standard\0Broad\0")) {
            const auto& p=presets[preset];
            brush.radius=p.radius;
            brush.strength=p.strength;
            brush.hardness=p.hardness;
            brush.falloff=p.falloff;
            brush.square=p.square;
            spacing=p.spacing;
        }
        ImGui::DragFloat("Radius (m)",&brush.radius,.1f,.05f,500.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        const bool displacement=!voxel && (brush.tool==Tool::Raise || brush.tool==Tool::Lower ||
                                              brush.tool==Tool::Noise || brush.tool==Tool::Stamp);
        if(!displacement) brush.strength=std::min(1.f,brush.strength);
        ImGui::SliderFloat(displacement?"Strength (m)":"Strength",&brush.strength,.01f,
                           displacement?20.f:1.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Spacing / R",&spacing,.05f,1.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Hardness",&brush.hardness,0,1,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Falloff",&brush.falloff,.1f,5.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::Checkbox(voxel?"Box":"Square",&brush.square);
        ImGui::SameLine();
        ImGui::Checkbox("Invert",&brush.invert);
        if(brush.tool==Tool::Flatten || brush.tool==Tool::Terrace)
            ImGui::InputFloat("Reference Y",&brush.reference);
        if(brush.tool==Tool::Noise || brush.tool==Tool::Terrace)
            ImGui::DragFloat(brush.tool==Tool::Noise?"Frequency":"Step (m)",&brush.frequency,.05f,.001f,100.f,"%.3f",ImGuiSliderFlags_AlwaysClamp);
        if(ImGui::Button("Update session preset"))
            presets[preset]={brush.radius,brush.strength,spacing,brush.hardness,brush.falloff,brush.square};
        ImGui::TextWrapped("Drag on the surface. Ctrl inverts, Shift smooths, Esc cancels. Release to publish.");
        if(!voxel) ImGui::TextWrapped("Select an imported height patch. For caves or overhangs use Voxel.");
    }

    void input(EditorCamera& camera,ViewportPanel& viewport,const SceneEdits& current,const Factory& factory) {
        const auto& io=ImGui::GetIO();
        const auto& v=viewport.state();
        const auto o=viewport.imageOrigin(),s=viewport.imageExtent();
        const bool over=v.hovered && v.isVisible() && !v.gizmoActive && !io.WantTextInput &&
                        !ImGui::IsMouseDown(1) && !ImGui::IsMouseDown(2) && !io.KeyAlt;
        if(recording && (!over || !v.focused || io.AppFocusLost)) {
            cancel();
            status="Stroke cancelled outside the viewport.";
            return;
        }
        if(!layers[voxel] || layers[0]==layers[1]) return;
        if(over && !released) {
            DirectX::XMFLOAT3 eye,dir;
            if(!camera.screenPointToRay((io.MousePos.x-o.x)*2/s.x-1,1-(io.MousePos.y-o.y)*2/s.y,eye,dir)) return;
            Ray r{{eye.x,eye.y,eye.z},{dir.x,dir.y,dir.z},camera.getFarPlane(),io.KeyCtrl,io.KeyShift};
            if(!sampler && !task.valid()) {
                try { sampler=cached(factory(),current); }
                catch(const std::exception& e){ status=e.what(); return; }
                if(!sampler) { status="Waiting for private sampling resources."; return; }
            }
            if(!sampler) return;
            if(ImGui::IsMouseClicked(0)) {
                recording=true;
                rays.clear();
            }
            auto differs=[&](const Ray& a) {
                return distance(a.direction,r.direction)>1.e-7f || distance(a.origin,r.origin)>1.e-6f;
            };
            if(recording && (rays.empty() || differs(rays.back()))) {
                if(rays.size()==8192) {
                    cancel();
                    status="Stroke exceeds the input budget. Use shorter strokes.";
                    return;
                }
                rays.push_back(r);
            }
            if(recording && !ImGui::IsMouseDown(0)) {
                recording=false;
                released=true;
            }
            if(resolved && preview.ray==TerrainRay::Hit)
                footprint(preview.hit,brush,voxel,camera,viewport);
            if(!task.valid() && !released && (!resolved || differs(last) || preview.ray==TerrainRay::Pending)) {
                last=r;
                task=std::async(std::launch::async,[current,sample=sampler,r] {
                    Result ret;
                    ret.ray=raycastTerrain(current->terrain().grid(),sample,r.origin,r.direction,r.range,ret.hit);
                    return ret;
                });
            }
        }
        if(released && !task.valid()) {
            released=false;
            if(!sampler || rays.empty()) return;
            publish(current,[sample=sampler,kernel=dispatch,inputRays=std::move(rays),b=brush,step=brush.radius*spacing,
                             vol=voxel,id=layers[voxel],order=orders[voxel]](TerrainStore& store,TerrainProgress& p){
                Path path{store.grid(),sample,p,{id,order,{},kernel},b,step};
                if(path.apply(store,vol,inputRays)) return true;
                if(p.message.empty()) p.message="No continuous hit or editable target. Check layer ID, zoom in or switch modes.";
                return false;
            });
        }
    }

    void draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,const Factory& factory) {
        auto current=editsOf(scene.registry());
        poll(scene,current);
        viewport.setSculptAvailable(bool(current));
        if(!current || scene.fileBusy() || !viewport.isSculptMode()) {
            if(!writing) cancel();
            active=false;
            sampler={};
            resolved=false;
            return;
        }
        if(source.lock()!=current || edit!=scene.editVersion() || generation!=current->contentGeneration()) {
            // Never up-label a result from a previous snapshot while its
            // private query is still draining.
            if(task.valid() && !writing) { cancel(); sampler={}; resolved=false; return; }
            if(!writing) cancel();
            resolved=false;
            sampler={};
            source=current;
            edit=scene.editVersion();
            generation=current->contentGeneration();
        }
        if(ImGui::IsKeyPressed(ImGuiKey_Escape,false)) cancel();
        const bool gridReady=bindEditGrid(current,core::SceneSerializer::voxelSettingsOf(scene.registry()));

        bool show=true;
        if(auto* details=ImGui::FindWindowByName("Details");details && details->DockId)
            ImGui::SetNextWindowDockID(details->DockId,ImGuiCond_FirstUseEver);
        if(!active) ImGui::SetNextWindowFocus();
        active=true;
        ImGui::SetNextWindowSize({340,620},ImGuiCond_FirstUseEver);
        if(ImGui::Begin("Sculpt",&show)) {
            ImGui::BeginDisabled(busy());
            if(ImGui::Button("Undo terrain")) history=-1;
            ImGui::SameLine();
            if(ImGui::Button("Redo terrain")) history=1;
            ImGui::EndDisabled();
            if(busy()) {
                ImGui::SameLine();
                if(ImGui::Button("Cancel")) cancel();
                if(writing) ImGui::ProgressBar(progress->fraction.load());
            }
            if(!gridReady) ImGui::TextWrapped("Restore the edited grid dimensions, origin and pitch.");
            if(!status.empty()) ImGui::TextWrapped("%s",status.c_str());
            if(task.valid() && !writing) ImGui::TextDisabled("Resolving surface...");
            else if(resolved && preview.ray==TerrainRay::Hit) {
                const auto& h=preview.hit;
                ImGui::Text("Hit %.2f  %.2f  %.2f",h.point.x,h.point.y,h.point.z);
                ImGui::TextDisabled("Normal %.2f  %.2f  %.2f",h.normal.x,h.normal.y,h.normal.z);
            } else if(resolved) ImGui::TextDisabled("No surface hit");
            ImGui::BeginDisabled(busy());
            if(ImGui::BeginTabBar("Terrain")) {
                if(ImGui::BeginTabItem("Brushes")) { importTab=false; brushes(); ImGui::EndTabItem(); }
                if(ImGui::BeginTabItem("Gaea import",nullptr,focusImport ? ImGuiTabItemFlags_SetSelected : 0)) {
                    focusImport=false;
                    importTab=true;
                    ImGui::BeginDisabled(task.valid() || !gridReady);
                    importUI(current,factory);
                    ImGui::EndDisabled();
                    ImGui::EndTabItem();
                }
                ImGui::EndTabBar();
            }
            ImGui::EndDisabled();
        }
        ImGui::End();
        if(!show) { viewport.setSculptMode(false); cancel(); return; }
        if(writing) return;
        if(history) {
            if(!task.valid() && !busy()) {
                publish(current,[undo=history<0](TerrainStore& s,TerrainProgress& p) {
                    const bool ok=undo?s.undo():s.redo();
                    p.message=ok?(undo?"Undone":"Redone"):"History unavailable or storage error";
                    return ok;
                });
                history=0;
            }
            return;
        }
        if(!gridReady || importTab || focusImport) { cancel(); return; }
        input(camera,viewport,current,factory);
    }
};
TerrainPanel::TerrainPanel():state(std::make_unique<Impl>()) {}
TerrainPanel::~TerrainPanel() { shutdown(); }
bool TerrainPanel::busy() const { return state->busy(); }
void TerrainPanel::shutdown() {
    state->cancel();
    if(state->task.valid()) state->task.wait();
    state->sampler={};
    state->dispatch={};
}
void TerrainPanel::selectImport(const std::string& path) {
    if(busy()) return;
    state->replace=false;
    state->active=false;
    state->focusImport=true;
    state->options.unsigned16=std::filesystem::path(path).extension()==".r16";
    state->status="Check the source dimensions, mapping and target before replacing a layer.";
    if(path.size()>=sizeof(state->path)) {
        state->status="Path exceeds the import limit.";
        state->path[0]=0;
    } else std::memcpy(state->path,path.c_str(),path.size()+1);
}
void TerrainPanel::requestHistory(bool redo) {
    if(!busy()) state->history=redo?1:-1;
}
void TerrainPanel::draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,Factory factory,TerrainDispatch dispatch) {
    state->dispatch=std::move(dispatch);
    state->draw(scene,camera,viewport,factory);
}
}
