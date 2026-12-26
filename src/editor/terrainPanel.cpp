#include "editor/terrainPanel.h"
#include "compute/svo/terrainTiming.h"
#include "editor/editorCamera.h"
#include "editor/editorScene.h"
#include "editor/fileDialog.h"
#include "editor/panels/viewportPanel.h"
#include "editor/sceneEdits.h"
#include "scene/sceneSerializer.h"
#include "core/logger.h"
#include <imgui_internal.h>
#include <chrono>
#include <cmath>
#include <future>
#include <condition_variable>
#include <mutex>
#include <deque>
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
    using Clock = std::chrono::steady_clock;
    int64_t micros(Clock::duration d) {
        return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
    }
    int64_t nowUs() { return micros(Clock::now().time_since_epoch()); }
    struct Ray {
        TerrainPoint origin, direction;
        float range;
        bool invert, smooth;
        int64_t inputUs=0;
        uint64_t frame=0;
        float seconds=0;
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
            uint64_t use=0, revision=0;
            std::unique_ptr<uint8_t[]> payload;
        };
        struct Cache {
            uint64_t clock=0;
            std::array<Brick,64> bricks{};
        };
        return [sample=std::move(sample),source,version=source->generation(),atlas=source->terrain().generation(),
                cache=std::make_shared<Cache>()](VoxelChunkKey key,uint8_t* out) {
            auto current=[&] { return version==source->generation() && atlas==source->terrain().generation(); };
            if(!current()) return false;
            auto* slot=&cache->bricks[0];
            // Each batch may see the previous preview. A reused sampler must
            // drop stale private bricks even though the stroke is uncommitted.
            const auto revision=source->terrain().revision(key);
            for(auto& brick:cache->bricks) {
                if(brick.use && brick.key==key) {
                    if(brick.revision!=revision) { slot=&brick; break; }
                    std::memcpy(out,brick.payload.get(),VoxelDataProvider::pageBytes);
                    brick.use=++cache->clock;
                    return true;
                }
                if(brick.use<slot->use) slot=&brick;
            }
            if(!sample(key,out) || !current() || revision!=source->terrain().revision(key)) return false;
            slot->revision=revision;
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
        size_t totalDabs=0;
        Ray previous{};
        bool havePrevious=false;

        bool trace(const Ray& r,TerrainPoint& p) {
            TerrainHit h{};
            if (progress.cancel || raycastTerrain(grid,sample,r.origin,r.direction,r.range,h)!=TerrainRay::Hit)
                return false;
            p=h.point;
            return true;
        }
        bool dab(const Ray& r,TerrainPoint p) {
            if (totalDabs++>=65536) return false;
            auto next=brush;
            next.center=p;
            next.invert^=r.invert;
            if (r.smooth) next.tool=Tool::Smooth;
            stroke.dabs.push_back(next);
            return true;
        }
        bool segment(Ray a,TerrainPoint from,Ray b,TerrainPoint to,int depth=0) {
            const float length=distance(from,to);
            if (length>step) {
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
            return dab(b,to);
        }
        bool extend(const Ray& r,TerrainHit& tip,bool voxel) {
            stroke.dabs.clear();
            const auto status=raycastTerrain(grid,sample,r.origin,r.direction,r.range,tip);
            if(progress.cancel || status==TerrainRay::Pending) return false;
            if(status==TerrainRay::Miss) {
                havePrevious=false; // Never bridge an air gap on re-entry.
                return true;
            }
            // Trace endpoints on the same revision. A displaced surface under
            // an unchanged cursor is not mouse travel. Every frame owns the
            // endpoint even if the spatial step never fires.
            TerrainPoint a;
            const bool moving=havePrevious && (distance(previous.direction,r.direction)>0 ||
                                                distance(previous.origin,r.origin)>0);
            if(moving && trace(previous,a)) {
                if(!segment(previous,a,r,tip.point)) return false;
            } else if(!dab(r,tip.point)) return false;
            previous=r;
            havePrevious=true;
            const float dt=r.seconds/float(stroke.dabs.size());
            for(auto& d:stroke.dabs) d.strength=frameStrength(d,voxel,dt);
            return true;
        }
    };

    // Never hold the input lock during GPU work, file access or commit. One
    // worker holds the transaction for the whole drag, including idle frames.
    struct Drag {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<Ray> pending;
        size_t received=0;
        bool released=false, stopped=false, haveHit=false;
        TerrainHit hit{};

        bool push(const Ray& r) {
            std::lock_guard lock(mutex);
            if(received>=8192 || released || stopped) return false;
            ++received;
            pending.push_back(r);
            changed.notify_one();
            return true;
        }
        void finish(bool abort) {
            std::lock_guard lock(mutex);
            released=true;
            stopped|=abort;
            changed.notify_one();
        }
        bool run(const SceneEdits& source,Path& path,bool voxel) {
            auto& p=path.progress;
            auto& store=source->terrain();
            if(!path.stroke.dispatch) { p.message="Private GPU brush unavailable"; return false; }
            auto tx=store.begin();
            if(!tx) { p.message="Terrain busy or changed"; return false; }
            uint64_t updates=0, fine=0, ancestors=0;
            const auto mode=voxel?"voxel":"height";
            Ray ray;
            for(;;) {
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock,[&]{ return released || !pending.empty(); });
                    if(stopped || p.cancel) return false;
                    if(pending.empty()) break;
                    ray=pending.front();
                    pending.pop_front();
                }
                terrainTiming={};
                const auto started=nowUs();
                TerrainHit tip;
                if(!path.extend(ray,tip,voxel)) {
                    p.message="No continuous surface hit. Zoom in or use a shorter stroke.";
                    return false;
                }
                const auto picked=nowUs();
                {
                    std::lock_guard lock(mutex);
                    hit=tip;
                    haveHit=path.havePrevious;
                }
                if(path.stroke.dabs.empty()) continue;
                if(voxel ? !stageVoxel(store,*tx,path.stroke,path.sample,p)
                         : !stageHeight(store,*tx,path.stroke,p)) return false;
                if(!p.finePages) continue;
                const auto staged=nowUs();
                // Record the fine spatial cell under the last dab. A revision
                // alone would also match halo pages far outside the stroke.
                const auto& center=path.stroke.dabs.back().center;
                const auto cell=[pitch=32.*path.grid.pitch](double world,double origin) {
                    return static_cast<int32_t>(std::floor((world-origin)/pitch));
                };
                const VoxelChunkKey focus{0,cell(center.x,path.grid.originX),cell(center.y,path.grid.originY),
                                          cell(center.z,path.grid.originZ)};
                uint64_t revision=0;
                if(p.cancel || !tx->preview(&revision,p.hasBounds ? &p.changed : nullptr,&focus)) {
                    p.message="Terrain preview failed. Stroke rolled back.";
                    return false;
                }
                const auto published=nowUs();
                ++updates;
                fine+=p.finePages;
                ancestors+=p.ancestors;
                const auto& t=terrainTiming;
                LOG_INFO("[SculptPreview] mode={} revision={} generation={} dabs={} input_us={} published_us={} "
                         "latest_us={} rays={} queue_us={} pick_us={} stage_us={} dispatch_us={} filter_us={} "
                         "preview_us={} sample_wait_us={} dispatch_wait_us={} samples={} dispatches={} fine={} ancestors={} "
                         "center_key={},{},{} input_frame={} seconds={:.7f}",
                         mode,revision,source->contentGeneration(),path.stroke.dabs.size(),ray.inputUs,published,
                         ray.inputUs,1,started-ray.inputUs,picked-started,staged-picked,
                         micros(t.dispatch),micros(t.filter),published-staged,micros(t.sampleWait),micros(t.dispatchWait),
                         t.samples,t.dispatches,p.finePages,p.ancestors,
                         focus.x,focus.y,focus.z,ray.frame,ray.seconds);
            }
            if(!updates || p.cancel) { p.message="No samples changed."; return false; }
            const auto start=nowUs();
            if(!tx->commit()) { p.message="Terrain commit failed"; return false; }
            p.finePages=fine;
            p.ancestors=ancestors;
            p.fraction=1;
            p.message=voxel?"Voxel stroke committed":"Height stroke committed";
            LOG_INFO("[SculptCommit] mode={} generation={} dabs={} updates={} commit_us={}",
                     mode,source->contentGeneration(),path.totalDabs,updates,nowUs()-start);
            return true;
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
    bool writing=false, recording=false, active=false, voxel=false;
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
    std::shared_ptr<Drag> drag;
    Result preview;
    std::string status;
    Ray last{};
    uint64_t frame=0;
    int64_t inputUs=0;
    bool resolved=false;

    bool busy() const { return writing || bool(drag); }
    void cancel() {
        if(progress) progress->cancel=true;
        if(drag) {
            if(recording) LOG_INFO("[SculptGesture] mode={} event=cancel time_us={}",voxel?"voxel":"height",nowUs());
            drag->finish(true);
        }
        if(!writing) drag.reset();
        recording=false;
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
        if(writing && drag) {
            drag.reset();
            sampler={};
            recording=resolved=false;
        }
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
        ImGui::TextWrapped("Drag on the surface. Ctrl inverts, Shift smooths, Esc cancels. Release to commit the preview as one stroke.");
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
        if(over && (!drag || recording)) {
            DirectX::XMFLOAT3 eye,dir;
            if(!camera.screenPointToRay((io.MousePos.x-o.x)*2/s.x-1,1-(io.MousePos.y-o.y)*2/s.y,eye,dir)) {
                if(recording) cancel();
                return;
            }
            Ray r{{eye.x,eye.y,eye.z},{dir.x,dir.y,dir.z},camera.getFarPlane(),io.KeyCtrl,io.KeyShift,inputUs,frame,io.DeltaTime};
            if(!sampler && !task.valid()) {
                try { sampler=cached(factory(),current); }
                catch(const std::exception& e){ status=e.what(); return; }
                if(!sampler) { status="Waiting for private sampling resources."; return; }
            }
            if(!sampler) return;
            const bool begin=!drag && ImGui::IsMouseClicked(0);
            if(begin) {
                drag=std::make_shared<Drag>();
                recording=true;
                LOG_INFO("[SculptGesture] mode={} event=press time_us={}",voxel?"voxel":"height",r.inputUs);
                status.clear();
            }
            const bool moved=distance(last.direction,r.direction)>1.e-7f || distance(last.origin,r.origin)>1.e-6f;
            if(recording && (begin || (ImGui::IsMouseDown(0) && (brush.tool!=Tool::Stamp || r.smooth)))) {
                if(!begin && brush.tool!=Tool::Stamp && inputUs>last.inputUs)
                    r.seconds=float(inputUs-last.inputUs)*1.e-6f;
                if(!drag->push(r)) {
                    cancel();
                    status="Stroke exceeds the input budget. Use shorter strokes.";
                    return;
                }
                last=r;
            }
            if(recording && !ImGui::IsMouseDown(0)) {
                recording=false;
                LOG_INFO("[SculptGesture] mode={} event=release time_us={}",voxel?"voxel":"height",r.inputUs);
                drag->finish(false);
            }
            if(drag) {
                std::lock_guard lock(drag->mutex);
                if(drag->haveHit) {
                    preview.hit=drag->hit;
                    preview.ray=TerrainRay::Hit;
                    resolved=true;
                }
            }
            if(resolved && preview.ray==TerrainRay::Hit)
                footprint(preview.hit,brush,voxel,camera,viewport);
            if(!task.valid() && !drag && (!resolved || moved || preview.ray==TerrainRay::Pending)) {
                last=r;
                task=std::async(std::launch::async,[current,sample=sampler,r] {
                    Result ret;
                    ret.ray=raycastTerrain(current->terrain().grid(),sample,r.origin,r.direction,r.range,ret.hit);
                    return ret;
                });
            }
        }
        // A hover ray may still own the private sampler when the user clicks.
        // Buffer the initial motion until it retires. Do not start a second
        // consumer or wait for the button to come up.
        if(drag && !task.valid()) {
            publish(current,[current,worker=drag,sample=sampler,kernel=dispatch,b=brush,step=brush.radius*spacing,
                             vol=voxel,id=layers[voxel],order=orders[voxel]](TerrainStore& store,TerrainProgress& p){
                Path path{store.grid(),sample,p,{id,order,{},kernel},b,step};
                return worker->run(current,path,vol);
            });
        }
    }

    void draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,const Factory& factory) {
        auto current=editsOf(scene.registry());
        poll(scene,current);
        viewport.setSculptAvailable(bool(current));
        if(!current || scene.fileBusy() || !viewport.isSculptMode()) {
            if(!writing || recording) cancel();
            active=false;
            sampler={};
            resolved=false;
            return;
        }
        if(drag && (source.lock()!=current || edit!=scene.editVersion())) cancel();
        if(!drag && (source.lock()!=current || edit!=scene.editVersion() || generation!=current->contentGeneration())) {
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
        if(writing && !recording) return;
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
void TerrainPanel::setReplayBrush(bool voxel) {
    if(busy()) return;
    state->voxel=voxel;
    state->brush.tool=voxel?Tool::Add:Tool::Raise;
}
void TerrainPanel::cancelStroke() {
    if(state->drag) state->cancel();
}
void TerrainPanel::requestHistory(bool redo) {
    if(!busy()) state->history=redo?1:-1;
}
void TerrainPanel::draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,Factory factory,TerrainDispatch dispatch,
                        uint64_t frame,int64_t inputUs) {
    state->frame=frame;
    state->inputUs=inputUs;
    state->dispatch=std::move(dispatch);
    state->draw(scene,camera,viewport,factory);
}
}
