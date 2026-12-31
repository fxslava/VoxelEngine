#include "core/vgTrace.h"
#include "core/graphicsOptions.h"
#include "editor/terrainPanel.h"
#include "editor/sculptPalette.h"
#include "editor/sculptTargets.h"
#include "editor/chunkDiagnostics.h"
#include "editor/brushAlphas.h"
#include <fstream>
#include "compute/svo/terrainTiming.h"
#include "editor/sculptPath.h"
#include "editor/editorCamera.h"
#include "editor/editorScene.h"
#include "editor/fileDialog.h"
#include "editor/panels/viewportPanel.h"
#include "editor/sceneEdits.h"
#include "scene/sceneSerializer.h"
#ifdef VOXEL_DX12_ONLY
#include "scene/maskBinding.h"
#include "editor/panels/fieldPanel.h"
#include "editor/input/sectionReplay.h"
#endif
#include "core/logger.h"
#include <imgui_internal.h>
#include <chrono>
#include <cmath>
#include <future>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace editor {
using namespace compute::svo;
namespace {
    using Action = EditorAction;
    using Tool = TerrainTool;
    using Clock = std::chrono::steady_clock;
    int64_t micros(Clock::duration d) {
        return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
    }
    int64_t nowUs() { return micros(Clock::now().time_since_epoch()); }
    unsigned replayValue(const char* name) {
        const auto* value=std::getenv(name);
        return value ? unsigned(std::strtoul(value,nullptr,10)) : 0;
    }
    using sculpt::Ray;
    using sculpt::Path;
    using sculpt::distance;
    struct Result {
        TerrainHit hit{};
        TerrainRay ray=TerrainRay::Pending;
        bool changed=false;
        std::string message;
    };
    // Nearby cursor rays revisit the same bricks. Retain up to 2 MiB of
    // private readbacks for this captured revision. One worker uses the
    // callback at a time; a new scene or edit drops the entire snapshot.
    enum class SampleScope { Visible, StrokeBase };
    TerrainSampler cached(TerrainSampler sample,const SceneEdits& source,SampleScope scope=SampleScope::Visible,bool compact=false) {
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
                scope,compact,cache=std::make_shared<Cache>()](VoxelChunkKey key,uint8_t* out) {
            auto current=[&] { return version==source->generation() && atlas==source->terrain().generation(); };
            if(!current()) return false;
            auto* slot=&cache->bricks[0];
            // Each batch may see the previous preview. A reused sampler must
            // drop stale private bricks even though the stroke is uncommitted.
            auto stamp=[&] { return scope==SampleScope::StrokeBase ? uint64_t{} : source->terrain().revision(key); };
            const auto revision=stamp();
            // Reclaim half the picking window for voxel carry. Keep the
            // ancestor window intact: a single seam can touch 38 keys.
            for(size_t index=0;index<(compact?32:64);++index) {
                auto& brick=cache->bricks[index];
                if(brick.use && brick.key==key) {
                    if(brick.revision!=revision) { slot=&brick; break; }
                    std::memcpy(out,brick.payload.get(),VoxelDataProvider::pageBytes);
                    brick.use=++cache->clock;
                    return true;
                }
                if(brick.use<slot->use) slot=&brick;
            }
            if(!sample(key,out) || !current() || revision!=stamp()) return false;
            slot->revision=revision;
            if(!slot->payload) slot->payload=std::make_unique<uint8_t[]>(VoxelDataProvider::pageBytes);
            std::memcpy(slot->payload.get(),out,VoxelDataProvider::pageBytes);
            slot->key=key;
            slot->use=++cache->clock;
            return true;
        };
    }

    // Never hold the input lock during GPU work, file access or commit. One
    // worker holds the transaction for the whole drag, including idle frames.
    struct Drag {
        std::mutex mutex;
        std::condition_variable changed;
        std::optional<Ray> pending;
        bool processing=false;
        size_t received=0;
        bool released=false, stopped=false, haveHit=false;
        TerrainHit hit{};
        uint64_t id=0;
        unsigned delay=0, missAt=0;
        HeightGuard guard;
        chunks::Columns columns;
        bool showColumns=false;
        void note(const ChunkDiagnostic& cell) {
            if(cell.kind==ChunkRepresentation::Missing) return;
            std::lock_guard lock(mutex);
            showColumns|=cell.kind!=ChunkRepresentation::Height;
            if(columns.size()>=256) columns.erase(columns.begin());
            auto& previous=columns[{cell.x,cell.z}];
            if(previous.kind!=ChunkRepresentation::Converted || cell.kind==ChunkRepresentation::Protected)
                previous=cell;
        }

        bool push(const Ray& r) {
            std::lock_guard lock(mutex);
            if(received>=8192 || released || stopped || processing || pending) return false;
            ++received;
            pending=r;
            changed.notify_one();
            return true;
        }
        void awaitPreview() {
            std::unique_lock lock(mutex);
            changed.wait(lock,[&]{ return stopped || (!pending && !processing); });
        }
        // Wake the renderer on a miss, an exception or an aborted GPU job too.
        struct SampleDone {
            Drag& drag;
            ~SampleDone() {
                std::lock_guard lock(drag.mutex);
                drag.processing=false;
                drag.changed.notify_all();
            }
        };
        struct WorkerDone {
            Drag& drag;
            ~WorkerDone() { drag.finish(true); }
        };
        void finish(bool abort) {
            std::lock_guard lock(mutex);
            released=true;
            stopped|=abort;
            changed.notify_one();
        }
        bool run(const SceneEdits& source,Path& path,bool voxel,const TerrainSampler& underlying) {
            auto& p=path.progress;
            auto& store=source->terrain();
            if(!path.stroke.dispatch) { p.message="Private GPU brush unavailable"; return false; }
            // A conversion may remove the final masked sample from a brick.
            // Use the ordinary journal transaction with a reversible tail
            // for those gestures. Put-only strokes retain the RAM fast path.
            if(!voxel) {
                path.stroke.heightGuard=guard;
                path.stroke.heightGuard.report=[this](const auto& cell){ note(cell); };
            }
            auto tx=!voxel && guard.mixed ? store.begin() : store.beginInteractive();
            if(!tx) { p.message="Terrain busy or changed"; return false; }
            // Keep the last valid footprint through a suspended pick. The
            // store tracks unacknowledged edits separately across release.
            struct Footprint {
                TerrainStore& store;
                VistaHandle handle=0;
                ~Footprint() { if(handle) store.releaseVista(handle); }
                bool set(const VistaRequest& request) {
                    if(handle) return store.updateVista(handle,request);
                    handle=store.registerVista(request);
                    return handle!=0;
                }
            } footprint{store};
            const float spacing=path.step/path.brush.radius;
            uint64_t updates=0, fine=0, ancestors=0;
            const auto mode=voxel?"voxel":"height";
            // During this single-writer transaction voxel masks can only grow.
            // stageVoxel resolves every read against tx.lookup, so cached bytes
            // are used only outside the stroke mask. Picking remains revision-aware.
            // Destroy the window on rollback or commit, including a failed preview.
            const auto base=voxel ? cached(underlying,source,SampleScope::StrokeBase) : TerrainSampler{};
            Ray ray;
            for(;;) {
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock,[&]{ return released || pending.has_value(); });
                    if(stopped || p.cancel) return false;
                    if(!pending) break;
                    ray=*pending;
                    pending.reset();
                    processing=true;
                }
                SampleDone completion{*this};
                vgtrace::frame=ray.frame;
                terrainTiming={};
                const auto started=nowUs();
                TerrainHit tip;
                // Replay-only fault injection at the same point where real
                // picks encounter pending data or lose the surface.
                if(delay) { --delay; ray.availability=TerrainRay::Pending; }
                else if(missAt && ray.frame>=missAt && ray.frame-missAt<5)
                    ray.availability=TerrainRay::Miss;
                if(ray.radius>0 && ray.radius!=path.brush.radius) {
                    path.brush.radius=ray.radius;
                    path.step=spacing*ray.radius;
                }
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
                if(path.stroke.dabs.empty()) {
                    LOG_INFO("[SculptGap] input_frame={} reason={} stroke={} pick={} state={}",
                             ray.frame,path.gap,id,ray.frame,updates?"suspended":"pending");
                    continue;
                }
                TerrainProgress support;
                for(const auto& d:path.stroke.dabs) {
                    const auto& c=d.center;
                    const float r=d.radius*(d.projection.ellipsoid ? (std::max)(1.f,d.projection.depth) : 1.f);
                    support.include(c.x-r,c.y-r,c.z-r);
                    support.include(c.x+r,c.y+r,c.z+r);
                }
                // Author at L0 regardless of radius. The scheduler alone
                // selects an effective coarser level under physical pressure.
                if(!footprint.set({id,support.changed,0,0})) {
                    p.message="Invalid sculpt footprint";
                    return false;
                }
                if(voxel ? !stageVoxel(store,*tx,path.stroke,base,p)
                         : !stageHeight(store,*tx,path.stroke,p)) return false;
                if(!voxel && !p.finePages && (guard.mixed || !p.message.empty())) continue;
                // Quantized or already-flat samples still publish their
                // frame's support, without adding no-op journal records.
                if(!p.hasBounds) { p.changed=support.changed; p.hasBounds=true; }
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
                if(p.cancel || !tx->preview(&revision,&p.changed,&focus,id,voxel)) {
                    p.message="Terrain preview failed. Stroke rolled back.";
                    return false;
                }
                const auto published=nowUs();
                if (vgtrace::stream()) {
                    vgtrace::span(ray.frame,"Brush","Pick",started,picked,0,revision);
                    vgtrace::span(ray.frame,"Brush","Author",picked,staged,0,revision);
                    vgtrace::span(ray.frame,"Brush","Publish",staged,published,0,revision);
                }
                ++updates;
                fine+=p.finePages;
                ancestors+=p.ancestors;
                const auto& t=terrainTiming;
                const auto& dab=path.stroke.dabs.back();
                const auto tool=dab.tool==Tool::ClayBuild ? "clay" : dab.tool==Tool::Smooth ? "smooth" : "other";
                LOG_INFO("[SculptPreview] mode={} revision={} generation={} dabs={} input_us={} published_us={} "
                         "latest_us={} rays={} queue_us={} pick_us={} stage_us={} dispatch_us={} filter_us={} "
                         "preview_us={} sample_wait_us={} dispatch_wait_us={} samples={} dispatches={} fine={} ancestors={} "
                         "center_key={},{},{} input_frame={} seconds={:.7f} stroke={} pick={} tool={} "
                         "normal={},{},{} center={},{},{} layer={} strength={} invert={} radius={}",
                         mode,revision,source->contentGeneration(),path.stroke.dabs.size(),ray.inputUs,published,
                         ray.inputUs,1,started-ray.inputUs,picked-started,staged-picked,
                         micros(t.dispatch),micros(t.filter),published-staged,micros(t.sampleWait),micros(t.dispatchWait),
                         t.samples,t.dispatches,p.finePages,p.ancestors,
                         focus.x,focus.y,focus.z,ray.frame,ray.seconds,id,ray.frame,tool,
                         tip.normal.x,tip.normal.y,tip.normal.z,center.x,center.y,center.z,
                         path.stroke.layer,dab.strength,dab.invert,dab.radius);
            }
            if(!fine || p.cancel) {
                if(p.message.empty()) p.message="No samples changed.";
                return false;
            }
            const auto start=nowUs();
            if(!tx->commit()) { p.message="Terrain commit failed"; return false; }
            p.finePages=fine;
            p.ancestors=ancestors;
            p.fraction=1;
            p.message=voxel?"Voxel stroke committed":"Height stroke committed";
            LOG_INFO("[SculptCommit] mode={} generation={} dabs={} updates={} commit_us={} stroke={}",
                     mode,source->contentGeneration(),path.totalDabs,updates,nowUs()-start,id);
            return true;
        }
    };

    void footprint(const TerrainHit& hit, const TerrainDab& brush, bool voxel,
                   const EditorCamera& camera, const ViewportPanel& viewport, bool sphere=false, bool field=false) {
        using namespace DirectX;
        const auto origin=viewport.imageOrigin(),size=viewport.imageExtent();
        const auto matrix=camera.getViewMatrix()*camera.getProjectionMatrix();
        auto p=XMVectorSet(hit.point.x,hit.point.y,hit.point.z,1);
        auto n=XMVectorSet(hit.normal.x,hit.normal.y,hit.normal.z,0);
        auto normal=voxel?n:XMVectorSet(0,1,0,0);
        if(XMVectorGetX(XMVector3LengthSq(normal))<1.e-6f)
            normal=XMVector3TransformNormal(XMVectorSet(0,0,1,0),XMMatrixTranspose(camera.getViewMatrix()));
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
        if(field) {
            // Clip each segment before projection so the near side of a
            // large sphere cannot wrap around behind the camera.
            auto ring=[&](XMVECTOR a,XMVECTOR b,float radius,ImU32 color,float width) {
                if(radius<=0) return;
                ImVec2 last;
                bool connected=false;
                for(int i=0;i<=64;++i) {
                    const float angle=XM_2PI*i/64;
                    const auto q=p+radius*(a*std::cos(angle)+b*std::sin(angle));
                    const bool visible=XMVectorGetW(XMVector3Transform(q,matrix))>=camera.getNearPlane();
                    if(visible) {
                        auto screen=project(q);
                        if(connected) draw->AddLine(last,screen,color,width);
                        last=screen;
                    }
                    connected=visible;
                }
            };
            if(sphere) {
                constexpr ImU32 extent=IM_COL32(255,199,112,215);
                ring(right,normal,brush.radius,extent,1.5f);
                ring(up,normal,brush.radius,extent,1.5f);
            }
            ring(right,up,brush.radius,IM_COL32(13,25,33,210),4.5f);
            ring(right,up,brush.radius,IM_COL32(92,225,249,255),2.f);
            if(brush.hardness<1)
                ring(right,up,brush.radius*brush.hardness,IM_COL32(222,255,255,204),1.25f);
            draw->AddCircleFilled(project(p),3,IM_COL32_WHITE);
            draw->PopClipRect();
            return;
        }
        for(float radius:{brush.radius,brush.radius*brush.hardness}) {
            if(radius<=0) continue;
            const int count=brush.square?4:64;
            for(int i=0;i<count;++i) {
                float angle=XM_2PI*i/count+(brush.square?XM_PIDIV4:0.f);
                auto v=right*std::cos(angle)+up*std::sin(angle);
                draw->PathLineTo(project(p+v*radius*(brush.square?1.414214f:1.f)));
            }
            draw->PathStroke(IM_COL32(255,159,74,240),ImDrawFlags_Closed,1.9f);
        }
        draw->AddLine(project(p),project(p+n*brush.radius*.4f),IM_COL32(255,215,100,255),2);
        draw->PopClipRect();
    }

    void adjustmentOverlay(const ViewportPanel& viewport, const EditorShortcuts& keys,
                           const BrushAdjustment::Parameter& field, const TerrainDab& brush,
                           ImVec2 anchor, bool surface) {
        auto* window=ImGui::FindWindowByName("Viewport");
        if(!window || !viewport.state().isVisible()) return;
        const auto origin=viewport.imageOrigin(), size=viewport.imageExtent();
        auto* draw=ImGui::GetForegroundDrawList(window->Viewport);
        draw->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
        const float line=ImGui::GetTextLineHeight();
        constexpr auto accent=IM_COL32(255,156,80,255);
        if(!surface) {
            // A schematic footprint keeps the falloff visible over sky and
            // while waiting for the first sample. Never infer a world hit.
            const float radius=std::min(.28f*std::min(size.x,size.y),line*3.f*std::pow(brush.radius/5.f,.4f));
            for(float r : {radius,radius*brush.hardness}) {
                if(r<1.f) continue;
                constexpr auto ink=IM_COL32(92,225,249,210);
                if(brush.square) draw->AddRect({anchor.x-r,anchor.y-r},{anchor.x+r,anchor.y+r},ink,0,0,1.6f);
                else draw->AddCircle(anchor,r,ink,64,1.6f);
            }
        }
        char title[128];
        std::snprintf(title,sizeof(title),"%s    %.3f%s%s",field.name,*field.value,field.unit,
                      surface ? "" : "    (schematic)");
        const std::string help=std::string(keys.labelFor(Action::ConfirmModal))+" confirm     "+
            keys.labelFor(Action::CancelModal)+" cancel     Shift fine";
        const float width=std::min(size.x, std::max(ImGui::CalcTextSize(title).x,ImGui::CalcTextSize(help.c_str()).x)+2*line);
        const float left=std::floor(origin.x+(size.x-width)*.5f);
        const float top=std::floor(origin.y+std::max(0.f,size.y-5.5f*line));
        draw->AddRectFilled({left,top},{left+width,top+4*line},IM_COL32(24,27,32,242),6);
        draw->AddText({left+line,top+.5f*line},IM_COL32_WHITE,title);
        const float t=field.minimum>0 ? std::log(*field.value/field.minimum)/std::log(field.maximum/field.minimum)
                                      : *field.value/field.maximum;
        const float span=std::max(0.f,width-2*line);
        const ImVec2 start{left+line,top+2*line};
        draw->AddLine(start,{start.x+span,start.y},IM_COL32(82,88,96,255),3);
        draw->AddLine(start,{start.x+span*t,start.y},accent,3);
        draw->AddText({left+line,top+2.5f*line},IM_COL32(197,205,216,255),help.c_str());
        draw->PopClipRect();
    }
}

bool BrushManager::aim(const EditorCamera& camera,const ViewportPanel& viewport,Point& eye,Point& direction) const {
    const auto& io=ImGui::GetIO();
    const auto& v=viewport.state();
    if(!v.isVisible() || (!v.hovered && !adjustment.active()) || (v.gizmoActive && io.MouseDown[0]) ||
       io.WantTextInput || io.MouseDown[1] || io.MouseDown[2]) return false;
    const auto o=viewport.imageOrigin(),s=viewport.imageExtent();
    const auto point=adjustment.active()?anchor:io.MousePos;
    DirectX::XMFLOAT3 start{},dir{};
    if(!camera.screenPointToRay((point.x-o.x)*2/s.x-1,1-(point.y-o.y)*2/s.y,start,dir)) return false;
    const auto ray=DirectX::XMLoadFloat3(&dir);
    if(!(DirectX::XMVectorGetX(DirectX::XMVector3LengthSq(ray))>0)) return false;
    DirectX::XMStoreFloat3(&dir,DirectX::XMVector3Normalize(ray));
    start=camera.getPosition();
    eye={start.x,start.y,start.z};
    direction={dir.x,dir.y,dir.z};
    return true;
}

struct TerrainPanel::Impl : BrushController {
    std::future<Result> task;
    std::chrono::steady_clock::time_point started{};
    std::shared_ptr<TerrainProgress> progress;
    std::weak_ptr<VoxelDataProvider> source;
    TerrainSampler sampler;
    bool compactPicking=false;
    TerrainDispatch dispatch;
    uint64_t edit=0, generation=0;
    bool writing=false, recording=false;
    uint64_t opened=0;
    bool historyWriting=false;
    std::weak_ptr<VoxelDataProvider> targetDocument;
    std::vector<TerrainLayerInfo> layerRows;
    uint64_t layerGeneration=UINT64_MAX, layerRevision=0;
    uint64_t importedHeight=0, duplicateId=0;
    std::string duplicateName;
    bool layerJob=false;
    const SculptTarget& target() const { return targets.get(palette.voxel); }
    bool gridReady=false;
    TerrainImport options;
    char path[1024]{};
    bool replace=false, focusImport=false, importTab=false, focusBrush=false;
    std::shared_ptr<Drag> drag;
    chunks::Inspector diagnostics;
    bool& resolved=preview.visible;
    std::string status;
    Ray last{};
    uint64_t frame=0;
    int64_t inputUs=0;
    bool clayReplay=false, replay=false;
    uint64_t pendingPress=0;
    unsigned traceBudget=8192;
    const bool trace=std::getenv("ISOLITH_TRACE_INPUT")!=nullptr;

    bool busy() const { return writing || bool(drag); }
    bool brushReady() const { return gridReady && !importTab && !focusImport && target().ready(); }
    void abortAdjustment(EditorShortcuts& keys) {
        adjustment.finish(false);
        if(keys.modal()==Action::AdjustRadius || keys.modal()==Action::AdjustStrength ||
           keys.modal()==Action::AdjustHardness) keys.abortModal();
    }
    void commands(EditorShortcuts& keys, const ViewportPanel& viewport) {

        if(recording && keys.strokeDown() && brushReady() &&
           (keys.isTriggered(Action::IncreaseRadius) || keys.isTriggered(Action::DecreaseRadius) ||
            keys.isTriggered(Action::WheelRadius))) {
            palette.handleCommands(keys);
            noticeUntil=ImGui::GetTime()+1.6;
        }
        // An invalid target must not trap the user in this representation.
        if(!busy() && !target().ready() && !importTab && !focusImport)
            palette.handleCommands(keys);
        if(busy() || !brushReady()) {
            abortAdjustment(keys);
            return;
        }
        if(keys.modal()==Action::None) {
            adjustment.finish(false);
            for(auto action : {Action::IncreaseRadius,Action::DecreaseRadius,Action::WheelRadius,
                               Action::IncreaseStrength,Action::DecreaseStrength,Action::WheelStrength,
                               Action::CycleNormalMode,Action::ToggleNormalLock,Action::ToggleRepresentation})
                if(keys.isTriggered(action)) noticeUntil=ImGui::GetTime()+1.6;
            palette.handleCommands(keys);
            return;
        }
        const auto o=viewport.imageOrigin(), s=viewport.imageExtent();
        adjust(keys,BrushAdjustment::parameter(keys.modal(),palette.brush,palette.voxel),
               viewport.state().hovered ? ImGui::GetMousePos() : ImVec2{o.x+s.x*.5f,o.y+s.y*.5f});
    }
    void cancel() {
        if(pendingPress) {
            LOG_INFO("[SculptTerminal] stroke={} reason=cancel-before-pick",pendingPress);
            pendingPress=0;
        }
        if(progress) progress->cancel=true;
        if(drag) {
            if(recording) LOG_INFO("[SculptGesture] mode={} event=cancel time_us={} stroke={}",
                                   palette.voxel?"voxel":"height",nowUs(),drag->id);
            drag->finish(true);
        }
        if(!writing) drag.reset();
        recording=false;
        if(!painting()) {
            finish(writing);
            history=0;
        }
    }
    void poll(EditorScene& scene,const SceneEdits& current) {
        if(!task.valid() || task.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
        try {
            auto result=task.get();
            if(writing && drag) {
                const auto reason=result.changed ? "commit" : progress->cancel ? "cancel" :
                                  result.message=="No samples changed." ? "empty" : "failure";
                LOG_INFO("[SculptTerminal] stroke={} reason={} detail={}",drag->id,reason,result.message);
            }
            if(current && current==source.lock()) {
                if (writing) {
                    status=result.message;
                    if(result.changed) {
                        scene.markDirty();
                        if(importedHeight) {
                            targets.select(false,importedHeight,0);
                            palette.setMode(false);
                        }
                        if(duplicateId) {
                            TerrainLayerSettings props;
                            props.name=duplicateName;
                            if(!current->terrain().configureLayer(duplicateId,props))
                                scene.setDiagnostic("Layer copied. Set the name in Details.");
                        }
                    } else if(layerJob) scene.setDiagnostic(status);
                    LOG_INFO("[Sculpt] {} | {} fine pages, {} ancestors, {:.2f} ms",
                             status,progress->finePages,progress->ancestors,
                             std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count());
                } else if(family()==Family::Sculpt) {
                    preview.hit=result.hit;
                    preview.ray=result.ray;
                    resolved=true;
                }
            }
        } catch(const std::exception& e) {
            status=e.what();
            resolved=false;
            if(writing && drag) LOG_INFO("[SculptTerminal] stroke={} reason=exception detail={}",drag->id,status);
        }
        if(writing && drag) {
            drag.reset();
            sampler={};
            recording=resolved=false;
        }
        importedHeight=duplicateId=0;
        layerJob=false;
        if(writing && lifecycle()==Phase::Finishing) finish();
        writing=historyWriting=false;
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
#ifdef VOXEL_DX12_ONLY
    FieldPanel fields{*this};
    // A cached read can still wait behind streaming I/O. Keep at most one
    // inspector job in flight and never join it from the interactive path.
    struct MaskProbe {
        std::weak_ptr<core::masks::Store> store;
        core::masks::Stats stats;
        core::masks::Options options;
        TerrainPoint point;
        bool hit=false;
        float weight=0;
        std::array<float,4> sample{};
    } probe;
    std::future<MaskProbe> pendingProbe;
    double nextProbe=0;

    void masksUI(const EditorScene& scene) {
        using namespace core::masks;
        using Mode=core::masks::Mode;
        const auto viewState=view();
        const auto* binding=scene.registry().ctx().find<Binding>();
        const auto* colorBinding=scene.registry().ctx().find<ColorBinding>();
        const bool hasMask=binding && viewState.store;
        const bool hasColor=colorBinding && viewState.colormap;
        if(!hasMask && !hasColor) {
            ImGui::TextWrapped("This scene has no voxel mask or colormap.");
            return;
        }

        auto settings=viewState.options;
        bool changed=false;
        ImGui::PushItemWidth(-88);
        static constexpr const char* labels[]={
            "Off","Grayscale","Green overlay","Chunk boundaries","Residency",
            "Surface intersection","Coverage","Colormap RGB","Colormap coverage","Colormap residency"};
        static_assert(IM_ARRAYSIZE(labels)==int(Mode::ColorResidency)+1);
        if(settings.mode>Mode::ColorResidency ||
           (settings.mode!=Mode::Off && !(settings.mode>=Mode::Color ? hasColor : hasMask))) {
            settings.mode=Mode::Off;
            changed=true;
        }
        if(ImGui::BeginCombo("Display",labels[int(settings.mode)])) {
            for(int i=0;i<IM_ARRAYSIZE(labels);++i) {
                if(i && !(i>=int(Mode::Color) ? hasColor : hasMask)) continue;
                if(ImGui::Selectable(labels[i],settings.mode==Mode(i))) {
                    settings.mode=Mode(i);
                    changed=true;
                }
                if(settings.mode==Mode(i)) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        const bool color=hasColor && (!hasMask || settings.mode>=Mode::Color);
        const auto& store=color ? viewState.colormap : viewState.store;
        const auto h=store->header();
        ImGui::Text("%s   L%u    %.3f m    %s    %u chunks",color ? "Color" : "Mask",
                    h.lod,h.pitch,h.codec ? "BC7" : "RGBA8",h.count);
        ImGui::SetItemTooltip("%s\nWorld origin    %.2f   %.2f   %.2f m",
                              color ? colorBinding->file.c_str() : binding->file.c_str(),
                              h.origin[0],h.origin[1],h.origin[2]);
        if(color) {
            const auto& fallback=viewState.fallback;
            ImGui::Text("Fallback RGB    %.3f   %.3f   %.3f",fallback[0],fallback[1],fallback[2]);
        } else {
            if(!h.count) ImGui::TextDisabled("Empty dataset. All weights are zero.");
            const auto channelLabel=[&](uint32_t i) {
                const auto group=std::to_string(i/4+1)+"."+"RGBA"[i%4];
                if(i<binding->channelNames.size() && !binding->channelNames[i].empty())
                    return group+"   "+binding->channelNames[i];
                return group+"   Unnamed";
            };
            if(ImGui::BeginCombo("Channel",channelLabel(settings.channel).c_str())) {
                for(uint32_t i=0;i<h.groups*4;++i) {
                    ImGui::PushID(int(i));
                    if(ImGui::Selectable(channelLabel(i).c_str(),settings.channel==i)) {
                        settings.channel=i;
                        changed=true;
                    }
                    if(settings.channel==i) ImGui::SetItemDefaultFocus();
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
        }
        if(h.surface) {
            if(ImGui::SliderFloat("Tolerance",&settings.tolerance,0.f,4.f,"%.2f m",ImGuiSliderFlags_AlwaysClamp))
                changed=true;
            ImGui::SetItemTooltip("Maximum vertical distance from the baked surface for masks and color.");
        }
        ImGui::PopItemWidth();
        if(changed) setOptions(settings);
        switch(settings.mode) {
        case Mode::Off: ImGui::TextWrapped("Overlay disabled. The brush still edits terrain."); break;
        case Mode::Gray: ImGui::TextWrapped("Black is zero weight. White is full weight."); break;
        case Mode::Green: ImGui::TextWrapped("Brighter green shows greater weight."); break;
        case Mode::Chunks: ImGui::TextWrapped("Yellow outlines mark 4 x 4 x 4 chunks."); break;
        case Mode::Residency: ImGui::TextWrapped("Teal is resident, orange pending and dark empty."); break;
        case Mode::Intersection:
            ImGui::TextWrapped(h.surface ? "Green is attached, red above and blue below. Orange is pending."
                                         : "Green marks volume support. Orange is pending.");
            break;
        case Mode::Color:
            ImGui::TextWrapped("Unlit color. Missing or detached samples use the scene fallback.");
            break;
        case Mode::ColorCoverage:
            ImGui::TextWrapped("White is full coverage, black is empty, blue is detached and orange is pending.");
            break;
        case Mode::ColorResidency:
            ImGui::TextWrapped("Teal marks resident support, orange pending pages and dark empty space.");
            break;
        case Mode::Coverage: ImGui::TextWrapped("Red to green shows increasing support. Blue adds weight. Orange is pending."); break;
        }

        if(pendingProbe.valid() && pendingProbe.wait_for(std::chrono::seconds(0))==std::future_status::ready)
            probe=pendingProbe.get();
        const bool sameStore=probe.store.lock()==store;
        const bool hit=gridReady && !busy() && !task.valid() && resolved && preview.ray==TerrainRay::Hit;
        const auto point=preview.hit.point;
        const bool current=sameStore && hit && probe.hit && probe.options.channel==settings.channel &&
            probe.options.tolerance==settings.tolerance && distance(point,probe.point)<1.e-5f;
        const double now=ImGui::GetTime();
        if(!pendingProbe.valid() && (!sameStore || now>=nextProbe)) {
            nextProbe=now+.2;
            pendingProbe=std::async(std::launch::async,[store,settings,hit,point,color] {
                MaskProbe result;
                result.store=store;
                result.options=settings;
                result.hit=hit;
                result.point=point;
                if(hit && color)
                    result.sample=store->sampleColor(point.x,point.y,point.z,settings.tolerance);
                else if(hit)
                    result.weight=store->sample(point.x,point.y,point.z,settings.channel,settings.tolerance);
                result.stats=store->stats();
                return result;
            });
        }
        ImGui::SeparatorText("Sculpt hit");
        if(hit) {
            ImGui::Text("Chunk    %.0f   %.0f   %.0f",std::floor((point.x-h.origin[0])/(4*h.pitch)),
                        std::floor((point.y-h.origin[1])/(4*h.pitch)),std::floor((point.z-h.origin[2])/(4*h.pitch)));
            if(current && color) {
                const auto& c=probe.sample;
                if(c[3]>0) ImGui::Text("CPU linear RGB    %.3f   %.3f   %.3f",c[0],c[1],c[2]);
                else ImGui::TextDisabled("No attached colormap sample");
                ImGui::Text("CPU coverage    %.3f",c[3]);
            } else if(current) ImGui::Text("CPU weight    %.4f",probe.weight);
            else ImGui::TextDisabled("Sampling...");
        } else ImGui::TextDisabled("Pause the pointer over terrain to inspect.");
        ImGui::SeparatorText("Residency");
        const auto gpu=color ? colorCounters() : counters();
        constexpr double mib=1024.*1024.;
        if(gpu.capacity) {
            char label[80];
            std::snprintf(label,sizeof(label),"%llu / %llu GPU slots",gpu.resident,gpu.capacity);
            ImGui::ProgressBar(float(gpu.resident)/float(gpu.capacity),{-1,0},label);
            ImGui::Text("Pool + table   %.2f MiB",gpu.gpuBytes/mib);
            ImGui::TextWrapped("Uploads %llu    Misses %llu    Evictions %llu",gpu.uploads,gpu.misses,gpu.evictions);
        } else ImGui::TextDisabled("No active GPU slots");
        if(sameStore) {
            const auto& s=probe.stats;
            ImGui::Text("RAM   %.2f MiB    Disk   %.2f MiB",(s.index+s.ram)/mib,s.disk/mib);
            ImGui::SetItemTooltip("Index   %.2f MiB\nPage cache   %.2f MiB",s.index/mib,s.ram/mib);
            ImGui::TextWrapped("Reads %llu    Hits %llu    Evictions %llu",s.reads,s.hits,s.evictions);
            if(s.errors) ImGui::TextColored({1.f,.4f,.16f,1.f},"Read errors    %llu",s.errors);
        }
    }
#endif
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
        const bool incompatible=std::any_of(layerRows.begin(),layerRows.end(),[&](const auto& layer) {
            return layer.id==o.layer && (layer.kind!=TerrainKind::Height ||
                layer.settings.locked || !layer.settings.visible);
        });
        if(incompatible) ImGui::TextWrapped("Choose an unused ID or an unlocked visible heightfield.");
        ImGui::Checkbox("Replace all content at target ID",&replace);
        ImGui::BeginDisabled(incompatible || !replace || !*path || !o.layer || !o.width || !o.height || o.extentX<=0 || o.extentZ<=0);
        if(ImGui::Button("Import heightfield")) {
            o.path=path;
            importedHeight=o.layer;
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
        ImGui::BeginDisabled(incompatible || !replace || !o.layer || o.extentX<=0 || o.extentZ<=0);
        if(ImGui::Button("Project top to height layer")) {
            try {
                auto src=factory(true);
                if(src) {
                    replace=false;
                    importedHeight=o.layer;
                    publish(current,[in=o,src](TerrainStore& store,TerrainProgress& p){
                        return projectTerrain(store,in,p,src);
                    });
                } else status="Private GPU sampler unavailable";
            } catch(const std::exception& e){status=e.what();}
        }
        ImGui::EndDisabled();
    }
    void input(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,const SceneEdits& current,const Factory& factory,
               const EditorShortcuts& keys,BrushController::Input gesture) {
        const bool press=gesture.event==Event::Begin;
        const auto& io=ImGui::GetIO();
        const auto& v=viewport.state();
        const auto o=viewport.imageOrigin(),s=viewport.imageExtent();
        const bool over=(v.hovered || adjustment.active()) && v.isVisible() &&
            !(v.gizmoActive && io.MouseDown[0]) && !io.WantTextInput;
        if(press) pendingPress=keys.pressId();
        if(!keys.strokeDown()) {
            if(pendingPress) {
                LOG_INFO("[SculptTerminal] stroke={} reason=release-before-pick",pendingPress);
                pendingPress=0;
                finish();
            }
            // A release owns the open transaction even off the image.
            if(recording) {
                recording=false;
                LOG_INFO("[SculptGesture] mode={} event=release time_us={} stroke={}",
                         palette.voxel?"voxel":"height",inputUs,drag->id);
                drag->finish(false);
                return;
            }
        }
        if(!target().ready()) return;
        const auto& brush=palette.brush;
        const bool voxel=palette.voxel;
        const float spacing=palette.spacing;
        if((over && !drag) || recording) {
            if(adjustment.active() && worldAnchor) {
                drawHandles(*worldAnchor,camera,viewport);
                return;
            }
            TerrainPoint eye{},dir{};
            const bool aiming=aim(camera,viewport,eye,dir);
            if(!aiming && !recording) return;
            Ray r{{eye.x,eye.y,eye.z},{dir.x,dir.y,dir.z},camera.getFarPlane(),
                  gesture.inverse,gesture.smooth,inputUs,frame,io.DeltaTime};
            r.radius=brush.radius;
            r.inspection=InspectionPick::capture();
            if(last.inspection!=r.inspection) resolved=false;
            if(!aiming) r.availability=TerrainRay::Miss;
            // Shift can switch any voxel gesture into a fractional brush.
            if(!drag && !task.valid() && compactPicking!=voxel) sampler={};
            if(!sampler && !task.valid()) {
                compactPicking=voxel;
                try { sampler=cached(factory(true),current,SampleScope::Visible,compactPicking); }
                catch(const std::exception& e){ status=e.what(); return; }
                if(!sampler) { status="Waiting for private sampling resources."; return; }
            }
            if(!sampler) return;
            const bool begin=!drag && pendingPress;
            if(begin) {
                drag=std::make_shared<Drag>();
                drag->id=pendingPress;
                if(!voxel) drag->guard=chunks::guard(scene,current,layerRows);
                pendingPress=0;
                if(replay) {
                    drag->delay=replayValue("ISOLITH_PENDING_PICKS");
                    drag->missAt=replayValue("ISOLITH_MISS_AT");
                }
                recording=true;
                if(clayReplay) LOG_INFO("[ClayGesture] inverted={}",r.invert);
                LOG_INFO("[SculptGesture] mode={} event=press time_us={} stroke={}",voxel?"voxel":"height",r.inputUs,drag->id);
                status.clear();
            }
            const bool moved=distance(last.direction,r.direction)>1.e-7f || distance(last.origin,r.origin)>1.e-6f;
            if(recording && (begin || (keys.strokeDown() && (brush.tool!=Tool::Stamp || r.smooth)))) {
                if(!begin && brush.tool!=Tool::Stamp && inputUs>last.inputUs)
                    r.seconds=float(inputUs-last.inputUs)*1.e-6f;
                if(clayReplay || std::getenv("ISOLITH_FIXED_REPLAY")) r.seconds=1.f/60; // fixed simulated time for cross-device comparisons
                if(trace && traceBudget) {
                    --traceBudget;
                    LOG_INFO("[SculptPick] stroke={} pick={} input_frame={} time_us={} scene={} edit={} "
                             "viewport={},{},{},{} eye={},{},{} direction={},{},{} range={} aiming={}",
                             drag->id,frame,frame,inputUs,current->contentGeneration(),edit,o.x,o.y,s.x,s.y,
                             eye.x,eye.y,eye.z,dir.x,dir.y,dir.z,r.range,aiming);
                }
                if(!drag->push(r)) {
                    cancel();
                    status="Stroke exceeds the input budget. Use shorter strokes.";
                    return;
                }
                last=r;
            }
            if(drag) {
                std::lock_guard lock(drag->mutex);
                resolved=false;
                if(aiming && drag->haveHit) {
                    preview.hit=drag->hit;
                    preview.ray=TerrainRay::Hit;
                    resolved=true;
                }
            }
            if(resolved && preview.ray==TerrainRay::Hit)
                drawHandles(handleCenter(preview.hit),camera,viewport);
            if(!task.valid() && !drag && (!resolved || moved || preview.ray==TerrainRay::Pending)) {
                last=r;
                const bool normal=brush.tool!=Tool::ClayBuild || brush.projection.oriented();
                task=std::async(std::launch::async,[current,sample=sampler,r,normal] {
                    Result ret;
                    ret.ray=r.inspection.cast(current->terrain().grid(),sample,r.origin,r.direction,r.range,ret.hit,normal);
                    return ret;
                });
            }
        }
        // The worker exclusively owns the sampler until commit or withdrawal.
        if(drag && !task.valid()) {
            publish(current,[current,worker=drag,sample=sampler,underlying=voxel ? factory(false) : TerrainSampler{},kernel=dispatch,b=brush,step=brush.radius*spacing,
                             vol=voxel,id=target().id,order=target().order](TerrainStore& store,TerrainProgress& p){
                Drag::WorkerDone signal{*worker};
                Path path{store.grid(),sample,p,{id,order,{},kernel},b,step};
                return worker->run(current,path,vol,underlying);
            });
        }
    }

    void drawHandles(const TerrainHit& hit,const EditorCamera& camera,const ViewportPanel& viewport) {
        // The inactive family reuses the visible hit. It gets an outline but
        // never a second sampler, stroke transaction or history entry.
        if(sculptEnabled()) footprint(hit,palette.brush,palette.voxel,camera,viewport);
#ifdef VOXEL_DX12_ONLY
        if(paintEnabled()) {
            TerrainDab shape;
            shape.radius=paint.brush.radius;
            shape.hardness=paint.brush.op==core::fields::Op::Fill?1.f:1-paint.brush.falloff;
            footprint(hit,shape,true,camera,viewport,fields.spherePreview(),true);
        }
#endif
    }

    void settings(EditorScene& scene,ViewportPanel& viewport,const Factory& factory,EditorShortcuts& keys,
                  const SceneEdits& current,bool blocked) {
        auto& w=viewport.workspace;
        if(!w.showSculpt) return;
        const bool armed=viewport.isSculptMode() && !viewport.isFieldMode();
        ImGui::SetNextWindowSize({352,540},ImGuiCond_FirstUseEver);
        constexpr auto accent=IM_COL32(241,113,30,255);
        ImGui::PushStyleColor(ImGuiCol_TabSelectedOverline,accent);
        ImGui::PushStyleColor(ImGuiCol_TabDimmedSelectedOverline,accent);
        ImGui::PushStyleColor(ImGuiCol_CheckMark,accent);
        ImGui::PushStyleColor(ImGuiCol_SliderGrab,accent);
        ImGui::PushStyleColor(ImGuiCol_SliderGrabActive,IM_COL32(255,156,80,255));
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram,accent);
        if(ImGui::Begin("Sculpt Brushes",&w.showSculpt,ImGuiWindowFlags_NoFocusOnAppearing)) {
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{5,3});
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{4,4});
            // Reserve a single stable status row. A hover ray completing must
            // never move the controls out from under a pointer on its way in.
            if(!armed) {
                ImGui::BeginDisabled(blocked);
                if(ImGui::Button("Activate sculpt")) {
                    viewport.setSculptMode(true);
                    w.brushes(false,true);
                }
                ImGui::EndDisabled();
            } else if(busy()) {
                const auto room=ImGui::GetContentRegionAvail().x-ImGui::CalcTextSize("Cancel").x-16;
                const char* gesture=keys.active(Action::TemporarySmooth) ? "Smoothing" :
                                    keys.active(Action::Invert) ? "Inverted stroke" : "Live stroke";
                ImGui::ProgressBar(writing ? progress->fraction.load() : 0.f,
                                   {std::max(1.f,room),0},recording ? gesture : nullptr);
                ImGui::SameLine();
                if(ImGui::Button("Cancel")) cancel();
                ImGui::SetItemTooltip("Cancel    %s",keys.labelFor(Action::Cancel));
            } else {
                ImGui::AlignTextToFramePadding();
                if(!gridReady) ImGui::TextWrapped("Restore the edited grid dimensions, origin and pitch.");
                else if(!status.empty()) {
                    ImGui::TextUnformatted(status.c_str());
                    ImGui::SetItemTooltip("%s",status.c_str());
                } else if(task.valid()) ImGui::TextUnformatted("Resolving surface...");
                else if(resolved && preview.ray==TerrainRay::Hit) {
                    const auto& h=preview.hit;
                    ImGui::Text("Hit    %.2f    %.2f    %.2f m",h.point.x,h.point.y,h.point.z);
                    if(distance(h.normal,{})>0)
                        ImGui::SetItemTooltip("Normal   %.2f   %.2f   %.2f",h.normal.x,h.normal.y,h.normal.z);
                } else if(resolved) ImGui::TextUnformatted("No surface hit");
                else ImGui::Text("Invert  %s    Smooth  %s",keys.labelFor(Action::Invert),keys.labelFor(Action::TemporarySmooth));
            }
            ImGui::BeginDisabled(blocked || busy() || adjustment.active());
            if(ImGui::BeginTabBar("Terrain")) {
                if(armed && ImGui::TabItemButton("Undo",ImGuiTabItemFlags_Trailing)) history=-1;
                ImGui::SetItemTooltip("Undo terrain edit    %s",keys.labelFor(Action::Undo));
                if(armed && ImGui::TabItemButton("Redo",ImGuiTabItemFlags_Trailing)) history=1;
                ImGui::SetItemTooltip("Redo terrain edit    %s",keys.labelFor(Action::Redo));
                if(ImGui::BeginTabItem("Brushes",nullptr,focusBrush ? ImGuiTabItemFlags_SetSelected : 0)) {
                    focusBrush=false;
                    importTab=false;
                    if(palette.draw(keys) && !armed) {
                        viewport.setSculptMode(true);
                        w.brushes(false,true);
                    }
                    ImGui::EndTabItem();
                }
                if(ImGui::BeginTabItem("Gaea import",nullptr,focusImport ? ImGuiTabItemFlags_SetSelected : 0)) {
                    focusImport=false;
                    importTab=true;
                    ImGui::BeginDisabled(task.valid() || !gridReady);
                    importUI(current,factory);
                    ImGui::EndDisabled();
                    ImGui::EndTabItem();
                }
#ifdef VOXEL_DX12_ONLY
                if(ImGui::BeginTabItem("Masks")) {
                    importTab=false; // Keep the selected terrain brush active.
                    masksUI(scene);
                    ImGui::EndTabItem();
                }
#endif
                ImGui::EndTabBar();
            }
            ImGui::EndDisabled();
            ImGui::PopStyleVar(2);
        }
        ImGui::End();
        ImGui::PopStyleColor(6);
    }

    void draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,const Factory& factory,EditorShortcuts& keys) {
        auto current=editsOf(scene.registry());
        poll(scene,current);
        viewport.setSculptAvailable(bool(current));
        if(armed() && !objectHistory && !busy()) {
            if(keys.consume(Action::Undo)) requestHistory(false);
            if(keys.consume(Action::Redo)) requestHistory(true);
        }
        if(family()==Family::Sculpt && opened!=activation()) {
            opened=activation();
            importTab=false;
            focusBrush=!focusImport;
            if(!target().ready() && !target().id && targets.get(!palette.voxel).ready())
                palette.setMode(!palette.voxel);
        }
        auto& workspace=viewport.workspace;
        if(workspace.selectSculptTarget && sculptEnabled() && !busy()) {
            workspace.selectSculptTarget=false;
            if(!target().ready() || (!workspace.selection.sculpt && !target().pending && !replay)) {
                for(const auto& row:layerRows) if(row.settings.visible && !row.settings.locked) {
                    const bool volume=row.kind==TerrainKind::Voxel;
                    targets.select(volume,row.id,row.order);
                    targets.resolve(layerRows);
                    palette.setMode(volume);
                    break;
                }
            }
            if(target().ready()) {
                scene.clearSelection();
                workspace.chooseSculpt(target().id);
            } else {
                status="Show and unlock a sculpt layer, or create one.";
                disable(false);
            }
        }
        if(!workspace.showSculpt) importTab=focusImport=false;
#ifdef VOXEL_DX12_ONLY
        fields.draw(scene,camera,viewport,keys,[&](bool live){
            return cached(factory(live),current,SampleScope::Visible,true);
        },busy());
        if(viewport.isFieldMode()) {
            TerrainHit hit{};
            TerrainDab shape;
            const bool visible=fields.preview(hit,shape) || (adjustment.active() && worldAnchor);
            preview.visible=visible;
            preview.ray=visible?TerrainRay::Hit:TerrainRay::Miss;
            if(visible) {
                preview.hit=handleCenter(hit);
                drawHandles(preview.hit,camera,viewport);
            }
            if(adjustment.active()) {
                shape.radius=paint.brush.radius;
                shape.hardness=1-paint.brush.falloff;
                adjustmentOverlay(viewport,keys,adjustment.current(),shape,anchor,visible);
            }
        }
#endif
        bool blocked=scene.fileBusy() || !current;
#ifdef VOXEL_DX12_ONLY
        blocked |= fields.busy() || viewport.sectionGizmo.dragging() || viewport.boxGizmo.dragging();
#endif
        settings(scene,viewport,factory,keys,current,blocked);
        chunks::Columns liveColumns;
        if(recording && drag && keys.strokeDown()) {
            std::lock_guard lock(drag->mutex);
            if(drag->showColumns || viewport.chunkDiagnostics) liveColumns=drag->columns;
        }
        if(viewport.chunkDiagnostics || !liveColumns.empty()) {
            auto* focus=resolved && preview.ray==TerrainRay::Hit ? &preview.hit : nullptr;
            diagnostics.draw(scene,current,layerRows,targets.get(false).id,viewport,camera,focus,liveColumns);
        }
        if(!current || scene.fileBusy() || !viewport.isSculptMode() || viewport.isFieldMode()) {
            if(!painting()) abortAdjustment(keys);
            gridReady=false;
            if(recording || pendingPress || (!writing && task.valid())) cancel();
            sampler={};
            if(!painting()) resolved=false;
            return;
        }
        if(drag && (source.lock()!=current || edit!=scene.editVersion())) cancel();
        if(!drag && (source.lock()!=current || edit!=scene.editVersion() || generation!=current->contentGeneration())) {
            abortAdjustment(keys);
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
        gridReady=bindEditGrid(current,core::SceneSerializer::voxelSettingsOf(scene.registry()));
        const auto before=palette.toolId();
        commands(keys,viewport);
        if(before!=palette.toolId()) {
            viewport.workspace.brushes(false,false);
            focusBrush=true;
        }

        if(writing && !recording) return;
        if(history) {
            if(!task.valid() && !busy()) {
                historyWriting=true;
                publish(current,[undo=history<0](TerrainStore& s,TerrainProgress& p) {
                    const bool ok=undo?s.undo():s.redo();
                    p.message=ok?(undo?"Undone":"Redone"):"History unavailable or storage error";
                    return ok;
                });
                history=0;
            }
            return;
        }
        const auto gesture=route(keys,{Family::Sculpt,target().id,brushReady()});
        if(gesture.event==Event::Cancel || !brushReady()) { abortAdjustment(keys); cancel(); return; }
        const bool press=gesture.event==Event::Begin;
        // Transfer the private sampler from a pending hover to the new stroke.
        if(!writing && task.valid() && viewport.state().hovered && press) {
            task.wait();
            poll(scene,current);
        }
        input(scene,camera,viewport,current,factory,keys,gesture);
        if(adjustment.active())
            adjustmentOverlay(viewport,keys,adjustment.current(),palette.brush,anchor,resolved && preview.ray==TerrainRay::Hit);
        else if(ImGui::GetTime()<noticeUntil && viewport.state().hovered) {
            char summary[196];
            std::snprintf(summary,sizeof(summary),"%s    Radius %.2f m    Strength %.2f    Normal setting    %s (%s)",
                          palette.voxel?"Voxel":"Heightfield",palette.brush.radius,palette.brush.strength,
                          palette.normalModeName(),palette.normalLocked()?"locked":"unlocked");
            const auto o=viewport.imageOrigin(), s=viewport.imageExtent();
            const auto size=ImGui::CalcTextSize(summary);
            const ImVec2 a{o.x+std::max(0.f,(s.x-size.x)*.5f-10),o.y+s.y-size.y-26};
            auto* draw=ImGui::GetForegroundDrawList();
            draw->PushClipRect(o,{o.x+s.x,o.y+s.y},true);
            draw->AddRectFilled(a,{a.x+size.x+20,a.y+size.y+12},IM_COL32(24,27,32,242),5);
            draw->AddText({a.x+10,a.y+6},IM_COL32_WHITE,summary);
            draw->PopClipRect();
        }
    }
};
#ifdef VOXEL_DX12_ONLY
// Compact icons share the palette's contour and accent colours.
static bool actionIcon(const char* label, int symbol, bool on, ImU32 accent, const char* hint) {
    ImGui::PushID(label);
    if(on) ImGui::PushStyleColor(ImGuiCol_Button,IM_COL32(49,62,72,255));
    bool click=ImGui::Button("##action",{34,32});
    if(on) ImGui::PopStyleColor();
    auto* pen=ImGui::GetWindowDrawList();
    const auto a=ImGui::GetItemRectMin();
    auto pt=[a](float x,float y){return ImVec2{a.x+x+1,a.y+y};};
    const auto ink=ImGui::GetColorU32(IM_COL32(216,225,230,255));
    const auto cue=ImGui::GetColorU32(accent);
    auto line=[&](int x,int y,int u,int v,ImU32 c){pen->AddLine(pt(x,y),pt(u,v),c,1.8f);};
    if(symbol==0) {
        pen->AddQuad(pt(6,11),pt(19,5),pt(26,11),pt(13,17),ink,1.5f);
        line(6,11,6,22,ink); line(6,22,13,27,ink); line(13,27,26,21,ink);
        line(13,17,13,27,ink); line(26,11,26,21,ink);
        line(3,19,29,8,cue); line(3,21,29,10,cue);
    } else if(symbol==1) {
        pen->AddRect(pt(6,11),pt(21,26),ink,1,0,1.5f);
        pen->AddRect(pt(11,6),pt(26,21),cue,1,0,1.5f);
        for(int x:{6,21}) for(int y:{11,26}) line(x,y,x+5,y-5,ink);
    } else if(symbol==2) {
        // A single highlighted voxel face.
        pen->AddQuadFilled(pt(5,11),pt(16,5),pt(27,11),pt(16,17),cue);
        line(5,11,5,21,ink); line(5,21,16,27,ink); line(16,27,27,21,ink);
        line(16,17,16,27,ink); line(27,11,27,21,ink);
        line(10,8,21,14,ink); line(11,14,22,8,ink);
    } else if(symbol==3) {
        pen->AddQuadFilled(pt(4,10),pt(16,4),pt(28,10),pt(16,16),cue);
        for(int y:{15,20}) {
            line(4,y,16,y+6,ink);
            line(16,y+6,28,y,ink);
        }
    } else if(symbol==5 || symbol==6) {
        line(15,26,15,12,ink);
        pen->AddQuadFilled(pt(15,16),pt(16,9),pt(26,5),pt(23,14),cue);
        pen->AddQuadFilled(pt(15,21),pt(7,19),pt(4,10),pt(13,14),ink);
        if(symbol==5) {
            for(int x:{7,15,23}) pen->AddCircleFilled(pt(x,26),2,cue);
        } else {
            pen->AddCircleFilled(pt(23,22),4,IM_COL32(255,123,98,255));
            pen->AddCircleFilled(pt(27,16),3,IM_COL32(250,201,87,255));
        }
    } else {
        pen->AddCircle(pt(16,16),11,ink,28,1.8f);
        pen->AddCircleFilled(pt(16,10),3,IM_COL32(255,123,98,255));
        pen->AddCircleFilled(pt(10,17),3,cue);
        pen->AddCircleFilled(pt(19,21),3,IM_COL32(250,201,87,255));
    }
    if(on) pen->AddRectFilled(pt(2,29),pt(30,31),cue);
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s\n%s",label,hint);
    ImGui::PopID();
    return click;
}

std::string TerrainPanel::workspaceState(bool paint) const {
    return paint ? state->fields.workspaceState() : state->palette.workspaceState();
}
void TerrainPanel::restoreWorkspace(bool paint,const std::string& text) {
    if(paint) state->fields.restoreWorkspace(text);
    else state->palette.restoreWorkspace(text);
}

void TerrainPanel::toolbar(EditorCamera& camera,ViewportPanel& v,EditorShortcuts& keys) {
    auto& w=v.workspace;
    auto& mode=core::fields::overlay();
    auto& palette=state->palette;
    auto& fields=state->fields;
    constexpr auto teal=IM_COL32(89,225,207,255);
    auto group=[&](const char* title) {
        ImGui::SameLine(0,10);
        ImGui::SeparatorEx(ImGuiSeparatorFlags_Vertical);
        if(w.captions && ImGui::GetWindowWidth()>1080) {
            ImGui::SameLine(0,8);
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s",title);
        }
        ImGui::SameLine(0,6);
    };
    group("Paint");
    auto paintIcon=[&](PaintTool tool,int symbol,SectionReplay::Widget id,const char* purpose) {
        const bool active=v.isFieldMode() && w.paintTool==tool;
        const auto hint=std::string(purpose)+"\n"+keys.labelFor(EditorAction::ActivatePaint)+
                        " toggles the last paint tool.";
        if(actionIcon(paintToolName(tool),symbol,active,teal,hint.c_str())) {
            if(active) v.setFieldMode(false);
            else v.selectPaintTool(tool);
        }
        sectionReplay().widget(id);
    };
    paintIcon(PaintTool::Mask,2,SectionReplay::Paint,"Edit a voxel mask directly. Show only that mask on terrain.");
    ImGui::SameLine();
    paintIcon(PaintTool::Terrain,3,SectionReplay::LayerBrush,"Paint a surface material or geological layer in Lit.");
    ImGui::SameLine();
    paintIcon(PaintTool::Colorize,4,SectionReplay::ColorBrush,"Paint or erase color and coverage in Lit.");
    ImGui::SameLine();
    paintIcon(PaintTool::Density,5,SectionReplay::DensityBrush,"Paint or erase distribution density in the selected layer.");
    ImGui::SameLine();
    paintIcon(PaintTool::VegetationColor,6,SectionReplay::VegetationColorBrush,"Paint or erase vegetation tint without changing density.");
    group("Inspect");
    if(actionIcon("Cross Section",0,mode.section,teal,"Cut terrain at camera focus. Drag the cyan arrow to move the plane.")) {
        fields.toggleSection(camera);
        if(mode.section) w.showInspection=w.revealInspection=true;
        w.focusViewport=true;
    }
    sectionReplay().widget(SectionReplay::Toggle);
    ImGui::SameLine();
    if(actionIcon("Isolation Box",1,mode.box.enabled,teal,"Clip to world bounds. Drag a face or edit dimensions in Inspection.")) {
        v.boxGizmo.toggle(camera);
        if(mode.box.enabled) w.showInspection=w.revealInspection=true;
        w.focusViewport=true;
    }
    sectionReplay().widget(SectionReplay::Box);
    group("Sculpt");
    ImGui::BeginDisabled(!v.canSculpt());
    const bool sculpt=v.isSculptMode() && !v.isFieldMode();
    if(palette.quickTools(keys,sculpt)) {
        state->abortAdjustment(keys);
        state->importTab=false;
        state->focusBrush=true;
        v.setSculptMode(true);
        w.brushes(false,!sculpt);
    }
    ImGui::EndDisabled();
}
#endif

TerrainPanel::TerrainPanel():state(std::make_unique<Impl>()) {}
TerrainPanel::~TerrainPanel() { shutdown(); }
void TerrainPanel::prepareInput(EditorScene& scene,bool replay) {
    state->replay=replay;
    refreshLayers(scene);
    if(!state->writing || state->recording) return;
    // A release or history edit may still be flushing its journal.
    // Preserve the order of subsequent clicks and remapped shortcuts.
    // Never wait on an active drag or unrelated import.
    if(state->drag || state->historyWriting) {
        for(int k=ImGuiKey_NamedKey_BEGIN;k<=ImGuiKey_MouseX2;++k) {
            if(CommandRegistry::validChord(k) && ImGui::GetKeyData(ImGuiKey(k))->DownDuration==0.f) {
                state->task.wait();
                break;
            }
        }
    }
    state->poll(scene,editsOf(scene.registry()));
}
bool TerrainPanel::busy() const {
#ifdef VOXEL_DX12_ONLY
    if(state->fields.busy()) return true;
#endif
    return state->busy();
}
BrushController& TerrainPanel::controller() { return *state; }
bool TerrainPanel::brushReady() const {
#ifdef VOXEL_DX12_ONLY
    if(state->painting()) return state->fields.ready();
#endif
    return state->brushReady();
}
bool TerrainPanel::activateFieldMask(ViewportPanel& viewport,uint64_t id,unsigned channel) {
#ifdef VOXEL_DX12_ONLY
    return !busy() && state->fields.activateMask(viewport,id,channel);
#else
    return false;
#endif
}
const TerrainDab& TerrainPanel::brush() const { return state->palette.brush; }
std::string TerrainPanel::toolId() const { return state->palette.toolId(); }
void TerrainPanel::awaitFramePreview() {
    if(state->recording && state->drag && state->writing) state->drag->awaitPreview();
}
TerrainSampler TerrainPanel::cacheSurface(EditorScene& scene,TerrainSampler sampler) {
    return cached(std::move(sampler),editsOf(scene.registry()));
}
void TerrainPanel::shutdown() {
#ifdef VOXEL_DX12_ONLY
    state->fields.shutdown();
#endif
    state->adjustment.finish(false);
    state->cancel();
    if(state->task.valid()) state->task.wait();
    state->sampler={};
    state->dispatch={};
}
void TerrainPanel::selectImport(const std::string& path) {
    if(busy()) return;
    state->replace=false;
    state->focusImport=true;
    state->options.unsigned16=std::filesystem::path(path).extension()==".r16";
    state->status="Check the source dimensions, mapping and target before replacing a layer.";
    if(path.size()>=sizeof(state->path)) {
        state->status="Path exceeds the import limit.";
        state->path[0]=0;
    } else std::memcpy(state->path,path.c_str(),path.size()+1);
}
const std::vector<TerrainLayerInfo>& TerrainPanel::sculptLayers() const {
    return state->layerRows;
}
uint64_t TerrainPanel::sculptTarget() const { return state->target().id; }
bool TerrainPanel::pendingVoxelTarget(uint64_t id) const {
    const auto& t=state->targets.get(true);
    return id==t.id && t.pending && t.ready();
}
std::string TerrainPanel::targetLabel() const {
    const auto& t=state->target();
    if(t.blocked) return t.blocked;
    return t.id ? t.label : "Choose a layer in Sculpt Layers.";
}
void TerrainPanel::refreshLayers(EditorScene& scene,bool force) {
    const auto doc=editsOf(scene.registry());
    if(state->targetDocument.lock()!=doc) {
        state->targetDocument=doc;
        state->layerGeneration=UINT64_MAX;
        state->layerRows.clear();
        state->targets={};
    }
    if(!doc || busy() || scene.fileBusy()) return;
    auto& store=doc->terrain();
    if(!force && state->layerGeneration==store.generation() && state->layerRevision==store.layerRevision()) return;
    state->layerGeneration=store.generation();
    state->layerRevision=store.layerRevision();
    state->layerRows=store.layerList();
    state->targets.resolve(state->layerRows);
}
void TerrainPanel::selectSculptLayer(bool voxel,uint64_t id,int32_t order,bool pending) {
    if(busy()) return;
    state->adjustment.finish(false);
    state->targets.select(voxel,id,order,pending);
    state->targets.resolve(state->layerRows);
    state->palette.setMode(voxel);
}
void TerrainPanel::selectVoxelLayer(uint64_t layer,int32_t order) {
    if(busy()) return;
    state->targets.select(true,layer,order);
    state->layerGeneration=UINT64_MAX;
}
void TerrainPanel::modifyLayer(EditorScene& scene,uint64_t id,bool duplicate) {
    const auto doc=editsOf(scene.registry());
    if(!doc || busy() || doc!=state->targetDocument.lock() || scene.fileBusy()) return;
    const auto& rows=state->layerRows;
    auto row=std::find_if(rows.begin(),rows.end(),[&](auto& r){return r.id==id;});
    if(row==rows.end() || row->settings.locked || !row->settings.visible) return;
    // A hover may be waiting on the same sampler. Drain before reusing the
    // worker future. Mutations check the generation displayed to the user.
    if(state->task.valid()) {
        state->task.wait();
        state->poll(scene,doc);
    }
    const auto copy=duplicate ? core::makeUUID() : 0;
    state->layerJob=true;
    state->duplicateId=copy;
    const auto name=layerLabel(*row);
    state->duplicateName=name.size()<=507 ? name+" copy" : "Layer copy";
    state->publish(doc,[id,copy,expected=state->layerGeneration](TerrainStore& store,TerrainProgress& progress) {
        auto tx=store.begin(expected);
        if(!tx || !(copy ? tx->duplicateLayer(id,copy,progress.cancel) : tx->eraseLayer(id)) ||
           progress.cancel || !tx->commit()) {
            progress.message="Layer unchanged. Check visibility, lock, available space and stack depth.";
            return false;
        }
        progress.message=copy ? "Layer duplicated" : "Layer removed";
        return true;
    });
}
void TerrainPanel::mergeLayers(EditorScene& scene,std::vector<uint64_t> ids) {
    const auto doc=editsOf(scene.registry());
    if(!doc || busy() || doc!=state->targetDocument.lock() || scene.fileBusy()) return;
    if(state->task.valid()) {
        state->task.wait();
        state->poll(scene,doc);
    }
    state->layerJob=true;
    state->publish(doc,[ids=std::move(ids),expected=state->layerGeneration,revision=state->layerRevision]
                    (TerrainStore& store,TerrainProgress& progress) {
        auto tx=store.begin(expected);
        if(!tx || revision!=store.layerRevision() || !tx->mergeVoxelLayers(ids,progress.cancel) ||
           progress.cancel || !tx->commit()) {
            progress.message="Merge cancelled. Choose visible unlocked voxel layers. Include intervening layers where they overlap.";
            return false;
        }
        progress.message="Merged sculpt layers. Use Sculpt Undo to restore them.";
        return true;
    });
}
void TerrainPanel::setReplayBrush(bool voxel) {
    if(busy()) return;
    state->adjustment.finish(false);
    state->palette.setMode(voxel);
}
void TerrainPanel::configureClayReplay(int alpha,float radius,const std::string& captureDir,bool directSmooth) {
    auto& d=state->palette.brush;
    if(busy() || d.tool!=(directSmooth ? Tool::Smooth : Tool::ClayBuild))
        throw std::runtime_error("Replay could not select requested brush via the shortcut manager");
    if(directSmooth) {
        d.hardness=0;
        d.falloff=3;
    }
    state->clayReplay=true;
    d.radius=radius;
    d.strength=1.5f;
    d.projection.alpha=builtinAlpha(alpha);
    d.projection.mapping.world=core::graphicsOption("ISOLITH_ALPHA_WORLD",0,0,1)!=0;
    const auto& mask=d.projection.alpha;
    LOG_INFO("[ClayReplay] alpha={} radius={} rate={} mapping={}",mask?mask->name:"Solid",radius,d.strength,
             d.projection.mapping.world?"world":"local");
    if(mask && !captureDir.empty()) {
        std::ofstream out(std::filesystem::path(captureDir)/"alpha.pgm",std::ios::binary);
        out << "P5\n" << mask->width << " " << mask->height << "\n255\n";
        for(auto sample:mask->pixels) out.put(char(sample>>8));
    }
}
void TerrainPanel::cancelStroke() {
    if(state->drag) state->cancel();
}
std::string TerrainPanel::lastStrokeMessage() const { return state->status; }
bool TerrainPanel::submitStroke(EditorScene& scene,TerrainStroke stroke,bool voxel,TerrainSampler sampler) {
    auto doc=editsOf(scene.registry());
    if(!doc || busy() || !state->canSwitch() || scene.fileBusy() || !stroke.dispatch ||
       (voxel && !sampler) || stroke.dabs.empty()) return false;
    state->poll(scene,doc);
    if(state->task.valid()) return false; // another private sampler is still running
    refreshLayers(scene,true);
    auto targets=state->targets;
    if(stroke.layer) targets.select(voxel,stroke.layer,stroke.order,voxel);
    targets.resolve(state->layerRows);
    auto target=targets.get(voxel);
    if(!target.ready()) return false;
    stroke.layer=target.id;
    stroke.order=target.order;
    state->status="Queued";
    state->publish(doc,[voxel,stroke=std::move(stroke),sampler=std::move(sampler)]
                       (TerrainStore& store,TerrainProgress& progress) {
        return voxel ? sculptVoxel(store,stroke,sampler,progress) : sculptHeight(store,stroke,progress);
    });
    return true;
}
bool TerrainPanel::submitHistory(EditorScene& scene,bool redo) {
    auto doc=editsOf(scene.registry());
    if(!doc || busy() || !state->canSwitch() || scene.fileBusy()) return false;
    state->poll(scene,doc);
    if(state->task.valid()) return false;
    state->status="Queued";
    state->publish(doc,[redo](TerrainStore& store,TerrainProgress& progress) {
        const bool changed=redo ? store.redo() : store.undo();
        progress.message=changed ? (redo ? "Redone" : "Undone") : "History unavailable or storage error";
        return changed;
    });
    return true;
}
void TerrainPanel::requestHistory(bool redo) {
    if(!busy()) state->requestHistory(redo);
}
void TerrainPanel::draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,Factory factory,TerrainDispatch dispatch,
                        uint64_t frame,int64_t inputUs,EditorShortcuts& keys) {
    refreshLayers(scene);
    state->frame=frame;
    state->inputUs=inputUs;
    state->dispatch=std::move(dispatch);
    state->draw(scene,camera,viewport,factory,keys);
}
}
