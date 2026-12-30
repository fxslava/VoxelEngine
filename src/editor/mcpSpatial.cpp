#include "editor/mcpDispatcher.h"
#include "editor/editorApp.h"
#include "editor/input/cinematicPresets.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/terrainNearest.h"
#include "core/fields.h"
#include "core/profiler.h"
#include "material/contract.h"
#include "material/proceduralAssets.h"
#include "scene/components.h"
#include "scene/transform.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <future>
#include <psapi.h>

namespace editor {
namespace {
using Json = nlohmann::json;
using namespace compute::svo;
using DirectX::XMFLOAT3;
using Point = core::fields::Point;

template<class P> Point coords(P p) { return {p.x,p.y,p.z}; }
XMFLOAT3 xyz(Point p) { return {p[0],p[1],p[2]}; }

float number(const Json& value, float lo, float hi) {
    if (!value.is_number() || !(value >= lo && value <= hi))
        throw std::invalid_argument("Number missing or out of range");
    return value.get<float>();
}

int option(const Json& a, const char* key, int lo, int hi) {
    if (!a.at(key).is_number_integer()) throw std::invalid_argument("Expected integer option");
    return int(number(a.at(key), float(lo), float(hi)));
}

Point point(const Json& a, const char* key) {
    const auto& v = a.at(key);
    if (!v.is_array() || v.size()!=3) throw std::invalid_argument("Expected [x,y,z]");
    Point p;
    for (unsigned i=0;i<3;++i) p[i] = number(v[i],-1.e6f,1.e6f);
    return p;
}

uint64_t idOf(const Json& a) {
    const auto& id = a.at("id");
    if (id.is_number_unsigned() && id.get<uint64_t>()) return id.get<uint64_t>();
    const auto text = id.get<std::string>();
    uint64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data()+text.size(), value);
    if (!value || result.ec!=std::errc{} || result.ptr!=text.data()+text.size())
        throw std::invalid_argument("Expected positive decimal ID");
    return value;
}

WorldBounds boxOf(const Json& a) {
    const Point lo=point(a,"min"), hi=point(a,"max");
    for (int i=0;i<3;++i) if (!(lo[i]<hi[i])) throw std::invalid_argument("Invalid box");
    return {xyz(lo),xyz(hi)};
}

void includePoint(WorldBounds& box, XMFLOAT3 p) {
    using namespace DirectX;
    if (box.isEmpty()) { box={p,p}; return; }
    XMStoreFloat3(&box.min,XMVectorMin(XMLoadFloat3(&box.min),XMLoadFloat3(&p)));
    XMStoreFloat3(&box.max,XMVectorMax(XMLoadFloat3(&box.max),XMLoadFloat3(&p)));
}

// Keep static instances separate from the density field. Transform all eight
// corners of the loaded mesh, including rotations and negative scale.
WorldBounds entityBox(EditorScene& scene, entt::entity e) {
    using namespace DirectX;
    const auto& r=scene.registry();
    if (!r.valid(e)) return {};
    if (r.all_of<core::VoxelNodeComponent>(e))
        return scene.csgTree().solidBounds(scene.uuidOf(e));
    const auto* tf=r.try_get<core::transform>(e);
    const auto* mesh=r.try_get<core::MeshComponent>(e);
    if (!tf || !mesh || !mesh->indexCount) return {};
    WorldBounds box;
    const auto matrix=tf->getMatrix();
    for (int i=0;i<8;++i) {
        const auto corner=XMVectorSet((i&1)?mesh->aabbMax.x:mesh->aabbMin.x,
                                      (i&2)?mesh->aabbMax.y:mesh->aabbMin.y,
                                      (i&4)?mesh->aabbMax.z:mesh->aabbMin.z,1);
        XMFLOAT3 p;
        XMStoreFloat3(&p,XMVector3TransformCoord(corner,matrix));
        includePoint(box,p);
    }
    return box;
}

// Inspect the same first eight visible geology masks as the stack upload.
// A distribution override is a premultiplied painted contribution and its
// coverage. The GPU still evaluates slope, exterior and placement rules.
Json materialAt(const Json& a) {
    namespace pm = isolith::materials;
    const auto p=point(a,"position");
    const auto& stack=pm::current();
    auto& library=core::fields::library();
    Json layers=Json::array(), distributions=Json::array();
    auto assetName=[&](uint64_t id) {
        const auto* asset=pm::find(stack,id);
        return asset ? asset->name : std::string{};
    };
    float total=0;
    for (const auto& layer:stack.layers) {
        if (layers.size()>=pm::maxLayers) break;
        if (!layer.enabled || layer.weight<=0 || !layer.field) continue;
        const auto d=library.get(layer.field);
        if (!d.id || !d.visible || layer.channel>=unsigned(core::fields::channels(d.role))) continue;
        const auto mask=library.sample(layer.field,p)[layer.channel];
        const auto weight=(layer.invert ? 1-mask : mask)*layer.weight;
        total+=weight;
        layers.push_back({{"id",std::to_string(layer.id)},{"asset",assetName(layer.asset)},
                          {"field",std::to_string(layer.field)},{"weight",weight}});
    }
    for (auto& layer:layers)
        layer["weight"]=layer.at("weight").get<float>()/(std::max)(1.f,total);
    const auto offset=a.contains("offset") ? option(a,"offset",0,1024) : 0;
    const auto limit=a.contains("limit") ? option(a,"limit",1,32) : 8;
    for (size_t i=offset;i<stack.distributions.size() && i<size_t(offset+limit);++i) {
        const auto& row=stack.distributions[i];
        Json entry={{"id",std::to_string(row.id)},{"name",row.name},{"enabled",row.enabled},
                    {"exterior",row.exterior},{"weight",row.weight},{"override",row.densityOverride}};
        if (row.field) {
            const auto d=library.get(row.field);
            entry["field"]=std::to_string(row.field);
            if (d.id && d.visible && row.channel<unsigned(core::fields::channels(d.role))) {
                const auto values=library.sample(row.field,p);
                entry["mask"]=row.invert ? 1-values[row.channel] : values[row.channel];
                if (row.densityOverride) entry["coverage"]=values[1];
            }
        }
        distributions.push_back(std::move(entry));
    }
    return {{"layers",layers},{"fallback",assetName(stack.fallback)},{"fallbackWeight",(std::max)(0.f,1-total)},
            {"voxelPlacement",stack.voxelPlacement},{"distributions",distributions},
            {"distributionCount",stack.distributions.size()}};
}

Json semantic(EditorScene& scene, const Json& a) {
    const auto op=a.at("op").get<std::string>();
    if (op=="material") return materialAt(a);
    if (op=="field") {
        auto& library=core::fields::library();
        auto id=idOf(a);
        auto desc=library.get(id);
        if (!desc.id) throw std::invalid_argument("No such field");
        return {{"value",library.sample(id,point(a,"position"))},{"name",desc.name},{"pitch",desc.pitch()}};
    }
    if (op!="bounds" && op!="nearby" && op!="overlap") return nullptr;
    scene.refreshCsgTree();
    if (op=="bounds") {
        const auto box=entityBox(scene,scene.findByUUID(idOf(a)));
        if (box.isEmpty()) throw std::runtime_error("No loaded geometry for ID");
        return {{"min",coords(box.min)},{"max",coords(box.max)}};
    }
    const auto offset=a.contains("offset") ? option(a,"offset",0,1000000) : 0;
    const auto limit=a.contains("limit") ? option(a,"limit",1,128) : 32;
    const auto area=op=="overlap" ? boxOf(a) : WorldBounds{};
    const auto center=op=="nearby" ? point(a,"position") : Point{};
    const float radius=op=="nearby" ? number(a.at("radius"),0,1.e5f) : 0.f;
    std::vector<std::pair<float,uint64_t>> hits;
    for (const auto e:scene.registry().view<core::UUIDComponent>()) {
        const auto box=entityBox(scene,e);
        if (box.isEmpty()) continue;
        float d2=0;
        if (op=="overlap") {
            if (!boundsOverlap(box,area)) continue;
        } else {
            auto lo=coords(box.min), hi=coords(box.max);
            for (int i=0;i<3;++i) {
                const auto d=center[i]-std::clamp(center[i],lo[i],hi[i]);
                d2+=d*d;
            }
            if (d2>radius*radius) continue;
        }
        hits.emplace_back(d2,scene.uuidOf(e));
    }
    std::sort(hits.begin(),hits.end());
    Json items=Json::array();
    const auto end=(std::min)(hits.size(),size_t(offset+limit));
    for (size_t i=offset;i<end;++i) {
        const auto [distance,id]=hits[i];
        Json item={{"id",std::to_string(id)},{"name",scene.displayName(scene.findByUUID(id))}};
        if (op=="nearby") item["distance"]=std::sqrt(distance);
        items.push_back(std::move(item));
    }
    return {{"items",items},{"total",hits.size()}};
}

Json terrain(const Json& a, const VoxelEditGrid& grid, const TerrainSampler& sample) {
    const auto op=a.at("op").get<std::string>();
    if (op=="density") {
        const auto p=point(a,"position");
        auto index=[&](float v,float o,unsigned count) {
            double i=std::round((double(v)-o)/grid.pitch);
            if (!(i>=0 && i<double(count)*32)) throw std::invalid_argument("Outside voxel grid");
            return int(i);
        };
        const auto x=index(p[0],grid.originX,grid.x), y=index(p[1],grid.originY,grid.y),
                   z=index(p[2],grid.originZ,grid.z);
        std::array<uint8_t,VoxelDataProvider::pageBytes> page;
        if (!sample({0,x/32,y/32,z/32},page.data())) throw std::runtime_error("Density unavailable");
        const int density=page[x%32+32*(z%32)+1024*(y%32)];
        return {{"density",density},{"solid",density>127},{"pitch",grid.pitch},
                {"position",{grid.originX+x*grid.pitch,grid.originY+y*grid.pitch,grid.originZ+z*grid.pitch}}};
    }

    const auto p=point(a,"origin");
    const auto range=a.contains("distance") ? number(a.at("distance"),.001f,10000) : 100.f;
    auto cast=[&](Point direction) -> Json {
        if (direction==Point{}) throw std::invalid_argument("Direction cannot be zero");
        TerrainHit hit{};
        const auto result=raycastTerrain(grid,sample,{p[0],p[1],p[2]},
            {direction[0],direction[1],direction[2]},range,hit,true);
        if (result==TerrainRay::Pending) throw std::runtime_error("Surface pending, retry query");
        if (result==TerrainRay::Miss) return {{"hit",false}};
        return {{"hit",true},{"position",coords(hit.point)},{"normal",coords(hit.normal)},{"distance",hit.distance}};
    };
    if (op=="raycast") return cast(point(a,"direction"));
    if (op=="height") return cast({0,-1,0});
    if (op=="clearance") {
        auto floor=cast({0,-1,0}), ceiling=cast({0,1,0});
        Json out={{"floor",floor},{"ceiling",ceiling}};
        if (floor["hit"]==true && ceiling["hit"]==true)
            out["height"]=floor["distance"].get<float>()+ceiling["distance"].get<float>();
        return out;
    }
    if (op=="nearest") {
        const auto maximum=nearestTerrainPitches*grid.pitch;
        const auto radius=a.contains("distance") ? range : maximum;
        if (radius>maximum) throw std::invalid_argument("Nearest radius exceeds 32 voxel pitches");
        TerrainHit hit{};
        const auto result=nearestTerrain(grid,sample,{p[0],p[1],p[2]},radius,hit);
        if (result==TerrainRay::Pending) throw std::runtime_error("Surface pending, retry query");
        if (result==TerrainRay::Miss) return {{"hit",false},{"radius",radius}};
        return {{"hit",true},{"position",coords(hit.point)},{"normal",coords(hit.normal)},
                {"distance",hit.distance},{"radius",radius}};
    }
    throw std::invalid_argument("Unknown query operation");
}

Json resultOf(Json results, bool batch) {
    Json out=batch ? Json{{"results",std::move(results)}} : std::move(results.at(0));
    out["ok"]=true;
    return out;
}

Json deferred() { return {{"deferred",true}}; }
} // namespace

struct McpSpatialState {
    uint64_t queryTicket=0, captureTicket=0, serial=0, revision=0;
    SceneEdits source;
    std::atomic<bool> cancel{false};
    std::future<Json> work;
    std::future<void> capture;
    std::string path;
    ~McpSpatialState() { cancel.store(true); }
};

namespace {
// Scene-owned lighting participates in the same history as other edits.
// Camera position, viewport diagnostics and preferences remain session-only.
class LightingChange final : public IEditorCommand {
    LightingSettings before, after;
    bool write(CommandContext& ctx, LightingSettings s) {
        if (!ctx.scene) return false;
        auto& world=ctx.scene->registry().ctx();
        if (auto* current=world.find<LightingSettings>()) {
            s.cine.diagnostic=current->cine.diagnostic;
            s.view=current->view;
        }
        world.insert_or_assign(s);
        ctx.scene->markDirty();
        return true;
    }
public:
    LightingChange(const LightingSettings& a,const LightingSettings& b) : before(a),after(b) {}
    const char* name() const override { return "Change scene lighting"; }
    bool apply(CommandContext& ctx) override { return write(ctx,after); }
    bool revert(CommandContext& ctx) override { return write(ctx,before); }
};

void setCamera(EditorCamera& camera, EditorScene& scene, const Json& a, bool frame) {
    using namespace DirectX;
    if (a.contains("fov"))
        camera.setLens(XMConvertToRadians(number(a.at("fov"),5.01f,169.99f)),
                       camera.getNearPlane(),camera.getFarPlane());
    if (frame) {
        if (a.contains("id")) {
            XMFLOAT3 center;
            float radius;
            if (!scene.boundingSphere(scene.findByUUID(idOf(a)),center,radius))
                throw std::invalid_argument("No frameable geometry for ID");
            camera.focusOn(center,radius);
        } else {
            WorldBounds box;
            scene.refreshCsgTree();
            for (auto id:scene.selectedIds()) {
                auto bounds=entityBox(scene,scene.findByUUID(id));
                if (!bounds.isEmpty()) {
                    includePoint(box,bounds.min);
                    includePoint(box,bounds.max);
                }
            }
            if (box.isEmpty()) throw std::invalid_argument("No frameable selection");
            XMFLOAT3 center;
            XMStoreFloat3(&center,XMVectorLerp(XMLoadFloat3(&box.min),XMLoadFloat3(&box.max),.5f));
            camera.focusOn(center,.5f*boundsDiagonal(box));
        }
        return;
    }
    const auto eye=a.contains("position") ? xyz(point(a,"position")) : camera.getPosition();
    float yaw=camera.getYaw(), pitch=camera.getPitch(), distance=camera.getFocusDistance();
    if (a.contains("target") || a.contains("id")) {
        if ((a.contains("target") && a.contains("id")) || a.contains("yaw") || a.contains("pitch"))
            throw std::invalid_argument("Specify either target, id or yaw/pitch");
        XMFLOAT3 target;
        float radius;
        if (a.contains("target")) target=xyz(point(a,"target"));
        else if (!scene.boundingSphere(scene.findByUUID(idOf(a)),target,radius))
            throw std::invalid_argument("Unknown target ID");
        const auto dx=target.x-eye.x, dy=target.y-eye.y, dz=target.z-eye.z;
        distance=std::sqrt(dx*dx+dy*dy+dz*dz);
        if (distance<.0001f) throw std::invalid_argument("Target coincides with eye");
        yaw=std::atan2(dx,dz);
        pitch=std::atan2(-dy,std::sqrt(dx*dx+dz*dz));
    } else {
        if (a.contains("yaw")) yaw=XMConvertToRadians(number(a.at("yaw"),-360,360));
        if (a.contains("pitch")) pitch=XMConvertToRadians(number(a.at("pitch"),-90,90));
    }
    camera.setPose(eye,yaw,pitch,distance);
}

Json viewState(const EditorCamera& camera, const LightingSettings& s, const EditorRenderer& renderer) {
    const auto& overlay=core::fields::overlay();
    return {{"ok",true},{"position",coords(camera.getPosition())},{"target",coords(camera.getPivot())},
            {"yaw",DirectX::XMConvertToDegrees(camera.getYaw())},{"pitch",DirectX::XMConvertToDegrees(camera.getPitch())},
            {"fov",DirectX::XMConvertToDegrees(camera.getFovY())},{"quality",s.cine.quality},
            {"cameraLight",gCameraLight.mode},{"lightingView",s.view},{"diagnostic",s.cine.diagnostic},
            {"exposure",s.exposure},{"simplified",wave6::settings.simplifiedLighting()},
            {"section",{{"enabled",overlay.clips()},{"axis",overlay.axis},{"plane",overlay.plane},
                        {"positive",overlay.keepPositive}}},
            {"isolation",{{"enabled",overlay.box.enabled},{"min",overlay.box.bounds.lo},
                          {"max",overlay.box.bounds.hi},{"inverted",overlay.box.inverted}}},
            {"width",renderer.getSceneWidth()},{"height",renderer.getSceneHeight()}};
}

Json spatialSchema() {
    Json looks=Json::object(), modes=Json::array();
    for (unsigned i=0;i<=unsigned(renderer::ViewportRenderMode::Depth);++i)
        modes.push_back(renderer::kViewportRenderModeNames[i]);
    for (unsigned i=0;i<std::size(lighting::looks);++i) looks[std::to_string(i+1)]=lighting::looks[i];
    return {{"ok",true},{"units","world XYZ metres, Y up, degrees (yaw +Z to +X, pitch down)"},
        {"view",{{"get",true},{"frame","id? or selection"},{"capture","name, width? 32..8192 max, returns PNG path"},
                 {"set",{{"pose","position?, target? | id? | yaw? pitch?, fov? 5.01..169.99"},
                         {"contact","bool, session only"},{"flySpeed","0.05..500 m/s"},
                         {"look",looks},{"cameraLight",{"off","fill","flashlight","auto"}},
                         {"simplified","boolean"},{"quality","0..3"},{"exposure","-8..8 EV"},
                         {"lightingView","0..12"},{"diagnostic","0..8"},
                         {"mode",modes},
                         {"section","null | {axis:0..2, plane, positive?}"},
                         {"isolation","null | {min, max, inverted?}"}}}}},
        {"query",{{"raycast","origin direction distance?"},{"height","origin distance? (-Y)"},
                  {"clearance","origin distance? (+/-Y from air)"},{"nearest","origin distance? (maximum 32 voxel pitches)"},
                  {"density","position -> closest LOD0 sample, solid above 127"},{"field","id position"},
                  {"material","position offset? limit?"},{"bounds","id"},{"nearby","position radius offset? limit?"},{"overlap","min max offset? limit?"},
                  {"batch","queries[1..128], ordered, no nesting"}}},
        {"status",{{"get",true},{"wait","frame?, revision?, assets?, terrain? (minimum frame/revision)"}}}};
}

void frameMetrics(Json& out) {
    std::vector<core::ProfileFrameSummary> frames;
    core::Profiler::get().copySummaries(frames);
    for (auto it=frames.rbegin();it!=frames.rend();++it) {
        if (!it->valid || it->cpuMs<=0) continue;
        if (!out.contains("cpuMs")) {
            out["cpuMs"]=it->cpuMs;
            out["cpuFrame"]=it->index;
        }
        if (it->gpuGraphicsMs>0) {
            out["gpuMs"]=it->gpuGraphicsMs;
            out["gpuFrame"]=it->index;
            break;
        }
    }
}

void memoryMetrics(Json& out, const Dx12EditorWorld& world) {
    PROCESS_MEMORY_COUNTERS_EX memory{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),sizeof(memory))) {
        out["workingSetBytes"]=memory.WorkingSetSize;
        out["privateBytes"]=memory.PrivateUsage;
    }
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (world.memoryUsage(DXGI_MEMORY_SEGMENT_GROUP_LOCAL,info))
        out["gpuLocalBytes"]=info.CurrentUsage;
    if (world.memoryUsage(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,info))
        out["gpuNonlocalBytes"]=info.CurrentUsage;
}
} // namespace

Json McpDispatcher::spatial(const std::string& tool, const Json& a, uint64_t ticket) {
    if (tool=="inspect") return spatialSchema();
    if (!spatialState) spatialState=std::make_shared<McpSpatialState>();
    auto& state=*spatialState;
    auto& scene=app.scene;
    auto& renderer=app.renderer;
    const auto op=a.value("op",std::string{"get"});
    constexpr auto poll=std::chrono::seconds(0);
    if (state.work.valid() && ticket!=state.queryTicket) {
        // A timed-out or disconnected client no longer owns the worker.
        state.cancel.store(true);
        if (state.work.wait_for(poll)==std::future_status::ready) {
            state.work=std::future<Json>{};
            state.source.reset();
        }
    }

    if (tool=="status") {
        const auto& g=app.voxelWorld.geometryStats();
        const auto rev=scene.editVersion();
        const auto assets=renderer.getAssets()->loadProgress();
        const bool loading=!assets.idle() || scene.hasPendingAssets();
        const bool baking=app.voxelWorld.voxelizeRunning();
        const bool editing=app.terrainPanel.busy() || !app.voxelWorld.snapshotReady();
        const bool ready=app.bootStage==BootStage::Ready && !scene.fileBusy() && !renderer.isDeviceLost();
        if (op=="wait") {
            for (auto key:{"frame","revision"}) {
                if (a.contains(key) && !a.at(key).is_number_unsigned() &&
                    (!a.at(key).is_number_integer() || a.at(key).get<int64_t>()<0))
                    throw std::invalid_argument("Expected nonnegative integer frame or revision");
            }
            if (!ready || g.frame<a.value("frame",uint64_t{}) || rev<a.value("revision",uint64_t{}) ||
                (a.value("assets",false) && loading) || (a.value("terrain",false) && (editing || baking)))
                return deferred();
        } else if (op!="get") throw std::invalid_argument("Unknown status operation");
        Json out={{"ok",true},{"ready",ready},{"frame",g.frame},{"revision",rev},{"fileBusy",scene.fileBusy()},
                  {"terrainBusy",editing},{"voxelizing",baking},{"assetBusy",loading},{"imports",assets.inFlight},
                  {"captureBusy",state.capture.valid() && state.capture.wait_for(poll)!=std::future_status::ready},
                  {"queryBusy",state.work.valid()},{"geometry",{{"dirty",g.dirty},{"deferred",g.refreshDeferred},
                     {"admitted",g.admitted},{"uncovered",g.uncovered},{"resident",g.resident}}},
                  {"materialPending",wave6::settings.pending},{"vegetation",wave6::settings.vegetation}};
        if (!scene.diagnostic().empty()) out["diagnostic"]=scene.diagnostic();
        if (auto source=editsOf(scene.registry())) {
            const auto stats=source->terrain().stats();
            out["terrainRevision"]=source->contentGeneration();
            out["terrainQueue"]=stats.queueDepth;
            out["terrainErrors"]=stats.errors;
        }
        frameMetrics(out);
        memoryMetrics(out,app.voxelWorld);
        return out;
    }

    if (tool=="query") {
        if (state.work.valid()) {
            if (state.queryTicket!=ticket || state.work.wait_for(poll)!=std::future_status::ready)
                return deferred();
            const auto source=std::move(state.source);
            Json reply=state.work.get();
            if (scene.fileBusy() || state.serial!=scene.editVersion() || editsOf(scene.registry())!=source ||
                state.revision!=source->contentGeneration())
                throw std::runtime_error("Scene changed during query, retry");
            return reply;
        }
        const bool batch=op=="batch";
        auto queries=batch ? a.at("queries") : Json::array({a});
        if (!queries.is_array() || queries.empty() || queries.size()>128)
            throw std::invalid_argument("Expected 1..128 queries");
        auto results=Json::array();
        bool needsTerrain=false;
        for (const auto& query:queries) {
            results.push_back(semantic(scene,query));
            needsTerrain|=results.back().is_null();
        }
        if (!needsTerrain) return resultOf(std::move(results),batch);
        const auto source=editsOf(scene.registry());
        if (!source || scene.fileBusy() || !app.voxelWorld.snapshotReady() || app.terrainPanel.busy())
            throw std::runtime_error("Surface unavailable during edits, retry");
        const auto grid=source->terrain().grid();
        auto sample=TerrainPanel::cacheSurface(scene,app.terrainSampler(true));
        if (!sample || !(grid.pitch>0)) throw std::runtime_error("Surface sampler unavailable");
        state.queryTicket=ticket;
        state.source=source;
        state.serial=scene.editVersion();
        state.revision=source->contentGeneration();
        state.cancel.store(false);
        state.work=std::async(std::launch::async,
            [sample=std::move(sample),cancel=&state.cancel,grid,batch,
             queries=std::move(queries),results=std::move(results)]() mutable {
                compute::svo::TerrainSampler guarded=[&](compute::svo::VoxelChunkKey key, uint8_t* bytes) {
                    return !cancel->load() && sample(key,bytes);
                };
                for (size_t i=0;i<queries.size();++i)
                    if (results[i].is_null()) results[i]=terrain(queries[i],grid,guarded);
                return resultOf(std::move(results),batch);
            });
        return deferred();
    }
    if (tool!="view") throw std::invalid_argument("Unknown spatial tool");
    if (op=="capture") {
        if (state.capture.valid() && state.captureTicket==ticket) {
            if (state.capture.wait_for(poll)!=std::future_status::ready) return deferred();
            state.capture.get();
            return {{"ok",true},{"path",state.path}};
        }
        if (state.capture.valid() && state.capture.wait_for(poll)!=std::future_status::ready)
            return deferred();
        auto name=a.at("name").get<std::string>();
        if (name.empty() || name.size()>64 ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)
            throw std::invalid_argument("Invalid capture name");
        const auto width=a.contains("width") ? option(a,"width",32,8192) : 0;
        const auto dir=std::filesystem::absolute("captures");
        std::filesystem::create_directories(dir);
        const auto base=name+"-"+std::to_string(GetCurrentProcessId())+"-"+std::to_string(ticket);
        auto path=dir/(base+".png");
        for (unsigned suffix=1; std::filesystem::exists(path); ++suffix)
            path=dir/(base+"-"+std::to_string(suffix)+".png");
        state.path=path.string();
        state.captureTicket=ticket;
        state.capture=renderer.captureViewport(state.path,width);
        return deferred();
    }
    auto& context=scene.registry().ctx();
    const auto* stored=context.find<LightingSettings>();
    auto settings=stored ? *stored : LightingSettings{};
    auto& viewport=app.editorUI.viewportControls();
    if (op=="set" || op=="frame") {
        // Stage every option before mutating session or scene state.
        auto camera=app.camera;
        setCamera(camera,scene,a,op=="frame");
        const bool contact=a.value("contact",app.contact.active());
        if (a.contains("flySpeed"))
            camera.setFlySpeed(number(a.at("flySpeed"),.05f,500.f));
        auto light=gCameraLight;
        auto overlay=core::fields::overlay();
        auto mode=viewport.renderMode();
        auto simplified=wave6::settings.editorEvaluation;
        if (a.contains("look")) lighting::applyLook(settings,light,option(a,"look",1,9));
        if (a.contains("quality")) lighting::applyQuality(settings,option(a,"quality",0,3));
        if (a.contains("cameraLight")) light.mode=option(a,"cameraLight",0,3);
        if (a.contains("exposure")) {
            settings.exposure=number(a.at("exposure"),-8,8);
            settings.cine.autoExposure=false;
        }
        if (a.contains("mode")) mode=static_cast<renderer::ViewportRenderMode>(
            option(a,"mode",0,int(renderer::ViewportRenderMode::Depth)));
        if (a.contains("diagnostic")) {
            settings.cine.diagnostic=option(a,"diagnostic",0,8);
            settings.view=0;
        }
        if (a.contains("lightingView")) {
            if (a.contains("diagnostic")) throw std::invalid_argument("Choose one diagnostic lane");
            settings.view=option(a,"lightingView",0,12);
            settings.cine.diagnostic=0;
        }
        if (a.contains("simplified")) simplified=a.at("simplified").get<bool>();
        if (a.contains("section")) {
            const auto& section=a.at("section");
            overlay.section=!section.is_null();
            if (overlay.section) {
                overlay.axis=option(section,"axis",0,2);
                overlay.plane=number(section.at("plane"),-1.e6f,1.e6f);
                overlay.keepPositive=section.value("positive",true);
                overlay.fieldOnly=false;
            }
        }
        if (a.contains("isolation")) {
            const auto& box=a.at("isolation");
            overlay.box.enabled=!box.is_null();
            if (overlay.box.enabled) {
                const auto bounds=boxOf(box);
                overlay.box.bounds={coords(bounds.min),coords(bounds.max)};
                overlay.box.inverted=box.value("inverted",false);
            }
        }
        const bool changed=a.contains("look") || a.contains("quality") || a.contains("exposure");
        if (changed) {
            if (scene.fileBusy()) throw std::runtime_error("Scene busy");
            app.undoHistory.recordApplied(std::make_unique<LightingChange>(stored ? *stored : LightingSettings{},settings));
            scene.markDirty();
        }
        if (changed || a.contains("diagnostic") || a.contains("lightingView"))
            context.insert_or_assign(settings);
        app.camera=camera;
        if (contact!=app.contact.active()) app.contact.toggle(false);
        gCameraLight=light;
        viewport.setRenderMode(mode);
        core::fields::overlay()=overlay;
        wave6::settings.editorEvaluation=simplified;
    } else if (op!="get") throw std::invalid_argument("Unknown view operation");
    auto result=viewState(app.camera,settings,renderer);
    result["mode"]=int(viewport.renderMode());
    result["contact"]=app.contact.active();
    result["flySpeed"]=app.camera.getFlySpeed();
    return result;
}
} // namespace editor
