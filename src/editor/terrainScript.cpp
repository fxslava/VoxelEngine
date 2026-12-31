#include "core/vgTrace.h"
#include "core/fields.h"
#include "editor/terrainScript.h"
#ifdef VOXEL_DX12_ONLY
#include "editor/geometryTest.h"
#endif
#include "editor/brushAlphas.h"
#include "compute/svo/brushInfluence.h"
#include "editor/editorScene.h"
#include "editor/panels/sceneHierarchy.h"
#include "editor/commands/editorUndo.h"
#include "scene/transform.h"
#include "scene/lightingJson.h"
#include "editor/input/cinematicPresets.h"
#include "editor/sceneEdits.h"
#include "core/logger.h"
#include "material/contract.h"
#include "material/proceduralAssets.h"
#include "core/debugVariable.h"
extern core::DebugVariable g_taaEnabled;
#include <fstream>
#include <cstring>
#include <map>
#include <nlohmann/json.hpp>

namespace editor {
using namespace compute::svo;
using Json=nlohmann::json;
struct TerrainScript::Commands { Json list; bool traceLighting=false; };
namespace {
TerrainPoint point(const Json& p) {
    auto v=p.get<std::array<float,3>>();
    for (auto x:v) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite point");
    return {v[0],v[1],v[2]};
}

// Offline validation only. Query the same live, composed L0 lattice and
// two-sided marching-cubes surface as the terrain authoring tools.
bool auditCamera(const Json& action, const VoxelEditGrid& grid, const TerrainSampler& source,
                 TerrainProgress& progress) {
    using Coord = std::array<int,3>;
    using Position = std::array<double,3>;
    using Brick = std::array<uint8_t,32768>;
    if (!source || !(grid.pitch>0) || !grid.x || !grid.y || !grid.z)
        throw std::runtime_error("Missing camera audit grid or sampler");
    std::map<Coord,Brick> cache;
    auto brick = [&](VoxelChunkKey key) -> const Brick& {
        if (key.lod || unsigned(key.x)>=grid.x || unsigned(key.y)>=grid.y || unsigned(key.z)>=grid.z)
            throw std::runtime_error("Camera audit outside composed grid");
        const Coord k{key.x,key.y,key.z};
        if (auto it=cache.find(k); it!=cache.end()) return it->second;
        if (cache.size()>=4096) cache.clear();
        auto& bytes=cache[k];
        if (!source(key,bytes.data())) throw std::runtime_error("Camera audit density unavailable");
        return bytes;
    };
    TerrainSampler sample=[&](VoxelChunkKey k,uint8_t* out) {
        std::memcpy(out,brick(k).data(),32768);
        return true;
    };
    auto density = [&](int x,int y,int z) {
        return int(brick({0,x/32,y/32,z/32})[x%32+32*(z%32)+1024*(y%32)]);
    };
    const Position origin{grid.originX,grid.originY,grid.originZ};
    const Coord size{int(grid.x*32),int(grid.y*32),int(grid.z*32)};
    const auto& radii=action.at("radii");
    const auto& eyes=action.at("eyes");
    if (!eyes.is_array() || eyes.empty() || eyes.size()>4096 || !radii.is_array() || radii.size()!=eyes.size())
        throw std::invalid_argument("Invalid camera path");
    TerrainPoint prev=point(eyes.front());
    unsigned frame=0;
    for (const auto& value:eyes) {
        if (progress.cancel) return false;
        const auto eye=point(value);
        const double radius=radii.at(frame).get<double>();
        if (!(radius>=.1 && radius<=5)) throw std::invalid_argument("Invalid camera radius");
        auto lattice = [&](TerrainPoint world) {
            Position p{world.x,world.y,world.z};
            for (int i=0;i<3;++i) {
                p[i]=(p[i]-origin[i])/grid.pitch;
                if (!(p[i]>=radius/grid.pitch && p[i]+radius/grid.pitch<size[i]-1))
                    throw std::runtime_error("Camera footprint outside density grid");
            }
            return p;
        };
        auto a=lattice(prev),b=lattice(eye);
        auto valueAt = [&](const Position& p) {
            double sum=0;
            for (int mask=0;mask<8;++mask) {
                Coord cell{};
                double wt=1;
                for (int j=0;j<3;++j) {
                    const int bit=(mask>>j)&1;
                    cell[j]=int(p[j])+bit;
                    const double f=p[j]-int(p[j]);
                    wt*=bit?f:1-f;
                }
                sum+=density(cell[0],cell[1],cell[2])*wt;
            }
            return sum;
        };
        auto ray = [&](TerrainPoint start,TerrainPoint dir,float length,bool cap) -> Json {
            TerrainHit hit{};
            TerrainSegment limits{0,length};
            if (cap) limits.entry={0,1,0};
            const auto result=raycastTerrainSegment(grid,sample,start,dir,limits,hit,false);
            if (result==TerrainRay::Pending) throw std::runtime_error("Camera audit ray pending");
            if (result==TerrainRay::Hit) return hit.distance;
            return nullptr;
        };
        TerrainPoint delta{eye.x-prev.x,eye.y-prev.y,eye.z-prev.z};
        const float length=std::sqrt(delta.x*delta.x+delta.y*delta.y+delta.z*delta.z);
        Json row={{"frame",++frame},{"x",eye.x},{"y",eye.y},{"z",eye.z},
                  {"pitch",grid.pitch},{"radius",radius},{"step_m",length},
                  {"density",valueAt(b)},{"down_m",ray(eye,{0,-1,0},1024,false)},
                  {"up_m",ray(eye,{0,1,0},1024,false)}};
        // A terrain column can have multiple surfaces. Top height is a
        // diagnostic only. Solid classification and clearance use the local
        // composed field, allowing valid voids beneath an overhang.
        const float top=grid.originY+float(size[1])*grid.pitch;
        const auto topHit=ray({eye.x,top,eye.z},{0,-1,0},float(size[1])*grid.pitch,false);
        row["top_y"]=topHit.is_null()?Json(nullptr):Json(top-topHit.get<float>());
        auto capped=ray(eye,{0,-1,0},grid.pitch,true);
        row["inside"]=!capped.is_null() && capped.get<float>()==0;
        row["crossing_m"]=length>0 ? ray(prev,delta,length,false) : Json(nullptr);
        // Bound each half-voxel subsegment by its expanded axis-aligned box.
        // Every cell intersected by the swept sphere must have all vertices
        // in air. A mixed cell is conservatively flagged even on its air side.
        const int steps=(std::max)(1,int(std::ceil(2.*length/grid.pitch)));
        double peak=0;
        int corner=0;
        Position last=a;
        for (int k=1;k<=steps;++k) {
            Coord lo{},hi{};
            Position pos{};
            for (int j=0;j<3;++j) {
                pos[j]=k==steps ? b[j] : a[j]+(b[j]-a[j])*k/steps;
                lo[j]=int(std::floor((std::min)(last[j],pos[j])-radius/grid.pitch));
                hi[j]=int(std::floor((std::max)(last[j],pos[j])+radius/grid.pitch))+1;
            }
            // Visit each intersected brick once per subsegment. Scanning
            // contiguous XZY spans avoids a map lookup per vertex at 5 m.
            for (int cy=lo[1]/32;cy<=hi[1]/32;++cy)
                for (int cz=lo[2]/32;cz<=hi[2]/32;++cz)
                    for (int cx=lo[0]/32;cx<=hi[0]/32;++cx) {
                        const auto& data=brick({0,cx,cy,cz});
                        const int begin=(std::max)(0,lo[0]-32*cx);
                        const int end=(std::min)(31,hi[0]-32*cx);
                        for (int y=(std::max)(0,lo[1]-32*cy);y<=(std::min)(31,hi[1]-32*cy);++y)
                            for (int z=(std::max)(0,lo[2]-32*cz);z<=(std::min)(31,hi[2]-32*cz);++z) {
                                auto offset=1024*y+32*z;
                                for (int x=begin;x<=end;++x)
                                    corner=(std::max)(corner,int(data[offset+x]));
                            }
                    }
            peak=(std::max)(peak,valueAt(pos));
            last=pos;
        }
        row["substeps"]=steps;
        row["peak_density"]=peak;
        row["max_corner"]=corner;
        row["clear"]=corner<=127 && row["crossing_m"].is_null() && !row["inside"].get<bool>();
        LOG_INFO("[CameraAudit] {} {}",action.at("label").get<std::string>(),row.dump());
        prev=eye;
    }
    return true;
}

bool execute(const Json& a, TerrainStore& store, TerrainProgress& p,
             const TerrainSampler& sample, const TerrainDispatch& dispatch) {
    const auto op=a.at("op").get<std::string>();
    if (op=="cameraAudit") return auditCamera(a,store.grid(),sample,p);
    if (op=="undo") return store.undo();
    if (op=="redo") return store.redo();
    if (op=="remove") {
        auto tx=store.begin();
        return tx && tx->eraseLayer(a.at("layer").get<uint64_t>()) && tx->commit();
    }
    if (op=="import" || op=="projectTop") {
        TerrainImport o;
        if (!a.value("replace",false)) throw std::invalid_argument("Explicit replace required");
        if(op=="import") o.path=std::filesystem::u8path(a.at("path").get<std::string>());
#define FIELD(f) o.f=a.value(#f,o.f)
        FIELD(width); FIELD(height); FIELD(unsigned16); FIELD(bigEndian); FIELD(flipX); FIELD(flipZ);
        FIELD(transpose); FIELD(nearest); FIELD(centers); FIELD(x); FIELD(z); FIELD(bottom);
        FIELD(extentX); FIELD(extentZ); FIELD(offset); FIELD(scale); FIELD(layer); FIELD(order);
#undef FIELD
        o.op=TerrainOp(a.value("composition",0u));
        if(op=="projectTop") return projectTerrain(store,o,p,sample);
        return importTerrain(store,o,p);
    }
    if (op=="sample") {
        auto q=a.at("key").get<std::array<int,4>>();
        std::vector<uint8_t> bytes(32768);
        if (!sample || !sample({uint32_t(q[0]),q[1],q[2],q[3]},bytes.data())) return false;
        int value=bytes.at(a.at("index").get<size_t>());
        LOG_INFO("[TerrainSample] {} = {}",a.dump(),value);
        return value>=a.value("min",0) && value<=a.value("max",255);
    }
    if (op=="ray") {
        TerrainHit hit{};
        auto result=raycastTerrain(store.grid(),sample,point(a.at("origin")),point(a.at("direction")),
                                   a.value("far",10000.f),hit);
        LOG_INFO("[TerrainRay] {} result {} point {:.6f} {:.6f} {:.6f} distance {:.6f}",
                 a.dump(),int(result),hit.point.x,hit.point.y,hit.point.z,hit.distance);
        if(a.value("miss",false)) return result==TerrainRay::Miss;
        return result==TerrainRay::Hit && hit.distance>=a.value("min",0.f) && hit.distance<=a.value("max",FLT_MAX);
    }
    if (op!="height" && op!="voxel") throw std::invalid_argument("Unknown terrain command");
    const bool volume=op=="voxel";
    TerrainStroke stroke;
    stroke.dispatch=dispatch;
    stroke.layer=a.value("layer",volume?uint64_t(2):uint64_t(1));
    stroke.order=a.value("order",volume?1:0);
    static const std::vector<std::string> names={"raise","lower","smooth","flatten","level","noise","terrace",
                                                  "stamp","add","subtract","inflate","deflate","clayBuild"};
    for (const auto& d:a.at("dabs")) {
        TerrainDab b;
        auto it=std::find(names.begin(),names.end(),d.at("tool").get<std::string>());
        if(it==names.end() || stroke.dabs.size()>=65536) throw std::invalid_argument("Invalid brush or stroke length");
        b.tool=TerrainTool(it-names.begin());
        if(b.tool==TerrainTool::ClayBuild) {
            b.hardness=0;
            b.falloff=3;
        }
        b.center=point(d.at("center"));
        b.radius=d.value("radius",b.radius);
        b.strength=d.value("strength",b.strength);
        b.hardness=d.value("hardness",b.hardness);
        b.falloff=d.value("falloff",b.falloff);
        b.frequency=d.value("frequency",b.frequency);
        b.reference=d.value("reference",b.reference);
        b.invert=d.value("invert",false);
        b.square=d.value("square",false);
        auto& mask=b.projection;
        mask.alpha=builtinAlpha(d.value("alpha",0));
        mask.mapping.world=d.value("worldAlpha",false);
        mask.mapping.offset=d.value("alphaOffset",mask.mapping.offset);
        mask.rotation=d.value("rotation",0.f);
        mask.scale=d.value("scale",1.f);
        mask.depth=d.value("depth",1.f);
        mask.intensity=d.value("intensity",1.f);
        mask.inverted=d.value("invertAlpha",false);
        mask.ellipsoid=volume && d.value("ellipsoid",false);
        if(volume && mask.oriented() && d.contains("normal")) {
            BrushFrame frame;
            mask.alignment=BrushAlignment::Hit;
            if(!frame.align(mask,{b.center,point(d.at("normal"))},b.radius,store.grid(),sample))
                throw std::invalid_argument("Invalid brush normal");
        }
        stroke.dabs.push_back(b);
    }
    return volume ? sculptVoxel(store,stroke,sample,p) : sculptHeight(store,stroke,p);
}
}
void TerrainScript::shutdown() {
    if(progress) progress->cancel=true;
    if(job.valid()) job.wait();
}
bool TerrainScript::tick(const std::string& path, uint64_t frame, float (&eye)[3], EditorScene& scene, TerrainPanel::Factory factory,
                         TerrainDispatch dispatch, const std::function<void(const std::vector<uint64_t>&)>& bake, EditorUndo& history, SceneHierarchy& hierarchy) {
    if(!commands) {
        if(std::filesystem::file_size(path)>(8u<<20)) throw std::runtime_error("Script exceeds 8 MiB");
        commands=std::make_shared<Commands>();
        std::ifstream in(path);
        in>>commands->list;
        if(!commands->list.is_array()) throw std::invalid_argument("Expected a terrain command array");
    }
    if (commands->traceLighting) {
        // The script runs before render. Stats are the latest completed submission.
        const auto& s=gLightingStats;
        LOG_INFO("[LightingStats] {} {} {} {} {} {} {} {} {} {} {}",frame,
                 s.residentPages,s.activeProbes,s.invalidProbes,s.updates,s.atlasBytes,s.shadowBytes,
                 s.shadowMs,s.giMs,s.compositionMs,s.convergenceMs);
    }
    auto session=editsOf(scene.registry());
    if(!session) throw std::runtime_error("No terrain provider");
    if(job.valid()) {
        if(job.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return false;
        vgtrace::mark("Script completion seen",index);
        if(!job.get()) throw std::runtime_error("Terrain command "+std::to_string(index)+" failed: "+progress->message);
        if(session->contentGeneration()!=before) scene.markDirty();
        ++index;
    }
    if(index==commands->list.size()) return true;
    auto action=commands->list.at(index);
    const auto op=action.at("op").get<std::string>();
    if (frame < action.value("atFrame", uint64_t(0))) return false;
    if (op=="layer" || (op=="voxel" && action.value("baked",false))) {
        auto& store=session->terrain();
        uint64_t layer=0;
        int order=INT_MIN;
        for (auto& info:store.layerList()) if (info.settings.baked && info.order>=order) {
            layer=info.id;
            order=info.order;
        }
        if (!layer) throw std::invalid_argument("No baked layer");
        if (op=="layer") {
            auto props=store.layerSettings(layer);
            props.visible=action.value("visible",props.visible);
            props.locked=action.value("locked",props.locked);
            props.name=action.value("label",props.name);
            if (action.contains("order")) props.order=action.at("order").get<int>();
            if (!store.configureLayer(layer,props)) throw std::runtime_error("Layer edit failed");
            scene.markDirty();
            LOG_INFO("[LayerScript] {} visible {} locked {}",layer,props.visible,props.locked);
            return ++index==commands->list.size();
        }
        action["layer"]=layer;
        action["order"]=order;
    }
    if (op=="distribution") {
        // Match the layer, not its shared asset. Validate the entire new stack
        // before publication so malformed scripts leave the live scene alone.
        namespace pm=isolith::materials;
        auto stack=pm::current();
        const auto name=action.at("name").get<std::string>();
        pm::Assignment* layer=nullptr;
        for(auto& row:stack.distributions) if(row.name==name) {
            if(layer) throw std::invalid_argument("Ambiguous distribution layer "+name);
            layer=&row;
        }
        if(!layer) throw std::invalid_argument("Missing distribution layer "+name);
        auto range=[&](const char* key,float& lo,float& hi) {
            if(!action.contains(key)) return;
            const auto& values=action.at(key);
            if(!values.is_array() || values.size()!=2) throw std::invalid_argument("Invalid distribution range");
            lo=values.at(0).get<float>();
            hi=values.at(1).get<float>();
        };
        range("slope",layer->slopeMin,layer->slopeMax);
        range("elevation",layer->elevationMin,layer->elevationMax);
        range("scale",layer->scaleMin,layer->scaleMax);
        range("yaw",layer->yawMin,layer->yawMax);
        layer->surfaceAlignment=action.value("surfaceAlignment",layer->surfaceAlignment);
        layer->weight=action.value("density",layer->weight);
        stack.voxelPlacement=action.value("voxelPlacement",stack.voxelPlacement);
        pm::publish(std::move(stack));
        scene.markDirty();
        LOG_INFO("[ModelScript] distribution {} frame={}",name,frame);
        return ++index==commands->list.size();
    }
    if (op=="contactSelect") {
        scene.clearSelection();
        const auto label=action.value("name",std::string{});
        if(!label.empty()) {
            auto& registry=scene.registry();
            for(auto e:registry.view<core::ProceduralLayerComponent,core::NameComponent>()) {
                if(scene.displayName(e)!=label) continue;
                if(scene.hasSelection()) throw std::invalid_argument("Ambiguous contact selection");
                scene.select(e);
            }
            if(!scene.hasSelection()) throw std::invalid_argument("Missing contact selection");
        }
        LOG_INFO("[ContactSelect] frame={} name={}",frame,label);
        return ++index==commands->list.size();
    }
    if (op=="selectAt") {
        if (!picking) {
            hierarchy.selectAt(action.value("x",0.f),action.value("y",0.f),
                               action.value("toggle",false),action.value("cycle",false));
            if (!hierarchy.modelQuery.busy()) throw std::runtime_error("Viewport query rejected");
            picking=true;
            return false;
        }
        if (hierarchy.modelQuery.busy()) return false;
        picking=false;
        if (!scene.hasSelection()) throw std::runtime_error("Expected a visible procedural surface");
        const auto id=scene.uuidOf(scene.selection());
        const auto* parent=scene.csgTree().find(scene.csgTree().parentOf(id));
        if (!parent || scene.displayName(parent->entity)!=action.at("name").get<std::string>())
            throw std::runtime_error("Wrong selected layer");
        LOG_INFO("[ModelSelection] {} picked {}",index,scene.displayName(parent->entity));
        return ++index==commands->list.size();
    }
#ifdef VOXEL_DX12_ONLY
    if (op=="importSolid") {
        // Replay the same OBJ validation, Asset Manager registration and undoable
        // Placer commit used by the editor. The next save embeds the mesh.
        const auto source=std::filesystem::u8path(action.at("file").get<std::string>());
        const auto name=action.value("name",source.stem().u8string());
        const auto center=point(action.at("center"));
        geometry::MeshOptions options;
        options.solid=true;
        options.scale=action.value("scale",1.f);
        options.orient=action.value("orient",false);
        options.weld=action.value("weld",false);
        geometry::Mesh mesh;
        geometry::MeshReport report;
        if(!geometry::importObj(source,options,mesh,report)) throw std::runtime_error(report.error);
        auto& library=geometryLibrary(scene);
        const bool existed=bool(library.find(mesh.id));
        auto asset=library.add(std::move(mesh));
        core::transform pose;
        pose.position={center.x,center.y,center.z};
        if(instantiateGeometry(scene,history,asset->id,pose,core::VoxelBlendMode::Union,name)==entt::null) {
            if(!existed) library.assets.erase(asset->id);
            throw std::runtime_error("Unable to place Mesh Solid");
        }
        LOG_INFO("[ModelScript] importSolid {} id={} triangles={} frame={}",name,asset->id,report.triangles,frame);
        return ++index==commands->list.size();
    }
    if (op=="geometryMotion") {
        auto e=scene.selection();
        auto& world=scene.registry();
        if (!world.valid(e) || !world.all_of<core::VoxelMeshComponent>(e))
            throw std::runtime_error("Expected selected Mesh Solid");
        auto& pose=world.get<core::transform>(e);
        pose.position.x+=.125f;
        pose.rotation.y+=.015f;
        scene.markDirty();
        return ++index==commands->list.size();
    }
    if (op=="geometryTest") {
        geometryTest::run(scene,history,factory(true),action,eye,geometryDevice);
        previewGeometry = action.value("preview",false);
        return ++index==commands->list.size();
    }
#endif
    if (op=="isolation") {
        auto box=core::fields::overlay().box;
        box.enabled=action.value("enabled",true);
        box.inverted=action.value("inverted",box.inverted);
        if(box.enabled) {
            box.bounds.lo=action.value("min",box.bounds.lo);
            box.bounds.hi=action.value("max",box.bounds.hi);
            for(int i=0;i<3;++i) {
                const auto size=box.bounds.hi[i]-box.bounds.lo[i];
                if(!std::isfinite(size) || size<=0) throw std::invalid_argument("Invalid isolation bounds");
            }
        }
        core::fields::overlay().box=box;
        LOG_INFO("[IsolationScript] frame {} {}",frame,action.dump());
        return ++index==commands->list.size();
    }
    if (op=="fieldSave") {
        // Export only the live field library. Never replace a previous replay or scene.
        const auto output=std::filesystem::u8path(path).parent_path() / "painted";
        if(!std::filesystem::create_directory(output))
            throw std::runtime_error("Field replay destination already exists");
        auto& db=core::fields::library();
        if(!db.save(output / "fields.vvf")) throw std::runtime_error(db.error());
        LOG_INFO("[FieldScript] fieldSave frame {} {}",frame,output.string());
        return ++index==commands->list.size();
    }
    if (op=="fieldView" || op=="fieldDab" || op=="fieldProbe" || op=="fieldUndo" || op=="fieldRedo") {
        namespace vf=core::fields;
        auto& db=vf::library();
        auto& display=vf::overlay();
        auto& brush=vf::painter();
        if(op=="fieldUndo" || op=="fieldRedo") {
            if(!(op=="fieldUndo" ? brush.undo() : brush.redo())) throw std::runtime_error("No field history");
            scene.markDirty();
        } else {
            const auto name=action.at("field").get<std::string>();
            vf::Desc d;
            for(auto& row:db.list()) if(row.name==name) d=row;
            if(!d.id && op=="fieldDab" && action.contains("role")) {
                d.name=name;
                d.role=vf::Role(action.at("role").get<unsigned>());
                d.format=vf::Format(action.at("format").get<unsigned>());
                if(d.role==vf::Role::Vegetation) d.fallback[0]=.5f;
                d.id=db.create(d);
            }
            if(!d.id) throw std::invalid_argument("Unknown field "+name);
            if(op=="fieldProbe") {
                const auto p=action.at("center").get<vf::Point>();
                const float expected=action.at("expected").get<float>();
                if(d.role!=vf::Role::Scalar || !std::isfinite(p[0]) || !std::isfinite(p[1]) ||
                   !std::isfinite(p[2]) || !(expected>=0 && expected<=1))
                    throw std::invalid_argument("Invalid scalar field probe");
                const float found=db.sample(d.id,p)[0];
                LOG_INFO("[FieldProbe] {} frame {} value {} expected {}",name,frame,found,expected);
                if(!(std::abs(found-expected)<=1.e-6f))
                    throw std::runtime_error("Unexpected sample of "+name);
            } else if(op=="fieldView") {
                if(action.contains("gpuPages") || action.contains("format")) {
                    d.gpuPages=action.value("gpuPages",d.gpuPages);
                    d.format=vf::Format(action.value("format",unsigned(d.format)));
                    if(!db.update(d,action.value("confirmLoss",false))) throw std::runtime_error(db.error());
                    scene.markDirty();
                }
                display.selected=d.id;
                display.display=vf::channels(d.role)>1 ? vf::Display::RGB : vf::Display::Gray;
                display.section=action.value("section",true);
                display.isolate=action.value("isolate",display.section);
                display.keepPositive=action.value("keepPositive",true);
                display.fieldOnly=action.value("fieldOnly",false);
                display.axis=std::clamp(action.value("axis",2),0,2);
                display.plane=action.value("plane",19.53f);
                if(!action.value("visible",true)) display.display=vf::Display::Off;
            } else {
                vf::Brush settings;
                if(action.value("erase",false)) settings.op=vf::Op::Erase;
                settings.mode=action.value("section",false) ? vf::Mode::Section : vf::Mode::Volume;
                settings.spacing=action.value("spacing",settings.spacing);
                settings.falloff=action.value("falloff",settings.falloff);
                settings.strength=action.value("strength",settings.strength);
                settings.radius=action.value("radius",1.f);
                settings.alpha=builtinAlpha(action.value("alpha",0));
                settings.mapping.world=action.value("worldAlpha",false);
                settings.mapping.offset=action.value("alphaOffset",settings.mapping.offset);
                settings.rotation=action.value("rotation",0.f)*.01745329252f;
                settings.scale=action.value("scale",1.f);
                settings.invertAlpha=action.value("invertAlpha",false);
                settings.value=action.at("value").get<vf::Value>();
                auto picks=action.value("path",std::vector<vf::Point>{});
                if(picks.empty()) picks.push_back(action.at("center").get<vf::Point>());
                const auto began=std::chrono::steady_clock::now();
                if(!brush.begin(d.id,settings)) throw std::runtime_error("Field stroke rejected");
                for(auto& hit:picks) if(!brush.move(hit)) {
                    brush.end(true);
                    throw std::runtime_error("Field movement rejected");
                }
                if(!brush.end()) throw std::runtime_error("Empty field stroke");
                const auto elapsed=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-began);
                if(std::getenv("ISOLITH_FIELD_CASE")) {
                    const auto stats=db.stats(d.id);
                    LOG_INFO("[FieldDab] id={} us={} overrides={} ram={} backing={}",
                             d.id,elapsed.count(),db.overrides(d.id).size(),stats.ramBytes,stats.diskBytes);
                }
                if(action.value("colorLayer",false)) {
                    namespace pm=isolith::materials;
                    if(d.role!=vf::Role::Color && d.role!=vf::Role::Colormap)
                        throw std::invalid_argument("A color layer requires RGB and coverage");
                    auto stack=pm::current();
                    stack.colors.push_back({pm::newId(),name,0,d.id});
                    auto& row=stack.colors.back();
                    row.blend=pm::Blend::Replace;
                    row.luminance=1;
                    pm::publish(std::move(stack));
                }
                scene.markDirty();
            }
        }
        LOG_INFO("[FieldScript] {} frame {} {}",op,frame,action.dump());
        return ++index==commands->list.size();
    }
    if (op=="geology") {
        auto& m=wave6::settings;
        if(!m.enabled || !m.geology) throw std::invalid_argument("Geology must be enabled");
        m.view=std::clamp(action.value("view",m.view),0,36);
        wave6::reviewMaterialLevel=std::clamp(action.value("forceLevel",wave6::reviewMaterialLevel),-1,12);
        m.vistaMode=std::clamp(action.value("vistaMode",m.vistaMode),0,2);
        auto stage=[&](const char* name,bool& saved,std::optional<bool>& startup) {
            if(!action.contains(name)) return;
            const bool value=action.at(name).get<bool>();
            if(value!=startup.value_or(saved)) ++m.source;
            startup.reset();
            saved=value;
        };
        stage("surfaceMaterials",m.surfaceMaterials,m.surfaceOverride);
        stage("geologicalBase",m.geologicalBase,m.baseOverride);
        m.vegetation=action.value("vegetation",m.vegetation);
        wave6::reviewVegetationView=std::clamp(action.value("coverageProbe",wave6::reviewVegetationView),-1,14);
        m.geoBatch=std::clamp(action.value("batch",m.geoBatch),0,65535);
        m.automaticLod=action.value("automatic",m.automaticLod);
        m.texelsPerPixel=std::clamp(action.value("texels",m.texelsPerPixel),.125f,4.f);
        m.lodBias=std::clamp(action.value("bias",m.lodBias),-4.f,4.f);
        const int refinement=std::clamp(action.value("refinement",m.refinement),0,5);
        if(refinement!=m.refinement) { m.refinement=refinement; ++m.source; }
        const auto scale=std::clamp(action.value("tiling",m.tiling),1.f,8.f);
        if(scale!=m.tiling) { m.tiling=scale; ++m.source; }
        m.normals=action.value("normals",m.normals);
        if (action.contains("evaluation")) {
            // A scripted recipe edit supersedes the startup preview for this run.
            m.evaluation = action.at("evaluation").get<bool>();
            m.editorEvaluation.reset();
        }
        m.ambient=std::clamp(action.value("ambient",m.ambient),0.f,2.f);
        m.aoStrength=std::clamp(action.value("ao",m.aoStrength),0.f,3.f);
        m.aoQuality=std::clamp(action.value("quality",m.aoQuality),0,2);
        m.aoDirect=std::clamp(action.value("direct",m.aoDirect),0.f,1.f);
        m.specular=std::clamp(action.value("specular",m.specular),0.f,1.f);
        m.azimuth=std::clamp(action.value("azimuth",m.azimuth),-180.f,180.f);
        LOG_INFO("[TerrainScript] {} geology ok=true frame {} {}",index,frame,action.dump());
        return ++index==commands->list.size();
    }
    if (op=="materialGain") {
        const float gain=action.at("gain").get<float>();
        if (!(gain>=0.f && gain<=3.f) || !wave6::settings.enabled)
            throw std::invalid_argument("Expected enabled material and gain in [0,3]");
        wave6::settings.gain=gain;
        LOG_INFO("[TerrainScript] {} materialGain ok=true frame {} gain {}",index,frame,gain);
        return ++index==commands->list.size();
    }
    if (op=="lighting") {
        auto& ctx=scene.registry().ctx();
        const auto* old=ctx.find<LightingSettings>();
        auto settings=old ? *old : LightingSettings{};
        lighting::applyLook(settings,gCameraLight,action.value("preset",-1));
        const int quality = action.value("quality",-1);
        if (quality >= 0 && quality <= 3) lighting::preview.limited = false;
        lighting::applyQuality(settings,quality);
        lighting::applyStage(settings.cine,gCameraLight,action.value("stage",-1));
        settings=core::readLighting(action,settings);
        settings.cine.diagnostic=std::clamp(action.value("diagnostic",settings.cine.diagnostic),0,8);
        gCameraLight.mode=std::clamp(action.value("cameraMode",gCameraLight.mode),0,3);
        ctx.insert_or_assign(settings);
        if (action.contains("fixture"))
            gLightingFixture=action.at("fixture").get<std::array<float,4>>();
        if (action.contains("taa")) g_taaEnabled.set(action.at("taa").get<bool>());
        gShadowReview.view=std::clamp(action.value("shadowDebug",0),0,12);
        gShadowReview.cascade=std::clamp(action.value("shadowCascade",-1),-1,3);
        gShadowReview.filter=std::clamp(action.value("shadowPcf",-1),-1,2);
        commands->traceLighting=true;
        LOG_INFO("[LightingScript] frame {} {}",frame+1,action.dump());
        if (!action.contains("label")) return ++index==commands->list.size();
    }
    if (op=="capture" || op=="lighting") {
        capture=true;
        LOG_INFO("[ModelCapture] {} frame {}",action.at("label").get<std::string>(),frame+1);
        return ++index==commands->list.size();
    }
    // Scene mutations run on the editor thread. Leave a frame between changes
    // so the world publishes its new CSG snapshot before the next sampler.
    if (op=="splinePoint" || op=="primitive" || op=="move" || op=="delete" || op=="bake" ||
        op=="sceneUndo" || op=="sceneRedo" || op=="group" || op=="transform") {
        auto& world=scene.registry();
        const auto name=action.value("name",std::string{});
        auto root=entt::entity(entt::null);
        auto named=[&](entt::entity e,const std::string& label) {
            return (op=="transform" || world.all_of<core::ProceduralLayerComponent>(e) ||
                    world.get<core::VoxelNodeComponent>(e).group) && scene.displayName(e)==label;
        };
        for (auto e:world.view<core::VoxelNodeComponent,core::NameComponent>()) {
            if (!named(e,name)) continue;
            if (root!=entt::null) throw std::invalid_argument("Ambiguous layer "+name);
            root=e;
        }
        auto vector=[](const Json& v) {
            const auto p=point(v);
            return DirectX::XMFLOAT3{p.x,p.y,p.z};
        };
        if (baking) {
            if (scene.findByUUID(baking)!=entt::null) {
                if (frame>requestedAt+120) throw std::runtime_error("Bake did not publish");
                return false;
            }
            baking=0;
        } else if (op=="sceneUndo" || op=="sceneRedo") {
            if (!(op=="sceneUndo" ? history.undo() : history.redo()))
                throw std::runtime_error("History operation rejected");
        } else if (op=="group") {
            scene.clearSelection();
            for (const auto& member:action.at("members")) {
                bool found=false;
                for (auto e:world.view<core::VoxelNodeComponent,core::NameComponent>())
                    if (named(e,member.get<std::string>())) {
                        scene.select(e,true);
                        found=true;
                    }
                if (!found) throw std::invalid_argument("Missing member "+member.dump());
            }
            if (history.groupSelection(name)==entt::null) throw std::runtime_error("Cannot group "+name);
        } else if (op=="primitive") {
            if (name.empty() || root!=entt::null) throw std::invalid_argument("Expected a unique layer name");
            const auto shape=action.at("shape").get<std::string>();
            auto kind=core::VoxelPrimitiveKind::Count;
            for (unsigned i=0;i<unsigned(core::VoxelPrimitiveKind::Mesh);++i)
                if (shape==core::kVoxelPrimitiveKindNames[i]) kind=core::toVoxelPrimitiveKind(i);
            if (kind==core::VoxelPrimitiveKind::Count || kind==core::VoxelPrimitiveKind::Mesh) throw std::invalid_argument("Unknown primitive");
            auto e=scene.instantiateCsgPrimitive(kind,shape,vector(action.at("center")));
            if (e==entt::null) throw std::runtime_error("Cannot instantiate "+name);
            auto& t=world.get<core::transform>(e);
            if (action.contains("rotation")) t.rotation=vector(action.at("rotation"));
            if (action.contains("scale")) t.scale=vector(action.at("scale"));
            t.updateHistory();
            if (auto* sphere=world.try_get<core::VoxelSphereComponent>(e)) sphere->radius=action.at("radius");
            if (auto* cylinder=world.try_get<core::VoxelCylinderComponent>(e)) {
                cylinder->radius=action.at("radius");
                cylinder->height=action.at("height");
            }
            if (auto* box=world.try_get<core::VoxelBoxComponent>(e)) box->extents=vector(action.at("extents"));
            if (auto* cone=world.try_get<core::VoxelConeComponent>(e)) {
                cone->lowerRadius=action.at("lowerRadius");
                cone->upperRadius=action.at("upperRadius");
                cone->height=action.at("height");
            }
            if (auto* torus=world.try_get<core::VoxelTorusComponent>(e)) {
                torus->majorRadius=action.at("majorRadius");
                torus->minorRadius=action.at("minorRadius");
            }
            root=scene.instantiateProceduralLayer(core::toVoxelBlendMode(action.at("blend").get<unsigned>()),name,scene.uuidOf(e));
            if (root==entt::null) throw std::runtime_error("Cannot wrap "+name);
            auto& layer=world.get<core::ProceduralLayerComponent>(root);
            layer.layerOrder=action.value("order",int(index));
            layer.blendRadius=action.value("smooth",layer.blendRadius);
            history.recordCreateWrapped(e,root,"Create CSG Primitive");
        } else if (root==entt::null) throw std::invalid_argument("Missing layer "+name);
        else if (op=="splinePoint") {
            auto entity=scene.findByUUID(world.get<core::ProceduralLayerComponent>(root).content);
            auto& path=world.get<core::VoxelSplineComponent>(entity);
            const auto old=path;
            auto& knot=path.points.at(action.at("index").get<size_t>());
            if (action.contains("position")) knot.position=vector(action.at("position"));
            if (action.contains("tangent")) knot.tangent=vector(action.at("tangent"));
            path.closed=action.value("closed",path.closed) && path.points.size()>=3;
            knot.radius=action.value("radius",knot.radius);
            knot.width=action.value("width",knot.width);
            knot.height=action.value("height",knot.height);
            knot.roll=action.value("roll",knot.roll);
            history.recordChange(entity,old,path,"Edit spline point");
            scene.markDirty();
        }
        else if (op=="move" || op=="transform") {
            auto entity=op=="transform" ? root : scene.findByUUID(world.get<core::ProceduralLayerComponent>(root).content);
            auto& t=world.get<core::transform>(entity);
            const auto old=t;
            if (action.contains("center")) t.position=vector(action.at("center"));
            if (action.contains("translate")) {
                auto delta=vector(action.at("translate"));
                t.position.x+=delta.x; t.position.y+=delta.y; t.position.z+=delta.z;
            }
            if (action.contains("scale")) t.scale=vector(action.at("scale"));
            if (action.contains("rotation")) t.rotation=vector(action.at("rotation"));
            t.updateHistory();
            history.recordChange(entity,old,t,"Move");
            scene.markDirty();
        } else if (op=="delete") history.recordDestroyTree(root,"Delete");
        else {
            requestedAt=frame;
            scene.select(root);
            scene.refreshCsgTree();
            const auto ids=scene.selectedLayers();
            if (ids.empty()) throw std::invalid_argument("Nothing to bake");
            baking=ids.front();
            bake(ids);
            return false;
        }
        LOG_INFO("[ModelScript] {} {} {} frame {}",index,op,name,frame);
        return ++index==commands->list.size();
    }
    if (op=="teleport") {
        const auto v=point(action.at("eye"));
        if(action.contains("yaw")) yaw=action.at("yaw").get<float>();
        if(action.contains("pitch")) pitch=action.at("pitch").get<float>();
        if(!std::isfinite(yaw.value_or(0)) || !std::isfinite(pitch.value_or(0)))
            throw std::invalid_argument("Nonfinite camera angle");
        eye[0]=v.x;
        eye[1]=v.y;
        eye[2]=v.z;
        LOG_INFO("[TerrainScript] {} teleport ok=true frame {} eye {} {} {}",index,frame,v.x,v.y,v.z);
        return ++index==commands->list.size();
    }
    TerrainSampler sample;
    if(op=="cameraAudit" || op=="voxel" || op=="ray" || op=="sample" || op=="projectTop") {
        vgtrace::Scope capture("Acquire authoring sampler");
        sample=factory(op!="voxel");
        if(!sample) throw std::runtime_error("Requested backend has no authoring sampler");
    }
    before=session->contentGeneration();
    progress=std::make_shared<TerrainProgress>();
    vgtrace::mark("Script enqueue",index);
    job=std::async(std::launch::async,[session,action,sample,dispatch,p=progress,op,n=index,frame] {
        vgtrace::frame=frame;
        vgtrace::Scope worker("Script execute",n);
        auto start=std::chrono::steady_clock::now();
        auto& store=session->terrain();
        bool ok=execute(action,store,*p,sample,dispatch);
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        worker.finish();
        auto s=store.stats();
        LOG_INFO("[TerrainScript] {} {} ok={} {:.3f} ms revision {} fine {} ancestors {} min {} max {} scratch {} hostPeak {} metadata {} disk {} reads {} writes {}",
                 n,op,ok,ms,store.generation(),p->finePages,p->ancestors,p->minimum,p->maximum,
                 p->scratchPeak,s.peakBytes,s.metadataBytes,s.diskBytes,s.reads,s.writes);
        return ok;
    });
    return false;
}
}
