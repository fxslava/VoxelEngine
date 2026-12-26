#include "editor/terrainScript.h"
#include "editor/brushAlphas.h"
#include "compute/svo/brushInfluence.h"
#include "editor/editorScene.h"
#include "editor/sceneEdits.h"
#include "core/logger.h"
#include <fstream>
#include <nlohmann/json.hpp>

namespace editor {
using namespace compute::svo;
using Json=nlohmann::json;
struct TerrainScript::Commands { Json list; };
namespace {
TerrainPoint point(const Json& p) {
    auto v=p.get<std::array<float,3>>();
    for (auto x:v) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite point");
    return {v[0],v[1],v[2]};
}
bool execute(const Json& a, TerrainStore& store, TerrainProgress& p,
             const TerrainSampler& sample, const TerrainDispatch& dispatch) {
    const auto op=a.at("op").get<std::string>();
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
bool TerrainScript::tick(const std::string& path, uint64_t frame, float (&eye)[3], EditorScene& scene, TerrainPanel::Factory factory, TerrainDispatch dispatch) {
    if(!commands) {
        if(std::filesystem::file_size(path)>(8u<<20)) throw std::runtime_error("Script exceeds 8 MiB");
        commands=std::make_shared<Commands>();
        std::ifstream in(path);
        in>>commands->list;
        if(!commands->list.is_array()) throw std::invalid_argument("Expected a terrain command array");
    }
    auto session=editsOf(scene.registry());
    if(!session) throw std::runtime_error("No terrain provider");
    if(job.valid()) {
        if(job.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return false;
        if(!job.get()) throw std::runtime_error("Terrain command "+std::to_string(index)+" failed: "+progress->message);
        if(session->contentGeneration()!=before) scene.markDirty();
        ++index;
    }
    if(index==commands->list.size()) return true;
    const auto& action=commands->list.at(index);
    const auto op=action.at("op").get<std::string>();
    if (frame < action.value("atFrame", uint64_t(0))) return false;
    if (op=="teleport") {
        const auto v=point(action.at("eye"));
        eye[0]=v.x;
        eye[1]=v.y;
        eye[2]=v.z;
        LOG_INFO("[TerrainScript] {} teleport ok=true frame {} eye {} {} {}",index,frame,v.x,v.y,v.z);
        return ++index==commands->list.size();
    }
    TerrainSampler sample;
    if(op=="voxel" || op=="ray" || op=="sample" || op=="projectTop") {
        sample=factory();
        if(!sample) throw std::runtime_error("Requested backend has no authoring sampler");
    }
    before=session->contentGeneration();
    progress=std::make_shared<TerrainProgress>();
    job=std::async(std::launch::async,[session,action,sample,dispatch,p=progress,op,n=index] {
        auto start=std::chrono::steady_clock::now();
        auto& store=session->terrain();
        bool ok=execute(action,store,*p,sample,dispatch);
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        auto s=store.stats();
        LOG_INFO("[TerrainScript] {} {} ok={} {:.3f} ms revision {} fine {} ancestors {} min {} max {} scratch {} hostPeak {} metadata {} disk {} reads {} writes {}",
                 n,op,ok,ms,store.generation(),p->finePages,p->ancestors,p->minimum,p->maximum,
                 p->scratchPeak,s.peakBytes,s.metadataBytes,s.diskBytes,s.reads,s.writes);
        return ok;
    });
    return false;
}
}
