#pragma once
#include "editor/geometryPlacement.h"
#include "compute/svo/meshField.h"
#include "core/vgTrace.h"
#include "editor/terrainCollisionSource.h"
#include "editor/collisionEmitter.h"
#include "editor/sceneEdits.h"
#include "geometry/terrainExport.h"
#include "scene/sceneSerializer.h"
#include <chrono>
#include <fstream>

namespace editor::geometryTest {
using Json = nlohmann::json;
using Point = core::fields::Point;
using namespace geometry;
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
}

// A terrain-script diagnostic. It deliberately reacquires a sampler for every
// publication, including undo, redo and a fresh process loading the snapshot.
inline void run(EditorScene& scene, EditorUndo& history, const dxcompute::TerrainSampler& sampler,
                const Json& action, float (&eye)[3], void* device) {
    namespace fs = std::filesystem;
    const auto dir = fs::path(action.at("directory").get<std::string>());
    fs::create_directories(dir);
    const auto step = action.at("step").get<std::string>();
    const auto settings = core::SceneSerializer::voxelSettingsOf(scene.registry());
    compute::svo::SvoWorldConfig world{settings.worldMin, settings.worldMax,
        settings.gridX, settings.gridY, settings.gridZ};
    const auto pitch = world.getVoxelSizeX();
    const auto session = editsOf(scene.registry());
    const auto start = Clock::now();
    auto write = [&](const std::string& name, const Json& data) {
        std::ofstream out(dir/name);
        if (!(out << data.dump(2))) throw std::runtime_error("Cannot write " + name);
    };
    auto extract = [&](const std::string& name, core::fields::WorldBounds bounds, bool closed, bool local) {
        TerrainExportOptions options;
        options.closed = closed;
        options.bounds = bounds;
        options.local = local;
        options.lod = action.value("lod", 0u);
        auto then = Clock::now();
        auto result = exportTerrainObj(dir/(name+".obj"),world,sampler,options);
        if (!result.ok || !result.triangles) throw std::runtime_error("Export " + name + " failed. " + result.error);
        write(name+".json", {{"min",bounds.lo},{"max",bounds.hi},{"chunks",result.chunks},
            {"bytes",result.bytes},{"triangles",result.triangles},{"exportMs",ms(then)}});
    };
    auto& box = core::fields::overlay().box;
    if (step == "locate") {
        // Find an occupied column at the requested grid coordinates. Keep the
        // box planes on sample locations and span a page seam on both axes.
        auto surface = [&](int x, int z) {
            std::array<uint8_t,32768> field;
            for (int page = int(world.gridY)-1; page >= 0; --page) {
                if (!sampler({0,x/32,page,z/32},field.data())) throw std::runtime_error("Cannot sample column");
                for (int y=31; y>=0; --y) {
                    if (field[y*1024+(z%32)*32+x%32] > 127)
                        return Point{world.worldMin.x+x*pitch, world.worldMin.y+(32*page+y)*pitch,
                                     world.worldMin.z+z*pitch};
                }
            }
            throw std::runtime_error("Column is empty");
        };
        int x = action.at("x"), z = action.at("z");
        if (x<12 || z<12 || x>int(world.gridX*32)-90 || z>int(world.gridZ*32)-12)
            throw std::invalid_argument("Out of range grid column");
        const auto src = surface(x,z);
        const auto dst = surface(x+64,z);
        write("centres.json", {{"source",src},{"target",dst},{"pitch",pitch}});
    }
    Json centres;
    std::ifstream(dir/"centres.json") >> centres;
    auto src = centres.at("source").get<Point>();
    auto dst = centres.at("target").get<Point>();
    const auto view = step=="locate" || step=="extract" ? src : dst;
    eye[0]=view[0]; eye[1]=view[1]+13; eye[2]=view[2]-14;
    auto region = [&](Point center, int half) {
        core::fields::WorldBounds b;
        for (int i=0;i<3;i++) {
            b.lo[i]=center[i]-half*pitch;
            b.hi[i]=center[i]+half*pitch;
        }
        return b;
    };
    if (step=="locate") {
        box = {region(src,10),true,false};
        return;
    }
    if (step=="extract") {
        if (!box.enabled) throw std::runtime_error("Isolation Box disabled");
        extract("surface",box.bounds,false,false);
        extract("isolated",box.bounds,true,true);
        box.enabled=false;
        return;
    }
    if (step=="import") {
        Mesh mesh;
        MeshOptions options;
        options.solid=true;
        MeshReport report;
        if (!importObj(dir/"isolated.obj",options,mesh,report)) {
            write("validation.json", encodeReport(report));
            throw std::runtime_error(report.error);
        }
        auto validation=encodeReport(report);
        validation["importMs"]=ms(start);
        validation["id"]=mesh.id;
        std::string error;
        if (!saveMesh(dir/"isolated.isomesh",mesh,error) || !exportObj(dir/"roundtrip.obj",mesh,error))
            throw std::runtime_error(error);
        write("validation.json", validation);
        geometryLibrary(scene).add(std::move(mesh));
        if (action.value("includeStatic",false)) {
            Mesh surface;
            if (!importObj(dir/"surface.obj",MeshOptions{},surface,report)) throw std::runtime_error(report.error);
            write("static.json",{{"id",surface.id},{"triangles",report.triangles}});
            geometryLibrary(scene).add(std::move(surface));
        }
        scene.markDirty();
        return;
    }
    if (step=="wide") {
        Mesh mesh;
        MeshOptions options;
        options.solid=true;
        MeshReport report;
        if (!importObj(fs::u8path(action.at("file").get<std::string>()),options,mesh,report))
            throw std::runtime_error(report.error);
        auto data=encodeReport(report);
        data["importMs"]=ms(start);
        if (report.triangles!=94080 || report.weldedVertices || report.flippedTriangles)
            throw std::runtime_error("Expected original 94080 triangle mesh");
        auto asset=geometryLibrary(scene).add(std::move(mesh));
        auto then=Clock::now();
        auto field=compute::svo::MeshField::acquire(asset);
        if (!field) throw std::runtime_error("No Direct Mesh acceleration");
        data["bvhMs"]=ms(then);
        data["nodes"]=field->nodeCount();
        data["packedBytes"]=field->bytes().size();
        data["id"]=asset->id;
        core::transform xf;
        xf.position={dst[0],dst[1]+4,dst[2]};
        xf.scale={.25f,1.5f,.25f};
        xf.rotation.y=.27f;
        if (instantiateGeometry(scene,history,asset->id,xf,core::VoxelBlendMode::Union,"Wide") == entt::null)
            throw std::runtime_error("Cannot instantiate wide solid");
        write("wide.json",data);
        return;
    }
    if (step=="sample") {
        auto label=action.at("label").get<std::string>();
        auto index=[&](float v,float o){return int(std::lround((v-o)/pitch));};
        const int x=index(dst[0],world.worldMin.x),y=index(dst[1]+4,world.worldMin.y),z=index(dst[2],world.worldMin.z);
        std::array<uint8_t,32768> field;
        std::vector<double> times;
        for(int i=0;i<17;i++) {
            if(i==1) vgtrace::mark("Direct begin");
            auto t=Clock::now();
            if(!sampler({0,x/32,y/32,z/32},field.data())) throw std::runtime_error("Stress sample failed");
            if(i) times.push_back(ms(t));
        }
        vgtrace::mark("Direct end");
        const int value=field[x%32+32*(z%32)+1024*(y%32)];
        write(label+".json",{{"density",value},{"pageMs",times},{"key",{x/32,y/32,z/32}}});
        if((value>127)!=action.at("solid").get<bool>()) throw std::runtime_error("Stress sample sign mismatch");
        return;
    }
    if (step=="probe") {
        // Compare both sides of the target seam, including the collision surface.
        auto label=action.at("label").get<std::string>();
        extract(label,region(dst,24),false,false);
        auto index=[&](float v,float o){return int(std::lround((v-o)/pitch));};
        const int x=index(dst[0],world.worldMin.x)/32,y=index(dst[1],world.worldMin.y)/32,
                  z=index(dst[2],world.worldMin.z)/32;
        auto submissions=dxcompute::makeSamplerQueue();
        auto emitter=makeCollisionEmitter(device,dxcompute::submissionQueue(*submissions,static_cast<ID3D12Device*>(device)));
        Json results=Json::array();
        for(int i=x-1;i<=x;i++) for(int j=z-1;j<=z;j++) {
            physics::ChunkKey key{i,y,j,0};
            CollisionSamples density;
            TrianglePositions faces;
            if(!collisionSamples(*session,key,collisionRevision(*session,key),density,sampler) ||
               !emitter || !emitter->emit(density,faces)) throw std::runtime_error("Collision probe failed");
            const auto occupied=std::count_if(density.begin(),density.end(),[](auto v){return v>127;});
            results.push_back({{"page",{i,y,j}},{"occupied",occupied},{"triangles",faces.size()/3}});
        }
        write(label+"-collision.json",results);
        return;
    }
    if (step=="subtract") {
        Json info;
        std::ifstream(dir/"validation.json") >> info;
        core::transform xf;
        xf.position = {dst[0]-10*pitch,dst[1]-6*pitch,dst[2]-10*pitch};
        if (instantiateGeometry(scene,history,info.at("id"),xf,core::VoxelBlendMode::Subtract,
                                "Isolation cut")==entt::null)
            throw std::runtime_error("Cannot instantiate Mesh Solid");
        return;
    }
    if (step=="before" || step=="undo" || step=="after" || step=="reload" || step=="coarse") {
        const auto b = region(dst,16);
        extract(step,b,false,false);
        auto index = [&](float p, float origin) { return int(std::lround((p-origin)/pitch)); };
        const int x=index(dst[0],world.worldMin.x), y=index(dst[1],world.worldMin.y)-2,
                  z=index(dst[2],world.worldMin.z);
        physics::ChunkKey key{x/32,y/32,z/32,0};
        CollisionSamples density;
        if (!collisionSamples(*session,key,collisionRevision(*session,key),density,sampler))
            throw std::runtime_error("Collision sampling failed");
        TrianglePositions faces;
        auto submissions=dxcompute::makeSamplerQueue();
        auto emitter = makeCollisionEmitter(device,dxcompute::submissionQueue(*submissions,static_cast<ID3D12Device*>(device)));
        if (!emitter || !emitter->emit(density,faces)) throw std::runtime_error("Collision emission failed");
        const int value=density[(x%32)+33*(z%32)+1089*(y%32)];
        const bool solid=step=="before" || step=="undo";
        write(step+"-collision.json", {{"density",value},{"triangles",faces.size()/3},
            {"key",{key.x,key.y,key.z}},{"elapsedMs",ms(start)}});
        if ((value>127)!=solid || (!solid && faces.empty()))
            throw std::runtime_error("Unexpected density or collision geometry at cut");
        return;
    }
    throw std::invalid_argument("Unknown geometry check");
}
}
