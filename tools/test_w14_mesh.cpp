// Standalone CPU checks, C++17. Link with src/geometry/mesh.cpp.
// test_w14_mesh <new-output-directory>
// test_w14_mesh --roundtrip <in.obj> <new-output-directory>
// test_w14_mesh --import <in.obj> <out.isomesh> <report.json>
#include "geometry/mesh.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

using namespace geometry;
using json=nlohmann::json;
using Clock=std::chrono::steady_clock;
namespace fs=std::filesystem;
constexpr double pi=3.14159265358979323846;

void check(bool value,const std::string& reason) {
    if (!value) throw std::runtime_error(reason);
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

MeshOptions solid() {
    MeshOptions options;
    options.solid=true;
    return options;
}

void addBox(Mesh& m,float x,float y,float z,float size,bool inward=false) {
    auto base=uint32_t(m.positions.size());
    for (int i=0; i<8; ++i)
        m.positions.emplace_back(x+((i&1)?size:0),y+((i&2)?size:0),z+((i&4)?size:0));
    const uint32_t triangles[]={0,2,1,1,2,3,4,5,6,6,5,7,0,1,4,4,1,5,2,6,3,3,6,7,
                                0,4,2,2,4,6,1,3,5,5,3,7};
    for (uint32_t i=0; i<36; i+=3)
        m.indices.insert(m.indices.end(),{base+triangles[i],base+triangles[i+(inward?2:1)],
                                          base+triangles[i+(inward?1:2)]});
}

Mesh parametric(bool torus,uint32_t nu,uint32_t nv) {
    Mesh m;
    for (uint32_t j=0; j<nv; ++j) {
        double v=torus ? 2*pi*j/nv : pi*((j+1.)/(nv+1.)-.5);
        for (uint32_t i=0; i<nu; ++i) {
            double u=2*pi*i/nu;
            double radius=std::cos(v)+(torus ? 3 : 0);
            m.positions.emplace_back(float(radius*std::cos(u)),float(radius*std::sin(u)),float(std::sin(v)));
        }
    }
    for (uint32_t j=0; j<nv-uint32_t(!torus); ++j) {
        for (uint32_t i=0; i<nu; ++i) {
            uint32_t a=j*nu+i, b=j*nu+(i+1)%nu, c=(a+nu)%(nu*nv), d=(b+nu)%(nu*nv);
            m.indices.insert(m.indices.end(),{a,b,c,c,b,d});
        }
    }
    if (!torus) {
        m.positions.emplace_back(0.f,0.f,-1.f);
        m.positions.emplace_back(0.f,0.f,1.f);
        for (uint32_t i=0; i<nu; ++i) {
            uint32_t next=(i+1)%nu, end=(nv-1)*nu;
            m.indices.insert(m.indices.end(),{i,nu*nv,next,end+i,end+next,nu*nv+1});
        }
    }
    return m;
}

void writeJson(const fs::path& path,const json& data) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out<<data.dump(2)<<'\n';
    out.close();
}

void run(const fs::path& dir) {
    check(fs::create_directories(dir),"Use a fresh output directory.");
    MeshReport report;
    json results=json::object();
    std::string error;
    auto expect=[&](const std::string& name,Mesh& m,bool valid,MeshOptions options=solid()) {
        auto start=Clock::now();
        auto id=m.id;
        bool ok=prepareMesh(m,options,report);
        double ms=elapsed(start);
        results[name]=encodeReport(report);
        results[name]["preprocessMs"]=ms;
        std::cout<<name<<" "<<report.triangles<<" triangles "<<ms<<" ms "<<report.error<<std::endl;
        check(ok==valid,name+" unexpected verdict. "+report.error);
        check(valid ? !m.id.empty() : m.id==id,"Unexpected asset mutation.");
    };
    auto roundTrip=[&](const std::string& name,const Mesh& m) {
        fs::path obj=dir/(name+".obj"),asset=dir/(name+".isomesh");
        auto start=Clock::now();
        check(exportObj(obj,m,error),error);
        results[name]["exportMs"]=elapsed(start);
        results[name]["objBytes"]=fs::file_size(obj);
        Mesh copy;
        start=Clock::now();
        check(importObj(obj,solid(),copy,report),report.error);
        double ms=elapsed(start);
        results[name]["importIncludingValidationMs"]=ms;
        check(copy.id==m.id && copy.indices==m.indices,name+" OBJ changed mesh identity or topology.");
        double errorMax=0;
        for (size_t i=0; i<copy.positions.size(); ++i) {
            auto a=copy.positions[i],b=m.positions[i];
            errorMax=std::max(errorMax,std::hypot(double(a.x)-b.x,double(a.y)-b.y,double(a.z)-b.z));
        }
        results[name]["maxCorrespondingVertexDistance"]=errorMax;
        check(saveMesh(asset,copy,error),error);
        Mesh restored;
        check(loadMesh(asset,restored,report) && restored.id==m.id,"Asset file round trip. "+report.error);
        auto embedded=encodeMesh(copy);
        check(decodeMesh(embedded,restored,report) && restored.id==m.id,"Embedded mesh round trip.");
        embedded["indices"][0]=-1;
        check(!decodeMesh(embedded,restored,report) && restored.id==m.id,"Tampered mesh accepted.");
    };

    Mesh cube;
    addBox(cube,-1,-1,-1,2);
    expect("cube",cube,true);
    check(std::abs(report.volume-8)<1e-10 && report.components==1,"Cube volume.");
    roundTrip("cube",cube);
    Mesh other=cube;
    expect("cube-static",other,true,{});
    check(cube.id!=other.id,"Asset ID failed to include intent.");

    Mesh sphere=parametric(false,32,15);
    expect("sphere",sphere,true);
    check(std::abs(report.volume-4*pi/3)<0.1,"Sphere volume.");
    roundTrip("sphere",sphere);
    Mesh torus=parametric(true,64,32);
    expect("torus",torus,true);
    check(std::abs(report.volume-6*pi*pi)<0.6,"Torus volume.");
    roundTrip("torus",torus);
    Mesh cavity=cube;
    addBox(cavity,-.5f,-.5f,-.5f,1,true);
    expect("cavity",cavity,true);
    check(std::abs(report.volume-7)<1e-10 && report.cavities==1,"Wrong cavity volume.");
    roundTrip("cavity",cavity);
    addBox(cavity,-.25f,-.25f,-.25f,.5f);
    addBox(cavity,-3,-3,-3,1);
    expect("nested-island-and-disjoint",cavity,true);
    check(std::abs(report.volume-8.125)<1e-10 && report.components==4 && report.cavities==1,"Incorrect shell nesting.");

    Mesh malformed=cube;
    addBox(malformed,-.5f,-.5f,-.5f,1);
    expect("inverted-cavity",malformed,false);
    MeshOptions repair=solid();
    repair.orient=true;
    expect("repair-cavity",malformed,true,repair);
    check(report.flippedTriangles==12 && std::abs(report.volume-7)<1e-10,"Cavity repair.");
    malformed=cube;
    std::swap(malformed.indices[2],malformed.indices[1]);
    expect("winding",malformed,false);
    expect("repair-winding",malformed,true,repair);
    check(report.flippedTriangles==1 && cube.id==malformed.id,"Face repair.");

    malformed=cube;
    malformed.indices.resize(33);
    expect("open-solid",malformed,false);
    check(report.boundaryEdges==3,"Missing boundary edges.");
    expect("open-static",malformed,true,{});
    malformed=cube;
    malformed.indices.insert(malformed.indices.end(),{0,2,1});
    expect("duplicate",malformed,false);
    check(report.duplicateTriangles==1,"Missing duplicate.");
    malformed=cube;
    malformed.indices.insert(malformed.indices.end(),{0,1,7});
    expect("nonmanifold-edge",malformed,false);
    check(report.nonManifoldEdges>0 && report.components==1,"Missing non-manifold edge.");
    malformed=cube;
    addBox(malformed,1,1,1,1);
    expect("unwelded-point-contact",malformed,false);
    check(report.error.find("intersection")!=std::string::npos,"Missed a coincident unshared vertex.");
    MeshOptions weld=solid();
    weld.weld=true;
    expect("nonmanifold-vertex",malformed,false,weld);
    check(report.nonManifoldVertices==1,"Missing non-manifold vertex.");
    malformed=cube;
    addBox(malformed,.25f,.25f,.25f,1);
    expect("self-intersection",malformed,false);
    check(report.error.find("intersection")!=std::string::npos,"Wrong intersection diagnosis.");
    malformed=cube;
    addBox(malformed,-.25f,1,-.25f,.5f);
    expect("coplanar-overlap",malformed,false);
    malformed=cube;
    malformed.positions[0]={.5f,.5f,-1};
    expect("coplanar-fold",malformed,false);
    check(report.error.find("intersection")!=std::string::npos,"Missed overlap across a shared edge.");
    malformed=cube;
    malformed.positions.push_back(malformed.positions[0]);
    malformed.indices[0]=8;
    expect("split-seam",malformed,false);
    expect("weld-seam",malformed,true,weld);
    check(report.weldedVertices==1 && malformed.id==cube.id,"Welding changed geometry.");
    malformed=cube;
    malformed.indices[0]=malformed.indices[1];
    expect("degenerate",malformed,false);
    malformed=cube;
    malformed.indices[0]=100;
    expect("bad-index",malformed,false);
    malformed=cube;
    malformed.positions[0].x=std::numeric_limits<float>::quiet_NaN();
    expect("nonfinite",malformed,false);

    auto polygon=dir/"source-prism.obj";
    {
        std::ofstream out(polygon);
        out<<"o prism\n";
        for (int z=0; z<2; ++z)
            for (auto xy:{"0 0","3 0","3 1","1 1","1 2","0 2"}) out<<"v "<<xy<<" "<<z<<"\n";
        out<<"vt 0 0\nvn 0 0 -1\ng base\nf 6/1/1 5/1/1 4/1/1 3/1/1 2/1/1 1/1/1\n"
              "g lid\nf -6 -5 -4 -3 -2 -1\no walls\ng side\n";
        for (int i=1; i<=6; ++i) out<<"f "<<i<<" "<<i%6+1<<" "<<i%6+7<<" "<<i+6<<"\n";
    }
    auto convert=solid();
    convert.scale=2;
    convert.zUp=true;
    Mesh concave;
    check(importObj(polygon,convert,concave,report),report.error);
    check(std::abs(report.volume-32)<1e-10 && concave.groups.size()==3 && concave.minimum.z==-4 &&
          concave.normals[0].y==-1 && !concave.texcoordIndices.empty(),"OBJ axes, group or UV conversion.");
    expect("concave-prism",concave,true);
    roundTrip("concave-prism",concave);

    int caseId=0;
    for (auto bad:{"f 0 2 3","f 1 2 -6","f 1//1 2 3","f 1/ 2 3","f 1 2 3 4",
                   "f 1 2","v nan 0 0","f 1 2 3junk","f 1 2 1","v 0 0 1e500","f 1 2 999999999999999999999"}) {
        auto path=dir/("invalid-"+std::to_string(++caseId)+".obj");
        std::ofstream(path)<<"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"<<bad<<'\n';
        auto original=concave.id;
        check(!importObj(path,{},concave,report) && concave.id==original && !report.error.empty(),
              std::string("Accepted malformed OBJ. ")+bad);
    }
    auto custom=solid();
    custom.triangleLimit=65536;
    auto previous=parametric(true,256,128);
    expect("explicit-65536",previous,true,custom);
    auto large=parametric(true,250,200);
    expect("limit",large,true);
    check(report.triangles==defaultSolidTriangleLimit,"Default triangle limit changed.");
    expect("explicit-65536-reject",large,false,custom);
    auto asset=dir/"limit.isomesh";
    check(saveMesh(asset,large,error),error);
    Mesh restored;
    check(!loadMesh(asset,restored,report,custom.triangleLimit),"Custom asset load limit ignored.");
    check(loadMesh(asset,restored,report) && restored.id==large.id,"Default asset limit mismatch.");
    check(!decodeMesh(encodeMesh(large),restored,report,custom.triangleLimit) &&
          restored.id==large.id,"Custom embedded limit ignored or load was not transactional.");
    auto over=parametric(true,251,200);
    expect("over-limit",over,false);
    expect("over-limit-static",over,true,{});
    custom.triangleLimit=101000;
    expect("over-limit-explicit",over,true,custom);
    writeJson(dir/"validation.json",results);
}

void roundTripFile(const fs::path& input,const fs::path& dir) {
    check(fs::create_directories(dir),"Use a fresh output directory.");
    Mesh m;
    MeshReport report;
    auto start=Clock::now();
    bool valid=importObj(input,solid(),m,report);
    const auto importMs=elapsed(start);
    auto result=encodeReport(report);
    result["id"]=m.id;
    result["importIncludingValidationMs"]=importMs;
    result["inputBytes"]=fs::file_size(input);
    result["defaultTriangleLimit"]=defaultSolidTriangleLimit;
    auto stage=[&](const std::string& name) {
        result["timingMs"][name]=elapsed(start);
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS_EX usage{};
        check(GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&usage),
                                  sizeof(usage))!=0,"Cannot read process memory counters.");
        result["cumulativePeakWorkingSetBytes"][name]=usage.PeakWorkingSetSize;
        result["cumulativePeakCommitBytes"][name]=usage.PeakPagefileUsage;
#endif
    };
    stage("importWithValidation");
    const auto path=dir/"roundtrip.json";
    writeJson(path,result);
    check(valid,report.error);
    auto asset=dir/"roundtrip.isomesh";
    std::string error;
    start=Clock::now();
    check(saveMesh(asset,m,error),error);
    stage("writeAsset");
    result["assetBytes"]=fs::file_size(asset);
    auto id=m.id;
    auto volume=report.volume;
    m={};
    start=Clock::now();
    check(loadMesh(asset,m,report),report.error);
    stage("readAssetWithValidation");
    check(m.id==id && report.volume==volume,"Saved mesh changed on load.");
    start=Clock::now();
    check(prepareMesh(m,solid(),report),report.error);
    stage("validateInMemory");
    check(m.id==id && report.volume==volume,"Mesh changed on repeated validation.");
    start=Clock::now();
    auto embedded=encodeMesh(m);
    stage("encodeSceneValue");
    m={};
    start=Clock::now();
    check(decodeMesh(embedded,m,report),report.error);
    stage("decodeSceneValueWithValidation");
    check(m.id==id && report.volume==volume,"Embedded mesh changed on load.");
    embedded.clear();
    auto obj=dir/"roundtrip.obj";
    start=Clock::now();
    check(exportObj(obj,m,error),error);
    stage("exportObj");
    m={};
    start=Clock::now();
    check(importObj(obj,solid(),m,report),report.error);
    stage("reimportObjWithValidation");
    check(m.id==id && report.volume==volume,"OBJ changed mesh identity or volume.");
    result["unchangedIdAndVolume"]=true;
    writeJson(path,result);
    std::cout<<result.dump(2)<<'\n';
}

int main(int argc,char** argv) {
    try {
        if (argc==4 && std::string(argv[1])=="--roundtrip") {
            roundTripFile(fs::u8path(argv[2]),fs::u8path(argv[3]));
        } else if (argc==5 && std::string(argv[1])=="--import") {
            Mesh mesh;
            MeshReport report;
            auto start=Clock::now();
            bool valid=importObj(fs::u8path(argv[2]),solid(),mesh,report);
            auto result=encodeReport(report);
            result["importIncludingValidationMs"]=elapsed(start);
            result["id"]=mesh.id;
            writeJson(fs::u8path(argv[4]),result);
            check(valid,report.error);
            std::string error;
            check(saveMesh(fs::u8path(argv[3]),mesh,error),error);
        } else {
            check(argc==2,"Pass a new test output directory, or --import in.obj out.isomesh report.json");
            run(fs::u8path(argv[1]));
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
