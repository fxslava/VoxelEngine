#include "renderer/probeScheduler.h"
#include "editor/sceneEdits.h"
#include "core/logger.h"

#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
using namespace compute::svo;
using renderer::ProbeScheduler;
using namespace std::chrono;
#define CHECK_TEST(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

void checkSchedule(const ProbeScheduler& s, unsigned capacity, unsigned budget) {
    std::set<unsigned> used, jobs;
    unsigned initialized = 0;
    for (unsigned i=0; i<s.table.size(); ++i) {
        const auto& p=s.table[i];
        if (!p.slotPlusOne) continue;
        CHECK_TEST(ProbeScheduler::address(p.x,p.y,p.z,i>>9)==i);
        CHECK_TEST(p.slotPlusOne<=capacity && used.insert(p.slotPlusOne).second);
        for (auto mask : p.initializedMask)
            while (mask) { mask &= mask-1; ++initialized; }
    }
    CHECK_TEST(initialized==s.activeProbes && used.size()==s.residentPages);
    CHECK_TEST(s.updates.size()<=budget);
    for (auto& job : s.updates) {
        CHECK_TEST(jobs.insert(job.probeIndex).second);
        const auto x=int(std::round(job.x/job.spacing));
        const auto y=int(std::round(job.y/job.spacing));
        const auto z=int(std::round(job.z/job.spacing));
        const auto index=ProbeScheduler::address(int(std::floor(x/4.)),int(std::floor(y/4.)),
                                                int(std::floor(z/4.)),job.lod);
        const auto& p=s.table[index];
        const unsigned k=(x&3)+4*(y&3)+16*(z&3);
        CHECK_TEST(p.slotPlusOne && p.generation==job.generation);
        CHECK_TEST(job.probeIndex == (p.slotPlusOne-1)*64+k);
        CHECK_TEST(p.initializedMask[k>>5] & (1u<<(k&31)));
    }
}

void addressAndBudget() {
    ProbeScheduler s;
    for (int i=-75; i<=75; ++i) {
        s.schedule({i*1.25f,0,-12},{1,0,0},1,15,129,1);
        checkSchedule(s,15,129);
        CHECK_TEST(s.residentPages==15 && s.updates.size()==129);
    }
    s.schedule({0,0,0},{1,0,0},1,24,2048,1);
    checkSchedule(s,24,2048);
    CHECK_TEST(s.invalidProbes==0 && s.activeProbes==24*64);
    unsigned lodMask=0;
    for (const auto& job : s.updates) lodMask |= 1u<<job.lod;
    CHECK_TEST(lodMask==15);
    s.schedule({0,0,0},{1,0,0},1,24,1,2);
    CHECK_TEST(s.invalidProbes==24*64-1 && s.activeProbes==24*64);
    CHECK_TEST(s.updates.front().reset);
    std::set<unsigned> all;
    for (unsigned i=0; i<24*8; ++i) {
        s.schedule({0,0,0},{1,0,0},1,24,1,i+5);
        all.insert(s.updates.front().probeIndex/64);
    }
    CHECK_TEST(all.size()==24);
    s.schedule({0,0,0},{1,0,0},.5f,24,1,1);
    CHECK_TEST(s.activeProbes==1 && s.updates.front().reset);
    s.clear();
    CHECK_TEST(!s.residentPages && s.updates.empty());
}

void terrain() {
    namespace fs=std::filesystem;
    const auto temp=fs::temp_directory_path()/("probe-test-"+std::to_string(steady_clock::now().time_since_epoch().count()));
    CHECK_TEST(fs::create_directory(temp));
    entt::registry scene;
    auto provider=std::make_shared<VoxelDataProvider>();
    CHECK_TEST(provider->open(temp));
    CHECK_TEST(provider->bindGrid({128,32,128,-512,-128,-512,.25f}));
    scene.ctx().insert_or_assign(provider);
    auto& store=provider->terrain();
    ProbeScheduler s;
    auto run = [&](unsigned budget=65536) {
        s.schedule({0,0,0},{1,0,0},2,1024,budget,1,&scene);
        checkSchedule(s,1024,budget);
    };
    run();
    CHECK_TEST(s.residentPages==0);
    auto add = [&](int x,unsigned layer) {
        auto tx=store.begin();
        TerrainPage page{{layer,{0,x,16,64},16,1,TerrainKind::Voxel,TerrainOp::Masked},
                         std::vector<uint8_t>(65536,255)};
        CHECK_TEST(tx && tx->put(page) && tx->commit());
    };
    add(64,1);
    add(62,2);
    run();
    CHECK_TEST(s.residentPages && s.invalidProbes==0);
    const auto start=steady_clock::now();
    for (int i=0; i<200; ++i) s.schedule({0,0,0},{1,0,0},2,1024,128,1,&scene);
    std::cout << s.residentPages << " pages, "
              << duration<double,std::micro>(steady_clock::now()-start).count()/200
              << " us/schedule (steady CPU)" << std::endl;
    CHECK_TEST(store.invalidateWorld({{300,0,0},{301,1,1}}));
    run(1);
    CHECK_TEST(!s.invalidProbes && !s.updates.front().reset);
    CHECK_TEST(store.invalidateWorld({{1,1,1},{2,2,2}}));
    run(1);
    CHECK_TEST(s.invalidProbes && s.activeProbes<s.residentPages*64);
    run();
    CHECK_TEST(!s.invalidProbes && s.convergenceMs>=0);
    ++wave6::settings.seed;
    run(1);
    CHECK_TEST(s.invalidProbes==s.residentPages*64-1 && s.activeProbes==s.residentPages*64);
    CHECK_TEST(store.undo() && store.undo());
    run();
    CHECK_TEST(!s.residentPages);
    CHECK_TEST(store.redo());
    run();
    CHECK_TEST(s.residentPages && !s.invalidProbes);
    TerrainLayerSettings hidden;
    hidden.visible=false;
    CHECK_TEST(store.configureLayer(1,hidden));
    run();
    CHECK_TEST(!s.residentPages);
    CHECK_TEST(store.stats().reads==0 && store.vistaInterests().empty());
    auto shape=scene.create();
    scene.emplace<core::UUIDComponent>(shape,12345ull);
    scene.emplace<core::VoxelNodeComponent>(shape);
    scene.emplace<core::VoxelPrimitiveComponent>(shape);
    auto& sphere=scene.emplace<core::VoxelSphereComponent>(shape);
    sphere.radius=6;
    run();
    CHECK_TEST(s.residentPages);
    sphere.radius=7;
    run(1);
    CHECK_TEST(s.invalidProbes && s.activeProbes<s.residentPages*64);
    scene.destroy(shape);
    run();
    CHECK_TEST(!s.residentPages);
    CHECK_TEST(provider->close());
    fs::remove(temp/"terrain.vta");
    fs::remove(temp/"edits.vxd");
    fs::remove(temp);
}
}

// Optional scene probe. Clone the journal only, leave the original unopened by
// the provider, and create no material, geometry or device resources.
void benchmark(const std::filesystem::path& path, std::array<float,3> eye) {
    namespace fs=std::filesystem;
    entt::registry scene;
    CHECK_TEST(core::SceneSerializer::loadFromFile(scene,path.string()));
    const auto temp=fs::temp_directory_path()/("probe-clone-"+std::to_string(steady_clock::now().time_since_epoch().count()));
    CHECK_TEST(fs::create_directory(temp));
    const auto original=editor::editDirectory(path);
    CHECK_TEST(!original.empty());
    fs::copy_file(original/"terrain.vta",temp/"terrain.vta");
    auto provider=std::make_shared<VoxelDataProvider>();
    CHECK_TEST(provider->open(temp));
    CHECK_TEST(editor::bindEditGrid(provider,core::SceneSerializer::voxelSettingsOf(scene)));
    scene.ctx().insert_or_assign(provider);
    ProbeScheduler s;
    auto schedule=[&] {s.schedule(eye,{0,-.5f,.866f},2,1024,128,1,&scene);};
    auto start=steady_clock::now();
    schedule();
    const auto cold=duration<double,std::micro>(steady_clock::now()-start).count();
    unsigned frames=1;
    while (s.invalidProbes && frames<1024) { schedule(); ++frames; }
    CHECK_TEST(s.residentPages && !s.invalidProbes);
    checkSchedule(s,1024,128);
    start=steady_clock::now();
    for (unsigned i=0; i<200; ++i) schedule();
    const auto steady=duration<double,std::micro>(steady_clock::now()-start).count()/200;
    auto& store=provider->terrain();
    CHECK_TEST(store.invalidateWorld({{eye[0],eye[1],eye[2]},{eye[0]+1,eye[1]+1,eye[2]+1}}));
    start=steady_clock::now();
    schedule();
    const auto edited=duration<double,std::micro>(steady_clock::now()-start).count();
    std::cout << path.filename() << ' ' << s.residentPages << " pages; " << frames
              << " frames to first coverage; " << cold << " us cold, " << steady
              << " us steady, " << edited << " us after edit; " << s.invalidProbes
              << " updates pending, " << s.activeProbes << " initialized, " << store.stats().reads << " terrain payload reads\n";
    CHECK_TEST(store.stats().reads==0);
    CHECK_TEST(provider->close());
    fs::remove(temp/"terrain.vta");
    fs::remove(temp/"edits.vxd");
    fs::remove(temp);
}

int main(int argc, char** argv) try {
    core::Logger::getCoreLogger()=spdlog::default_logger();
    if (argc==5) benchmark(argv[1],{std::stof(argv[2]),std::stof(argv[3]),std::stof(argv[4])});
    addressAndBudget();
    terrain();
    std::cout << "Probe scheduler tests passed\n";
} catch (const std::exception& e) {
    std::cerr << "Failed: " << e.what() << '\n';
    return 1;
}
