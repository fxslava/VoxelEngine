#include "editor/driveRuntime.h"
#include "editor/editorScene.h"
#include "physics/physicsEngine.h"
#include "core/logger.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <utility>

namespace editor {
namespace {
using namespace DirectX;
using namespace physics;
using A=DriveAction;
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point from) {
    return std::chrono::duration<double,std::milli>(Clock::now()-from).count();
}
std::string option(const char* key) {
    auto p=std::getenv(key);
    return p?p:"";
}
void interpolate(BodyState& pose,const BodyState& from,float a) {
    auto f=from.position, t=pose.position;
    pose.position={f.x+a*(t.x-f.x),f.y+a*(t.y-f.y),f.z+a*(t.z-f.z)};
    XMStoreFloat4(&pose.rotation,XMQuaternionSlerp(XMLoadFloat4(&from.rotation),XMLoadFloat4(&pose.rotation),a));
}
std::vector<BodyDesc> track(PhysicsEngine& world) {
    std::vector<BodyDesc> course;
    auto box=[&](Double3 p,Float3 half,float angle=0.f) {
        BodyDesc body;
        body.motion=MotionKind::Static;
        body.shape=ShapeKind::Box;
        body.friction=.94f;
        body.halfExtents=half;
        body.position=p;
        XMStoreFloat4(&body.rotation,XMQuaternionRotationRollPitchYaw(angle,0,0));
        if(world.createBody(body).isValid()) course.push_back(body);
    };
    box({0,299,350},{64,1,450});
    for(double side:{-1.,1.}) {
        box({64*side,300.65,350},{.18f,.7f,450});
        box({0,300.65,350+450*side},{64,.7f,.18f});
    }
    // A broad lane for speed runs and parallel lanes for obstacles and ramps.
    for(int i=0;i<13;i++) box({-12,300,16+i*2.7},{3,.06f+.025f*(i%4),.28f});
    box({12,301.25,28},{3,.12f,7},-.19f);
    box({24,301.9,32},{4,.1f,13},-.157f);
    box({24,301.9,57.65},{4,.1f,13},.157f);
    for(int i=0;i<12;i++) box({0,300,10+i*12.},{.07f,.012f,2});
    return course;
}
}

void DriveRuntime::loaded(const std::string& path) {
    settings=DriveSettings{};
    std::string name=std::filesystem::path(path).stem().string();
    if(name=="MountainCaves") {
        settings.spawn={-353.515625,-40.90,-101.5625};
        settings.yaw=2.23402144f;
    } else if(name=="Mountain") {
        settings.spawn={-175,15.55,-56.64};
        settings.yaw=-XM_PIDIV2;
    } else settings.track=true;
    ui.sceneSpawn(settings);
    route=option("ISOLITH_DRIVE_ROUTE");
    auto mode=option("ISOLITH_VEHICLE");
    if(mode=="track") settings.track=true;
    ui.visible=mode=="diagnostics" || route=="keys";
    if(settings.track) settings.spawn={0,301.1,0};
    if(route=="rough") settings.spawn.x=-12;
    if(route=="jump") settings.spawn.x=12;
    if(route=="incline") settings.spawn.x=24;
    if(route=="downhill") settings.spawn={24,305.6,45};
    if(auto p=std::getenv("ISOLITH_DRIVE_SPAWN")) {
        double x,y,z;
        float yaw;
        if(sscanf_s(p,"%lf,%lf,%lf,%f",&x,&y,&z,&yaw)==4) {
            settings.spawn={x,y,z};
            settings.yaw=yaw;
        }
    }
}

void DriveRuntime::stop(EditorCamera& camera) {
    if(frame.running) {
        camera=saved;
        LOG_INFO("[Drive] stop tick={} maxDelta={}m",frame.tick,frame.divergence);
    }
    tape.close();
    buggy.destroy();
    bodies.end();
    ground.shutdown();
    visual.clear();
    clock.reset();
    step=recover=false;
    frame={};
}

void DriveRuntime::action(DriveAction request,void* device,core::AssetManager& assets,EditorScene& scene,EditorCamera& camera) {
    if(request==A::None) return;
    if(request==A::Stop) { stop(camera); return; }
    if(request==A::Pause) { if(frame.running) frame.paused=!frame.paused; return; }
    if(request==A::Step) { step=frame.running && frame.paused; return; }
    if(request==A::Eject) {
        if(frame.running) {
            frame.possessed=!frame.possessed;
            if(frame.possessed) ui.reset();
        }
        return;
    }
    if(request==A::Record && frame.recording) {
        frame.recording=false;
        tape.close();
        frame.message="Saved vehicle-replay.jsonl";
        return;
    }
    const bool possess=request==A::Restart?frame.possessed:request!=A::Simulate;
    stop(camera);
    if(request==A::Replay && !tape.replay(settings,scene.currentPath())) {
        frame.message="Recording unavailable, invalid or from another scene";
        return;
    }
    if(settings.track && (settings.spawn.y<300.4 || std::abs(settings.spawn.x)>62 ||
                           settings.spawn.z < -98 || settings.spawn.z>798)) {
        frame.message="Use a spawn inside the track, at least 300.4 m high";
        tape.close();
        return;
    }
    if(!ground.startDriving(settings.track?nullptr:device,settings.hz)) {
        frame.message="Could not start physics";
        tape.close();
        return;
    }
    auto& world=ground.driveWorld();
    std::vector<physics::BodyDesc> course;
    if(settings.track) course=track(world);
    else bodies.begin(scene,world);
    if(!buggy.create(world,settings.car,settings.spawn,settings.yaw)) {
        stop(camera);
        frame.message="Invalid vehicle configuration or body capacity reached";
        return;
    }
    world.optimizeBroadPhase();
    visual.build(assets,course);
    saved=camera;
    frame.running=true;
    frame.parked=true;
    frame.possessed=possess;
    frame.replaying=request==A::Replay;
    if(request==A::Record) {
        frame.recording=tape.record(settings,scene.currentPath());
        if(!frame.recording) frame.message="Could not open vehicle-replay.jsonl for writing";
    }
    frame.vehicle=previous=current=buggy.sample(0);
    ui.reset();
    LOG_INFO("[Drive] start scene={} hz={} track={} possession={} spawn={},{},{}",scene.currentPath(),
        settings.hz,settings.track,possess,settings.spawn.x,settings.spawn.y,settings.spawn.z);
}

void DriveRuntime::demand() {
    interest.clear();
    auto& c=current.chassis;
    auto v=c.linearVelocity;
    interest.push_back({c.position,{v.x,v.y,v.z},{2.4,2.4,2.4}});
    bodies.demand(interest);
}

// Feed the same keyboard path as interactive play. This replay stays inside
// the headless editor and never changes OS capture or pointer coordinates.
void DriveRuntime::enqueueKeys(uint64_t f) {
    if(route!="keys") return;
    ui.replayKeys=true;
    auto& io=ImGui::GetIO();
    io.ClearEventsQueue();
    io.AddFocusEvent(true);
    io.AddKeyEvent(ImGuiMod_Alt,f==226);
    io.AddKeyEvent(ImGuiMod_Ctrl,f==192);
    io.AddKeyEvent(ImGuiMod_Shift,f==208 || f==248);
    io.AddKeyEvent(ImGuiKey_F5,f==8 || f==192 || f==208 || f==248);
    io.AddKeyEvent(ImGuiKey_F9,f==55 || f==78);
    io.AddKeyEvent(ImGuiKey_F7,f==66);
    io.AddKeyEvent(ImGuiKey_F8,f==142 || f==162);
    io.AddKeyEvent(ImGuiKey_C,f==81 || f==100 || f==117 || f==136);
    io.AddKeyEvent(ImGuiKey_W,f>=16 && f<135);
    io.AddKeyEvent(ImGuiKey_D,f>=88 && f<112);
    io.AddKeyEvent(ImGuiKey_S,f==226);
    io.AddKeyEvent(ImGuiKey_R,f==166);
    io.AddKeyEvent(ImGuiKey_Escape,f==181);
}

void DriveRuntime::tick(void* device,core::AssetManager& assets,EditorScene& scene,EditorCamera& camera,
        DriveAction request,double elapsed,uint64_t index,bool headless,bool autoPlay,unsigned visualPages) {
    const auto start=Clock::now();
    if(!index) {
        const auto mode=option("ISOLITH_VEHICLE");
        if(autoPlay || mode=="play" || mode=="track") request=A::Play;
        if(mode=="simulate") request=A::Simulate;
        if(mode=="record") request=A::Record;
        if(mode=="replay") request=A::Replay;
        if(auto path=std::getenv("ISOLITH_DRIVE_TRACE")) {
            trace.open(path);
            ticks.open(std::string(path)+".ticks");
            trace<<"frame,elapsedMs,tick,ready,active,cpuMs,bytes,pending,resident,missing,stale,rejected,hits,evictions,generateMs,insertMs,queueMs,visualPages,x,y,z,speed,contacts,paused,possessed,divergence\n";
            ticks<<"tick,physicsMs,vehicleMs,x,y,z,qx,qy,qz,qw,vx,vy,vz,contacts,speed,rpm,gear\n";
        }
    }
    if(headless && route=="lifecycle") {
        switch(index%120) {
        case 0: request=A::Play; break;
        case 42: case 55: request=A::Pause; break;
        case 48: request=A::Step; break;
        case 60: case 68: request=A::Eject; break;
        case 75: request=A::Restart; break;
        case 106: request=A::Stop; break;
        }
    }
    if(headless && route=="edit" && (index==70 || index==165)) request=A::Pause;
    // Undo can intentionally put solid matter through a stationary car.
    // Do not advance it inside a solid. Recovery here returns to the authored spawn.
    if(frame.running && !frame.collision.ready && !settings.track &&
       ((frame.possessed && !headless && ui.input().recover) ||
        (headless && route=="edit" && index==244))) request=A::Restart;
    action(request,device,assets,scene,camera);
    if(headless && !ui.replayKeys && request!=A::None) ui.reset(false);
    int contacts=0;
    if(frame.running) {
        auto& world=ground.driveWorld();
        const float dt=world.getFixedTimeStep();
        const double renderDt=headless?1./60.:elapsed;
        if(settings.track) frame.collision.ready=true;
        else {
            demand();
            frame.collision=ground.prepareDrive(scene,interest,settings.budget);
            if(ui.wantsDebug()) ground.driveDebug(frame.pages,frame.triangles,ui.wantsTriangles());
        }
        auto live=frame.possessed && (!headless || ui.replayKeys)?ui.input():physics::DriveInput{};
        recover|=live.recover;
        int count=clock.advance(renderDt,settings.hz,settings.catchUp,frame.paused,step);
        if(!frame.collision.ready) count=0;
        for(int i=0;i<count;++i) {
            if(!settings.track && i) {
                demand();
                if(!std::all_of(interest.begin(),interest.end(),[&](const auto& b){return ground.driveCovered(b,dt);})) {
                    frame.collision.ready=false;
                    break;
                }
            }
            step=false;
            live.recover=std::exchange(recover,false);
            auto input=route.empty() || ui.replayKeys?live:routeInput(route,double(frame.tick)/settings.hz);
            if(route=="edit") input=index<306?physics::DriveInput{0,0,1}:physics::DriveInput{.72f,0,0};
            // Engage the actual rear wheel brakes on spawn, including Simulate.
            // Any pedal or Space releases the latch. A recording stores the applied input.
            if(input.throttle || input.handbrake || input.recover) frame.parked=false;
            if(frame.parked) input.handbrake=1;
            if(frame.recording || frame.replaying) input=tape.input(frame.tick,input);
            if(frame.replaying) frame.parked=false;
            auto begin=Clock::now();
            buggy.drive(input,dt);
            auto solve=Clock::now();
            world.step(dt);
            auto solved=Clock::now();
            bodies.stepped();
            previous=current;
            current=buggy.sample(dt);
            if(input.recover) previous=current;
            frame.vehicle=current;
            frame.physicsMs=std::chrono::duration<double,std::milli>(solved-solve).count();
            frame.vehicleMs=std::chrono::duration<double,std::milli>(solve-begin).count()+ms(solved);
            frame.activeBodies=world.activeBodyCount();
            ++frame.tick;
            if(ticks.is_open()) {
                auto p=current.chassis.position;
                auto q=current.chassis.rotation;
                auto v=current.chassis.linearVelocity;
                int mask=0;
                for(int w=0;w<4;w++) mask|=int(current.wheels[w].contact)<<w;
                ticks<<std::setprecision(9)<<frame.tick<<','<<frame.physicsMs<<','<<frame.vehicleMs<<','<<p.x<<','<<p.y<<','<<p.z<<','<<q.x<<','<<q.y<<','<<q.z<<','<<q.w<<','<<v.x<<','<<v.y<<','<<v.z<<','<<mask<<','<<current.speed<<','<<current.rpm<<','<<current.gear<<'\n';
            }
            if(frame.recording || frame.replaying) {
                tape.sample(frame);
                frame.divergence=tape.divergence();
                if(tape.ended() || tape.failed()) {
                    frame.paused=true;
                    frame.message=tape.failed()?"Replay or recording failed":"Replay complete";
                    frame.recording=frame.replaying=false;
                    tape.close();
                    break;
                }
            }
        }
        if(!frame.collision.ready && !settings.track && !frame.collision.pending) {
            frame.message="No safe collision coverage. R to respawn or check the terrain and page budget.";
        } else if(frame.message.starts_with("No safe collision")) frame.message.clear();
        blend=frame.paused || !frame.collision.ready?1:clock.alpha();
        frame.vehicle=current;
        interpolate(frame.vehicle.chassis,previous.chassis,blend);
        for(int w=0;w<4;w++) {
            interpolate(frame.vehicle.wheels[w].pose,previous.wheels[w].pose,blend);
            contacts+=current.wheels[w].contact;
        }
        if(route=="eject" && frame.tick>=uint64_t(settings.hz)*2 && frame.possessed) {
            frame.possessed=false;
            auto p=current.chassis.position;
            camera.setPose({float(p.x),float(p.y)+60,float(p.z)-140},0,.36f,151);
        }
        if(frame.possessed) ui.camera(camera,frame,float(renderDt),[this](auto a,auto b){return ground.clipCamera(a,b);});
    }
    frame.frameCpuMs=ms(start);
    if(trace.is_open()) {
        auto p=frame.vehicle.chassis.position;
        auto& c=frame.collision;
        trace<<index<<','<<1000*elapsed<<','<<frame.tick<<','<<c.ready<<','<<frame.activeBodies<<','<<frame.frameCpuMs<<','<<c.bytes<<','<<c.pending<<','<<c.resident<<','<<c.missing<<','<<c.stale<<','<<c.rejected<<','<<c.hits<<','<<c.evictions<<','<<c.generateMs<<','<<c.insertMs<<','<<c.queueMs<<','<<visualPages<<','<<p.x<<','<<p.y<<','<<p.z<<','<<frame.vehicle.speed<<','<<contacts<<','<<frame.paused<<','<<frame.possessed<<','<<frame.divergence<<'\n';
    }
}
void DriveRuntime::submit(EditorScene& scene) {
    if(!frame.running) return;
    bodies.bind(scene,blend);
    visual.submit(scene.registry(),frame.vehicle);
}
void DriveRuntime::retire(EditorScene& scene) {
    if(!frame.running) return;
    visual.retire(scene.registry());
    bodies.restore(scene);
}
}

