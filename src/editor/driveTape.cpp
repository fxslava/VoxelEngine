#include "editor/driveTape.h"
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace editor {
namespace {
using Json=nlohmann::json;

constexpr int version=1;

template<class V> Json xyz(const V& v) { return Json::array({v.x,v.y,v.z}); }
Json header(const DriveSettings& s,const std::string& scene) {
    const auto& c=s.car;
    const auto& b=s.budget;
    // Initial linear and angular velocity are zero. No stochastic inputs.
    return {{"version",version},{"scene",scene},{"seed",0},{"hz",s.hz},{"catchUp",s.catchUp},
            {"track",s.track},{"spawn",xyz(s.spawn)},{"yaw",s.yaw},
            {"velocity",{0,0,0}},{"angular",{0,0,0}},
            {"car",{{"mass",c.mass},{"torque",c.torque},{"finalDrive",c.finalDrive},{"springHz",c.springHz},
                    {"damping",c.damping},{"travel",c.travel},{"friction",c.friction},{"steerDegrees",c.steerDegrees},
                    {"antiRoll",c.antiRoll},{"com",xyz(c.com)},{"tester",c.tester}}},
            {"budget",{{"detail",b.detail},{"prepared",b.prepared},{"predictive",b.predictive},
                       {"memoryMB",b.memoryMB},{"pages",b.pages}}}};
}

void require(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid vehicle input tape");
}
double number(const Json& value,double low,double high) {
    require(value.is_number());
    const auto n=value.get<double>();
    require(n>=low && n<=high);
    return n;
}
int integer(const Json& value,int low,int high) {
    require(value.is_number_integer());
    return static_cast<int>(number(value,low,high));
}
physics::Double3 vector3(const Json& v,double limit=1.e7) {
    require(v.is_array() && v.size()==3);
    return {number(v[0],-limit,limit),number(v[1],-limit,limit),number(v[2],-limit,limit)};
}
DriveSettings settings(const Json& h,const std::string& scene) {
    DriveSettings s;
    require(h.at("version")==version && h.at("scene")==scene && h.at("seed")==0);
    vector3(h.at("velocity"),0);
    vector3(h.at("angular"),0);
    s.hz=integer(h.at("hz"),60,240);
    s.catchUp=integer(h.at("catchUp"),1,32);
    s.track=h.at("track").get<bool>();
    s.spawn=vector3(h.at("spawn"));
    s.yaw=float(number(h.at("yaw"),-1.e5,1.e5));
    const auto& b=h.at("budget");
    auto& p=s.budget;
    p.detail=float(number(b.at("detail"),1,200));
    p.prepared=float(number(b.at("prepared"),p.detail,200));
    p.predictive=float(number(b.at("predictive"),p.prepared,400));
    p.pages=integer(b.at("pages"),32,1024);
    p.memoryMB=integer(b.at("memoryMB"),8,1024);
    auto& c=s.car;
    const auto& v=h.at("car");
    c.mass=float(number(v.at("mass"),400,2000));
    c.torque=float(number(v.at("torque"),100,600));
    c.finalDrive=float(number(v.at("finalDrive"),2,7.5));
    c.springHz=float(number(v.at("springHz"),.8f,4));
    c.damping=float(number(v.at("damping"),.1f,1.5));
    c.travel=float(number(v.at("travel"),.12f,.60f));
    c.friction=float(number(v.at("friction"),.2f,3));
    c.steerDegrees=float(number(v.at("steerDegrees"),10,50));
    c.antiRoll=float(number(v.at("antiRoll"),0,15000));
    c.tester=integer(v.at("tester"),0,2);
    const auto com=vector3(v.at("com"),.35f);
    c.com={float(com.x),float(com.y),float(com.z)};
    return s;
}

Json readLine(std::ifstream& in) {
    char line[16384];
    require(bool(in.getline(line,sizeof(line))));
    // The schema nests at most three levels. Limit malformed files before
    // accepting any input, even if an individual line fits the byte limit.
    return Json::parse(line,[](int depth,Json::parse_event_t,Json&) {
        require(depth<=5);
        return true;
    });
}
}

void DriveTape::close() {
    if (source.is_open()) source.close();
    if (sink.is_open()) sink.close();
    sink.clear();
    source.clear();
    peakMetres=0;
    nextTick=0;
    finished=error=false;
}

bool DriveTape::record(const DriveSettings& s,const std::string& scene) {
    close();
    try {
        const auto h=header(s,scene);
        settings(h,scene); // Never replace a tape with an unplayable setup.
        const auto line=h.dump();
        require(line.size()<16383);
        sink.open(path,std::ios::trunc);
        require(bool(sink<<line<<'\n'));
        return true;
    } catch (const std::exception&) {
        close();
        finished=error=true;
        return false;
    }
}

bool DriveTape::replay(DriveSettings& target,const std::string& scene) {
    close();
    try {
        source.open(path);
        const auto restored=settings(readLine(source),scene);
        require(readTick());
        target=restored;
        return true;
    } catch (const std::exception&) {
        close();
        finished=error=true;
        return false;
    }
}

// One tick of lookahead keeps long recordings bounded. Validate each input
// and reference pose before use. A corrupt tail stops at the last good tick.
bool DriveTape::readTick() {
    if (source.peek()==std::char_traits<char>::eof()) {
        finished=true;
        error=source.bad();
        return false;
    }
    const auto row=readLine(source);
    require(row.at("tick").is_number_unsigned() && row.at("tick")==nextTick);
    const auto& u=row.at("input");
    require(u.is_array() && u.size()==4);
    controls={float(number(u[0],-1,1)),float(number(u[1],-1,1)),float(number(u[2],0,1)),u[3].get<bool>()};
    reference=vector3(row.at("position"));
    vector3(row.at("velocity"));
    vector3(row.at("angular"));
    const auto& q=row.at("rotation");
    require(q.is_array() && q.size()==4);
    double norm=0;
    for (auto& axis:q) {
        const double a=number(axis,-1.001,1.001);
        norm+=a*a;
    }
    require(std::abs(norm-1)<.01);
    integer(row.at("contacts"),0,15);
    return true;
}

physics::DriveInput DriveTape::input(uint64_t tick,physics::DriveInput live) {
    if (!source.is_open() && !sink.is_open()) return live;
    if (finished || tick!=nextTick) {
        if (!finished) finished=error=true;
        return {};
    }
    if (sink.is_open()) controls=live;
    return controls;
}

void DriveTape::sample(const DriveFrame& f) {
    if (finished || (!source.is_open() && !sink.is_open())) return;
    try {
        require(f.tick==nextTick+1);
        const auto& body=f.vehicle.chassis;
        const auto p=body.position;
        if (source.is_open()) {
            peakMetres=std::max(peakMetres,std::hypot(reference.x-p.x,reference.y-p.y,reference.z-p.z));
            ++nextTick;
            readTick();
            return;
        }
        const auto q=body.rotation;
        const auto& c=f.collision;
        int contacts=0;
        for (int i=0;i<4;i++) if (f.vehicle.wheels[i].contact) contacts|=1<<i;
        const Json row{
            {"tick",nextTick},{"input",{controls.throttle,controls.steer,controls.handbrake,controls.recover}},
            {"position",xyz(p)},{"rotation",{q.x,q.y,q.z,q.w}},{"velocity",xyz(body.linearVelocity)},
            {"angular",xyz(body.angularVelocity)},{"contacts",contacts},{"gear",f.vehicle.gear},
            {"rpm",f.vehicle.rpm},{"speed",f.vehicle.speed},{"physicsMs",f.physicsMs},
            {"vehicleMs",f.vehicleMs},{"previousRuntimeMs",f.frameCpuMs},{"active",f.activeBodies},
            {"cache",{{"bytes",c.bytes},{"pending",c.pending},{"resident",c.resident},{"missing",c.missing},
                      {"stale",c.stale},{"evictions",c.evictions},{"hits",c.hits},{"rejected",c.rejected},
                      {"queueMs",c.queueMs},{"generateMs",c.generateMs},{"insertMs",c.insertMs}}}};
        sink<<row.dump()<<'\n';
        if (++nextTick%120==0) sink.flush();
        require(bool(sink));
    } catch (const std::exception&) {
        finished=error=true;
    }
}

physics::DriveInput routeInput(const std::string& route,double seconds) {
    const float t=float(seconds);
    if (route=="straight") return {t<6?1.f:t<9?-1.f:0.f,0,t>=9?1.f:0.f};
    if (route=="slalom") return {t<3?.8f:.35f,t<2?0.f:.58f*std::sin((t-2)*2.8f)};
    if (route=="incline") return {1,0};
    if (route=="downhill") return {t<2?.35f:t<4?-.48f:0.f,0,t>=4?1.f:0.f};
    if (route=="rough") return {.55f,.15f*std::sin(t*1.5f)};
    if (route=="jump") return {t<5?1.f:0.f,0,t>=8?1.f:0.f};
    if (route=="boundary") return {.75f,.07f};
    if (route=="fast") return {1,0};
    if (route=="cave") return {t<2?.45f:.20f,0};
    if (route=="eject") return {.65f,0};
    return {};
}
}
