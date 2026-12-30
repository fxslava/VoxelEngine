#pragma once
#include "core/profiler.h"
#include "material/flightReadout.h"
#include "editor/editorCamera.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace editor::route {
// Optional unattended benchmark only. The runner checks the scene binding and
// every swept edge against the composed Mountain clearance receipt first.
class QualificationFlight {
    using Clock=std::chrono::steady_clock;
    using Point=std::array<float,3>;
    static constexpr unsigned warmup=100, lag=8;
    static constexpr double length=15., ramp=1.5, recovery=2.5;
    std::array<Point,61> eye{};
    std::array<double,61> distance{};
    Clock::time_point start{};
    std::ofstream trace;
    bool visual=false;
    core::ProfileFrame history;
    struct Sample { double time,speed; DirectX::XMFLOAT3 pos; float yaw; };
    Sample samples[lag]{};

    void save(uint64_t frame) {
        auto& p=core::Profiler::get();
        if(!p.copyFrame(frame,history)) throw std::runtime_error("Missing flight frame");
        float first=1e20f,last=-1e20f;
        unsigned scopes=0;
        for(const auto& e:history.events) {
            if(e.lane!=uint8_t(core::ProfileLane::GpuGraphics) || e.depth)continue;
            const auto name=p.nameOf(e.nameId);
            if(name=="Scene")scopes|=1;
            if(name=="Editor UI")scopes|=2;
            if(name=="Thumbnails")scopes|=4;
            first=std::min(first,e.startMs);
            last=std::max(last,e.endMs);
        }
        if(scopes!=7 || last<=first)throw std::runtime_error("Incomplete flight GPU timestamps");
        auto& s=samples[frame%lag];
        trace<<frame+1<<','<<s.time<<','<<s.speed<<','<<s.pos.x<<','<<s.pos.y<<','<<s.pos.z
             <<','<<s.yaw<<','<<last-first<<','<<history.cpuFrameMs<<'\n';
    }
public:
    explicit QualificationFlight(const char* path) {
        if(!path) return;
        std::ifstream input(path,std::ios::binary);
        static_assert(sizeof(eye)==61*12);
        // Bind to the exact float32 nodes 312..372 in corrected_sweep. No
        // arbitrary camera input or splines outside the validated segments.
        input.read(reinterpret_cast<char*>(eye.data()),sizeof(eye));
        uint32_t checksum=2166136261u;
        for(auto& node:eye) for(float coordinate:node) {
            auto* bytes=reinterpret_cast<unsigned char*>(&coordinate);
            for(unsigned k=0;k<4;k++) checksum=(checksum^bytes[k])*16777619u;
        }
        if(!input || input.peek()!=EOF || checksum!=3244120038u)
            throw std::runtime_error("Unvalidated flight");
        for(size_t i=1;i<eye.size();i++) {
            double sq=0;
            for(unsigned k=0;k<3;k++) {
                double d=double(eye[i][k])-eye[i-1][k];
                sq+=d*d;
            }
            distance[i]=distance[i-1]+std::sqrt(sq);
        }
        visual=wave6::readout::label()!=nullptr;
        if(visual)return;
        trace.exceptions(std::ios::failbit|std::ios::badbit);
        trace.open(std::string(path)+".csv");
        trace<<"frame,t,speed,x,y,z,yaw,gpu_ms,cpu_ms\n"<<std::setprecision(15);
    }
    template<class Limit>
    bool apply(EditorCamera& camera,uint64_t frame,Limit& limit) {
        if(!visual && !trace.is_open()) return false;
        const auto now=Clock::now();
        if(frame<=warmup) start=now+(visual?std::chrono::milliseconds(2500):std::chrono::milliseconds(0));
        if(!visual && frame>=warmup+lag) save(frame-lag);
        const double seconds=std::getenv("ISOLITH_AUDIT_SEQUENCE") ?
            (double(frame)-warmup)/16. : std::chrono::duration<double>(now-start).count();
        if(visual)wave6::readout::elapsed=seconds;
        const double t=std::max(0.,seconds);
        const double v=distance.back()/(length-ramp);
        const double tail=std::max(0.,length-t);
        const double speed=v*std::min({1.,t/ramp,tail/ramp});
        const double at=t<ramp ? v*t*t/(2*ramp) : tail<ramp ?
            distance.back()-v*tail*tail/(2*ramp) : v*(t-ramp*.5);
        size_t i=1;
        while(i+1<eye.size() && distance[i]<at)++i;
        const double u=std::clamp((at-distance[i-1])/(distance[i]-distance[i-1]),0.,1.);
        auto lerp=[&](unsigned k){return float((1-u)*eye[i-1][k]+u*eye[i][k]);};
        // Smooth head turns along the path. Hold both position and orientation at rest.
        float yaw=float(.85*std::sin(12.566370614359172*at/distance.back()));
        auto& s=samples[frame%lag];
        s={t,speed,{lerp(0),lerp(1),lerp(2)},yaw};
        camera.setPose(s.pos,yaw,.65f,6.f);
        if(t>length+recovery && limit>frame+lag+2) limit=static_cast<Limit>(frame+lag+2);
        return true;
    }
};
}
