#include "compute/svo/splineSweep.h"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <random>

namespace {
    using namespace compute::svo;
    using namespace core;
    using V=DirectX::XMFLOAT3;
    using Clock=std::chrono::steady_clock;

    void require(bool test,const char* message) {
        if (!test) throw std::runtime_error(message);
    }
    void close(float a,float b) {
        require(std::abs(a-b)<.0002f,"unexpected distance");
    }
    float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }

    void profileTests() {
        VoxelSplineComponent c;
        c.smooth=false;
        for (auto kind : {SplineProfile::Circle,SplineProfile::Ellipse,SplineProfile::Rectangle,
                          SplineProfile::RoundedRectangle,SplineProfile::Trapezoid,
                          SplineProfile::Arch,SplineProfile::Ribbon}) {
            c.profile=kind;
            SplineSweep s(c);
            require(s.sdf({},4)<0,"missing profile center");
            close(s.sdf({0,0,12},4),0);
            close(s.sdf({0,0,-12.125f},4),.125f);
            require(s.sdf({5,0,0},4)>0,"profile width");
            require(s.sdf({0,4.1f,0},4)>0,"profile height");
            for (auto v:s.outline(s.controlFrame(0))) {
                v.z=0;
                require(std::abs(s.sdf(v,3))<.005f,"preview and actual section differ");
            }
        }
        c.profile=SplineProfile::Circle;
        close(SplineSweep(c).sdf({3.75f,0,0},4),-.25f);
        c.profile=SplineProfile::RoundedRectangle;
        require(SplineSweep(c).sdf({3.9f,2.9f,0},2)>0,"corner radius ignored");
        c.profile=SplineProfile::Ribbon;
        c.thickness=.8f;
        close(SplineSweep(c).sdf({0,.4f,0},2),0);
        c.profile=SplineProfile::Arch;
        SplineSweep arch(c);
        require(arch.sdf({3.5f,-2.5f,0},3)<0 && arch.sdf({3.5f,2.5f,0},3)>0,"arch springline");
        c.profile=SplineProfile::Trapezoid;
        c.topRatio=.1f;
        require(SplineSweep(c).sdf({2,2,0},3)>0,"trapezoid top ratio");
        c.profile=SplineProfile::Custom;
        c.offset={.5f,0};
        c.rotation=90;
        c.scale={2,1};
        const auto annulus=[](float x,float y) { return std::abs(std::sqrt(x*x+y*y)-.7f)-.15f; };
        SplineSweep ring(c);
        require(ring.sdf({0,.5f,0},4,annulus)>0 && ring.sdf({0,6.1f,0},4,annulus)<0,"custom hole");
        require(ring.sdf({0,6.1f,0},4)>0,"missing reference contributed geometry");

        c=VoxelSplineComponent{};
        c.points[0].radius=1;
        c.points[1].radius=3;
        close(SplineSweep(c).sdf({2,0,0},3),0);
        c.points[0].position.z=-1;
        c.points[1].position.z=1;
        SplineSweep shortSweep(c);
        close(shortSweep.sdf({0,0,-1.125f},4),.125f);
        close(shortSweep.sdf({0,0,1.125f},4),.125f);
        c.points[0].position.z=-12;
        c.points[1].position.z=12;
        c.profile=SplineProfile::Rectangle;
        c.points[1].roll=180;
        require(SplineSweep(c).sdf({0,3.8f,0},3)<0,"roll");
    }

    void frameTests() {
        VoxelSplineComponent c;
        c.points={{{0,-12,0}},{{0,0,0}},{{0,0,0}},{{0,12,0}},{{8,20,0}},
                  {{16,12,0}},{{16,0,0}},{{16,-12,0}},{{8,-16,0}}};
        c.profile=SplineProfile::Ribbon;
        for (const bool loop:{false,true}) for (const bool curve:{false,true}) {
            c.closed=loop;
            c.smooth=curve;
            const SplineSweep s(c);
            for (const auto& k:s.segments()) {
                close(dot(k.right,k.right),1);
                close(dot(k.up,k.up),1);
                close(dot(k.right,k.dir),0);
                close(dot(k.right,k.up),0);
                close(dot(k.dir,k.up),0);
                require(k.length>0,"collapsed chord");
            }
            for (auto v:c.points)
                require(loop?s.sdf(v.position,1)<0:s.sdf(v.position,1)<.0001f,"gap at join");
            require(s.segments().front().first==uint32_t(!loop) && s.segments().back().last==uint32_t(!loop),"loop caps");
        }
        c.points={{{0,0,0}},{{0,0,0}}};
        SplineSweep empty(c);
        require(empty.bounds().isEmpty() && empty.sdf({},1)==1,"degenerate line contributed geometry");
        c.points={{{0,0,0},{0,16,0}},{{8,0,0},{0,-16,0}}};
        c.closed=false;
        c.profile=SplineProfile::Circle;
        require(SplineSweep(c).sdf({4,4,0},5)<-3.9f,"edited tangent ignored");
        c.points={{{-8,0,-8}},{{8,0,8}},{{-8,0,8}},{{8,0,-8}}};
        c.smooth=false;
        require(SplineSweep(c).sdf({},5)<-3.9f,"self-intersection seam");
    }

    void stress() {
        VoxelSplineComponent c;
        c.profile=SplineProfile::RoundedRectangle;
        c.points.clear();
        for (int i=0;i<=256;++i) {
            const float z=i*8.f;
            c.points.push_back({{12*std::sin(z*.02f),2*std::sin(z*.03f),z}});
        }
        const SplineSweep base(c);
        c.points[128].position.x+=1.25f;
        const SplineSweep edit(c,1.42f,&base), fresh(c);
        require(edit.rebuiltSpans()<=5,"nonlocal geometry reconstruction");
        const auto dirty=edit.changedBounds(base);
        require(!dirty.empty() && dirty.size()<base.segments().size()/8,"nonlocal density invalidation");
        for (auto b:dirty)
            require(b.min.z>990 && b.max.z<1058,"unaffected distant pages invalidated");
        require(edit.changedBounds(fresh).empty(),"cache disagrees with cold compile");
        require(!edit.intersects({{100,-2,0},{120,2,2048}},5),"false positive broadphase");

        // Check the stackless index against a very broad traversal which
        // cannot cull before finding its first candidate, and cross-check
        // sampled signs after rebuilding all spans from scratch.
        const auto slice=[](float,float){return 1e9f;};
        std::mt19937 rng(711);
        std::uniform_real_distribution<float> z(-2,2050), lateral(-10,10);
        std::vector<V> probes;
        for (int i=0;i<100000;++i) {
            const float t=z(rng);
            probes.push_back({12*std::sin(t*.02f)+lateral(rng),lateral(rng),t});
            if (i<2048) close(edit.sdf(probes.back(),2),std::min(2.f,fresh.sdf(probes.back(),10000)));
        }
        uint32_t counter=0;
        double total=0;
        const auto start=Clock::now();
        for (auto p:probes) total+=edit.sdf(p,2,slice,&counter);
        const auto middle=Clock::now();
        require(counter<probes.size()*24,"excessive leaf count");
        uint32_t built=0;
        for (int i=0;i<250;++i) {
            c.points[128].position.x+=.001f;
            const SplineSweep updated(c,1.42f,&base);
            built+=updated.rebuiltSpans();
        }
        const auto done=Clock::now();
        std::printf("2048 m, 256 spans, %zu chords, %zu bytes, %u rebuilt spans, %zu dirty boxes\n",
                    edit.segments().size(),edit.bytes(),edit.rebuiltSpans(),dirty.size());
        std::printf("%.2f leaf tests/query, %.1f ns/query, %.2f us/edit, checksums %.4f %u\n",
                    double(counter)/probes.size(),
                    std::chrono::duration<double,std::nano>(middle-start).count()/probes.size(),
                    std::chrono::duration<double,std::micro>(done-middle).count()/250,total,built);
    }
}

int main() {
    try {
        profileTests();
        frameTests();
        stress();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"Spline sweep failure: %s\n",e.what());
        return 1;
    }
}
