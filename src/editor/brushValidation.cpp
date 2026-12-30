#include "editor/brushValidation.h"
#include "editor/smoothValidation.h"
#include "compute/svo/terrainAuthoring.h"
#include "compute/svo/terrainTiming.h"
#include "core/logger.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace editor {
namespace {
using namespace compute::svo;
#ifdef VOXEL_DX12_ONLY
constexpr auto backend = "DX12";
#else
constexpr auto backend = "CUDA";
#endif
constexpr int count = 32 * 32 * 32;

// Bilinear patches of this asymmetric polynomial reproduce the continuous
// function exactly. The reference needs no texture sampling code. Odd row
// width and non-repeated bytes exercise R16 upload pitch and precision.
double polynomial(double x, double y) {
    return 1739 + 4129*x + 2357*y + 1289*x*y;
}

std::shared_ptr<const AlphaMask> gradient() {
    auto mask = std::make_shared<AlphaMask>();
    mask->width = 7;
    mask->height = 4;
    for(unsigned y=0; y<mask->height; ++y)
        for(unsigned x=0; x<mask->width; ++x)
            mask->pixels.push_back(static_cast<uint16_t>(polynomial(x,y)));
    return mask;
}

// Evaluate analytically in the brush's local coordinate system, independent
// of production falloff, projection, density and quantization functions.
struct Local {
    double x, y, depth;
    Local(const TerrainKernelInput& cmd, int index) {
        const auto& dab = cmd.dab;
        const double pitch = cmd.pitch;
        const double dx = (cmd.origin.x + (index%32)*pitch - dab.center.x) / dab.radius;
        const double dz = (cmd.origin.z + (index/32%32)*pitch - dab.center.z) / dab.radius;
        const double dy = cmd.height ? 0 : (cmd.origin.y + (index/1024)*pitch - dab.center.y) / dab.radius;
        auto dot = [&](TerrainPoint axis) { return axis.x*dx + axis.y*dy + axis.z*dz; };
        x = dot(dab.projection.tangent);
        y = dot(dab.projection.bitangent);
        depth = dot(dab.projection.normal);
    }
    double mask(const BrushProjection& p) const {
        if(!p.alpha) return 1;
        if(std::abs(depth)>p.depth) return 0;
        const double angle = p.rotation * (std::acos(-1.)/180.);
        const double u = (std::cos(angle)*x + std::sin(angle)*y) / p.scale;
        const double v = (std::cos(angle)*y - std::sin(angle)*x) / p.scale;
        if(std::max(std::abs(u),std::abs(v))>1) return 0;
        const double f = polynomial((u+1)*3, (v+1)*1.5)/65535.;
        return p.intensity * (p.inverted ? 1-f : f);
    }
    double clay(const TerrainDab& dab) const {
        const auto& p = dab.projection;
        const double z = p.ellipsoid ? depth/p.depth : depth;
        const double d2 = x*x + y*y + z*z;
        const double h = dab.hardness;
        const double radial = std::pow(std::clamp((1-d2)/std::max(1-h*h,1e-6),0.,1.), dab.falloff);
        return (dab.invert ? -127. : 127.) * dab.strength * radial * mask(p);
    }
};

struct Error {
    const char* name;
    double peak = 0;
    int samples = 0;
    bool check(int i, double value, double expected, double tolerance) {
        const double error = std::abs(value - expected);
        if(!std::isfinite(error) || error>tolerance) {
            LOG_ERROR("[BrushValidation] backend={} case={} index={} actual={} expected={} tolerance={}",
                      backend,name,i,value,expected,tolerance);
            return false;
        }
        peak = std::max(peak,error);
        ++samples;
        return true;
    }
    void report() const {
        LOG_INFO("[BrushValidation] backend={} case={} samples={} max_error={:.8f}",backend,name,samples,peak);
    }
};

TerrainDab sphere() {
    TerrainDab dab;
    dab.center = {16,16,16};
    dab.tool = TerrainTool::ClayBuild;
    dab.radius = 13;
    dab.strength = .73f;
    dab.hardness = 0;
    dab.falloff = 3;
    return dab;
}

struct Probe {
    TerrainDispatch run;
    std::vector<uint8_t> density = std::vector<uint8_t>(count);
    std::vector<uint8_t> result = std::vector<uint8_t>(count);
    std::vector<float> carry = std::vector<float>(count);
    explicit Probe(void* device) : run(makeTerrainDispatch(device)) {}

    // One second of exposure has the same analytic answer for every frame
    // count. Check exact final bytes as well as reconstructed sub-byte values.
    // The integer sphere samples every axis permutation and reflection.
    bool stationary(int fps, bool invert) {
        TerrainDab dab = sphere();
        dab.invert = invert;
        std::fill(density.begin(),density.end(),100);
        std::fill(carry.begin(),carry.end(),0.f);
        TerrainKernelInput cmd{dab,{},1,nullptr,nullptr,0,false,0,carry.data()};
        cmd.dab.strength = frameStrength(dab,true,1.f/fps);
        for(int frame=0; frame<fps; ++frame) {
            cmd.input = density.data();
            cmd.output = result.data();
            if(!run(cmd)) return false;
            result.swap(density);
        }
        Error error{invert ? "stationary_cut" : "stationary_build"};
        for(int i=0; i<count; ++i) {
            const double expected = 100 + Local(cmd,i).clay(dab);
            if(!error.check(i,density[i],std::round(expected),0) ||
               !error.check(i,density[i]+double(carry[i]),expected,.004)) return false;
        }
        LOG_INFO("[BrushValidation] backend={} case={} fps={} center_byte={} max_error={:.8f}",
                 backend,error.name,fps,int(density[16*1057]),error.peak);
        return true;
    }

    // Center on a brick seam. Both sides must match a single continuous field
    // in world coordinates, including off-axis samples and fractional carry.
    bool seam(const char* name, const TerrainDab& dab) {
        Error error{name}, quantized{"nearest_byte"};
        for(float originX : {-17.f,-1.f}) {
            std::fill(density.begin(),density.end(),117);
            std::fill(carry.begin(),carry.end(),0.f);
            TerrainKernelInput cmd{dab,{originX,.5f,-9},.5f,density.data(),result.data(),0,false,0,carry.data()};
            if(!run(cmd)) return false;
            for(int i=0; i<count; ++i) {
                const double expected = std::clamp(117 + Local(cmd,i).clay(dab),0.,255.);
                if(!error.check(i,result[i]+double(carry[i]),expected,.001) ||
                   !quantized.check(i,result[i],expected,.501)) return false;
            }
        }
        error.report();
        return true;
    }

    // Grow solid material through the isovalue in initially empty space.
    // Previously accumulated fractions must survive movement out of support.
    bool moving() {
        auto dab = sphere();
        dab.radius = 9;
        dab.strength = .06f;
        std::fill(density.begin(),density.end(),0);
        std::fill(carry.begin(),carry.end(),0.f);
        std::vector<double> expected(count);
        TerrainKernelInput cmd{dab,{},1,nullptr,nullptr,0,false,0,carry.data()};
        for(int i=0; i<32; ++i) {
            cmd.dab.center.x = 12.125f + .25f*i;
            cmd.input = density.data();
            cmd.output = result.data();
            if(!run(cmd)) return false;
            result.swap(density);
            for(int j=0; j<count; ++j) expected[j] += Local(cmd,j).clay(cmd.dab);
        }
        Error error{"moving_build"};
        for(int i=0; i<count; ++i)
            if(!error.check(i,density[i]+double(carry[i]),expected[i],.002)) return false;
        error.report();
        return density[16*1057]>127;
    }

    // Compare every byte, including sub-byte carry, with the polynomial
    // ramp at an independently calculated UV. Samples cross negative tile
    // boundaries and the moving cursor visits a non-integral world path.
    bool maskedCuts(bool world,bool moving) {
        auto d=sphere();
        d.radius=9;
        d.strength=.04f;
        d.invert=true;
        auto& p=d.projection;
        p.alpha=gradient();
        p.scale=2;
        p.mapping.world=world;
        p.mapping.offset={.125f,-.375f};
        std::fill(density.begin(),density.end(),200);
        std::fill(carry.begin(),carry.end(),0.f);
        std::vector<double> expected(count,200.);
        TerrainKernelInput cmd{d,{-16,0,-16},1,nullptr,nullptr,0,false,0,carry.data()};
        for(int frame=0;frame<24;frame++) {
            cmd.dab.center={moving ? -3.125f+.25f*frame : .125f,16,.25f};
            cmd.input=density.data();
            cmd.output=result.data();
            if(!run(cmd)) return false;
            result.swap(density);
            for(int i=0;i<count;++i) {
                const double wx=i%32-16, wz=i/32%32-16;
                const double x=wx-cmd.dab.center.x, y=i/1024-16, z=wz-cmd.dab.center.z;
                const double radial=std::max(0.,1.-(x*x+y*y+z*z)/81.);
                double u=.5+(world ? (wx-.125)/4 : x/36);
                double v=.5+(world ? (wz+.375)/4 : z/36);
                if(world) { u-=std::floor(u); v-=std::floor(v); }
                const double alpha=polynomial(6*u,3*v)/65535.;
                expected[i]-=127.*d.strength*radial*radial*radial*alpha;
            }
        }
        Error error{world ? (moving?"world_moving_cut":"world_held_cut") :
                            (moving?"local_moving_cut":"local_held_cut")};
        for(int i=0;i<count;++i)
            if(!error.check(i,density[i]+double(carry[i]),expected[i],.001)) return false;
        error.report();
        return true;
    }

    bool height(const BrushProjection& projection) {
        std::array<float,1152> src{};
        std::array<float,1024> dst{};
        src.fill(24.f);
        auto dab = sphere();
        dab.tool = TerrainTool::Raise;
        dab.strength = 1.5f;
        dab.projection = projection;
        TerrainKernelInput cmd{dab,{},1,reinterpret_cast<const uint8_t*>(src.data()),
                               reinterpret_cast<uint8_t*>(dst.data()),0,true};
        if(!run(cmd)) return false;
        Error error{"height_raise"};
        for(int i=0; i<1024; ++i) {
            const Local point(cmd,i);
            const double t = std::hypot(point.x,point.y);
            const double expected = 24 + 1.5*std::pow(std::max(0.,1-t),3)*point.mask(projection);
            if(!error.check(i,dst[i],expected,.00005)) return false;
        }
        error.report();
        return true;
    }

    // Time warm dispatch through fence completion and host readback. The wait
    // counter overlaps this interval. Neither is an isolated GPU timestamp.
    bool benchmark(const TerrainDab& dab) {
        std::fill(density.begin(),density.end(),117);
        TerrainKernelInput cmd{dab,{},1,density.data(),result.data(),0,false,0,carry.data()};
        constexpr int rounds = 101;
        std::array<double,rounds> dispatch{}, wait{};
        for(int i=-5; i<rounds; ++i) {
            std::fill(carry.begin(),carry.end(),0.f);
            terrainTiming = {};
            if(!run(cmd)) return false;
            if(i<0) continue;
            using Micros = std::chrono::duration<double,std::micro>;
            dispatch[i] = Micros(terrainTiming.dispatch).count();
            wait[i] = Micros(terrainTiming.dispatchWait).count();
        }
        std::sort(dispatch.begin(),dispatch.end());
        std::sort(wait.begin(),wait.end());
        LOG_INFO("[BrushBenchmark] backend={} brush={} frames={} dispatch_median_us={:.2f} "
                 "dispatch_p95_us={:.2f} wait_median_us={:.2f}",
                 backend,dab.projection.alpha ? "alpha" : "sphere",rounds,
                 dispatch[rounds/2],dispatch[rounds*95/100],wait[rounds/2]);
        return true;
    }

    // At a solid-air jump, a quarter-pitch sweep must transport exactly
    // 254/4 bytes into the receiving side. A half mask halves this again.
    // The donor lies in a different page and the next plane is saturated.
    bool surfaceClay() {
        std::vector<uint8_t> region(count*7);
        auto half=std::make_shared<AlphaMask>();
        half->width=half->height=1;
        half->pixels={32768};
        Error error{"surface_clay"};
        for(bool cut:{false,true}) for(bool masked:{false,true}) {
            auto d=sphere();
            d.surfaceClay=true;
            d.strength=.125f;
            d.invert=cut;
            d.center.y=cut?31.f:0.f;
            if(masked) d.projection.alpha=half;
            const int face=cut?3:2;
            const int before=cut?254:0;
            std::fill(region.begin(),region.end(),uint8_t(before));
            std::fill_n(region.begin()+count*(face+1),count,uint8_t(254-before));
            std::fill(carry.begin(),carry.end(),0.f);
            TerrainKernelInput cmd{d,{},1,region.data(),result.data(),1u<<face,false,0,carry.data()};
            if(!run(cmd)) return false;
            const int center=16*33+1024*int(d.center.y);
            const int interior=center+(cut?-1024:1024);
            const double move=63.5*(cut?-1:1)*(masked ? 32768./65535 : 1.);
            if(!error.check(center,result[center]+carry[center],before+move,.001) ||
               !error.check(interior,result[interior]+carry[interior],before,0)) return false;
        }
        error.report();
        return true;
    }

    bool test() {
        if(!surfaceClay()) return false;
        for(int fps : {30,60,120})
            if(!stationary(fps,false) || !stationary(fps,true)) return false;

        if(!moving()) return false;
        for(bool world:{false,true})
            if(!maskedCuts(world,false) || !maskedCuts(world,true)) return false;
        TerrainDab dab = sphere();
        dab.center = {-1.25f,8.35f,-1.23f};
        dab.radius = 6.9f;
        dab.strength = 2.4f;
        if(!seam("saturate_build",dab)) return false;
        dab.invert = true;
        if(!seam("saturate_cut",dab)) return false;

        dab.invert = false;
        dab.hardness = .21f;
        dab.falloff = 2.25f;
        dab.strength = .84f;
        auto& p = dab.projection;
        p.alpha = gradient();
        p.rotation = 37;
        p.scale = .723f;
        p.depth = .437f;
        p.intensity = .67f;
        if(!seam("horizontal",dab) || !height(p)) return false;
        auto projected = sphere();
        projected.projection = p;
        p.normal = {1,0,0};
        p.tangent = {0,-1,0};
        p.inverted = true;
        if(!seam("cliff_inverted",dab)) return false;
        p.normal = {0,.6f,.8f};
        p.tangent = {1,0,0};
        p.bitangent = {0,-.8f,.6f};
        p.inverted = false;
        p.ellipsoid = true;
        if(!seam("slope_ellipsoid",dab)) return false;
        p.normal = {0,-1,0};
        p.bitangent = {0,0,-1};
        p.depth = 1.35f;
        dab.invert = true;
        if(!seam("overhang_cut",dab)) return false;
        p.alpha.reset();
        if(!seam("ellipsoid_solid",dab)) return false;
        return benchmark(sphere()) && benchmark(projected);
    }
};
} // namespace

bool validateBrushKernels(void* device) {
    struct ProbeScope {
        TerrainTiming previous=terrainTiming;
        bool active=terrainProbeActive;
        ProbeScope(){ terrainProbeActive=true; }
        ~ProbeScope(){ terrainTiming=previous; terrainProbeActive=active; }
    } scope;
    const bool clay = device && Probe(device).test();
    const bool smooth = device && smooth_validation::run(makeTerrainDispatch(device),[](const auto& r,bool ok) {
        LOG_INFO("[SmoothValidation] backend={} voxel={} cold={} sign={} fps={} borders={} center={} expected={} max_error={} drift={} passed={}",
                 backend,r.voxel,r.cold,r.sign,r.fps,r.borders,r.center,r.expected,r.maxError,r.drift,int(ok));
    });
    const bool passed = clay && smooth;
    LOG_INFO("[BrushValidation] backend={} passed={}",backend,int(passed));
    return passed;
}
} // namespace editor
