// Offline comparison for ISOLITH_MATERIAL_DUMP. No driver or GPU needed.
#include "material/contract.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <span>

using uint = std::uint32_t;
#define W6_FN inline
#define W6_FLOOR std::floor
#define W6_ABS std::abs
#define W6_POW std::pow
#define W6_SQRT std::sqrt
#define W6_SIN std::sin
#include "shaders/w6Geology.hlsli"

namespace {
using wave6::Job;
using wave6::Sample;
using Features=std::span<const uint16_t>;
constexpr int byteTolerance=2;
static_assert(std::endian::native==std::endian::little);
static_assert(sizeof(W6Out)==sizeof(Sample));

void require(bool ok,const char* why) {
    if(!ok) throw std::runtime_error(why);
}

// Decode FP16 independently of DirectX, HLSL and CUDA.
double halfValue(uint16_t h) {
    int exponent=(h>>10)&31;
    require(exponent!=31,"nonfinite FP16 latent");
    double fraction=(h&1023)/1024.;
    double v=std::ldexp(exponent ? 1.+fraction : fraction, exponent ? exponent-15 : -14);
    return h&32768 ? -v : v;
}

struct Position {
    float x,y,z;
    double fx,fy,fz;
};
Position position(const Job& j,int t) {
    auto axis=[&](int brick,int shift,float origin) {
        double g=4.*brick+((t>>shift)&3);
        double scaled=std::ldexp(g,j.key.lod-int(j.latentLod));
        float world=float(origin+std::ldexp(double(j.step)*g,j.key.lod));
        require(std::isfinite(world) && std::abs(world)<250000.f,"world coordinate outside diagnostic range");
        return std::pair{world,scaled-std::floor(scaled)};
    };
    auto [x,fx]=axis(j.key.x,0,j.ox);
    auto [y,fy]=axis(j.key.y,2,j.oy);
    auto [z,fz]=axis(j.key.z,4,j.oz);
    return {x,y,z,fx,fy,fz};
}

// Explicit sums in FP64, no device corner cache or chained lerps.
W6In interpolate(const Job& j,Features features,int t) {
    auto p=position(j,t);
    std::array<double,21> solid{},skin{};
    auto axis=[](double fraction,bool high) {return high ? fraction : 1.-fraction;};
    for (int i=0;i<8;++i) {
        auto base=size_t(j.solid[i])*j.components;
        double weight=axis(p.fx,i&1)*axis(p.fy,i&2)*axis(p.fz,i&4);
        for(int c=8;c<=15;++c) solid[c]+=weight*halfValue(features[base+c]);
    }
    for (int i=0;i<4;++i) {
        auto base=size_t(j.surface[i])*j.components;
        double weight=axis(p.fx,i&1)*axis(p.fz,i&2);
        for(int c=8;c<=20;++c) skin[c]+=weight*halfValue(features[base+c]);
    }
    W6In a{};
    a.x=p.x; a.y=p.y; a.z=p.z; a.spacing=std::ldexp(j.step,j.key.lod);
    a.r=float(solid[8]); a.g=float(solid[9]); a.b=float(solid[10]);
    a.rough=float(solid[11]); a.metal=float(solid[12]); a.vein=float(solid[13]);
    a.relief=float(solid[14]); a.phase=float(solid[15]);
    a.sr=float(skin[8]); a.sg=float(skin[9]); a.sb=float(skin[10]);
    a.srough=float(skin[11]); a.smetal=float(skin[12]); a.svein=float(skin[13]);
    a.srelief=float(skin[14]); a.height=float(skin[15]);
    a.nx=float(skin[16]); a.ny=float(skin[17]); a.nz=float(skin[18]);
    a.grass=float(skin[19]); a.snow=float(skin[20]); a.surface=float(j.flags&1u);
    a.seed=j.seed; a.layer=j.layer; a.gain=j.gain;
    return a;
}

void selfTest() {
    require(halfValue(1)==std::ldexp(1.,-24) && halfValue(0xfc00-1)==-65504.,"FP16 limits");
    int tested=0;
    for(uint stride:{32u,256u}) for(uint lod:{5u,6u,7u}) for(int decoded=-4;decoded<=3;++decoded)
    for(int key:{-33,-9,-1,0,7,31}) {
        Job j{};
        j.components=stride; j.latentLod=lod; j.key={key,-key-1,key+2,decoded};
        j.step=2000.f/4096; j.ox=j.oz=-1000; j.oy=-50;
        std::vector<uint16_t> data(256*stride);
        // Deliberately discontiguous support with exact affine FP16 samples.
        for(int i=0;i<8;++i) {
            uint v=j.solid[i]=uint(247-19*i);
            data[v*stride+8]=uint16_t(0x3800+i*128); // .5 + i/16
            data[v*stride+11]=0x3800;
        }
        for(int i=0;i<4;++i) {
            uint v=j.surface[i]=uint(63-17*i);
            data[v*stride+8]=uint16_t(0x3800+i*128);
            data[v*stride+15]=uint16_t(0x5600+i*16); // 96 + i
        }
        for(int t=0;t<64;++t) {
            auto a=interpolate(j,data,t);
            int n=1<<(lod-decoded);
            auto frac=[&](int k,int shift) {return double(((k*4+((t>>shift)&3))%n+n)%n)/n;};
            double x=frac(key,0), y=frac(-key-1,2), z=frac(key+2,4);
            require(std::abs(a.r-(.5+(x+2*y+4*z)/16))<=2.e-5,"solid affine");
            require(std::abs(a.sr-(.5+(x+2*z)/16))<=2.e-5,"surface affine");
            require(std::abs(a.height-(96+x+2*z))<=.001,"height affine");
            require(a.rough==.5f,"constant");
            ++tested;
        }
    }
    std::cout<<"PASS CPU interpolation samples="<<tested<<"\n";
}

template<typename T> void read(std::istream& f,T* p,size_t count) {
    require(bool(f.read(reinterpret_cast<char*>(p),sizeof(T)*count)),"truncated capture");
}

struct AddressCheck {
    // A logical vector must resolve to one slot and vice versa in a single dump.
    using Lattice=std::array<int64_t,6>;
    std::map<Lattice,uint> forward;
    std::map<uint,Lattice> reverse;
    void verify(const Job& j,bool surface,int i,uint v) {
        auto low=[&](int key) {return int64_t(std::floor(std::ldexp(4.*key,j.key.lod-int(j.latentLod))));};
        auto x=low(j.key.x)+(i&1);
        auto y=surface ? 0 : low(j.key.y)+((i>>1)&1);
        auto z=low(j.key.z)+(i>>(surface?1:2));
        uint local=uint(x&3)+4u*uint(surface ? (z&3) : (y&3)+4*(z&3));
        require(v%(surface ? 16 : 64)==local,"incorrect local latent address");
        Lattice k={j.layer,surface,j.latentLod,x,y,z};
        require(forward.emplace(k,v).first->second==v,"inconsistent neighbor address");
        require(reverse.emplace(v,k).first->second==k,"aliased latent vectors");
    }
};

using Bytes=std::array<unsigned char,16>;
struct Brick {
    std::vector<uint16_t> corners;
    std::array<Bytes,64> samples;
};
using Matched=std::map<std::array<uint,13>,Brick>;

bool compare(const char* path,Matched* kept=nullptr) {
    std::ifstream f(path,std::ios::binary);
    require(bool(f),"cannot open capture");
    uint jobs=0,halfCount=0;
    read(f,&jobs,1); read(f,&halfCount,1);
    require(jobs && jobs<=65536 && halfCount && halfCount<=134217728,"invalid capture header");
    std::vector<Job> batch(jobs);
    std::vector<uint16_t> data(halfCount);
    read(f,batch.data(),batch.size()); read(f,data.data(),data.size());
    AddressCheck addresses;
    std::set<uint> slots;
    uint samples=0, failed=0, over=0, changed=0, skinJobs=0;
    std::array<int,16> peaks{};

    for(uint i=0;i<jobs;++i) {
        const auto& j=batch[i];
        require(j.key.lod>=-4 && j.key.lod<=3 && j.latentLod>=5 && j.latentLod<=7,"invalid LOD");
        require(j.components==32 || j.components==256,"invalid layout");
        require(j.step>0 && std::isfinite(j.gain),"invalid step or gain");
        require(slots.insert(j.slot).second,"same output slot assigned twice");
        for(int k=0;k<12;++k) {
            uint v=k<4 ? j.surface[k] : j.solid[k-4];
            require(v<halfCount/j.components,"latent vector outside atlas");
            addresses.verify(j,k<4,k<4 ? k : k-4,v);
        }
        skinJobs+=j.flags&1;
        Brick* brick=nullptr;
        if(kept) {
            auto bits=[](float f){return std::bit_cast<uint>(f);};
            std::array<uint,13> id{uint(j.key.x),uint(j.key.y),uint(j.key.z),uint(j.key.lod),
                  j.layer,j.seed,j.latentLod,j.flags,bits(j.ox),bits(j.oy),bits(j.oz),bits(j.step),bits(j.gain)};
            auto [entry,unique]=kept->try_emplace(id);
            require(unique,"duplicate logical brick");
            brick=&entry->second;
            for(int k=0;k<12;++k) {
                size_t base=size_t(k<4 ? j.surface[k] : j.solid[k-4])*j.components;
                brick->corners.insert(brick->corners.end(),data.begin()+base+8,data.begin()+base+(k<4 ? 21 : 16));
            }
        }
        for(int t=0;t<64;++t) {
            auto in=interpolate(j,data,t);
            auto expected=std::bit_cast<Bytes>(w6Decode(in));
            Bytes actual{};
            read(f,&actual,1);
            if(brick) brick->samples[t]=actual;
            bool error=false;
            for(int c=0;c<16;++c) {
                int delta=std::abs(int(actual[c])-int(expected[c]));
                peaks[c]=std::max(peaks[c],delta);
                if(delta) ++changed;
                if(delta<=byteTolerance) continue;
                if(!over) std::cerr<<path<<" first mismatch job="<<i<<" slot="<<j.slot
                    <<" key="<<j.key.x<<','<<j.key.y<<','<<j.key.z<<','<<j.key.lod
                    <<" local="<<t<<" byte="<<c<<" CPU="<<int(expected[c])
                    <<" device="<<int(actual[c])<<" world="<<in.x<<','<<in.y<<','<<in.z<<"\n";
                ++over; error=true;
            }
            if(error) ++failed;
            ++samples;
        }
    }
    require(f.peek()==std::char_traits<char>::eof(),"trailing bytes in capture");
    std::cout<<(failed?"FAIL ":"PASS ")<<path<<" jobs="<<jobs<<" surface_jobs="<<skinJobs
        <<" vectors="<<addresses.forward.size()<<" samples="<<samples<<" failed_samples="<<failed
        <<" changed_bytes="<<changed<<" over_tolerance="<<over<<" max_byte_error=";
    for(auto d:peaks) std::cout<<d<<' ';
    std::cout<<"\n";
    return failed==0;
}
}

static bool match(const char* left,const char* right,int tolerance) {
    Matched a,b;
    bool okA=compare(left,&a),okB=compare(right,&b);
    size_t shared=0,changedInputs=0,changed=0,over=0;
    int peak=0;
    for(const auto& [key,brick]:a) {
        auto other=b.find(key);
        if(other==b.end()) continue;
        ++shared;
        if(brick.corners!=other->second.corners) {
            ++changedInputs;
            continue;
        }
        for(int t=0;t<64;++t) for(int c=0;c<16;++c) {
            int delta=std::abs(int(brick.samples[t][c])-int(other->second.samples[t][c]));
            peak=std::max(peak,delta);
            if(delta) ++changed;
            if(delta>tolerance) {
                if(!over) std::cerr<<"first paired mismatch key="<<int(key[0])<<','<<int(key[1])<<','
                    <<int(key[2])<<','<<key[3]<<" local="<<t<<" byte="<<c<<" difference="<<delta<<"\n";
                ++over;
            }
        }
    }
    bool ok=okA && okB && shared && !changedInputs && !over;
    std::cout<<(ok ? "PASS" : "FAIL")<<" shared_jobs="<<shared<<" mismatched_inputs="<<changedInputs
             <<" paired_samples="<<(shared-changedInputs)*64<<" changed_bytes="<<changed
             <<" max_error="<<peak<<" tolerance="<<tolerance<<" over_tolerance="<<over<<"\n";
    return ok;
}

int main(int argc,char** argv) {
    if(argc==4 && (!std::strcmp(argv[1],"--pair") || !std::strcmp(argv[1],"--repeat"))) {
        try {
            return match(argv[2],argv[3],std::strcmp(argv[1],"--repeat")==0 ? 0 : byteTolerance) ? 0 : 1;
        } catch(const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<"\n"; return 1;}
    }
    if(argc<2) {std::cerr<<"Usage: w6_compare --self-test | capture.bin [... ] | [--pair|--repeat] a.bin b.bin\n"; return 2;}
    bool ok=true;
    for(int i=1;i<argc;++i) {
        try {
            if(std::strcmp(argv[i],"--self-test")==0) selfTest();
            else ok=compare(argv[i]) && ok;
        } catch(const std::exception& e) {std::cerr<<"FAIL "<<argv[i]<<" "<<e.what()<<"\n"; ok=false;}
    }
    return ok ? 0 : 1;
}
