// Native scalar CPU microbenchmark. Include the same generated tables used
// by geoPalette.hlsli. Counters measure logical reads, not cache transactions.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using U=uint32_t;
struct uint2 { U x,y; constexpr uint2(U a,U b):x(a),y(b){} };
struct float2 { float x,y; constexpr float2(double a,double b):x(float(a)),y(float(b)){} };
struct float3 { float x,y,z; constexpr float3(double a,double b,double c):x(float(a)),y(float(b)),z(float(c)){} };
#include "geoModes.hlsli"

namespace {
constexpr U colors=U(std::size(geoColors));
using Weights=std::array<float,4>;
struct Cell { Weights w; U key,component; bool granite; };
struct Reads { uint64_t spans=0,entries=0,rgb=0; };
enum Method { flat, divide, product };
constexpr const char* names[]={"flattened","normalized","division_free"};

U key(int x,int y,int z,U stream) {
    U a=(U(x)*0x9e3779b9u)^(U(y)*0x85ebca77u)^(U(z)*0xc2b2ae3du)^stream;
    a^=((U(x)>>31)*0x4275aad3u)^((U(y)>>31)*0xc147a175u)^((U(z)>>31)*0x153fa881u);
    a^=a>>16;
    a*=0x7feb352du;
    a^=a>>15;
    a*=0x846ca68bu;
    return a^(a>>16);
}

template<bool normalize,bool count>
U sampleMode(const float2* table,U n,float r,float width,Reads& reads) {
    if constexpr(normalize) { r/=width; width=1; }
    for(U i=0;i<n;++i) {
        const auto item=table[i];
        if constexpr(count) ++reads.entries;
        if(i+1==n || r<width*item.y) return U(item.x);
    }
    throw std::logic_error("empty mode");
}

template<Method method,bool count>
U draw(const Cell& c,Reads& reads) {
    const auto& w=c.w;
    const auto low=w[0]+w[1], high=w[2]+w[3];
    float mass=std::max(1.f,low+high), width=mass-(low+high);
    float r=float(c.key>>8)*(1.f/16777216.f)*mass;
    auto mode=[&](U material) {
        if constexpr(count) ++reads.spans;
        if(material==1 && c.granite) material=5;
        return geoModes[material*4+c.component];
    };
    if constexpr(method==flat) {
        // Runtime sparse merge. A bitset enumerates only IDs in support.
        float weight[colors]{};
        uint64_t bits=0;
        for(U m=0;m<5;++m) {
            float a=m?w[m-1]:width;
            if(!a)continue;
            auto list=mode(m);
            float prev=0;
            for(U j=0;j<list.y;++j) {
                auto item=geoCDF[list.x+j];
                if constexpr(count) ++reads.entries;
                U id=U(item.x);
                bits|=1ull<<id;
                weight[id]+=a*(item.y-prev);
                prev=item.y;
            }
        }
        while(bits) {
            U id=U(std::countr_zero(bits));
            bits&=bits-1;
            if(!bits || r<weight[id])return id;
            r-=weight[id];
        }
        throw std::logic_error("no support");
    } else {
        U material=0;
        if(r<low+high || width<=0) {
            bool upper=r>=low && high>0;
            if(upper) r-=low;
            U j=upper?2:0;
            if(r>=w[j] && w[j+1]>0) {r-=w[j];++j;}
            width=w[j];
            material=1+j;
        } else r-=low+high;
        const auto list=mode(material);
        return sampleMode<method==divide,count>(geoCDF+list.x,list.y,r,width,reads);
    }
}

template<Method method,bool count>
float3 sample(const Cell& cell,Reads& reads,U& id) {
    id=draw<method,count>(cell,reads);
    if constexpr(count)++reads.rgb;
    return geoColors[id];
}

void boundaries() {
    Reads reads{};
    const float2 single[]={{7,1}};
    const float2 rare[]={{3,.000001},{5,1}};
    if(sampleMode<false,true>(single,1,0,1,reads)!=7 || reads.entries!=1 ||
       sampleMode<true,false>(rare,2,0,1,reads)!=3 ||
       sampleMode<false,false>(rare,2,1./16777216.,1,reads)!=3)
        throw std::runtime_error("singleton or rare");
    for(U c=0;c<4;++c) for(U mask=0;mask<16;++mask)
        for(U k:{0u,1u,0x3fffff00u,0x40000000u,0x80000000u,0xffffff00u,~0u}) {
            Cell cell{{},k,c,false};
            for(U i=0;i<4;++i) if((mask>>i)&1)cell.w[i]=.5f;
            if(draw<divide,false>(cell,reads)!=draw<product,false>(cell,reads))
                throw std::runtime_error("binary material boundary");
        }
}

template<Method method>
__declspec(noinline) double benchmark(const std::vector<Cell>& input) {
    Reads ignored{};
    double checksum=0;
    for(const auto& cell:input) {
        U id;
        const auto rgb=sample<method,false>(cell,ignored,id);
        checksum+=rgb.x+rgb.y+rgb.z;
    }
    return checksum;
}

template<Method method>
void validate(U fixture,U component,const std::vector<Cell>& input) {
    std::array<U,colors> histogram{};
    Reads reads{};
    for(auto cell:input) {
        U id;
        sample<method,true>(cell,reads,id);
        ++histogram.at(id);
    }
    std::printf("hist,%u,%u,%s,%llu,%llu,%llu",fixture,component,names[method],
                reads.spans,reads.entries,reads.rgb);
    for(auto n:histogram)std::printf(",%u",n);
    std::puts("");
}

int mainImpl() {
    static_assert(colors<64);
    boundaries();
    constexpr U objects=262144;
    std::vector<Cell> input;
    std::vector<Weights> cases;
    Weights weights;
    while(std::scanf("%f %f %f %f",&weights[0],&weights[1],&weights[2],&weights[3])==4)
        cases.push_back(weights);
    if(cases.empty())throw std::runtime_error("missing cases");
    uint64_t mismatch=0;
    Reads ignored{};
    for(U fixture=0;fixture<cases.size();++fixture)for(U component=0;component<4;++component) {
        input.clear();
        // One draw per signed 3D anchor. Distinct component streams
        // exercise the generator's geoKey without invoking morphology.
        for(int i=0;i<int(objects);++i) {
            auto k=key((i&63)-32,((i>>6)&63)-32,(i>>12)-32,7349u+0xaed3cb29u*component);
            Cell cell{cases[fixture],k,component,fixture==cases.size()-1};
            mismatch+=draw<divide,false>(cell,ignored)!=draw<product,false>(cell,ignored);
            input.push_back(cell);
        }
        validate<flat>(fixture,component,input);
        validate<divide>(fixture,component,input);
        validate<product>(fixture,component,input);
    }
    std::printf("mismatch,%llu\n",mismatch);
    // Vary support per object, precompute identical IDs for each trial.
    // Rotate order to avoid giving one implementation all cold runs.
    for(U i=0;i<objects;++i) {
        auto fixture=((i>>2)%cases.size());
        input[i]={cases[fixture],key(int(i)-131072,17,-215,7349),i%4,fixture==cases.size()-1};
    }
    using clock=std::chrono::steady_clock;
    const auto methods=std::array{benchmark<flat>,benchmark<divide>,benchmark<product>};
    for(U round=0;round<10;++round)for(U k=0;k<3;++k) {
        const auto m=(round+k)%3;
        const auto start=clock::now();
        auto checksum=methods[m](input);
        const auto ns=std::chrono::duration<double,std::nano>(clock::now()-start).count();
        std::printf("time,%s,%u,%.6f,%.10f\n",names[m],round,ns/objects,checksum);
    }
    return 0;
}
} // namespace
int main() {
    try {return mainImpl();}
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
