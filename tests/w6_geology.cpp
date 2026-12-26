// Standalone, independent larger-radius Worley reference and material checks.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>
#ifdef W6_VISUAL
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#endif

using uint = std::uint32_t;
#define W6_FN inline
#define W6_FLOOR std::floor
#define W6_ABS std::abs
#define W6_POW std::pow
#define W6_SQRT std::sqrt
#define W6_SIN std::sin
#include "../src/shaders/w6Geology.hlsli"

static void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

using Point=std::array<int,3>;
static Point feature(int x,int y,int z,uint seed) {
    uint id=w6CellID(x,y,z,seed);
    Point p{x,y,z};
    for (auto& i:p) {
        i=4096*i+1152+int(std::floor(1.75*(id%1024u)));
        id/=1024u;
    }
    return p;
}

static W6Nearest check(Point point,uint seed) {
    Point origin=point;
    for (int& v:origin) v=int(std::floor(v/4096.));
    using Entry=std::tuple<double,int,int,int>;
    std::array<Entry,343> entries;
    int n=0;
    for (int x=origin[0]-3;x<=origin[0]+3;++x)
        for (int y=origin[1]-3;y<=origin[1]+3;++y)
            for (int z=origin[2]-3;z<=origin[2]+3;++z) {
                Point p=feature(x,y,z,seed);
                double squared=0;
                for (int k=0;k<3;++k) {
                    double d=point[k]-p[k];
                    squared+=d*d;
                }
                entries[n++]={squared,z,y,x};
            }
    std::partial_sort(entries.begin(),entries.begin()+2,entries.end());
    auto [first,z,y,x]=entries[0];
    auto result=w6Nearest(point[0],point[1],point[2],seed);
    require(first==result.first && std::get<0>(entries[1])==result.second,"F1 or F2 mismatch");
    require(w6CellID(x,y,z,seed)==result.id,"nearest identity mismatch");
    return result;
}

static W6In fixture() {
    W6In a{};
    a.seed=7349; a.layer=1; a.gain=1; a.spacing=2000.f/4096;
    a.r=.08f; a.g=.19f; a.b=.365f; a.rough=.52f; a.metal=.1f;
    a.vein=.94f; a.relief=.7f; a.phase=.12f;
    a.sr=.08f; a.sg=.09f; a.sb=.055f; a.srough=.8f;
    a.svein=.18f; a.srelief=.56f;
    a.grass=.7f; a.ny=.98f;
    return a;
}
static bool same(W6Out a,W6Out b) {
    return a.color==b.color && a.relief==b.relief && a.masks==b.masks && a.emission==b.emission;
}

#ifdef W6_VISUAL
static void render(const char* path) {
    constexpr int width=960, height=440;
    std::vector<uint> pixels(width*height);
    for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
        W6In a=fixture();
        a.x=(x-width/2)*.08f;
        a.y=(height/2-y)*.08f;
        a.z=-28.f;
        if (x>=width/2) {
            a.r=.18f; a.g=.12f; a.b=.092f;
            a.vein=.57f; a.surface=1.f; a.height=14.f;
        }
        pixels[y*width+x]=w6Decode(a).color|0xff000000u;
    }
    require(stbi_write_png(path,width,height,4,pixels.data(),width*4)!=0,"fixture write");
}
#endif

int main(int argc,char** argv) {
    int count=0,ties=0;
    std::mt19937 rng(54276);
    std::uniform_int_distribution<int> pos(-10000000,10000000);
    for(int i=0;i<20000;++i) {
        check({pos(rng),pos(rng),pos(rng)},rng());
        ++count;
    }
    for (int x=-2;x<=2;++x) for(int y=-2;y<=2;++y) for(int z=-2;z<=2;++z) {
        for (int delta:{-1,0,1,2048}) {
            check({4096*x+delta,4096*y+delta,4096*z+delta},42);
            ++count;
        }
    }
    for (uint seed=0;seed<1024;++seed) {
        Point a=feature(-1,-1,0,seed), b=feature(0,-1,0,seed), midpoint{};
        bool exact=true;
        for (int k=0;k<3;++k) {
            exact=exact && ((a[k]+b[k])%2==0);
            midpoint[k]=(a[k]+b[k])/2;
        }
        if (!exact) continue;
        auto pair=check(midpoint,seed);
        ++count;
        if (pair.first==pair.second) ++ties;
    }
    require(ties>0,"no tie cases");
    require(w6Pack(0.f,.5f,1.f,1.f)==0xffff8000u,"packing");
    W6In a=fixture();
    a.y=-14.f;
    auto deep=w6Decode(a);
    a.surface=1; a.snow=1; a.grass=1;
    require(same(deep,w6Decode(a)),"skin leaked into tunnel");
    a.y=0.f;
    auto skin=w6Decode(a);
    a.surface=0;
    auto exposed=w6Decode(a);
    require(!same(exposed,skin),"surface composition");
    require(same(exposed,w6Decode(a)),"regeneration");
    ++a.layer;
    require(!same(exposed,w6Decode(a)),"layer identity");
    --a.layer; ++a.seed;
    require(!same(exposed,w6Decode(a)),"seed");
    --a.seed; a.gain=.45f;
    require(exposed.color!=w6Decode(a).color,"latent edit");
    long fine=0,coarse=0;
    for(int i=0;i<10000;++i) {
        a.x=float(i)*.146f;
        a.spacing=.48828125f;
        fine+=(w6Decode(a).masks>>16)&255u;
        a.spacing*=8.f;
        coarse+=(w6Decode(a).masks>>16)&255u;
    }
    require(fine>coarse && coarse>0,"seam filtering");
#ifdef W6_VISUAL
    if(argc>1) render(argv[1]);
#endif
    std::cout<<"PASS 7^3 CPU reference points="<<count<<" exact ties="<<ties
             <<" seam coat sum fine="<<fine<<" coarse="<<coarse<<"\n";
}
