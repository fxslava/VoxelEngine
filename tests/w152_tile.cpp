// Independent check of the raw-buffer mip directory consumed by both passes.
#include "material/meadowTile.h"
#include <cassert>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

int main(int argc,char** argv) {
    assert(argc==2);
    const auto folder=std::filesystem::path(argv[1]);
    for(auto preset:{"sparse","meadow","dense"}) for(int i=0;i<2;i++) {
        const std::string name=std::string(preset)+"-"+std::to_string(i)+"-";
        auto a=wave6::MeadowTile::load(folder/(name+"1024.isotile"));
        auto b=wave6::MeadowTile::load(folder/(name+"2048.isotile"));
        assert(a.levels==11 && a.side==1024 && b.levels==12 && b.side==2048);
        assert(a.inverseWidth==b.inverseWidth && a.inverseWidth>0);
        assert(std::abs(a.alpha-b.alpha)<1.f/255);
        for(auto t:{&a,&b}) {
            auto offset=8*t->levels;
            for(unsigned j=0,size=t->side;j<t->levels;j++,size>>=1) {
                auto d=t->payload.data()+j*8;
                assert(d[0]==4*offset && d[1]==4*(offset+size*size) && d[2]==size);
                float m[4];
                std::memcpy(m,d+4,sizeof m);
                for(float v:m) assert(v>=0 && v<=1);
                assert(std::abs(m[3]-t->alpha)<1.f/255);
                offset+=2*size*size;
            }
            assert(offset==t->payload.size());
        }
        assert(std::equal(a.payload.begin()+a.payload[0]/4,a.payload.end(),
                          b.payload.begin()+b.payload[8]/4,b.payload.end()));
        std::cout<<name<<" alpha "<<a.alpha<<" shared tail verified\n";
    }
    return 0;
}
