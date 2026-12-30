#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace wave6 {
// One immutable, periodic, linear tile. No camera or placement data enters
// this upload. The directory gives shader-side byte addresses for each mip
// and the alpha-weighted mean of that mip for zero-centred reconstruction.
struct MeadowTile {
    using U=uint32_t;
    U side=0,levels=0;
    float inverseWidth=0,alpha=0;
    std::vector<U> payload;
    static U word(float x) { U u; std::memcpy(&u,&x,sizeof u); return u; }
    static MeadowTile load(const std::filesystem::path& path) {
        std::ifstream stream(path,std::ios::binary);
        std::array<U,8> h{};
        if(!stream.read(reinterpret_cast<char*>(h.data()),32) || h[0]!=0x4c545349u || h[1]!=1 ||
           (h[2]!=1024 && h[2]!=2048) || h[3]!=(h[2]==1024?11u:12u) ||
           !h[4] || !h[5] || h[7]) throw std::runtime_error("Invalid meadow tile header");
        MeadowTile t;
        t.side=h[2];t.levels=h[3];t.inverseWidth=1000.f/float(h[4]);
        auto& p=t.payload;
        p.resize(8*t.levels);
        for(U level=0,size=t.side;level<t.levels;++level,size>>=1) {
            const U offset=U(p.size()),count=size*size;
            p.resize(offset+2*count);
            if(!stream.read(reinterpret_cast<char*>(p.data()+offset),8ull*count))
                throw std::runtime_error("Truncated meadow level");
            uint64_t total=0,weighted[3]{};
            for(U i=0;i<count;++i) {
                const U pixel=p[offset+i],a=pixel>>24;
                total+=a;
                for(U k=0;k<3;++k) weighted[k]+=a*((pixel>>(8*k))&255u);
            }
            const float coverage=float(double(total)/(255.*count));
            if(!level) t.alpha=coverage;
            U* entry=p.data()+8*level;
            entry[0]=4*offset; entry[1]=4*(offset+count);entry[2]=size;
            for(U k=0;k<3;++k) entry[4+k]=word(total?float(double(weighted[k])/(255.*total)):0);
            entry[7]=word(coverage);
        }
        if(t.alpha<=0 || stream.peek()!=std::char_traits<char>::eof())
            throw std::runtime_error("Empty or oversized meadow tile");
        return t;
    }
};
}
