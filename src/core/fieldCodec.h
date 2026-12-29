#pragma once
#include "core/fields.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace core::fields {
// A page is four tightly packed XZ images. No D3D row padding here.
inline uint32_t pageBytes(Format format) {
    switch (format) {
        case Format::R8:    return 64;
        case Format::R16:   return 128;
        case Format::RGBA8: return 256;
        case Format::BC1:
        case Format::BC4:   return 32;
        case Format::BC5:
        case Format::BC7:   return 64;
    }
    return 0;
}

namespace codec {
using Pixel=std::array<int,4>;
using Block=std::array<Pixel,16>;

inline int unorm(float value, int scale=255) {
    return int(std::clamp(value,0.f,1.f)*float(scale)+.5f);
}

inline float srgb(float v) {
    return v<=.0031308f ? 12.92f*v : 1.055f*std::pow(v,1.f/2.4f)-.055f;
}

inline int distanceSquared(const Pixel& a,const Pixel& b,int n) {
    int error=0;
    for(int c=0;c<n;++c) error+=(a[c]-b[c])*(a[c]-b[c]);
    return error;
}

// Find a representative axis without assuming positive correlation between
// channels. Transparent BC1 texels must not bias the two opaque endpoints.
inline std::pair<Pixel,Pixel> endpoints(const Block& block,bool coverage) {
    int best=-1;
    Pixel a{},b{};
    for(int i=0;i<16;++i) {
        if(coverage && block[i][3]<128) continue;
        for(int j=i;j<16;++j) {
            if(coverage && block[j][3]<128) continue;
            const int d=distanceSquared(block[i],block[j],coverage ? 3 : 4);
            if(d>best) {
                best=d;
                a=block[i];
                b=block[j];
            }
        }
    }
    return {a,b};
}

inline uint16_t rgb565(const Pixel& p) {
    return uint16_t(((p[0]*31+127)/255<<11) | ((p[1]*63+127)/255<<5) | ((p[2]*31+127)/255));
}

inline Pixel expand565(uint16_t code) {
    const int r=code>>11, g=(code>>5)&63, b=code&31;
    return {(r<<3)|(r>>2),(g<<2)|(g>>4),(b<<3)|(b>>2),255};
}

inline void bc1(const Block& block,uint8_t* out) {
    const auto pair=endpoints(block,true);
    auto a=rgb565(pair.first), b=rgb565(pair.second);
    const bool alpha=std::any_of(block.begin(),block.end(),[](auto p){return p[3]<128;});
    if((alpha && a>b) || (!alpha && a<b)) std::swap(a,b);
    Pixel colors[4]{expand565(a),expand565(b)};
    for(int c=0;c<3;++c) {
        const int lo=colors[0][c],hi=colors[1][c];
        colors[2][c]=a>b ? (2*lo+hi)/3 : (lo+hi)/2;
        colors[3][c]=(lo+2*hi)/3;
    }
    uint32_t selectors=0;
    for(int i=0;i<16;++i) {
        int best=1<<24, index=3;
        if(block[i][3]>=128) {
            for(int j=0;j<(a>b ? 4 : 3);++j) {
                int d=distanceSquared(block[i],colors[j],3);
                if(d<best) { best=d; index=j; }
            }
        }
        selectors|=uint32_t(index)<<(2*i);
    }
    std::memcpy(out,&a,2);
    std::memcpy(out+2,&b,2);
    std::memcpy(out+4,&selectors,4);
}

inline void bc4(const Block& block,int channel,uint8_t* out) {
    int lo=255,hi=0;
    for(const auto& p:block) {
        lo=std::min(lo,p[channel]);
        hi=std::max(hi,p[channel]);
    }
    uint64_t bits=uint64_t(hi|(lo<<8));
    for(int i=0;i<16;++i) {
        const int t=hi==lo ? 0 : ((hi-block[i][channel])*7+(hi-lo)/2)/(hi-lo);
        const int selector=t==7 ? 1 : t==0 ? 0 : t+1;
        bits|=uint64_t(selector)<<(16+3*i);
    }
    std::memcpy(out,&bits,8);
}

// Mode 6 uses two RGBA endpoints, one shared low bit per endpoint, and
// 4-bit selectors. Selector zero is the anchor and only stores three bits.
inline void bc7(const Block& block,uint8_t* out) {
    auto [a,b]=endpoints(block,false);
    for(auto p:{&a,&b}) {
        int odd=0;
        for(int v:*p) odd+=v&1;
        for(int& v:*p) v=(v&254)|int(odd>2);
    }
    constexpr int weights[16]={0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64};
    int index[16]{};
    const int length=std::max(1,distanceSquared(a,b,4));
    for(int i=0;i<16;++i) {
        int projection=0;
        for(int c=0;c<4;++c) projection+=(block[i][c]-a[c])*(b[c]-a[c]);
        int j=0;
        while(j<15 && projection*128>length*(weights[j]+weights[j+1])) ++j;
        index[i]=j;
    }
    if(index[0]>7) {
        std::swap(a,b);
        for(int& i:index) i=15-i;
    }
    uint64_t lower=64 | (uint64_t(a[0]&1)<<63);
    for(int c=0;c<4;++c) {
        lower|=uint64_t(a[c]>>1)<<(7+14*c);
        lower|=uint64_t(b[c]>>1)<<(14+14*c);
    }
    uint64_t upper=uint64_t((b[0]&1)|(index[0]<<1));
    for(int i=1;i<16;++i) upper|=uint64_t(index[i])<<(4*i);
    std::memcpy(out,&lower,8);
    std::memcpy(out+8,&upper,8);
}
}

inline void encodePage(const Desc& desc,const Page& page,uint8_t* out) {
    using namespace codec;
    if(desc.format==Format::R8 || desc.format==Format::R16) {
        for(const auto& value:page) {
            if(desc.format==Format::R8) *out++=uint8_t(unorm(value[0]));
            else {
                const auto code=uint16_t(unorm(value[0],65535));
                std::memcpy(out,&code,2);
                out+=2;
            }
        }
        return;
    }
    for(int y=0;y<4;++y) {
        Block block;
        for(int i=0;i<16;++i) {
            const auto& value=page[16*y+i];
            for(int c=0;c<4;++c)
                block[i][c]=unorm(desc.srgb && c<3 ? srgb(value[c]) : value[c]);
        }
        switch(desc.format) {
            case Format::RGBA8:
                for(const auto& p:block)
                    for(int v:p) *out++=uint8_t(v);
                continue;
            case Format::BC1: bc1(block,out); break;
            case Format::BC4: bc4(block,0,out); break;
            case Format::BC5: bc4(block,0,out); bc4(block,1,out+8); break;
            case Format::BC7: bc7(block,out); break;
            default: return;
        }
        out+=pageBytes(desc.format)/4;
    }
}
}
