#pragma once
#include "core/voxelMasks.h"
#include <algorithm>
#include <cstring>

namespace isolith::materials {
// One immutable projection for height-attached VVM1 channel zero. Each
// supported column carries weight | 256 and an independent world Y. A
// supported zero is distinct from a hole when reconstructing height.
inline std::vector<uint32_t> exteriorMask(const std::shared_ptr<core::masks::Store>& store,float tolerance) {
    using U=uint32_t;
    if(!store || !store->header().surface || store->index().empty()) return {};
    const auto h=store->header();
    int x0=INT32_MAX,z0=INT32_MAX,x1=INT32_MIN,z1=INT32_MIN;
    for(auto& item:store->index()) if(!item.key.group) {
        x0=std::min(x0,item.key.x); z0=std::min(z0,item.key.z);
        x1=std::max(x1,item.key.x); z1=std::max(z1,item.key.z);
    }
    if(x1<x0 || z1<z0) return {};
    const int64_t nx=4*(int64_t(x1)-x0+1),nz=4*(int64_t(z1)-z0+1);
    if(nx>16384 || nz>16384 || nx*nz>8388608) return {};
    auto bits=[](float x){ U value; std::memcpy(&value,&x,sizeof(value)); return value; };
    std::vector<U> data{bits(h.origin[0]+x0*4.f*h.pitch),bits(h.origin[2]+z0*4.f*h.pitch),
                        bits(h.pitch),bits(tolerance),U(nx),U(nz)};
    data.resize(6+2*nx*nz);
    for(auto& item:store->index()) {
        auto k=item.key;
        if(k.group) continue;
        core::masks::Page p;
        if(!store->read(k,p)) return {};
        for(U i=0;i<64;++i) if(p.support&(uint64_t(1)<<i)) {
            U x=4*(k.x-x0)+(i&3),z=4*(k.z-z0)+((i>>2)&3);
            U index=6+2*(x+U(nx)*z);
            data[index]=256|(core::masks::unpackColor(p,h.codec!=0,i)&255u);
            data[index+1]=bits(h.origin[1]+h.pitch*(4.f*k.y+p.height[i&15]/1024.f));
        }
    }
    return data;
}
}
