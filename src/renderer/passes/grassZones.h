#pragma once
#include "renderer/passes/grassVolume.h"
#include <algorithm>
#include <cmath>

namespace renderer::grass {
// Absolute chunk coordinates are independent of the residency window. Each
// 256x256 distribution block has 16x16 chunks of 16x16 root candidates.
// A compact torus replaces only newly exposed rows/columns. 2048 slots
// cover 44 full rows of 46 chunks plus 24 chunks of the preceding row.
class GrassZones {
    static constexpr int perBlock = 16, perChunk = 16;
    static constexpr uint32_t missing = 0xffffffffu;
    struct Resident {
        int32_t x=0, z=0;
        uint32_t identity=0;
        uint32_t dirty=0;
    };
    int count_=1024, width_=32, height_=32;
    std::vector<Resident> cache_=std::vector<Resident>(1024);
    float edge_=0;
    GrassVolume volume_;

    static int blockOf(int c) noexcept { return c >= 0 ? c/perBlock : (c+1)/perBlock-1; }
    static int wrap(int value,int modulus) noexcept {
        const int r=value%modulus;
        return r<0 ? r+modulus : r;
    }
    uint32_t slotOf(int x,int z) const noexcept {
        // Preserve the original rectangular mapping, including negative XZ.
        if(count_==width_*height_)
            return uint32_t(wrap(z,height_)*width_+wrap(x,width_));
        // The clipped window spans exactly count_ consecutive linear indices.
        // Wrap the *absolute* index so overlap never changes physical slots.
        return uint32_t(wrap(z*width_+x,count_));
    }
public:
    void configure(uint32_t chunkCount) {
        const int next=int(std::clamp(chunkCount,1u,4096u));
        if(next==count_) return;
        volume_.reset();
        cache_.assign(next,Resident{});
        count_=next;
        width_=int(std::ceil(std::sqrt(double(count_))));
        height_=(count_+width_-1)/width_;
        edge_=0;
    }
    void reset() noexcept {
        volume_.reset();
        std::fill(cache_.begin(),cache_.end(),Resident{});
        edge_=0;
    }
    template<class Surface>
    void reviseVolume(const Surface& surface) {
        if(!surface.localChange) return;
        const auto& b=*surface.localChange;
        if(b.low[0]>b.high[0]) return;
        for(const auto& r:surface.additionalChanges)
            volume_.invalidate({float(r.low[0]),float(r.low[1]),float(r.low[2])},
                               {float(r.high[0]),float(r.high[1]),float(r.high[2])},15);
        volume_.revise(surface,{float(b.low[0]),float(b.low[1]),float(b.low[2])},
                               {float(b.high[0]),float(b.high[1]),float(b.high[2])});
    }
    bool isVolume() const noexcept { return volume_.active(); }
    const VolumeStats& volumeStats() const noexcept { return volume_.stats(); }
    static uint32_t subdivisions(float pagePitch,float spacing) noexcept {
        return GrassVolume::subdivisions(pagePitch,spacing);
    }
    template<class Surface>
    std::vector<Chunk> planVolume(float x,float y,float z,float spacing,float range,
                                  uint32_t budget,const Surface& surface,const uint32_t* feedback=nullptr, uint32_t brushBudget=~0u) {
        if(edge_!=0) reset();
        return volume_.plan(uint32_t(count_),{x,y,z},spacing,range,budget,surface,feedback,brushBudget);
    }
    // width >= height. Include the unsnapped part of the camera's chunk.
    float scanRadius(float spacing) const noexcept {
        return float(width_/2+1)*(spacing*perChunk);
    }
    // Called with closed XZ bounds of a published or previewed edit. Include
    // one L0 cell of support for derivative and height reconstruction.
    void invalidate(float minX,float minZ,float maxX,float maxZ,uint32_t flags=15u) noexcept {
        if(isVolume()) {
            volume_.invalidate({minX,-INFINITY,minZ},{maxX,INFINITY,maxZ},flags);
            return;
        }
        constexpr float halo=2000.f/4096.f;
        for(auto& c:cache_) {
            if(c.identity && float(c.x)*edge_ <= maxX+halo && float(c.x+1)*edge_ >= minX-halo &&
               float(c.z)*edge_ <= maxZ+halo && float(c.z+1)*edge_ >= minZ-halo) c.dirty|=flags;
        }
    }

    void invalidate(float minX,float minY,float minZ,float maxX,float maxY,float maxZ,
                    uint32_t flags=15u) noexcept {
        if(isVolume()) volume_.invalidate({minX,minY,minZ},{maxX,maxY,maxZ},flags);
        else invalidate(minX,minZ,maxX,maxZ,flags);
    }
    std::vector<Chunk> plan(float x,float z,float spacing,uint32_t /*frame*/) {
        if(isVolume()) reset();
        std::vector<Chunk> chunks(count_, Chunk{0,0,0,0,{missing,missing,missing},0});
        const float edge=spacing*perChunk;
        // Keep signed 16-bit chunk coordinates lossless in the feedback tag.
        const float bound=32768.f-float(width_/2+2);
        if(!std::isfinite(edge) || !(edge>0) || !(std::abs(x/edge)<bound) ||
           !(std::abs(z/edge)<bound)) {
            reset();
            return chunks;
        }
        const int left=int(std::floor(x/edge))-width_/2;
        const int top=int(std::floor(z/edge))-height_/2;
        const int skip=width_*height_-count_;
        for(int bz=blockOf(top);bz<=blockOf(top+height_-1);++bz) {
            for(int bx=blockOf(left);bx<=blockOf(left+width_-1);++bx) {
                for(int lz=0;lz<perBlock;++lz) {
                    const int cz=bz*perBlock+lz;
                    if(cz<top || cz>=top+height_) continue;
                    for(int lx=0;lx<perBlock;++lx) {
                        const int cx=bx*perBlock+lx;
                        if(cx<left || cx>=left+width_ || (cz==top && cx<left+skip)) continue;
                        const auto i=slotOf(cx,cz);
                        auto& c=cache_[i];
                        const uint32_t tag=(uint32_t(cz+32768)<<16) | uint32_t(cx+32768);
                        const auto dirty=c.identity!=tag || edge!=edge_ ? 15u : c.dirty;
                        c={cx,cz,tag,false};
                        chunks[i]={cx,cz,tag,dirty,{missing,missing,missing},0};
                    }
                }
            }
        }
        edge_=edge;
        return chunks;
    }
};
}
