#pragma once
#include "shaders/grassContracts.hlsli"
#include <array>
#include <cmath>

namespace renderer::grass {
// Absolute chunk coordinates are independent of the residency window. Each
// 256x256 distribution block has 16x16 chunks of 16x16 root candidates.
// A toroidal 32x32 cache replaces only newly exposed rows/columns.
class GrassZones {
    static constexpr int side = 32, perBlock = 16, perChunk = 16;
    static constexpr uint32_t missing = 0xffffffffu;
    struct Resident {
        int32_t x=0, z=0;
        uint32_t identity=0;
        bool dirty=false;
    };
    std::array<Resident, side*side> cache_{};
    float edge_=0;

    static int blockOf(int c) noexcept { return c >= 0 ? c/perBlock : (c+1)/perBlock-1; }
    static uint32_t slotOf(int x,int z) noexcept {
        return (uint32_t(z)&(side-1))*side + (uint32_t(x)&(side-1));
    }
public:
    // Called with closed XZ bounds of a published or previewed edit. Include
    // one L0 cell of support for derivative and height reconstruction.
    void invalidate(float minX,float minZ,float maxX,float maxZ) noexcept {
        constexpr float halo=2000.f/4096.f;
        for(auto& c:cache_) {
            if(c.identity && float(c.x)*edge_ <= maxX+halo && float(c.x+1)*edge_ >= minX-halo &&
               float(c.z)*edge_ <= maxZ+halo && float(c.z+1)*edge_ >= minZ-halo) c.dirty=true;
        }
    }

    std::vector<Chunk> plan(float x,float z,float spacing,uint32_t /*frame*/) {
        std::vector<Chunk> chunks(side*side, Chunk{0,0,0,0,{missing,missing,missing},0});
        const float edge=spacing*perChunk;
        // Keep signed 16-bit chunk coordinates lossless in the feedback tag.
        if(!std::isfinite(edge) || !(edge>0) || !(std::abs(x/edge)<32750.f) ||
           !(std::abs(z/edge)<32750.f)) {
            cache_={};
            return chunks;
        }
        const int left=int(std::floor(x/edge))-side/2;
        const int top=int(std::floor(z/edge))-side/2;
        for(int bz=blockOf(top);bz<=blockOf(top+side-1);++bz) {
            for(int bx=blockOf(left);bx<=blockOf(left+side-1);++bx) {
                for(int lz=0;lz<perBlock;++lz) {
                    const int cz=bz*perBlock+lz;
                    if(cz<top || cz>=top+side) continue;
                    for(int lx=0;lx<perBlock;++lx) {
                        const int cx=bx*perBlock+lx;
                        if(cx<left || cx>=left+side) continue;
                        const auto i=slotOf(cx,cz);
                        auto& c=cache_[i];
                        const uint32_t tag=(uint32_t(cz+32768)<<16) | uint32_t(cx+32768);
                        const bool regenerate=c.dirty || c.identity!=tag || edge!=edge_;
                        c={cx,cz,tag,false};
                        chunks[i]={cx,cz,tag,regenerate?15u:0u,{missing,missing,missing},0};
                    }
                }
            }
        }
        edge_=edge;
        return chunks;
    }
};
}
