#pragma once
#include "core/vgTrace.h"
#include "core/renderContracts.h"
#include "dxcompute/renderPacket.h"
#include <cstdio>
#include <stdexcept>
#include <string>

namespace renderer {
// Bits 0 and 1 record CPU submission and conservative bounds respectively.
// Bit 2 marks GPU compaction. Predict those draws from bounds and actual
// nonzero arguments, then compare to independent hardware IA vertex counts.
class PageMaskTrace {
    using Packet = compute::render::VoxelRenderManager;
    const Packet& packet;
    std::string bits;

    static FILE* stream() {
        static auto* file = [] {
            auto path = std::string(std::getenv("ISOLITH_VG_TIMELINE")) + ".masks.csv";
            auto* f = std::fopen(path.c_str(),"wb");
            if (!f) throw std::runtime_error("Cannot create page mask trace");
            std::setvbuf(f,nullptr,_IOFBF,256*1024);
            std::fputs("frame,tick,pass,pixels,resident,selected,mask\n",f);
            return f;
        }();
        return file;
    }
public:
    explicit PageMaskTrace(const Packet& p) : packet(p) {
        if (p.traceMasks) bits.resize(p.gridCenters.size(),'0');
    }
    void submit(unsigned first, unsigned count) {
        if (bits.empty()) return;
        for (auto i=first; i<first+count; ++i) bits.at(i) |= 1;
    }
    void test(const Packet::Range& range, DirectX::FXMMATRIX transposedMvp, const LightingData* gi=nullptr) {
        if (bits.empty()) return;
        using namespace DirectX;
        const auto& m=transposedMvp.r;
        XMFLOAT4 planes[6];
        XMStoreFloat4(&planes[0], XMVectorAdd(m[3],m[0]));
        XMStoreFloat4(&planes[1], XMVectorSubtract(m[3],m[0]));
        XMStoreFloat4(&planes[2], XMVectorAdd(m[3],m[1]));
        XMStoreFloat4(&planes[3], XMVectorSubtract(m[3],m[1]));
        XMStoreFloat4(&planes[4], m[2]);
        XMStoreFloat4(&planes[5], XMVectorSubtract(m[3],m[2]));
        for (auto& plane : planes)
            plane.w += 18.f*(fabsf(plane.x)+fabsf(plane.y)+fabsf(plane.z));
        const float step=packet.world.getVoxelSizeX()*(1u<<range.lod);
        for (auto i=range.first; i<range.first+range.count; ++i) {
            const auto& c=packet.gridCenters.at(i);
            bool outside=false;
            if (gi) {
                // Capture also writes exterior sky columns above/below the
                // local volume. Only an XZ miss excludes both representations.
                const float extent=gi->volume.w*gi->captureGrid;
                const float x=packet.world.worldMin.x+c.x*step-gi->volume.x;
                const float z=packet.world.worldMin.z+c.z*step-gi->volume.z;
                const float pad=18.f*step;
                outside=x < -pad || z < -pad || x > extent+pad || z > extent+pad;
            } else {
                for (const auto& p : planes)
                    if (p.x*c.x+p.y*c.y+p.z*c.z+p.w < 0.f) { outside=true; break; }
            }
            if (!outside) bits.at(i) |= 2;
        }
    }
    void compact(const Packet::Range& range) {
        if (bits.empty()) return;
        for (auto i=range.first; i<range.first+range.count; ++i) bits.at(i) |= 4;
    }
    void emit(const char* label, unsigned pixels) {
        if (bits.empty()) return;
        if (std::fprintf(stream(),"%llu,%llu,%s,%u,%u,%u,%s\n",vgtrace::frame,packet.traceTick,
                         label,pixels,packet.traceResident,packet.traceSelected,bits.c_str())<0)
            throw std::runtime_error("Cannot write page mask trace");
    }
};
}
