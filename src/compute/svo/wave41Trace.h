#pragma once
#include "voxelDataProvider.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace compute::svo {
// Optional, per-process diagnostic stream. One buffered write per record keeps
// the worker and graphics clocks comparable without inserting GPU waits.
inline FILE* wave41Stream() {
    static FILE* stream=[]() -> FILE* {
        const char* path=std::getenv("ISOLITH_PAGE_TRACE");
        if(!path || !*path) return nullptr;
        auto f=std::fopen(path,"wb");
        if(f) {
            std::setvbuf(f,nullptr,_IOFBF,256*1024);
            std::fprintf(f,"us,event,lod,x,y,z,slot,revision\n");
        }
        return f;
    }();
    return stream;
}
inline bool wave41Tracing() { return wave41Stream()!=nullptr; }
inline uint64_t wave41Micros() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void tracePage(const char* event,VoxelChunkKey k={},uint32_t slot=0,uint64_t revision=0) {
    if(auto* f=wave41Stream())
        std::fprintf(f,"%llu,%s,%u,%d,%d,%d,%u,%llu\n",
            static_cast<unsigned long long>(wave41Micros()),event,k.lod,k.x,k.y,k.z,slot,
            static_cast<unsigned long long>(revision));
}
}
