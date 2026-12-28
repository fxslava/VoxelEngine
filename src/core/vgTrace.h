#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>

namespace vgtrace {
    inline FILE* stream() {
        static FILE* file = []() -> FILE* {
            auto* path = std::getenv("ISOLITH_VG_TIMELINE");
            if (!path || !*path) return nullptr;
            auto* f = std::fopen(path, "wb");
            if (f) {
                std::setvbuf(f,nullptr,_IOFBF,256*1024);
                std::fputs("frame,lane,name,begin_us,end_us,depth,value,thread\n",f);
            }
            return f;
        }();
        return file;
    }
    inline int64_t now() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    inline thread_local uint64_t frame = 0;
    inline void span(uint64_t index, const char* lane, const char* name, int64_t begin,
                     int64_t end, unsigned depth=0, uint64_t value=0) {
        if (auto* f=stream()) {
            static thread_local const auto thread=std::hash<std::thread::id>{}(std::this_thread::get_id());
            std::fprintf(f,"%llu,%s,\"%s\",%lld,%lld,%u,%llu,%zu\n",
                static_cast<unsigned long long>(index),lane,name,
                static_cast<long long>(begin),static_cast<long long>(end),depth,
                static_cast<unsigned long long>(value),thread);
        }
    }
    inline void mark(const char* name, uint64_t value=0) {
        if (!stream()) return;
        const auto t=now();
        span(frame,"Marker",name,t,t,0,value);
    }
    class Scope {
        const char* name_;
        int64_t start_;
        uint64_t value_;
    public:
        explicit Scope(const char* name, uint64_t value=0)
            : name_(name),start_(stream()?now():0),value_(value) {}
        ~Scope() {
            if (start_) span(frame,"Detail",name_,start_,now(),0,value_);
        }
    };
}
