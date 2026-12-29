#include "core/voxelMasks.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>

namespace core::masks {
namespace {
    std::mutex guard;
    Counters totals,colorTotals;
    Options initialOptions() {
        Options options;
        if (const char* mode=std::getenv("ISOLITH_MASK_MODE"))
            options.mode=Mode(std::clamp(std::atoi(mode),0,int(Mode::ColorResidency)));
        if (const char* channel=std::getenv("ISOLITH_MASK_CHANNEL"))
            options.channel=uint32_t(std::clamp(std::atoi(channel),0,255));
        if (const char* value=std::getenv("ISOLITH_MASK_TOLERANCE")) {
            float t=std::strtof(value,nullptr);
            if (std::isfinite(t) && t>=0) options.tolerance=t;
        }
        return options;
    }
    View current{nullptr,initialOptions(),nullptr,{}};
}
View view() {
    std::lock_guard lock(guard);
    return current;
}
void activate(std::shared_ptr<Store> store,std::shared_ptr<Store> colormap,std::array<float,3> fallback) {
    std::lock_guard lock(guard);
    current.store=std::move(store);
    current.colormap=std::move(colormap);
    current.fallback=fallback;
    colorTotals={};
    if (current.store && current.options.channel>=4*current.store->header().groups)
        current.options.channel=0;
    totals={};
}
void setOptions(Options options) {
    std::lock_guard lock(guard);
    current.options=options;
}
void report(Counters counters) {
    std::lock_guard lock(guard);
    totals=counters;
}
void reportColor(Counters counters) {
    std::lock_guard lock(guard);
    colorTotals=counters;
}
Counters colorCounters() {
    std::lock_guard lock(guard);
    return colorTotals;
}
Counters counters() {
    std::lock_guard lock(guard);
    return totals;
}
}
