#include "core/voxelMasks.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>

namespace core::masks {
namespace {
    std::mutex guard;
    Counters totals;
    Options initialOptions() {
        Options options;
        if (const char* mode=std::getenv("ISOLITH_MASK_MODE"))
            options.mode=Mode(std::clamp(std::atoi(mode),0,6));
        if (const char* channel=std::getenv("ISOLITH_MASK_CHANNEL"))
            options.channel=uint32_t(std::clamp(std::atoi(channel),0,255));
        if (const char* value=std::getenv("ISOLITH_MASK_TOLERANCE")) {
            float t=std::strtof(value,nullptr);
            if (std::isfinite(t) && t>=0) options.tolerance=t;
        }
        return options;
    }
    View current{nullptr,initialOptions()};
}
View view() {
    std::lock_guard lock(guard);
    return current;
}
void activate(std::shared_ptr<Store> store) {
    std::lock_guard lock(guard);
    current.store=std::move(store);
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
Counters counters() {
    std::lock_guard lock(guard);
    return totals;
}
}
