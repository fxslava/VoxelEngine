#pragma once
#include <chrono>
#include <cstdint>

namespace compute::svo {
// A stroke's path, sample queries and brush dispatch run on the same worker.
// Counters overlap (filter may sample, dispatch includes fence wait). No
// events or profiling fences are inserted into either device queue.
struct TerrainTiming {
    using Duration=std::chrono::steady_clock::duration;
    Duration sampleWait{}, dispatch{}, dispatchWait{}, filter{};
    uint64_t samples=0, dispatches=0;
};
inline thread_local TerrainTiming terrainTiming;
// Kernel probes use a separate store on the calling thread. Preserve all
// their lifecycle events without aliasing the active scene's revisions.
inline thread_local bool terrainProbeActive=false;
struct TerrainStageTimer {
    TerrainTiming::Duration& value;
    std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
    explicit TerrainStageTimer(TerrainTiming::Duration& d):value(d){}
    ~TerrainStageTimer() { value+=std::chrono::steady_clock::now()-start; }
};
} // namespace compute::svo
