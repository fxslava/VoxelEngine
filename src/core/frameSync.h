#pragma once

#include <cstdint>

namespace core {

    // The four values one frame puts on the shared CUDA/D3D12 timeline.
    //
    // The point of the split is that the two parties signal DISJOINT sets of values: CUDA
    // signals the odd ones and the graphics queue the even ones. A wait for an odd value
    // can therefore only be released by CUDA and a wait for an even value only by the
    // queue, which is what makes each side's wait an ordering rather than a formality. When
    // both sides signal the same value, each side's own signal from the previous frame
    // already satisfies its wait this frame, and the handshake orders nothing at all --
    // the draws go out alongside the meshing and compaction they are reading.
    struct FrameSyncValues {
        uint64_t simWait    = 0;
        uint64_t simSignal  = 0;
        uint64_t drawWait   = 0;
        uint64_t drawSignal = 0;
    };

    // `timeline` is the value the PREVIOUS frame's queue signalled; frame zero starts at 0,
    // where simWait is the "no wait" sentinel both sides already treat as such.
    inline constexpr FrameSyncValues frameSyncFor(uint64_t timeline) {
        FrameSyncValues values;
        values.simWait    = timeline;
        values.simSignal  = timeline + 1u;
        values.drawWait   = values.simSignal;
        values.drawSignal = values.simSignal + 1u;
        return values;
    }

    // A frame whose simulation half did not run signals nothing, so the queue must not be
    // left waiting on a value that will never arrive. Collapsing the wait onto the value
    // the previous frame already published keeps the timeline advancing and the alternation
    // intact -- it just has nothing to order this frame.
    inline constexpr FrameSyncValues withoutSimulation(FrameSyncValues values) {
        values.simSignal  = values.simWait;
        values.drawWait   = values.simWait;
        values.drawSignal = values.simWait + 1u;
        return values;
    }

}
