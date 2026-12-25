#pragma once

#include <cstddef>
#include <cstdint>

namespace compute::streaming {
    // All cursors count bytes, including wrap padding. Refusal leaves the
    // producer in place so repeated polls never consume the remaining tail.
    inline bool tryClaimStaging(size_t capacity, size_t bytes, bool eventAvailable,
                                bool live, uint64_t oldest, uint64_t& written,
                                uint64_t& start) {
        if (!eventAvailable || !bytes || bytes > capacity) return false;
        const size_t tail = capacity - size_t(written % capacity);
        const uint64_t candidate = written + (tail < bytes ? tail : 0);
        if (live && candidate + bytes - oldest > capacity) return false;
        start = candidate;
        written = candidate + bytes;
        return true;
    }
}
