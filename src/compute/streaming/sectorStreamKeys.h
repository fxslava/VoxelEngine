#pragma once

#include "compute/svo/svoManager.h"

#include <cstdint>
#include <vector>

namespace compute::streaming {
    // ---- THE TWO SORT KEYS, AND WHY THEY ARE MIRRORS OF EACH OTHER -------------------
    //
    // Streaming has exactly two queues and they rank the same sectors by opposite rules.
    // Both are 64-bit unsigned keys sorted ASCENDING, so every "descending" field below is
    // stored complemented rather than sorted with a comparator -- that is what lets one
    // radix pass over a flat uint64 array replace a predicate, and it is why the ordering
    // lives here rather than in a lambda at each call site.
    //
    // THE SVO IS A TREE AND THE TREE HAS A TRUNK. A coarse sector is not a worse version
    // of a fine one; it is the thing that COVERS the fine one's hole while the fine one is
    // still on the disk, and it covers the whole of the far field besides. So:
    //
    //   * additions build the trunk first  -- LOD descending, then near-to-far. The coarse
    //     horizon lands everywhere in the first few ticks and nothing is ever seen through.
    //   * evictions trim the leaves first  -- LOD ascending, then far-to-near. The furthest
    //     LOD0 sector is sacrificed first; the LOD10 trunk goes last or not at all.
    //
    // Getting either inversion backwards does not fail loudly. It produces a world that
    // fills in from the wrong end -- holes that close and reopen as the camera moves -- so
    // both round trips are asserted rather than eyeballed.
    //
    // ---- LAYOUT, MSB -> LSB ----------------------------------------------------------
    //
    //   [63..60]  LOD field       4 bits
    //   [59..32]  distance field  28 bits
    //   [31.. 0]  payload         32 bits
    //
    // THE PAYLOAD RIDES IN THE KEY on purpose. A radix sort over one uint64 array is then
    // the whole operation -- no parallel value array to keep in step, and no chance of the
    // two being permuted apart. It occupies the LOW bits so it can never perturb the
    // ordering the two fields above it define, except as a final tiebreak between two
    // sectors at the same cascade and the same distance, where any stable answer will do.

    inline constexpr uint32_t kStreamKeyPayloadBits = 32;
    inline constexpr uint32_t kStreamKeyDistBits    = 28;
    inline constexpr uint32_t kStreamKeyLodBits     = 4;

    static_assert(kStreamKeyPayloadBits + kStreamKeyDistBits + kStreamKeyLodBits == 64,
                  "the three fields ARE the key; a gap here silently reorders both queues");

    inline constexpr uint32_t kStreamKeyDistShift = kStreamKeyPayloadBits;
    inline constexpr uint32_t kStreamKeyLodShift  = kStreamKeyPayloadBits + kStreamKeyDistBits;

    inline constexpr uint32_t kStreamKeyLodMax  = (1u << kStreamKeyLodBits) - 1u;
    inline constexpr uint32_t kStreamKeyDistMax = (1u << kStreamKeyDistBits) - 1u;

    static_assert(compute::svo::SVO_MAX_LODS - 1u <= kStreamKeyLodMax,
                  "a seventeenth cascade needs a fifth LOD bit, and it has to come out of "
                  "the distance field -- not out of the payload, which is a slot index");

    // ---- the distance metric ---------------------------------------------------------
    //
    // RING FIRST, THEN EXACT. The high 11 bits are the Chebyshev ring -- which cubic shell
    // of the window the sector sits in -- and the low 17 are the squared Euclidean
    // distance within it. The window is a CUBE and the vista's boxes are cubes, so filling
    // shell by shell is what closes the horizon evenly; ordering within a shell by true
    // distance is what puts the sector the camera is actually looking at first.
    //
    // Squared, never rooted: the square root buys no ordering and costs a float round trip
    // in what is otherwise integer key composition.
    //
    // SATURATION IS DELIBERATE AND IT DEGRADES IN THE SAFE DIRECTION. A distance past the
    // field clamps rather than wraps -- a wrap would put the furthest sector in the world
    // at the FRONT of the addition queue. The fine half saturates first (around ring 209),
    // and losing it costs only the within-shell tiebreak; the ring half orders correctly
    // out to a 4094-sector window, two orders of magnitude past any cascade's.
    //
    // The units are SECTOR CELLS AT THIS CASCADE, and they do not need to be comparable
    // across cascades: LOD is the most significant field, so a distance is only ever
    // weighed against another distance at the same LOD.

    inline constexpr uint32_t kStreamKeyRingBits = 11;
    inline constexpr uint32_t kStreamKeyFineBits = 17;

    static_assert(kStreamKeyRingBits + kStreamKeyFineBits == kStreamKeyDistBits, "");

    inline constexpr uint32_t kStreamKeyRingMax = (1u << kStreamKeyRingBits) - 1u;
    inline constexpr uint32_t kStreamKeyFineMax = (1u << kStreamKeyFineBits) - 1u;

    inline constexpr uint32_t streamKeyAbs(int32_t v) {
        // Through int64 because negating INT32_MIN is undefined, and a sector coordinate
        // is only small by convention -- nothing in the type system says so.
        const int64_t w = static_cast<int64_t>(v);
        return static_cast<uint32_t>(w < 0 ? -w : w);
    }

    // Distance from a sector cell to the camera's sector cell, both at the same cascade.
    inline constexpr uint32_t sectorDistance(int32_t sx, int32_t sy, int32_t sz,
                                             int32_t camSx, int32_t camSy, int32_t camSz) {
        const uint32_t ax = streamKeyAbs(sx - camSx);
        const uint32_t ay = streamKeyAbs(sy - camSy);
        const uint32_t az = streamKeyAbs(sz - camSz);

        const uint32_t ring = (ax > ay ? (ax > az ? ax : az) : (ay > az ? ay : az));

        const uint64_t sq = static_cast<uint64_t>(ax) * ax
                          + static_cast<uint64_t>(ay) * ay
                          + static_cast<uint64_t>(az) * az;

        const uint32_t r = ring > kStreamKeyRingMax ? kStreamKeyRingMax : ring;
        const uint32_t f = sq   > kStreamKeyFineMax ? kStreamKeyFineMax
                                                    : static_cast<uint32_t>(sq);

        return (r << kStreamKeyFineBits) | f;
    }

    // ---- composition -----------------------------------------------------------------

    inline constexpr uint32_t clampStreamLod(uint32_t lod) {
        return lod > kStreamKeyLodMax ? kStreamKeyLodMax : lod;
    }

    inline constexpr uint32_t clampStreamDistance(uint32_t distance) {
        return distance > kStreamKeyDistMax ? kStreamKeyDistMax : distance;
    }

    inline constexpr uint64_t composeStreamKey(uint32_t lodField, uint32_t distField,
                                               uint32_t payload) {
        return (static_cast<uint64_t>(lodField  & kStreamKeyLodMax)  << kStreamKeyLodShift)
             | (static_cast<uint64_t>(distField & kStreamKeyDistMax) << kStreamKeyDistShift)
             | static_cast<uint64_t>(payload);
    }

    // ADDITIONS: build the trunk, then the leaves.
    //
    // LOD DESCENDING, so LOD10 sorts ahead of LOD0 -- the complement is what turns an
    // ascending radix pass into a descending cascade order. DISTANCE ASCENDING, verbatim,
    // so within one cascade the near shells land first.
    //
    // The effect is that the entire coarse horizon is queued before the first LOD0 sector.
    // That is affordable precisely because it is coarse: a deep cascade's window is a
    // handful of sectors wide, so "all of LOD10 everywhere" is a rounding error against one
    // tick's decode budget, while "no LOD10 anywhere" is a world you can see through.
    inline constexpr uint64_t makeAdditionKey(uint32_t lod, uint32_t distance,
                                              uint32_t payload) {
        return composeStreamKey(kStreamKeyLodMax - clampStreamLod(lod),
                                clampStreamDistance(distance), payload);
    }

    // EVICTIONS: trim the leaves, protect the trunk.
    //
    // LOD ASCENDING, so LOD0 is offered up first and the trunk last. DISTANCE DESCENDING
    // -- complemented -- so within a cascade the sector furthest from the camera goes
    // before one under its feet.
    //
    // THE PAYLOAD HERE IS A UDC SLOT INDEX, not an index into a candidate array. An
    // eviction candidate IS a resident slot, and naming it directly is what makes the swap
    // a pop-and-assign with nothing to look up in between. SectorIndexPool::planSwap still
    // revalidates that the slot is resident before reusing it -- a queue built this tick
    // and consumed this tick cannot go stale, but nothing in the types says so.
    inline constexpr uint64_t makeEvictionKey(uint32_t lod, uint32_t distance,
                                              uint32_t slot) {
        return composeStreamKey(clampStreamLod(lod),
                                kStreamKeyDistMax - clampStreamDistance(distance), slot);
    }

    // ---- decomposition, for the consumer and for the tests ---------------------------

    inline constexpr uint32_t streamKeyPayload(uint64_t key) {
        return static_cast<uint32_t>(key & 0xFFFFFFFFull);
    }

    inline constexpr uint32_t streamKeyLodField(uint64_t key) {
        return static_cast<uint32_t>(key >> kStreamKeyLodShift) & kStreamKeyLodMax;
    }

    inline constexpr uint32_t streamKeyDistField(uint64_t key) {
        return static_cast<uint32_t>(key >> kStreamKeyDistShift) & kStreamKeyDistMax;
    }

    inline constexpr uint32_t additionKeyLod(uint64_t key) {
        return kStreamKeyLodMax - streamKeyLodField(key);
    }
    inline constexpr uint32_t additionKeyDistance(uint64_t key) {
        return streamKeyDistField(key);
    }

    inline constexpr uint32_t evictionKeyLod(uint64_t key) {
        return streamKeyLodField(key);
    }
    inline constexpr uint32_t evictionKeyDistance(uint64_t key) {
        return kStreamKeyDistMax - streamKeyDistField(key);
    }

    // The ring and the fine half of a distance field, for a view that wants to say WHICH
    // shell a sector was queued in rather than quoting a composite integer at someone.
    inline constexpr uint32_t streamDistanceRing(uint32_t distance) {
        return distance >> kStreamKeyFineBits;
    }
    inline constexpr uint32_t streamDistanceFine(uint32_t distance) {
        return distance & kStreamKeyFineMax;
    }

    // ---- the sort itself -------------------------------------------------------------
    //
    // ONE LSD RADIX PASS PER BYTE over a flat uint64 array, which is the whole reason the
    // fields above are packed the way they are. A comparator sort would produce the same
    // order; what it could not do is guarantee that the order is a pure function of the
    // key, with no predicate to get backwards at a call site and no parallel value array
    // to permute out of step with it.
    //
    // STABLE, and that is load-bearing rather than incidental. Two sectors at the same
    // cascade and the same distance are ranked by the order the sweep found them in, which
    // is the window's own scan order -- so a cold window fills deterministically, and a
    // test can assert what the queue did rather than what it was allowed to do.
    //
    // `scratch` is the caller's so the per-tick allocation is not repeated; it is resized
    // and its contents are not read.
    inline void radixSortStreamKeys(std::vector<uint64_t>& keys,
                                    std::vector<uint64_t>& scratch) {
        const size_t n = keys.size();
        if (n < 2) return;

        scratch.resize(n);

        uint32_t counts[256];

        std::vector<uint64_t>* src = &keys;
        std::vector<uint64_t>* dst = &scratch;

        for (uint32_t byte = 0; byte < 8; ++byte) {
            const uint32_t shift = byte * 8u;

            for (uint32_t i = 0; i < 256; ++i) counts[i] = 0;
            for (size_t i = 0; i < n; ++i) {
                ++counts[static_cast<uint8_t>((*src)[i] >> shift)];
            }

            // EVERY KEY IN ONE BUCKET means this byte cannot reorder anything, and skipping
            // the scatter keeps the buffers in the same roles rather than flipping them for
            // no work. The LOD byte is in exactly this state on a single-cascade sweep.
            if (counts[static_cast<uint8_t>((*src)[0] >> shift)] == n) continue;

            uint32_t offset = 0;
            for (uint32_t i = 0; i < 256; ++i) {
                const uint32_t c = counts[i];
                counts[i] = offset;
                offset += c;
            }

            for (size_t i = 0; i < n; ++i) {
                const uint64_t key = (*src)[i];
                (*dst)[counts[static_cast<uint8_t>(key >> shift)]++] = key;
            }

            std::vector<uint64_t>* swap = src; src = dst; dst = swap;
        }

        // An odd number of scatters leaves the answer in the scratch buffer.
        if (src != &keys) keys.swap(scratch);
    }

    // ---- the round trips, proved at compile time -------------------------------------
    //
    // These are the claims the whole scheme rests on, and they are cheap enough to assert
    // here so that a change to a field width cannot land without moving them.

    static_assert(makeAdditionKey(10, 5, 0) < makeAdditionKey(0, 5, 0),
                  "ADDITIONS: a coarse sector must be built before a fine one");
    static_assert(makeAdditionKey(3, 1, 0) < makeAdditionKey(3, 9, 0),
                  "ADDITIONS: within a cascade, near before far");
    static_assert(makeEvictionKey(0, 5, 0) < makeEvictionKey(10, 5, 0),
                  "EVICTIONS: a leaf must be trimmed before the trunk");
    static_assert(makeEvictionKey(3, 9, 0) < makeEvictionKey(3, 1, 0),
                  "EVICTIONS: within a cascade, far before near");

    static_assert(additionKeyLod(makeAdditionKey(7, 12345, 99)) == 7, "");
    static_assert(additionKeyDistance(makeAdditionKey(7, 12345, 99)) == 12345, "");
    static_assert(streamKeyPayload(makeAdditionKey(7, 12345, 99)) == 99, "");
    static_assert(evictionKeyLod(makeEvictionKey(7, 12345, 99)) == 7, "");
    static_assert(evictionKeyDistance(makeEvictionKey(7, 12345, 99)) == 12345, "");
    static_assert(streamKeyPayload(makeEvictionKey(7, 12345, 99)) == 99, "");

    // The saturation clamps, in the direction that matters: a distance past the field must
    // still rank LAST in the addition queue and FIRST in the eviction queue.
    static_assert(makeAdditionKey(0, kStreamKeyDistMax + 7u, 0)
                      == makeAdditionKey(0, kStreamKeyDistMax, 0), "");
    static_assert(makeEvictionKey(0, kStreamKeyDistMax + 7u, 0)
                      == makeEvictionKey(0, kStreamKeyDistMax, 0), "");

}
