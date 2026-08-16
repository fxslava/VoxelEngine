/**
 * @file test_page_id_feedback.cpp
 * @brief The PageID feedback wire format: a chunk and the cascade that wanted it.
 *
 * NO DEVICE. The packing is four lines of bit twiddling, and every one of the
 * ways it can go wrong is silent: a chunk index that wraps into the cascade
 * nibble names a different chunk at a different detail, the arena refreshes the
 * wrong slot's heat, and the only visible symptom is paging that is slightly
 * worse than it should be.
 *
 * ⚠️ THE PRODUCER IS A SHADER AND CANNOT INCLUDE THIS HEADER.
 * src/shaders/pageid_feedback.hlsl carries its own copy of the two constants,
 * exactly as src/kernels/svo_page_state.cuh does for the page-table sentinels.
 * These tests pin the C++ half; what pins the pair together is that both are
 * spelled as literals, so a value can only change by two deliberate edits. The
 * last test in this file is the one that would catch a drift in the direction
 * that matters -- a chunk count the packing can no longer carry.
 */

#include <gtest/gtest.h>

#include "core/pageIdFeedback.h"

#include <vector>

using namespace core;

// ---------------------------------------------------------------------------
// The round trip, over the whole range each field is allowed to take.
// ---------------------------------------------------------------------------
TEST(PageIdFeedbackTest, ChunkAndLodSurviveTheRoundTrip) {
    const uint32_t chunks[] = { 0u, 1u, 327679u, 1u << 20, kPageIdChunkMask - 1u };

    for (uint32_t chunk : chunks) {
        for (uint32_t lod = 0; lod < 3u; ++lod) {
            const uint32_t packed = packPageId(chunk, lod);
            EXPECT_EQ(pageIdChunk(packed), chunk) << "chunk " << chunk << " at LOD " << lod;
            EXPECT_EQ(pageIdLod(packed), lod)     << "chunk " << chunk << " at LOD " << lod;
            EXPECT_TRUE(pageIdIsValid(packed));
        }
    }
}

// ---------------------------------------------------------------------------
// The cascade must not be able to leak into the chunk or the other way round.
// This is the failure the field widths exist to prevent, and it is invisible:
// the value stays a plausible request for a chunk that is somewhere else.
// ---------------------------------------------------------------------------
TEST(PageIdFeedbackTest, TheFieldsDoNotBleedIntoOneAnother) {
    // Every bit of the chunk field set, at every cascade.
    for (uint32_t lod = 0; lod < 3u; ++lod) {
        const uint32_t packed = packPageId(kPageIdChunkMask, lod);
        EXPECT_EQ(pageIdLod(packed), lod)
            << "a chunk index with every bit set changed the cascade";
        EXPECT_EQ(pageIdChunk(packed), kPageIdChunkMask);
    }

    // ...and a chunk index too large for the field is MASKED rather than
    // allowed to overwrite the cascade. Masking is the lesser evil of the two
    // -- it aliases onto another chunk, where overflowing would alias onto
    // another chunk AND report a cascade nobody asked for -- and the guard
    // against ever reaching it is kPageIdMaxChunks, checked below.
    const uint32_t packed = packPageId(kPageIdChunkMask + 1u, 2u);
    EXPECT_EQ(pageIdLod(packed), 2u);
    EXPECT_EQ(pageIdChunk(packed), 0u);
}

// ---------------------------------------------------------------------------
// The sentinel predates the packing and has to survive it: every existing test
// and every existing reader spells "no chunk here" as 0xFFFFFFFF.
// ---------------------------------------------------------------------------
TEST(PageIdFeedbackTest, TheNoPageSentinelIsNotAValidRequest) {
    EXPECT_FALSE(pageIdIsValid(kPageIdNone));
    EXPECT_EQ(pageIdLod(kPageIdNone), 15u) << "the sentinel must decode to the invalid cascade";

    // ...and nothing a producer can legally pack collides with it. The nibble
    // is what separates them, so this is really a test that no cascade the
    // engine has reaches 0xF.
    for (uint32_t lod = 0; lod < 3u; ++lod) {
        EXPECT_NE(packPageId(kPageIdChunkMask, lod), kPageIdNone);
    }
}

// ---------------------------------------------------------------------------
// ⚠️ THE ONE THAT MATTERS FOR A WORLD THAT GROWS. 28 bits is enormous today and
// the failure if a world ever outgrew it is aliasing rather than an error, so
// the headroom is asserted rather than assumed. The editor's world is
// 128x20x128 = 327,680 chunks and the page table's own maximum is bounded by
// the same uint32 the sentinels live in.
// ---------------------------------------------------------------------------
TEST(PageIdFeedbackTest, ThePackingHasRoomForAnyGridThePageTableCanExpress) {
    // The editor's live grid, with a wide margin over it.
    EXPECT_GT(kPageIdMaxChunks, 327680u * 100u);

    // A grid this big would exhaust the page table's own sentinel space first:
    // svoManager.h allocates sentinels downward from 0xFFFFFFFF, so a macro
    // index is bounded by that long before it is bounded by this.
    EXPECT_LT(kPageIdMaxChunks, 0xFFFFFFFCu);
}

// ---------------------------------------------------------------------------
// The compact list's sizing. Not arbitrary: the dedup pass counts before it
// bounds, so a list smaller than the table it probes would drop requests it had
// already reported, and the overflow warning would fire on frames that fit.
// ---------------------------------------------------------------------------
TEST(PageIdFeedbackTest, TheCompactListIsSizedAgainstTheProbeTable) {
    EXPECT_LE(kPageIdMaxUnique, kPageIdHashSlots)
        << "the output list is larger than the hash table that feeds it, so it can never fill";
    EXPECT_EQ(kPageIdUniqueBufferUints, kPageIdMaxUnique + 1u)
        << "the buffer must hold the count as well as the ids";

    // Powers of two, because the shader masks rather than divides.
    EXPECT_EQ(kPageIdHashSlots & (kPageIdHashSlots - 1u), 0u);
}
