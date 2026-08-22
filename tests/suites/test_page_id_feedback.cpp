#include <gtest/gtest.h>

#include "core/pageIdFeedback.h"

#include <vector>

using namespace core;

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

TEST(PageIdFeedbackTest, TheFieldsDoNotBleedIntoOneAnother) {
    for (uint32_t lod = 0; lod < 3u; ++lod) {
        const uint32_t packed = packPageId(kPageIdChunkMask, lod);
        EXPECT_EQ(pageIdLod(packed), lod)
            << "a chunk index with every bit set changed the cascade";
        EXPECT_EQ(pageIdChunk(packed), kPageIdChunkMask);
    }

    const uint32_t packed = packPageId(kPageIdChunkMask + 1u, 2u);
    EXPECT_EQ(pageIdLod(packed), 2u);
    EXPECT_EQ(pageIdChunk(packed), 0u);
}

TEST(PageIdFeedbackTest, TheNoPageSentinelIsNotAValidRequest) {
    EXPECT_FALSE(pageIdIsValid(kPageIdNone));
    EXPECT_EQ(pageIdLod(kPageIdNone), 15u) << "the sentinel must decode to the invalid cascade";

    for (uint32_t lod = 0; lod < 3u; ++lod) {
        EXPECT_NE(packPageId(kPageIdChunkMask, lod), kPageIdNone);
    }
}

TEST(PageIdFeedbackTest, ThePackingHasRoomForAnyGridThePageTableCanExpress) {
    EXPECT_GT(kPageIdMaxChunks, 327680u * 100u);

    EXPECT_LT(kPageIdMaxChunks, 0xFFFFFFFCu);
}

TEST(PageIdFeedbackTest, TheCompactListIsSizedAgainstTheProbeTable) {
    EXPECT_LE(kPageIdMaxUnique, kPageIdHashSlots)
        << "the output list is larger than the hash table that feeds it, so it can never fill";
    EXPECT_EQ(kPageIdUniqueBufferUints, kPageIdMaxUnique + 1u)
        << "the buffer must hold the count as well as the ids";

    EXPECT_EQ(kPageIdHashSlots & (kPageIdHashSlots - 1u), 0u);
}
