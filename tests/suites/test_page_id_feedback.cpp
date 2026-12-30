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

TEST(PageIdFeedbackTest, ClippedTilesAndPartialGroupsStayInBounds) {
    constexpr uint32_t sizes[][2]={{1,1},{7,8},{8,9},{1279,719},{1281,721},{1365,767},
                                   {1919,1079},{1921,1081},{16384,16384}};
    for(const auto& size:sizes) for(uint32_t side:{1u,2u,4u,8u}) {
        const FeedbackGrid grid{size[0],size[1],side};
        ASSERT_TRUE(grid.valid());
        EXPECT_EQ(grid.packedPixels()&65535u,size[0]);
        EXPECT_EQ(grid.packedPixels()>>16,size[1]);
        EXPECT_EQ(grid.groupsX(),1+(size[0]-1)/(8*side));
        EXPECT_EQ(grid.groupsY(),1+(size[1]-1)/(8*side));
        EXPECT_EQ(grid.area(),(1+(size[0]-1)/side)*(1+(size[1]-1)/side));
        if(side==8)
            EXPECT_EQ(grid.pageWords(true),grid.area()+grid.columns()*size[1]+4);
        for(uint32_t edge:size) {
            const uint32_t base=((edge-1)/side)*side;
            unsigned hits[8]={};
            for(uint32_t phase=0;phase<side;++phase) {
                const uint32_t offset=phase*(edge-base)/side;
                ASSERT_LT(base+offset,edge);
                ++hits[offset];
            }
            for(uint32_t i=0;i<edge-base;++i) EXPECT_NE(hits[i],0u);
        }
    }
}

TEST(PageIdFeedbackTest, InvalidViewportOrReductionCannotDispatch) {
    EXPECT_FALSE((FeedbackGrid{0,720,8}.valid()));
    EXPECT_FALSE((FeedbackGrid{1280,0,8}.valid()));
    EXPECT_FALSE((FeedbackGrid{1280,720,0}.valid()));
    EXPECT_FALSE((FeedbackGrid{1280,720,3}.valid()));
    EXPECT_FALSE((FeedbackGrid{16385,720,8}.valid()));
}
