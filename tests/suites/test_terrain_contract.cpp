#include "compute/svo/terrainStore.h"
#include <gtest/gtest.h>
using namespace compute::svo;
TEST(TerrainContract, SolidBelowAndNoImplicitColumnReplacement) {
    EXPECT_EQ(terrainHeight(4,4,0.5f),127);
    EXPECT_EQ(terrainHeight(4,3,0.5f),254);
    EXPECT_EQ(terrainHeight(4,5,0.5f),0);
    EXPECT_EQ(terrainBlend(193,42,TerrainOp::Union),193);
    EXPECT_EQ(terrainBlend(193,222,TerrainOp::Subtract),32);
    EXPECT_EQ(terrainBlend(193,42,TerrainOp::Intersect),42);
    EXPECT_EQ(terrainBlend(193,42,TerrainOp::Masked),42);
    static_assert(sizeof(TerrainDesc)==52 || sizeof(TerrainDesc)==56);
}
