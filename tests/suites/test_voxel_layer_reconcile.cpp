#include <gtest/gtest.h>

#include "editor/voxelLayerReconcile.h"

using editor::planVoxelLayerReconcile;

namespace {
    constexpr uint64_t kSourceLayer = 0xA11CE0000000001ull;
    constexpr uint64_t kBakedLayer  = 0xB0B0000000000002ull;
    constexpr uint64_t kOtherLayer  = 0xC0FFEE0000000003ull;

}

TEST(VoxelLayerReconcileTest, AnEmptyRegistryCollectsNothing) {
    EXPECT_TRUE(planVoxelLayerReconcile({}, {}, 0).empty());
    EXPECT_TRUE(planVoxelLayerReconcile({}, { kBakedLayer }, 0).empty());
}

TEST(VoxelLayerReconcileTest, ALayerNoEntityClaimsIsCollected) {
    const std::vector<uint64_t> orphans =
        planVoxelLayerReconcile({ kBakedLayer }, {},  0);

    ASSERT_EQ(orphans.size(), 1u);
    EXPECT_EQ(orphans[0], kBakedLayer);
}

TEST(VoxelLayerReconcileTest, AClaimedLayerSurvives) {
    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer }, { kBakedLayer }, 0).empty());
}

TEST(VoxelLayerReconcileTest, AClaimUnderTheSourceUuidDoesNotSaveTheBakedLayer) {
    const std::vector<uint64_t> orphans =
        planVoxelLayerReconcile({ kBakedLayer }, { kSourceLayer },  0);

    ASSERT_EQ(orphans.size(), 1u)
        << "a layer keyed by the baked uuid is not claimed by an entity carrying the source uuid";
    EXPECT_EQ(orphans[0], kBakedLayer);

    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer }, { kBakedLayer }, 0).empty());
}

TEST(VoxelLayerReconcileTest, TheLayerBeingWrittenIsUnbornRatherThanOrphaned) {
    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer }, {},  kBakedLayer).empty());

    const std::vector<uint64_t> orphans =
        planVoxelLayerReconcile({ kBakedLayer, kOtherLayer }, {},  kBakedLayer);

    ASSERT_EQ(orphans.size(), 1u);
    EXPECT_EQ(orphans[0], kOtherLayer);
}

TEST(VoxelLayerReconcileTest, ZeroIsNeitherAClaimNorAnExemption) {
    const std::vector<uint64_t> claimedByAZero =
        planVoxelLayerReconcile({ kBakedLayer }, { 0ull },  0);
    ASSERT_EQ(claimedByAZero.size(), 1u);
    EXPECT_EQ(claimedByAZero[0], kBakedLayer);

    const std::vector<uint64_t> zeroKeyed =
        planVoxelLayerReconcile({ 0ull }, {},  0);
    ASSERT_EQ(zeroKeyed.size(), 1u);
    EXPECT_EQ(zeroKeyed[0], 0ull);
}

TEST(VoxelLayerReconcileTest, OrphansComeBackInRegistryOrder) {
    const std::vector<uint64_t> registered{ kOtherLayer, kBakedLayer, kSourceLayer };
    const std::vector<uint64_t> orphans = planVoxelLayerReconcile(registered, {}, 0);

    ASSERT_EQ(orphans.size(), 3u);
    EXPECT_EQ(orphans[0], kOtherLayer);
    EXPECT_EQ(orphans[1], kBakedLayer);
    EXPECT_EQ(orphans[2], kSourceLayer);
}

TEST(VoxelLayerReconcileTest, DuplicateClaimsAreHarmless) {
    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer },
                                        { kBakedLayer, kBakedLayer, kOtherLayer }, 0).empty());
}
