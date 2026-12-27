#include "editor/terrainCollisionSource.h"
#include <gtest/gtest.h>
#include <chrono>

namespace {
    using Samples = std::array<uint8_t, 33*33*33>;
    using editor::collisionTopologyLoss;

    template<class Field>
    Samples sample(Field field) {
        Samples result;
        for (int y = 0; y <= 32; ++y)
            for (int z = 0; z <= 32; ++z)
                for (int x = 0; x <= 32; ++x)
                    result[x + 33*z + 1089*y] = field(x, y, z) ? 254 : 0;
        return result;
    }

    TEST(CollisionTopology, LiveSnapshotSuppliesEveryPositiveHaloAndRejectsFailedReads) {
        using namespace compute::svo;
        const auto dir=std::filesystem::temp_directory_path() /
            ("contact-halo-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        VoxelDataProvider data;
        ASSERT_TRUE(data.open(dir,2,1));
        ASSERT_TRUE(data.bindGrid({2,2,2,0,0,0,1}));
        Samples field{};
        const physics::ChunkKey page{0,0,0,0};
        const auto revision=editor::collisionRevision(data,page);
        int reads=0;
        TerrainSampler composed=[&](VoxelChunkKey k,uint8_t* out) {
            ++reads;
            for (int i=0;i<32768;++i)
                out[i]=uint8_t(32*k.x+i%32 + 3*(32*k.z+i/32%32) + 7*(32*k.y+i/1024));
            return true;
        };
        ASSERT_TRUE(editor::collisionSamples(data,page,revision,field,composed));
        EXPECT_EQ(reads,8);
        for (int y=0;y<=32;++y) for (int z=0;z<=32;++z) for (int x=0;x<=32;++x)
            ASSERT_EQ(field[x+33*z+1089*y],uint8_t(x+3*z+7*y));
        EXPECT_FALSE(editor::collisionSamples(data,page,revision,field,[](auto,auto){return false;}));
        EXPECT_FALSE(editor::collisionSamples(data,page,revision+1,field,composed));
        reads=0;
        ASSERT_TRUE(editor::collisionSamples(data,{1,1,1,0},0,field,composed));
        EXPECT_EQ(reads,1);
        EXPECT_EQ(field.back(),0);
        ASSERT_TRUE(data.close());
        for (auto file:{"terrain.vta","edits.vxd"}) std::filesystem::remove(dir/file);
        std::filesystem::remove(dir);
    }

    TEST(CollisionTopology, InternalPassageNeedsCapsuleClearance) {
        Samples rock;
        rock.fill(254);
        const auto tunnel = sample([](int, int y, int) { return y < 9 || y > 12; });
        EXPECT_TRUE(collisionTopologyLoss(rock, tunnel, 0, 0.5f));
        EXPECT_FALSE(collisionTopologyLoss(rock, tunnel, 0, 0.4f));
        EXPECT_FALSE(collisionTopologyLoss(rock, tunnel, 8, 1.f));
    }

    TEST(CollisionTopology, MatchingChildOctantAndHalfStepLines) {
        // Child 5 begins at (16,0,16). The surviving tunnel is four
        // parent samples high and spans both odd and even fine columns.
        const auto parent = sample([](int x, int y, int z) {
            return x < 16 || z < 16 || y < 4 || y >= 8;
        });
        const auto child = sample([](int, int y, int) { return y < 8 || y >= 16; });
        EXPECT_FALSE(collisionTopologyLoss(parent, child, 5, 0.5f));
        EXPECT_TRUE(collisionTopologyLoss(parent, child, 7, 0.5f));
    }

    TEST(CollisionTopology, OpenSlopesAndSmallOffsetsDoNotIndicateLoss) {
        const auto slope = sample([](int x, int y, int) { return y <= x; });
        const auto shifted = sample([](int x, int y, int) { return y <= x + 3; });
        EXPECT_FALSE(collisionTopologyLoss(slope, shifted, 0, 1.f));
        const auto parent = sample([](int, int y, int) { return y >= 4 && y <= 6; });
        const auto floor = sample([](int, int y, int) { return y >= 9 && y <= 14; });
        EXPECT_FALSE(collisionTopologyLoss(parent, floor, 0, 1.f));
        EXPECT_TRUE(collisionTopologyLoss(Samples{}, floor, 0, 1.f));
    }

    TEST(CollisionTopology, ThinWallsDetectedAlongBothHorizontalAxes) {
        const auto wallX = sample([](int x, int, int) { return x == 15; });
        const auto wallZ = sample([](int, int, int z) { return z == 11; });
        EXPECT_TRUE(collisionTopologyLoss(Samples{}, wallX, 0, 0.5f));
        EXPECT_TRUE(collisionTopologyLoss(Samples{}, wallZ, 0, 0.5f));
    }
}
