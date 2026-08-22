#include <gtest/gtest.h>

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgCompiler.h"

#include <cmath>
#include <set>

using namespace compute::svo;

namespace {
    constexpr uint32_t kGx = 128, kGy = 20, kGz = 128;
}

TEST(CoarsePageSpaceTest, ACascadesPageCoversTwiceTheWorldPerLevel) {
    EXPECT_EQ(coarseGroupSpan(0), 1u);
    EXPECT_EQ(coarseGroupSpan(1), 2u);
    EXPECT_EQ(coarseGroupSpan(2), 4u);

    EXPECT_EQ(coarseGroupChunks(0), 1u);
    EXPECT_EQ(coarseGroupChunks(1), 8u);
    EXPECT_EQ(coarseGroupChunks(2), 64u);

    EXPECT_FLOAT_EQ(coarseWorldStep(1.0f, 0), 1.0f);
    EXPECT_FLOAT_EQ(coarseWorldStep(1.0f, 1), 2.0f);
    EXPECT_FLOAT_EQ(coarseWorldStep(1.0f, 2), 4.0f);

    EXPECT_FLOAT_EQ(coarsePageWorldSpan(1.0f, 0), 32.0f);
    EXPECT_FLOAT_EQ(coarsePageWorldSpan(1.0f, 1), 64.0f);
    EXPECT_FLOAT_EQ(coarsePageWorldSpan(1.0f, 2), 128.0f);

    EXPECT_EQ(kCoarsePageBytes, SVO_PAGE_VOXELS);
}

TEST(CoarsePageSpaceTest, AGridThatIsNotAMultipleOfTheGroupStillFitsEntirely) {
    const CoarseGrid lod2 = coarseGridFor(129, kGy, 130, 2);
    EXPECT_EQ(lod2.x, 33u) << "129 chunks need 33 groups of 4; flooring loses the last one";
    EXPECT_EQ(lod2.y, 5u);
    EXPECT_EQ(lod2.z, 33u);

    const GroupRef last = coarseGroupOf(128, 19, 129, 2, 129, kGy, 130);
    ASSERT_TRUE(last.valid);
    EXPECT_LT(last.index, lod2.cells());
    EXPECT_EQ(last.gx, 32u);

    const CoarseGrid lod0 = coarseGridFor(kGx, kGy, kGz, 0);
    EXPECT_EQ(lod0.x, kGx);
    EXPECT_EQ(lod0.y, kGy);
    EXPECT_EQ(lod0.z, kGz);

    const GroupRef fine = coarseGroupOf(7, 3, 11, 0, kGx, kGy, kGz);
    ASSERT_TRUE(fine.valid);
    EXPECT_EQ(fine.index, 3u * kGx * kGz + 11u * kGx + 7u)
        << "at LOD0 the group index must be the macro index the page table already uses";
}

TEST(CoarsePageSpaceTest, EveryChunkOfAGroupResolvesToItAndBackToTheAnchor) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const uint32_t span = coarseGroupSpan(lod);

        for (int32_t cy = 0; cy < 8; ++cy) {
            for (int32_t cz = 0; cz < 9; ++cz) {
                for (int32_t cx = 0; cx < 9; ++cx) {
                    const GroupRef ref = coarseGroupOf(cx, cy, cz, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(ref.valid) << "chunk " << cx << "," << cy << "," << cz;

                    const GroupAnchor anchor =
                        coarseGroupAnchor(ref.index, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(anchor.valid) << "group " << ref.index << " at LOD " << lod;

                    EXPECT_GE(cx - anchor.cx, 0);
                    EXPECT_GE(cy - anchor.cy, 0);
                    EXPECT_GE(cz - anchor.cz, 0);
                    EXPECT_LT(static_cast<uint32_t>(cx - anchor.cx), span);
                    EXPECT_LT(static_cast<uint32_t>(cy - anchor.cy), span);
                    EXPECT_LT(static_cast<uint32_t>(cz - anchor.cz), span);

                    const GroupRef reround =
                        coarseGroupOf(anchor.cx, anchor.cy, anchor.cz, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(reround.valid);
                    EXPECT_EQ(reround.index, ref.index);
                }
            }
        }
    }
}

TEST(CoarsePageSpaceTest, GroupsPartitionTheGridWithNoOverlapAndNoGaps) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        std::set<uint32_t> seen;
        size_t chunksVisited = 0;

        for (int32_t cy = 0; cy < static_cast<int32_t>(kGy); ++cy) {
            for (int32_t cz = 0; cz < 16; ++cz) {
                for (int32_t cx = 0; cx < 16; ++cx) {
                    const GroupRef ref = coarseGroupOf(cx, cy, cz, lod, kGx, kGy, kGz);
                    ASSERT_TRUE(ref.valid);
                    seen.insert(ref.index);
                    ++chunksVisited;
                }
            }
        }

        const uint32_t span = coarseGroupSpan(lod);
        const auto ceilDiv = [](uint32_t a, uint32_t b) -> size_t {
            return size_t(a / b) + ((a % b) ? 1u : 0u);
        };
        const size_t expected = ceilDiv(16, span) * ceilDiv(16, span) * ceilDiv(kGy, span);
        EXPECT_EQ(seen.size(), expected)
            << "LOD " << lod << ": " << chunksVisited << " chunks collapsed to " << seen.size()
            << " groups, which is not the " << expected << " the span implies";
    }
}

TEST(CoarsePageSpaceTest, CoordinatesOutsideTheGridAreRefusedNotWrapped) {
    EXPECT_FALSE(coarseGroupOf(-1, 0, 0, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(0, -1, 0, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(0, 0, -1, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(static_cast<int32_t>(kGx), 0, 0, 1, kGx, kGy, kGz).valid);
    EXPECT_FALSE(coarseGroupOf(0, static_cast<int32_t>(kGy), 0, 1, kGx, kGy, kGz).valid);

    EXPECT_FALSE(coarseGroupOf(0, 0, 0, SVO_MAX_LODS, kGx, kGy, kGz).valid);
    const size_t cells = coarseTableCells(kGx, kGy, kGz, 2);
    EXPECT_FALSE(coarseGroupAnchor(static_cast<uint32_t>(cells), 2, kGx, kGy, kGz).valid);
    EXPECT_TRUE(coarseGroupAnchor(static_cast<uint32_t>(cells) - 1, 2, kGx, kGy, kGz).valid);
}

TEST(CoarsePageSpaceTest, SeparateCoarsePoolsAreWhatSavesTheHalfGigabyte) {
    size_t shared = 0, separate = 0;
    coarsePoolComparison( 8192, shared, separate,  3);

    EXPECT_EQ(shared, 768ull * 1024ull * 1024ull);

    const size_t expected = (8192ull + 1024ull + 128ull) * 32768ull;
    EXPECT_EQ(separate, expected);

    const size_t savedMiB = (shared - separate) / (1024ull * 1024ull);
    EXPECT_EQ(savedMiB, 476u)
        << "the shared-index design's overhead is no longer 476 MiB, which is the figure "
           "§0.8.5 recommended against it on and the one the developer decided against";

    const size_t fine   = coarseTableCells(kGx, kGy, kGz, 0);
    const size_t coarse = coarseTableCells(kGx, kGy, kGz, 2);
    EXPECT_EQ(fine, size_t(kGx) * kGy * kGz);
    EXPECT_LE(coarse * 64u, fine + 64u * 64u)
        << "a LOD2 table should be ~1/64th of the fine one; it is " << coarse << " against " << fine;
}

TEST(CoarsePageSpaceTest, TheDeepChainConvergesInsteadOfCompounding) {
    size_t sharedAt3 = 0, separateAt3 = 0;
    coarsePoolComparison( 8192, sharedAt3, separateAt3,  3);

    size_t sharedAtMax = 0, separateAtMax = 0;
    coarsePoolComparison( 8192, sharedAtMax, separateAtMax, SVO_MAX_LODS);

    EXPECT_EQ(sharedAtMax, sharedAt3 / 3ull * SVO_MAX_LODS);

    const size_t addedPages = (separateAtMax - separateAt3) / 32768ull;
    EXPECT_GT(addedPages, 0u) << "the deep cascades must cost SOMETHING, or they are not there";
    EXPECT_LT(addedPages, 1024u)
        << "cascades 3.." << (SVO_MAX_LODS - 1) << " added " << addedPages
        << " pages, which is more than cascade 1 costs on its own -- the 8x-a-level "
           "decay that makes a deep chain affordable is not happening";

    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        if (coarseGroupChunks(lod) < 8192u) continue;

        size_t sharedHere = 0, thisMany = 0, oneFewer = 0, unused = 0;
        coarsePoolComparison(8192, sharedHere, thisMany, lod + 1);
        coarsePoolComparison(8192, unused,     oneFewer, lod);

        EXPECT_EQ((thisMany - oneFewer) / 32768ull, 1u)
            << "cascade " << lod << " covers " << coarseGroupChunks(lod)
            << " chunks per group, which is past the residency -- it must cost one page";
    }
}

TEST(CoarsePageSpaceTest, TheGlobalVoxelGridIsUnchangedByTheMigration) {
    for (uint32_t lod = 0; lod < SVO_LEGACY_LODS; ++lod) {
        const CoarseVoxelGrid after = coarseVoxelGrid(kGx, kGy, kGz, lod);

        EXPECT_EQ(after.x, kGx * SVO_LOD_DIM[lod]) << "cascade " << lod;
        EXPECT_EQ(after.z, kGz * SVO_LOD_DIM[lod]) << "cascade " << lod;

        EXPECT_GE(after.y, kGy * SVO_LOD_DIM[lod]) << "cascade " << lod;
        EXPECT_LT(after.y - kGy * SVO_LOD_DIM[lod], kCoarsePageDim) << "cascade " << lod;
    }

    const CoarseVoxelGrid ragged = coarseVoxelGrid(129, 129, 129, 2);
    EXPECT_EQ(ragged.x, 33u * kCoarsePageDim)
        << "129 chunks at LOD2 needs 33 groups; flooring to 32 loses the last chunk";
}

TEST(CoarsePageSpaceTest, EveryCascadeSpansTheSameWorldInHalfTheVoxels) {
    constexpr uint32_t gx = 130, gy = 21, gz = 67;

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const CoarseVoxelGrid grid = coarseVoxelGrid(gx, gy, gz, lod);
        const uint32_t span = coarseGroupSpan(lod);

        const auto expectAxis = [&](uint32_t voxels, uint32_t chunks, const char* axis) {
            const uint32_t authored = (chunks * kCoarsePageDim + span - 1u) / span;
            EXPECT_GE(voxels, authored) << "cascade " << lod << ", axis " << axis;
            EXPECT_LT(voxels - authored, kCoarsePageDim) << "cascade " << lod << ", axis " << axis;
        };

        expectAxis(grid.x, gx, "x");
        expectAxis(grid.y, gy, "y");
        expectAxis(grid.z, gz, "z");
    }
}

TEST(CoarsePageSpaceTest, TheVoxelRouteAndTheChunkRouteNameTheSameGroup) {
    constexpr uint32_t gx = 5, gy = 3, gz = 7;

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const CoarseVoxelGrid voxels = coarseVoxelGrid(gx, gy, gz, lod);
        const uint32_t span = coarseGroupSpan(lod);
        uint32_t checked = 0;

        for (uint32_t vy = 0; vy < voxels.y; ++vy)
        for (uint32_t vz = 0; vz < voxels.z; ++vz)
        for (uint32_t vx = 0; vx < voxels.x; ++vx) {
            const CoarseSample s = coarseSampleAt((int32_t)vx, (int32_t)vy, (int32_t)vz,
                                                  lod, gx, gy, gz);
            ASSERT_TRUE(s.valid) << "cascade " << lod << ": voxel " << vx << "," << vy << ","
                                 << vz << " inside the cascade's own grid was refused";

            const uint32_t cx = (vx * span) / kCoarsePageDim;
            const uint32_t cy = (vy * span) / kCoarsePageDim;
            const uint32_t cz = (vz * span) / kCoarsePageDim;

            if (cx >= gx || cy >= gy || cz >= gz) continue;

            const GroupRef ref = coarseGroupOf((int32_t)cx, (int32_t)cy, (int32_t)cz,
                                               lod, gx, gy, gz);
            ASSERT_TRUE(ref.valid);
            ASSERT_EQ(s.groupIndex, ref.index)
                << "cascade " << lod << ", voxel (" << vx << "," << vy << "," << vz
                << ") resolves to group " << s.groupIndex << ", but the chunk it lies in ("
                << cx << "," << cy << "," << cz << ") is in group " << ref.index;
            ++checked;
        }
        ASSERT_GT(checked, 0u) << "cascade " << lod << " compared nothing";
    }
}

TEST(CoarsePageSpaceTest, AGroupsVoxelsFillItsPageExactlyOnce) {
    constexpr uint32_t gx = 4, gy = 4, gz = 4;
    constexpr uint32_t lod = 1;
    constexpr uint32_t pageVoxels = kCoarsePageDim * kCoarsePageDim * kCoarsePageDim;

    const CoarseVoxelGrid voxels = coarseVoxelGrid(gx, gy, gz, lod);
    std::set<uint64_t> seen;

    for (uint32_t vy = 0; vy < voxels.y; ++vy)
    for (uint32_t vz = 0; vz < voxels.z; ++vz)
    for (uint32_t vx = 0; vx < voxels.x; ++vx) {
        const CoarseSample s = coarseSampleAt((int32_t)vx, (int32_t)vy, (int32_t)vz,
                                              lod, gx, gy, gz);
        ASSERT_TRUE(s.valid);
        ASSERT_LT(s.localIndex, pageVoxels);

        EXPECT_EQ(s.localIndex,
                  s.ly * kCoarsePageDim * kCoarsePageDim + s.lz * kCoarsePageDim + s.lx);

        ASSERT_TRUE(seen.insert((uint64_t)s.groupIndex * pageVoxels + s.localIndex).second)
            << "two voxels share one address in group " << s.groupIndex;
    }

    EXPECT_EQ(seen.size(), coarseTableCells(gx, gy, gz, lod) * pageVoxels)
        << "the groups' pages are not completely covered";
}

TEST(CoarsePageSpaceTest, ANegativeVoxelIsRefusedBeforeTheDivide) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        EXPECT_FALSE(coarseSampleAt(-1, 0, 0, lod, kGx, kGy, kGz).valid);
        EXPECT_FALSE(coarseSampleAt(0, -1, 0, lod, kGx, kGy, kGz).valid);
        EXPECT_FALSE(coarseSampleAt(0, 0, -1, lod, kGx, kGy, kGz).valid);

        const CoarseVoxelGrid v = coarseVoxelGrid(kGx, kGy, kGz, lod);
        EXPECT_FALSE(coarseSampleAt((int32_t)v.x, 0, 0, lod, kGx, kGy, kGz).valid);
        EXPECT_TRUE (coarseSampleAt((int32_t)v.x - 1, 0, 0, lod, kGx, kGy, kGz).valid);
    }
}

TEST(CoarsePageSpaceTest, TheFillsWorldOriginMatchesTheAnchorChunks) {
    constexpr float worldMin  = -512.0f;
    constexpr float baseVoxel = 1.0f;

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const size_t cells = coarseTableCells(kGx, kGy, kGz, lod);
        ASSERT_GT(cells, 0u);

        for (uint32_t g : { 0u, 1u, 7u, (uint32_t)(cells / 2), (uint32_t)(cells - 1) }) {
            if (g >= cells) continue;

            const CoarseFillLaunch fill = coarseFillFor(g, lod, kGx, kGy, kGz, baseVoxel);
            ASSERT_TRUE(fill.valid) << "group " << g << " at cascade " << lod;

            EXPECT_EQ(fill.pageDim, kCoarsePageDim) << "pages are uniform at every cascade";
            EXPECT_FLOAT_EQ(fill.voxelStep, baseVoxel * (float)coarseGroupSpan(lod));

            const float viaGroup = coarsePageWorldOrigin(worldMin, fill.gx, baseVoxel, lod);

            const GroupAnchor anchor = coarseGroupAnchor(g, lod, kGx, kGy, kGz);
            ASSERT_TRUE(anchor.valid);
            const float viaChunk = worldMin + (float)anchor.cx * (float)SVO_PAGE_DIM * baseVoxel;

            EXPECT_FLOAT_EQ(viaGroup, viaChunk)
                << "cascade " << lod << ", group " << g << ": the fill would evaluate this page "
                << "somewhere other than where its anchor chunk is. Passing the anchor instead "
                << "of the group index is the way to get exactly this.";

            EXPECT_EQ((uint32_t)anchor.cx, (uint32_t)fill.gx * coarseGroupSpan(lod));
        }
    }
}

TEST(CoarsePageSpaceTest, AFillOutsideTheCascadesTableIsRefused) {
    const size_t cells = coarseTableCells(kGx, kGy, kGz, 2);
    EXPECT_FALSE(coarseFillFor((uint32_t)cells, 2, kGx, kGy, kGz, 1.0f).valid);
    EXPECT_TRUE (coarseFillFor((uint32_t)cells - 1, 2, kGx, kGy, kGz, 1.0f).valid);
    EXPECT_FALSE(coarseFillFor(0, SVO_MAX_LODS, kGx, kGy, kGz, 1.0f).valid);
}

namespace {
    SvoWorldConfig worldFor(uint32_t gx, uint32_t gy, uint32_t gz, float voxel) {
        SvoWorldConfig config;
        config.gridX = gx; config.gridY = gy; config.gridZ = gz;
        config.worldMin = { -100.0f, -20.0f, 40.0f };
        config.worldMax = { config.worldMin.x + voxel * gx * SVO_PAGE_DIM,
                            config.worldMin.y + voxel * gy * SVO_PAGE_DIM,
                            config.worldMin.z + voxel * gz * SVO_PAGE_DIM };
        return config;
    }
}

TEST(CoarsePageSpaceTest, TheCoarseQueryBoxIsTheChunkQueryBoxAtLod0) {
    const SvoWorldConfig config = worldFor(8, 4, 8, 0.5f);

    for (int32_t c = 0; c < 8; ++c) {
        const WorldBounds chunkBox  = csgChunkQueryBounds(config, c, 1, 2);
        const WorldBounds coarseBox = csgCoarseQueryBounds(config, c, 1, 2, 0);

        EXPECT_FLOAT_EQ(coarseBox.min.x, chunkBox.min.x) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.min.y, chunkBox.min.y) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.min.z, chunkBox.min.z) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.max.x, chunkBox.max.x) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.max.y, chunkBox.max.y) << "at chunk " << c;
        EXPECT_FLOAT_EQ(coarseBox.max.z, chunkBox.max.z) << "at chunk " << c;
    }
}

TEST(CoarsePageSpaceTest, TheCoarseQueryBoxStartsWhereTheFillDoes) {
    constexpr float kVoxel = 0.5f;
    const SvoWorldConfig config = worldFor(16, 8, 16, kVoxel);

    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        const size_t cells = coarseTableCells(16, 8, 16, lod);

        for (uint32_t g = 0; g < cells; ++g) {
            const CoarseFillLaunch fill = coarseFillFor(g, lod, 16, 8, 16, kVoxel);
            ASSERT_TRUE(fill.valid) << "lod " << lod << " group " << g;

            const WorldBounds box = csgCoarseQueryBounds(config, fill.gx, fill.gy, fill.gz, lod);

            const float step = coarseWorldStep(kVoxel, lod);
            EXPECT_FLOAT_EQ(box.min.x, coarsePageWorldOrigin(config.worldMin.x, fill.gx, kVoxel, lod) - step);
            EXPECT_FLOAT_EQ(box.min.y, coarsePageWorldOrigin(config.worldMin.y, fill.gy, kVoxel, lod) - step);
            EXPECT_FLOAT_EQ(box.min.z, coarsePageWorldOrigin(config.worldMin.z, fill.gz, kVoxel, lod) - step);
        }
    }
}

TEST(CoarsePageSpaceTest, TheQueryDilationIsOneVoxelOfItsOwnCascade) {
    constexpr float kVoxel = 1.0f;
    const SvoWorldConfig config = worldFor(16, 8, 16, kVoxel);

    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const WorldBounds box = csgCoarseQueryBounds(config, 1, 1, 1, lod);

        const float span   = box.max.x - box.min.x;
        const float page   = coarsePageWorldSpan(kVoxel, lod);
        const float dilate = (span - page) * 0.5f;

        EXPECT_NEAR(dilate, coarseWorldStep(kVoxel, lod), 1.0e-4f)
            << "cascade " << lod << " is dilated by the wrong voxel";
    }

    const WorldBounds fine   = csgCoarseQueryBounds(config, 1, 1, 1, 0);
    const WorldBounds coarse = csgCoarseQueryBounds(config, 1, 1, 1, 2);

    const float fineDilate   = (fine.max.x - fine.min.x) - coarsePageWorldSpan(kVoxel, 0);
    const float coarseDilate = (coarse.max.x - coarse.min.x) - coarsePageWorldSpan(kVoxel, 2);
    EXPECT_NEAR(coarseDilate, fineDilate * 4.0f, 1.0e-3f);
}

TEST(CoarsePageSpaceTest, AGroupsQueryBoxContainsEveryChunkItCovers) {
    constexpr float kVoxel = 1.0f;
    constexpr uint32_t gx = 9, gy = 5, gz = 9;
    const SvoWorldConfig config = worldFor(gx, gy, gz, kVoxel);

    for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
        const size_t cells = coarseTableCells(gx, gy, gz, lod);

        for (uint32_t g = 0; g < cells; ++g) {
            const CoarseFillLaunch fill = coarseFillFor(g, lod, gx, gy, gz, kVoxel);
            ASSERT_TRUE(fill.valid);
            const WorldBounds group = csgCoarseQueryBounds(config, fill.gx, fill.gy, fill.gz, lod);

            const GroupAnchor anchor = coarseGroupAnchor(g, lod, gx, gy, gz);
            ASSERT_TRUE(anchor.valid);

            const uint32_t span = coarseGroupSpan(lod);
            for (uint32_t dz = 0; dz < span; ++dz) {
                for (uint32_t dy = 0; dy < span; ++dy) {
                    for (uint32_t dx = 0; dx < span; ++dx) {
                        const int32_t cx = anchor.cx + (int32_t)dx;
                        const int32_t cy = anchor.cy + (int32_t)dy;
                        const int32_t cz = anchor.cz + (int32_t)dz;

                        if (cx >= (int32_t)gx || cy >= (int32_t)gy || cz >= (int32_t)gz) continue;

                        const WorldBounds chunk = csgChunkQueryBounds(config, cx, cy, cz);

                        EXPECT_LE(group.min.x, chunk.min.x) << "lod " << lod << " group " << g;
                        EXPECT_LE(group.min.y, chunk.min.y) << "lod " << lod << " group " << g;
                        EXPECT_LE(group.min.z, chunk.min.z) << "lod " << lod << " group " << g;
                        EXPECT_GE(group.max.x, chunk.max.x) << "lod " << lod << " group " << g;
                        EXPECT_GE(group.max.y, chunk.max.y) << "lod " << lod << " group " << g;
                        EXPECT_GE(group.max.z, chunk.max.z) << "lod " << lod << " group " << g;
                    }
                }
            }
        }
    }
}
