#include <gtest/gtest.h>

#include "support/test_utils.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/svoScout.h"
#include "core/pageIdFeedback.h"

#include <algorithm>
#include <cmath>

using test_utils::VoxelCodecTestBase;

using compute::svo::CoarseGrid;
using compute::svo::ScoutView;
using compute::svo::SvoManager;
using compute::svo::SvoScout;
using compute::svo::SvoScoutConfig;
using compute::svo::SVO_MAX_LODS;
using compute::svo::SVO_PAGE_EMPTY;
using compute::svo::coarseGridFor;
using compute::svo::coarseGroupSpan;

namespace {
constexpr uint32_t kGrid = 32;
constexpr float    kWorldSpan = 1024.0f;

class SvoScoutTest : public VoxelCodecTestBase {
protected:
    SvoManager svo;
    SvoScout   scout;
    CUstream   stream = nullptr;

    SvoManager::LodSampling sampling(uint32_t lod) { return svo.samplingFor(lod); }

    static compute::svo::SvoWorldConfig world() {
        compute::svo::SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { kWorldSpan, kWorldSpan, kWorldSpan };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    void bringUp(std::initializer_list<uint32_t> coarseCascades, SvoScoutConfig config = {}) {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        for (const uint32_t lod : coarseCascades) {
            ASSERT_TRUE(svo.initializeCoarseCascade(lod, 64)) << "cascade " << lod;
        }

        config.maxFineRequestsPerTick   = 4096;
        config.maxCoarseRequestsPerTick = 4096;
        ASSERT_TRUE(scout.initialize(cuda, &svo, config));

        stream = cuda->getMainStream();
    }

    void TearDown() override {
        scout.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    ScoutView lookingAlongX(float y = kWorldSpan * 0.5f, float z = kWorldSpan * 0.5f) {
        ScoutView view;
        view.eye     = { 1.0f, y, z };
        view.forward = { 1.0f, 0.0f, 0.0f };
        view.right   = { 0.0f, 0.0f, -1.0f };
        view.up      = { 0.0f, 1.0f, 0.0f };
        view.fovY    = 1.0f;
        view.aspect  = 1.0f;
        view.nearZ   = 0.0f;
        return view;
    }

    void drain() {
        std::vector<uint32_t> f;
        while (scout.takeFineRequests(f) > 0) {}
        std::vector<SvoScout::CoarseRequest> c;
        while (scout.takeCoarseRequests(c) > 0) {}
    }

    void march(const ScoutView& view) {
        drain();
        scout.update(view, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        drain();
        scout.update(view, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    std::vector<uint32_t> fine() {
        std::vector<uint32_t> out;
        scout.takeFineRequests(out);
        return out;
    }

    std::vector<SvoScout::CoarseRequest> coarse() {
        std::vector<SvoScout::CoarseRequest> out;
        scout.takeCoarseRequests(out);
        return out;
    }

    uint32_t groupAt(float x, float y, float z, uint32_t lod) const {
        const float chunkSpan = kWorldSpan / static_cast<float>(kGrid);
        const auto ref = compute::svo::coarseGroupOf(
            static_cast<int32_t>(x / chunkSpan),
            static_cast<int32_t>(y / chunkSpan),
            static_cast<int32_t>(z / chunkSpan),
            lod, kGrid, kGrid, kGrid);
        EXPECT_TRUE(ref.valid);
        return ref.index;
    }

    uint32_t groupCount(uint32_t lod) const {
        const compute::svo::CoarseGrid grid =
            compute::svo::coarseGridFor(kGrid, kGrid, kGrid, lod);
        return grid.x * grid.y * grid.z;
    }
};

}

TEST_F(SvoScoutTest, ADormantWorldIsMarchedWithoutFaulting) {
    bringUp({});

    march(lookingAlongX());

    EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS)
        << "the CUDA context faulted marching a world whose cascades are dormant";
    EXPECT_TRUE(fine().empty());
    EXPECT_TRUE(coarse().empty());
}

TEST_F(SvoScoutTest, APageInFrontOfTheCameraIsRequested) {
    bringUp({ 1 });

    march(lookingAlongX());

    const std::vector<SvoScout::CoarseRequest> requests = coarse();
    ASSERT_FALSE(requests.empty()) << "the scout saw nothing in a world made entirely of "
                                      "compressed pages, with the camera inside it";

    const CoarseGrid grid = coarseGridFor(kGrid, kGrid, kGrid, 1);
    for (const SvoScout::CoarseRequest& r : requests) {
        EXPECT_EQ(r.lod, 1u) << "cascade 1 is the only one that is live";
        EXPECT_LT(r.groupIndex, grid.cells())
            << "group " << r.groupIndex << " is outside cascade 1's table of " << grid.cells();
    }

    EXPECT_TRUE(fine().empty())
        << "a cascade-0 request arrived from a world whose fine table is entirely EMPTY";
}

TEST_F(SvoScoutTest, ASingleRayReportsTheGroupItIsPointedAt) {
    SvoScoutConfig config;
    config.rayRows = 1;

    config.maxHolesPerRay = 1;
    bringUp({ 1 }, config);

    const float y = kWorldSpan * 0.5f;
    const float z = kWorldSpan * 0.5f;
    march(lookingAlongX(y, z));

    const std::vector<SvoScout::CoarseRequest> requests = coarse();
    ASSERT_EQ(requests.size(), 1u) << "one ray reported " << requests.size() << " pages";

    EXPECT_EQ(requests[0].lod, 1u);
    EXPECT_EQ(requests[0].groupIndex, groupAt(1.0f, y, z, 1))
        << "the single ray reported group " << requests[0].groupIndex
        << ", but the group it starts inside is " << groupAt(1.0f, y, z, 1);
}

TEST_F(SvoScoutTest, TheMarchIsDirectional) {
    bringUp({ 1 });

    ScoutView outward = lookingAlongX();
    outward.eye = { kWorldSpan - 0.5f, kWorldSpan * 0.5f, kWorldSpan * 0.5f };
    march(outward);
    const size_t lookingOut = coarse().size();

    ScoutView inward = outward;
    inward.forward = { -1.0f, 0.0f, 0.0f };
    inward.right   = { 0.0f, 0.0f, 1.0f };
    march(inward);
    const size_t lookingIn = coarse().size();

    EXPECT_GT(lookingIn, lookingOut)
        << "turning the camera around changed nothing: looking out of the world reported "
        << lookingOut << " pages and looking into it reported " << lookingIn;
}

TEST_F(SvoScoutTest, AFurtherBandIsAskedForAtACoarserCascade) {
    bringUp({ 1, 2, 3, 4, 5 });

    const auto paintBand = [&](float xMin, float xMax) {
        for (uint32_t lod = 1; lod <= 5; ++lod) {
            const CoarseGrid grid = coarseGridFor(kGrid, kGrid, kGrid, lod);
            const float groupSpan = (kWorldSpan / static_cast<float>(kGrid))
                                  * static_cast<float>(coarseGroupSpan(lod));

            std::vector<uint32_t> table(grid.cells(), SVO_PAGE_EMPTY);
            for (uint32_t gy = 0; gy < grid.y; ++gy)
            for (uint32_t gz = 0; gz < grid.z; ++gz)
            for (uint32_t gx = 0; gx < grid.x; ++gx) {
                const float lo = gx * groupSpan;
                const float hi = lo + groupSpan;
                if (hi <= xMin || lo >= xMax) continue;
                table[gy * grid.x * grid.z + gz * grid.x + gx] = compute::svo::SVO_PAGE_COMPRESSED;
            }

            ASSERT_EQ(cuMemcpyHtoD(svo.getCoarsePageTable(lod), table.data(),
                                   table.size() * sizeof(uint32_t)), CUDA_SUCCESS);
        }
    };

    const auto finestReported = [&]() {
        march(lookingAlongX());
        uint32_t finest = SVO_MAX_LODS;
        for (const SvoScout::CoarseRequest& r : coarse()) finest = std::min(finest, r.lod);
        return finest;
    };

    paintBand(64.0f, 128.0f);
    const uint32_t nearBand = finestReported();

    paintBand(768.0f, 832.0f);
    const uint32_t farBand = finestReported();

    ASSERT_LT(nearBand, SVO_MAX_LODS) << "the near band was never reported";
    ASSERT_LT(farBand,  SVO_MAX_LODS) << "the far band was never reported";

    EXPECT_LT(nearBand, farBand)
        << "a band at 768 m was asked for at cascade " << farBand << " and one at 64 m at cascade "
        << nearBand << ": the cone is not widening with distance, so the scout is a radius with "
           "extra steps and the far field will be requested at a cascade it cannot afford";
}

TEST_F(SvoScoutTest, AWiderConeAsksForCoarserPages) {
    bringUp({ 1, 2, 3, 4, 5 });

    const auto finestReported = [&](float fovY, uint32_t rows) {
        SvoScoutConfig config;
        config.rayRows = rows;
        config.maxFineRequestsPerTick = 4096;
        config.maxCoarseRequestsPerTick = 4096;
        scout.setConfig(config);

        ScoutView view = lookingAlongX();
        view.fovY = fovY;
        march(view);

        uint32_t finest = SVO_MAX_LODS;
        for (const SvoScout::CoarseRequest& r : coarse()) finest = std::min(finest, r.lod);
        return finest;
    };

    const uint32_t narrow = finestReported(0.2f, 135);
    const uint32_t wide   = finestReported(0.8f, 135);

    ASSERT_LT(narrow, SVO_MAX_LODS) << "the narrow view reported nothing";
    ASSERT_LT(wide,   SVO_MAX_LODS) << "the wide view reported nothing";

    EXPECT_LE(narrow, wide)
        << "a wider cone asked for FINER pages (" << wide << " against " << narrow
        << "), which inverts the whole point of the cone";
}

TEST_F(SvoScoutTest, EmptyPagesAreSkippedRatherThanWalked) {
    SvoScoutConfig config;

    config.maxSteps = 64;
    bringUp({ 1 }, config);

    const CoarseGrid grid = coarseGridFor(kGrid, kGrid, kGrid, 1);
    std::vector<uint32_t> table(grid.cells(), SVO_PAGE_EMPTY);

    const uint32_t halfX = grid.x / 2u;
    uint32_t compressedGroups = 0;
    for (uint32_t gy = 0; gy < grid.y; ++gy)
    for (uint32_t gz = 0; gz < grid.z; ++gz)
    for (uint32_t gx = halfX; gx < grid.x; ++gx) {
        table[gy * grid.x * grid.z + gz * grid.x + gx] = compute::svo::SVO_PAGE_COMPRESSED;
        ++compressedGroups;
    }
    ASSERT_GT(compressedGroups, 0u);

    ASSERT_EQ(cuMemcpyHtoD(svo.getCoarsePageTable(1), table.data(),
                           table.size() * sizeof(uint32_t)), CUDA_SUCCESS);

    march(lookingAlongX());

    const std::vector<SvoScout::CoarseRequest> requests = coarse();
    ASSERT_FALSE(requests.empty())
        << "nothing was reported: with " << config.maxSteps << " steps the rays never crossed "
           "the empty near half, so the empty-space skip is not happening";

    for (const SvoScout::CoarseRequest& r : requests) {
        const uint32_t gx = r.groupIndex % grid.x;
        EXPECT_GE(gx, halfX) << "group " << r.groupIndex << " is in the EMPTY half";
    }
}

TEST_F(SvoScoutTest, RequestsAreHandedOutInBoundedBatchesAndNotLost) {
    SvoScoutConfig config;
    config.maxCoarseRequestsPerTick = 3;
    config.maxFineRequestsPerTick   = 3;
    bringUp({ 1 }, config);

    config.rayRows = 135;
    scout.setConfig(config);

    march(lookingAlongX());

    std::vector<SvoScout::CoarseRequest> batch;
    const uint32_t first = scout.takeCoarseRequests(batch);
    ASSERT_GT(first, 0u);
    EXPECT_LE(first, 3u) << "the per-tick bound was ignored";
    EXPECT_EQ(batch.size(), first);

    uint32_t total = first;
    for (int i = 0; i < 64 && scout.takeCoarseRequests(batch) > 0; ++i) {
        EXPECT_LE(batch.size(), 3u);
        total += static_cast<uint32_t>(batch.size());
    }

    EXPECT_GT(total, first) << "the remainder of the list was dropped rather than carried";
}

TEST_F(SvoScoutTest, DeepCascadeIdsSurviveTheFeedbackPacking) {
    for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
        const uint32_t packed = core::packPageId(12345u, lod);

        EXPECT_TRUE(core::pageIdIsValid(packed))
            << "cascade " << lod << " decodes as the no-page sentinel, so every request the "
               "scout makes at that cascade would be discarded as sky";
        EXPECT_EQ(core::pageIdLod(packed), lod);
        EXPECT_EQ(core::pageIdChunk(packed), 12345u);
    }

    EXPECT_FALSE(core::pageIdIsValid(core::kPageIdNone));
}

TEST_F(SvoScoutTest, ARayReportsTheWholeColumnItPassesThrough) {
    SvoScoutConfig config;
    config.rayRows = 1;
    config.maxHolesPerRay = 4;
    bringUp({ 1 }, config);

    const float y = kWorldSpan * 0.5f;
    const float z = kWorldSpan * 0.5f;
    march(lookingAlongX(y, z));

    const std::vector<SvoScout::CoarseRequest> requests = coarse();

    EXPECT_GT(requests.size(), 1u)
        << "one ray through a fully compressed world reported " << requests.size()
        << " page(s). The march is still stopping at the first hole it meets, so a column "
           "takes one frame per page to be requested";

    EXPECT_LE(requests.size(), size_t(config.maxHolesPerRay))
        << "the per-ray budget is not being honoured, so a ray down a cold layer can emit "
           "a page per step for the whole march";

    for (const SvoScout::CoarseRequest& request : requests) {
        EXPECT_EQ(request.lod, 1u);
        EXPECT_LT(request.groupIndex, groupCount(1))
            << "the march reported a group outside cascade 1's grid";
    }
}

TEST_F(SvoScoutTest, AOneHoleBudgetRestoresTheStopAtFirstMarch) {
    SvoScoutConfig config;
    config.rayRows = 1;
    config.maxHolesPerRay = 1;
    bringUp({ 1 }, config);

    march(lookingAlongX(kWorldSpan * 0.5f, kWorldSpan * 0.5f));

    EXPECT_EQ(coarse().size(), 1u)
        << "a budget of one still reported more than one page, so the bound is not the "
           "thing stopping the march";
}
