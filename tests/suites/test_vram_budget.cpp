#include <gtest/gtest.h>

#include "compute/memory/vramBudgetManager.h"
#include "compute/svo/meshBuilder.h"
#include "support/mc_test_scene.h"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <vector>

using compute::memory::BudgetReport;
using compute::memory::ChunkBudgetGrant;
using compute::memory::ChunkBudgetRequest;
using compute::memory::GeometryBudget;
using compute::memory::VramBudgetManager;

namespace {
constexpr uint32_t kCoarsestLod = 2;

std::vector<ChunkBudgetRequest> makeRadialScene(uint32_t chunkCount, uint32_t lod0Vertices,
                                                float viewRadius = 768.0f) {
    std::vector<ChunkBudgetRequest> requests;
    requests.reserve(chunkCount);

    for (uint32_t i = 0; i < chunkCount; ++i) {
        const float fraction = static_cast<float>(i + 1) / static_cast<float>(chunkCount);
        ChunkBudgetRequest req{};
        req.chunkIndex = i;
        req.distance   = viewRadius * std::cbrt(fraction);

        req.desiredLod = (req.distance <= 256.0f) ? 0u : (req.distance <= 512.0f ? 1u : 2u);
        req.estimatedVertices = lod0Vertices >> (2 * req.desiredLod);
        requests.push_back(req);
    }
    return requests;
}

uint64_t sumGranted(const std::vector<ChunkBudgetGrant>& grants) {
    uint64_t total = 0;
    for (const ChunkBudgetGrant& g : grants) total += g.grantedVertices;
    return total;
}

uint64_t sumRequested(const std::vector<ChunkBudgetRequest>& requests) {
    uint64_t total = 0;
    for (const ChunkBudgetRequest& r : requests) total += r.estimatedVertices;
    return total;
}

GeometryBudget budgetOf(uint64_t vertices) {
    GeometryBudget budget;
    budget.maxTotalVertices = vertices;
    budget.maxTotalIndices  = vertices;
    return budget;
}

}

class VramBudgetTest : public ::testing::Test {
protected:
    VramBudgetManager governor;
    std::vector<ChunkBudgetGrant> grants;

    void SetUp() override {
        governor.configure(budgetOf(1'000'000), kCoarsestLod);
    }
};

TEST_F(VramBudgetTest, WithinBudgetNothingIsDowngraded) {
    const auto requests = makeRadialScene( 100,  10'000);
    const uint64_t demand = sumRequested(requests);
    ASSERT_LT(demand, governor.effectiveVertexBudget());

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_FALSE(report.overBudget);
    EXPECT_EQ(report.downgradedChunks, 0u);
    EXPECT_EQ(report.culledChunks, 0u);
    EXPECT_EQ(report.grantedVertices, demand);
    ASSERT_EQ(grants.size(), requests.size());
    for (size_t i = 0; i < grants.size(); ++i) {
        EXPECT_EQ(grants[i].grantedLod, requests[i].desiredLod);
        EXPECT_EQ(grants[i].grantedVertices, requests[i].estimatedVertices);
    }
}

TEST_F(VramBudgetTest, FiveTimesOverBudgetIsForcedToFit) {
    const auto requests = makeRadialScene( 500,  40'000);
    governor.configure(budgetOf(sumRequested(requests) / 5), kCoarsestLod);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    ASSERT_EQ(grants.size(), requests.size());
    EXPECT_TRUE(report.overBudget);
    EXPECT_EQ(report.requestedVertices, sumRequested(requests));
    EXPECT_EQ(report.requestedVertices, governor.effectiveVertexBudget() * 5);

    EXPECT_LE(report.grantedVertices, governor.effectiveVertexBudget());
    EXPECT_EQ(report.grantedVertices, sumGranted(grants));

    EXPECT_GT(report.downgradedChunks, 0u);

    for (size_t i = 0; i < grants.size(); ++i) {
        if (grants[i].grantedLod == VramBudgetManager::kCulledLod) continue;
        EXPECT_GE(grants[i].grantedLod, requests[i].desiredLod);
        EXPECT_LE(grants[i].grantedLod, kCoarsestLod);
    }

    std::cout << "[ STATS    ] requested " << report.requestedVertices
              << " -> granted " << report.grantedVertices
              << " (budget " << governor.effectiveVertexBudget() << "), "
              << report.downgradedChunks << " chunks coarsened over "
              << report.downgradeLevels << " levels, "
              << report.culledChunks << " culled\n";
}

TEST_F(VramBudgetTest, DetailNeverImprovesWithDistance) {
    const auto requests = makeRadialScene( 500,  40'000);
    governor.configure(budgetOf(sumRequested(requests) / 5), kCoarsestLod);
    governor.evaluateAndRedistribute(requests, grants);

    uint32_t previousLod = 0;
    bool sawDowngrade = false;
    size_t firstCulled = grants.size();

    for (size_t i = 0; i < grants.size(); ++i) {
        if (grants[i].grantedLod == VramBudgetManager::kCulledLod) {
            if (firstCulled == grants.size()) firstCulled = i;
            continue;
        }
        EXPECT_GE(grants[i].grantedLod, previousLod)
            << "Chunk " << i << " at distance " << requests[i].distance
            << " was granted finer detail than a chunk in front of it";
        previousLod = grants[i].grantedLod;
        if (grants[i].grantedLod > requests[i].desiredLod) sawDowngrade = true;
    }

    for (size_t i = firstCulled; i < grants.size(); ++i) {
        EXPECT_EQ(grants[i].grantedLod, VramBudgetManager::kCulledLod)
            << "Chunk " << i << " survived while a nearer chunk was culled";
    }

    EXPECT_TRUE(sawDowngrade) << "Nothing was coarsened in a 5x over-budget scene";
}

TEST_F(VramBudgetTest, ModerateDeficitSparesTheNearField) {
    const auto requests = makeRadialScene( 500,  40'000);
    const uint64_t demand = sumRequested(requests);
    governor.configure(budgetOf(demand * 4 / 5), kCoarsestLod);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_TRUE(report.overBudget);
    EXPECT_LE(report.grantedVertices, governor.effectiveVertexBudget());
    EXPECT_GT(report.downgradedChunks, 0u);
    EXPECT_EQ(report.culledChunks, 0u) << "Nothing should need dropping at this deficit";

    size_t nearFieldChunks = 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        if (requests[i].desiredLod != 0) continue;
        ++nearFieldChunks;
        EXPECT_EQ(grants[i].grantedLod, 0u)
            << "Near-field chunk " << i << " at distance " << requests[i].distance << " was coarsened";
        EXPECT_EQ(grants[i].grantedVertices, requests[i].estimatedVertices);
    }
    EXPECT_GT(nearFieldChunks, 0u) << "The scene has no near-field chunks to protect";
}

TEST_F(VramBudgetTest, ImpossibleSceneIsCulledRatherThanOverspent) {
    governor.configure(budgetOf(50'000), kCoarsestLod);

    const auto requests = makeRadialScene( 1000,  1'600'000);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_TRUE(report.overBudget);
    EXPECT_GT(report.culledChunks, 0u);
    EXPECT_LE(report.grantedVertices, 50'000u);
    EXPECT_EQ(report.grantedVertices, sumGranted(grants));

    for (const ChunkBudgetGrant& grant : grants) {
        if (grant.grantedLod == VramBudgetManager::kCulledLod) {
            EXPECT_EQ(grant.grantedVertices, 0u) << "A culled chunk was still billed for";
        }
    }
}

TEST_F(VramBudgetTest, ZeroBudgetGrantsNothing) {
    governor.configure(budgetOf(0), kCoarsestLod);
    const auto requests = makeRadialScene( 64,  1000);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_EQ(report.grantedVertices, 0u);
    EXPECT_EQ(report.culledChunks, requests.size());
}

TEST_F(VramBudgetTest, TheSmallerOfTheTwoCeilingsBinds) {
    GeometryBudget budget;
    budget.maxTotalVertices = 1'000'000;
    budget.maxTotalIndices  = 250'000;
    governor.configure(budget, kCoarsestLod);

    EXPECT_EQ(governor.effectiveVertexBudget(), 250'000u);

    const auto requests = makeRadialScene( 500,  40'000);
    ASSERT_LT(sumRequested(requests), 1'000'000u * 3);
    ASSERT_GT(sumRequested(requests), 250'000u);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_TRUE(report.overBudget);
    EXPECT_LE(report.grantedVertices, 250'000u);
}

TEST_F(VramBudgetTest, GrantsAreOrderIndependent) {
    const auto requests = makeRadialScene( 300,  20'000);

    governor.configure(budgetOf(sumRequested(requests) / 3), kCoarsestLod);

    std::vector<ChunkBudgetGrant> forward;
    governor.evaluateAndRedistribute(requests, forward);

    std::vector<ChunkBudgetRequest> shuffled(requests.rbegin(), requests.rend());
    std::vector<ChunkBudgetGrant> reverse;
    governor.evaluateAndRedistribute(shuffled, reverse);

    ASSERT_EQ(forward.size(), reverse.size());
    for (size_t i = 0; i < forward.size(); ++i) {
        const ChunkBudgetGrant& mirrored = reverse[reverse.size() - 1 - i];
        EXPECT_EQ(forward[i].chunkIndex, mirrored.chunkIndex);
        EXPECT_EQ(forward[i].grantedLod, mirrored.grantedLod) << "at index " << i;
        EXPECT_EQ(forward[i].grantedVertices, mirrored.grantedVertices) << "at index " << i;
    }
}

TEST_F(VramBudgetTest, PerLodTotalsReconcile) {
    const auto requests = makeRadialScene( 500,  40'000);
    governor.configure(budgetOf(sumRequested(requests) / 5), kCoarsestLod);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    const uint64_t summed = std::accumulate(report.grantedPerLod.begin(), report.grantedPerLod.end(), uint64_t{0});
    EXPECT_EQ(summed, report.grantedVertices);
}

class McCostEstimateTest : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::svo::MeshBuilder mesher;

    CUdeviceptr d_cells = 0;
    std::vector<uint8_t> h_densities;
    std::vector<mc_test_scene::ShellInstance> cells;

    void SetUp() override {
        cuda = new CudaManager();

        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device "
                            "(CudaManager::initialize() failed). GPU kernel "
                            "validation cannot run headless.";
        }

        h_densities = mc_test_scene::buildHeightmapDensities();
        ASSERT_NO_FATAL_FAILURE(mc_test_scene::uploadSinglePage(cuda, svo, h_densities));

        cells = mc_test_scene::collectActiveCells(h_densities);
        ASSERT_FALSE(cells.empty());

        ASSERT_EQ(cuMemAlloc(&d_cells, cells.size() * sizeof(mc_test_scene::ShellInstance)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoD(d_cells, cells.data(), cells.size() * sizeof(mc_test_scene::ShellInstance)), CUDA_SUCCESS);

        ASSERT_TRUE(mesher.initialize(cuda, static_cast<uint32_t>(cells.size())));
    }

    void TearDown() override {
        if (d_cells) { cuMemFree(d_cells); d_cells = 0; }
        if (cuda) {
            mesher.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
    }
};

TEST_F(McCostEstimateTest, EstimateMatchesTheMeshExactly) {
    const uint32_t cellCount = static_cast<uint32_t>(cells.size());
    CUstream stream = cuda->getAsyncStream();

    const compute::svo::McGeometryEstimate estimate =
        mesher.estimateGeometry(d_cells, cellCount, &svo,  0, stream);

    EXPECT_GT(estimate.activeCells, 0u);
    EXPECT_GT(estimate.requiredVertices, 0u);

    EXPECT_EQ(estimate.activeCells, cellCount);

    CUdeviceptr d_vertices = 0, d_indices = 0;
    ASSERT_EQ(cuMemAlloc(&d_vertices, static_cast<size_t>(estimate.requiredVertices) * 60), CUDA_SUCCESS);
    ASSERT_EQ(cuMemAlloc(&d_indices, static_cast<size_t>(estimate.requiredVertices) * sizeof(uint32_t)), CUDA_SUCCESS);

    const compute::svo::RawMeshResult mesh = mesher.generateMesh(
        d_cells, cellCount, d_vertices, d_indices, estimate.requiredVertices, &svo,  0, stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    EXPECT_EQ(mesh.vertexCount, estimate.requiredVertices)
        << "The pre-pass and the mesher disagree -- the vertex pool would be mis-sized";
    EXPECT_EQ(mesh.indexCount, estimate.requiredVertices)
        << "One index per vertex is the assumption the index budget is based on";

    std::cout << "[ STATS    ] cells: " << cellCount
              << " | estimated vertices: " << estimate.requiredVertices
              << " | worst-case reservation would be: " << cellCount * mc_test_scene::MAX_VERTS_PER_CELL
              << " (" << (100.0 * estimate.requiredVertices) / (cellCount * mc_test_scene::MAX_VERTS_PER_CELL)
              << "% of it)\n";

    cuMemFree(d_vertices);
    cuMemFree(d_indices);
}

TEST_F(McCostEstimateTest, InertCellsCostNothing) {
    std::vector<mc_test_scene::ShellInstance> inert;
    for (int z = 0; z <= mc_test_scene::CELL_MAX && inert.size() < 256; ++z) {
        for (int x = 0; x <= mc_test_scene::CELL_MAX && inert.size() < 256; ++x) {
            if (mc_test_scene::cubeIndexAt(h_densities, x, 0, z) != 255u) continue;
            inert.push_back({ static_cast<uint16_t>(x), 0u, static_cast<uint16_t>(z), 0u });
        }
    }
    ASSERT_FALSE(inert.empty()) << "The field has no fully-solid cells to test with";

    CUdeviceptr d_inert = 0;
    ASSERT_EQ(cuMemAlloc(&d_inert, inert.size() * sizeof(mc_test_scene::ShellInstance)), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoD(d_inert, inert.data(), inert.size() * sizeof(mc_test_scene::ShellInstance)), CUDA_SUCCESS);

    const compute::svo::McGeometryEstimate estimate =
        mesher.estimateGeometry(d_inert, static_cast<uint32_t>(inert.size()), &svo,  0, cuda->getAsyncStream());

    EXPECT_EQ(estimate.activeCells, 0u);
    EXPECT_EQ(estimate.requiredVertices, 0u);

    cuMemFree(d_inert);
}

TEST_F(McCostEstimateTest, EmptyListIsZeroAndSafe) {
    const compute::svo::McGeometryEstimate estimate =
        mesher.estimateGeometry(d_cells,  0, &svo,  0, cuda->getAsyncStream());

    EXPECT_EQ(estimate.activeCells, 0u);
    EXPECT_EQ(estimate.requiredVertices, 0u);
}

TEST_F(McCostEstimateTest, MeasuredSceneFitsTheBudgetAfterRedistribution) {
    const uint32_t cellCount = static_cast<uint32_t>(cells.size());
    const compute::svo::McGeometryEstimate estimate =
        mesher.estimateGeometry(d_cells, cellCount, &svo,  0, cuda->getAsyncStream());
    ASSERT_GT(estimate.requiredVertices, 0u);

    constexpr uint32_t kChunks = 64;
    const uint64_t sceneCost = static_cast<uint64_t>(estimate.requiredVertices) * kChunks;
    const uint64_t poolSize  = sceneCost / 5;

    std::vector<ChunkBudgetRequest> requests;
    for (uint32_t i = 0; i < kChunks; ++i) {
        ChunkBudgetRequest req{};
        req.chunkIndex = i;
        req.distance   = 32.0f * static_cast<float>(i + 1);
        req.desiredLod = (req.distance <= 256.0f) ? 0u : (req.distance <= 512.0f ? 1u : 2u);
        req.estimatedVertices = estimate.requiredVertices;
        requests.push_back(req);
    }

    VramBudgetManager governor;
    governor.configure(budgetOf(poolSize), kCoarsestLod);

    std::vector<ChunkBudgetGrant> grants;
    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_TRUE(report.overBudget);
    EXPECT_LE(report.grantedVertices, poolSize);
    EXPECT_GT(report.downgradedChunks, 0u);

    std::cout << "[ STATS    ] measured chunk costs " << estimate.requiredVertices
              << " vertices; " << kChunks << " of them need " << sceneCost
              << ", pool holds " << poolSize << ", governor granted "
              << report.grantedVertices << "\n";
}
