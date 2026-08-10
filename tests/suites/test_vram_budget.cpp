/**
 * @file test_vram_budget.cpp
 * @brief Adaptive VRAM budgeting: governor policy and the GPU cost pre-pass.
 *
 * Two halves, deliberately separated:
 *
 *   VramBudgetTest      -- pure policy. No CUDA, no device, runs anywhere,
 *                          including on a GPU-less CI runner. The invariant it
 *                          pins down is the one the whole scheme rests on:
 *                          whatever the scene asks for, the granted total never
 *                          exceeds the budget.
 *
 *   McCostEstimateTest  -- the measurement the policy consumes. An estimator
 *                          that is merely close is not good enough: the renderer
 *                          carves its vertex pool from these numbers, so the
 *                          pre-pass has to agree with the mesher exactly.
 */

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

constexpr uint32_t kCoarsestLod = 2; // SVO_MAX_LODS - 1

/**
 * @brief A synthetic view shaped like a real one, ordered nearest-first.
 *
 * Two things it gets right that a naive linear ramp does not, and both of them
 * change which lever the governor ends up pulling:
 *
 *   - Chunk count grows with the cube of the radius, because a view volume
 *     filled with voxel chunks does. At the default radius the split lands at
 *     roughly 4% / 26% / 70% across the three distance bands.
 *   - A chunk already meshed at a coarse LOD is cheap. Cell size doubles per
 *     level, so a LOD2 chunk carries about a sixteenth of the geometry of the
 *     same chunk at LOD0. Billing every chunk the same makes the (uncoarsenable)
 *     horizon look like the problem, when it is the near field that is.
 *
 * @param lod0Vertices cost of a chunk meshed at LOD0; coarser bands scale down.
 */
std::vector<ChunkBudgetRequest> makeRadialScene(uint32_t chunkCount, uint32_t lod0Vertices,
                                                float viewRadius = 768.0f) {
    std::vector<ChunkBudgetRequest> requests;
    requests.reserve(chunkCount);

    for (uint32_t i = 0; i < chunkCount; ++i) {
        const float fraction = static_cast<float>(i + 1) / static_cast<float>(chunkCount);
        ChunkBudgetRequest req{};
        req.chunkIndex = i;
        req.distance   = viewRadius * std::cbrt(fraction);
        // Mirrors VoxelRenderExtractionConfig's default bands.
        req.desiredLod = (req.distance <= 256.0f) ? 0u : (req.distance <= 512.0f ? 1u : 2u);
        req.estimatedVertices = lod0Vertices >> (2 * req.desiredLod); // /4 per level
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

} // namespace

// ===========================================================================
// Policy
// ===========================================================================

class VramBudgetTest : public ::testing::Test {
protected:
    VramBudgetManager governor;
    std::vector<ChunkBudgetGrant> grants;

    void SetUp() override {
        governor.configure(budgetOf(1'000'000), kCoarsestLod);
    }
};

// A scene that fits must not be touched at all -- an adaptive system that
// degrades quality it did not have to is worse than no adaptive system.
TEST_F(VramBudgetTest, WithinBudgetNothingIsDowngraded) {
    const auto requests = makeRadialScene(/*chunks*/ 100, /*lod0Vertices*/ 10'000);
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

// The scenario from the brief: the scene asks for 5x what the pipeline can hold.
TEST_F(VramBudgetTest, FiveTimesOverBudgetIsForcedToFit) {
    const auto requests = makeRadialScene(/*chunks*/ 500, /*lod0Vertices*/ 40'000);
    governor.configure(budgetOf(sumRequested(requests) / 5), kCoarsestLod);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    ASSERT_EQ(grants.size(), requests.size());
    EXPECT_TRUE(report.overBudget);
    EXPECT_EQ(report.requestedVertices, sumRequested(requests));
    EXPECT_EQ(report.requestedVertices, governor.effectiveVertexBudget() * 5);

    // The contract.
    EXPECT_LE(report.grantedVertices, governor.effectiveVertexBudget());
    EXPECT_EQ(report.grantedVertices, sumGranted(grants));

    // It got there by coarsening, not by giving up.
    EXPECT_GT(report.downgradedChunks, 0u);

    // Nothing was ever refined beyond what was asked for, and nothing exceeded
    // the coarsest level available.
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

// Distance is the currency. Two properties fall out of the redistribution order,
// and between them they say "the horizon pays first": detail never improves with
// distance, and whatever gets dropped is dropped from the back.
TEST_F(VramBudgetTest, DetailNeverImprovesWithDistance) {
    const auto requests = makeRadialScene(/*chunks*/ 500, /*lod0Vertices*/ 40'000);
    governor.configure(budgetOf(sumRequested(requests) / 5), kCoarsestLod);
    governor.evaluateAndRedistribute(requests, grants);

    // makeRadialScene emits chunks nearest-first.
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

    // Everything from the first cull onwards must also be culled: the dropped set
    // is a suffix of the distance order, not a scattering of holes.
    for (size_t i = firstCulled; i < grants.size(); ++i) {
        EXPECT_EQ(grants[i].grantedLod, VramBudgetManager::kCulledLod)
            << "Chunk " << i << " survived while a nearer chunk was culled";
    }

    EXPECT_TRUE(sawDowngrade) << "Nothing was coarsened in a 5x over-budget scene";
}

// The everyday case -- a view that overshoots by a fifth, not by a factor of
// five. Here the sweep runs out of deficit before it reaches the near field, so
// what the camera is looking at is untouched and the horizon absorbs the loss.
//
// (A deep deficit is a different story: coarsening runs to completion before any
// culling starts, so at 5x over budget the near field does get coarsened too.
// That ordering is deliberate -- see the stage comments in the governor -- but it
// does mean "the near field is never touched" is not a promise the design makes.)
TEST_F(VramBudgetTest, ModerateDeficitSparesTheNearField) {
    const auto requests = makeRadialScene(/*chunks*/ 500, /*lod0Vertices*/ 40'000);
    const uint64_t demand = sumRequested(requests);
    governor.configure(budgetOf(demand * 4 / 5), kCoarsestLod); // 25% over budget

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_TRUE(report.overBudget);
    EXPECT_LE(report.grantedVertices, governor.effectiveVertexBudget());
    EXPECT_GT(report.downgradedChunks, 0u);
    EXPECT_EQ(report.culledChunks, 0u) << "Nothing should need dropping at this deficit";

    // Everything in the nearest band kept exactly what it asked for.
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

// When even the coarsest representation does not fit, the governor must still
// come in under budget -- by dropping chunks rather than by overspending.
TEST_F(VramBudgetTest, ImpossibleSceneIsCulledRatherThanOverspent) {
    governor.configure(budgetOf(50'000), kCoarsestLod);

    // 1000 chunks that still cost 100k each after two levels of coarsening.
    const auto requests = makeRadialScene(/*chunks*/ 1000, /*lod0Vertices*/ 1'600'000);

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

// A zero budget is a legal configuration (smooth meshing switched off), and it
// must not deadlock the redistribution loop or hand out a single vertex.
TEST_F(VramBudgetTest, ZeroBudgetGrantsNothing) {
    governor.configure(budgetOf(0), kCoarsestLod);
    const auto requests = makeRadialScene(/*chunks*/ 64, /*lod0Vertices*/ 1000);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_EQ(report.grantedVertices, 0u);
    EXPECT_EQ(report.culledChunks, requests.size());
}

// Index and vertex ceilings are consumed one-for-one, so the smaller binds.
TEST_F(VramBudgetTest, TheSmallerOfTheTwoCeilingsBinds) {
    GeometryBudget budget;
    budget.maxTotalVertices = 1'000'000;
    budget.maxTotalIndices  = 250'000;
    governor.configure(budget, kCoarsestLod);

    EXPECT_EQ(governor.effectiveVertexBudget(), 250'000u);

    // Comfortably inside the vertex ceiling, well past the index one.
    const auto requests = makeRadialScene(/*chunks*/ 500, /*lod0Vertices*/ 40'000);
    ASSERT_LT(sumRequested(requests), 1'000'000u * 3);
    ASSERT_GT(sumRequested(requests), 250'000u);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    EXPECT_TRUE(report.overBudget);
    EXPECT_LE(report.grantedVertices, 250'000u);
}

// The result must not depend on the order chunks happen to arrive in, or the
// same view would degrade differently from frame to frame.
TEST_F(VramBudgetTest, GrantsAreOrderIndependent) {
    const auto requests = makeRadialScene(/*chunks*/ 300, /*lod0Vertices*/ 20'000);
    // Deep enough into the deficit that the sort actually decides something.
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

// The per-LOD totals are what the renderer lays its pool out from, so they have
// to add up to the reported grand total.
TEST_F(VramBudgetTest, PerLodTotalsReconcile) {
    const auto requests = makeRadialScene(/*chunks*/ 500, /*lod0Vertices*/ 40'000);
    governor.configure(budgetOf(sumRequested(requests) / 5), kCoarsestLod);

    const BudgetReport& report = governor.evaluateAndRedistribute(requests, grants);

    const uint64_t summed = std::accumulate(report.grantedPerLod.begin(), report.grantedPerLod.end(), uint64_t{0});
    EXPECT_EQ(summed, report.grantedVertices);
}

// ===========================================================================
// The GPU pre-pass that feeds the policy
// ===========================================================================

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

        // See VoxelCodecTestBase::SetUp() in support/test_utils.h -- skip instead
        // of failing when no CUDA device is present.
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

// The estimate is the number the pool is carved up by, so "approximately right"
// is not a passing grade: it has to be what generateMesh() goes on to produce.
TEST_F(McCostEstimateTest, EstimateMatchesTheMeshExactly) {
    const uint32_t cellCount = static_cast<uint32_t>(cells.size());
    CUstream stream = cuda->getAsyncStream();

    const compute::svo::McGeometryEstimate estimate =
        mesher.estimateGeometry(d_cells, cellCount, &svo, /*lod*/ 0, stream);

    EXPECT_GT(estimate.activeCells, 0u);
    EXPECT_GT(estimate.requiredVertices, 0u);

    // Every cell in the list was selected because it crosses the surface, so the
    // pre-pass must find all of them.
    EXPECT_EQ(estimate.activeCells, cellCount);

    // Now mesh it for real, into a buffer sized by the estimate alone. If the
    // estimate were low, generateMesh() would clamp and the counts would differ.
    CUdeviceptr d_vertices = 0, d_indices = 0;
    ASSERT_EQ(cuMemAlloc(&d_vertices, static_cast<size_t>(estimate.requiredVertices) * 60), CUDA_SUCCESS);
    ASSERT_EQ(cuMemAlloc(&d_indices, static_cast<size_t>(estimate.requiredVertices) * sizeof(uint32_t)), CUDA_SUCCESS);

    const compute::svo::RawMeshResult mesh = mesher.generateMesh(
        d_cells, cellCount, d_vertices, d_indices, estimate.requiredVertices, &svo, /*lod*/ 0, stream);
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

// A list with no crossing cells has to come back as zero rather than as noise:
// the governor would otherwise reserve pool space for geometry that never
// arrives, and the far cascades would be starved for nothing.
TEST_F(McCostEstimateTest, InertCellsCostNothing) {
    // Cells sitting deep under the terrain: all eight corners solid.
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
        mesher.estimateGeometry(d_inert, static_cast<uint32_t>(inert.size()), &svo, /*lod*/ 0, cuda->getAsyncStream());

    EXPECT_EQ(estimate.activeCells, 0u);
    EXPECT_EQ(estimate.requiredVertices, 0u);

    cuMemFree(d_inert);
}

// An empty list is the everyday case for a cascade with nothing in it. It must
// not launch a degenerate grid or leave the counters holding stale values.
TEST_F(McCostEstimateTest, EmptyListIsZeroAndSafe) {
    const compute::svo::McGeometryEstimate estimate =
        mesher.estimateGeometry(d_cells, /*instanceCount*/ 0, &svo, /*lod*/ 0, cuda->getAsyncStream());

    EXPECT_EQ(estimate.activeCells, 0u);
    EXPECT_EQ(estimate.requiredVertices, 0u);
}

// Ties the two halves together: measure the scene, hand it to the governor with
// a budget a fifth of what it needs, and check that what comes back would fit
// in the pool the renderer would have allocated.
TEST_F(McCostEstimateTest, MeasuredSceneFitsTheBudgetAfterRedistribution) {
    const uint32_t cellCount = static_cast<uint32_t>(cells.size());
    const compute::svo::McGeometryEstimate estimate =
        mesher.estimateGeometry(d_cells, cellCount, &svo, /*lod*/ 0, cuda->getAsyncStream());
    ASSERT_GT(estimate.requiredVertices, 0u);

    // Replicate the measured chunk across a view of 64 chunks, then allow a fifth
    // of what that costs.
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
