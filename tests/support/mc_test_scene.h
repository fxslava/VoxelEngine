#pragma once

/**
 * @file mc_test_scene.h
 * @brief Deterministic Marching Cubes scene shared by the MC test suites.
 *
 * One 32^3 SVO page holding a heightmap density field, plus the helpers needed
 * to reproduce the mesher's own cell classification on the CPU. Both the
 * watertightness suite and the VRAM-budget suite build their world from here, so
 * a change to the field is a change to every MC test at once rather than a
 * silent divergence between them.
 */

#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mc_test_scene {

// ===========================================================================
// Configuration
// ===========================================================================

/// One LOD0 macro-chunk.
constexpr uint32_t CHUNK_DIM = compute::svo::SVO_LOD_DIM[0]; // 32

/// Cells are indexed by their minimum corner, so the last cell whose eight
/// corners all live inside the page is CHUNK_DIM - 2.
constexpr int CELL_MAX = static_cast<int>(CHUNK_DIM) - 2; // 30

/// The mesher's isovalue (MC_ISOVALUE in mc.cu).
constexpr int ISOVALUE = 127;

/// Density units per voxel of distance from the surface.
constexpr float DENSITY_SLOPE = 32.0f;

/// Worst case for the classic tables: 5 triangles == 15 vertices per cell.
constexpr uint32_t MAX_VERTS_PER_CELL = 15;

// ===========================================================================
// GPU-side struct mirrors
// ===========================================================================

/// Mirror of ShellInstance in mc.cu -- the MC cell list the mesher consumes.
struct alignas(8) ShellInstance {
    uint16_t x, y, z;
    uint16_t packedNormal; // Unused by the mesher, present for alignment.
};
static_assert(sizeof(ShellInstance) == 8, "ShellInstance must stay 8 bytes");

/// Mirror of McVertex in mc.cu (== renderer::vertex, 60 bytes).
struct McVertex {
    float px, py, pz;
    float cr, cg, cb, ca;
    float u, v;
    float nx, ny, nz;
    float tx, ty, tz;
};
static_assert(sizeof(McVertex) == 60, "McVertex must match the kernel's 60-byte layout");

/// Corner offsets in the kernel's cube numbering (Lorensen-Cline / Bourke).
constexpr int kCornerOffset[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1},
    {0, 1, 0}, {1, 1, 0}, {1, 1, 1}, {0, 1, 1}
};

// ===========================================================================
// Density field
// ===========================================================================

/**
 * @brief Terrain height, in voxel units, for a column.
 *
 * A sloping plane plus gentle waves would be separable, h(x,z) = A(x) + B(z),
 * and for any separable height the two diagonals of a horizontal cell face have
 * equal sums -- which makes an ambiguous Marching Cubes face arithmetically
 * impossible and reduces the stitching test to its easiest case. The
 * sin(x)*sin(z) term makes the surface saddle locally, so the mesher actually
 * has to resolve ambiguous faces consistently between neighbours.
 */
inline float terrainHeight(int x, int z) {
    const float fx = static_cast<float>(x);
    const float fz = static_cast<float>(z);
    return 16.0f
         + 0.30f * (fx - 16.0f)
         + 2.00f * std::sin(0.35f * fx)
         + 1.50f * std::cos(0.40f * fz)
         + 5.00f * std::sin(1.10f * fx) * std::sin(0.95f * fz);
}

/**
 * @brief Quantises a signed distance (> 0 == below the terrain) into a voxel.
 *
 * A corner counts as solid only when its density is strictly greater than the
 * isovalue, which makes 127 the one value that must never be emitted: a corner
 * sitting exactly on the isovalue interpolates to t == 0, placing a vertex on a
 * cube corner. Several cells would then collapse triangles onto that corner and
 * a weld would produce degenerate (zero-length) edges -- a property of the test
 * input, not of the mesher.
 *
 * Solid samples are therefore encoded into [128, 255] and empty ones into
 * [0, 126]. Every crossing then satisfies 1/129 <= t <= 128/129, so no vertex
 * ever lands closer than ~7.7e-3 voxel units to a grid corner.
 */
inline uint8_t encodeDensity(float signedDistance) {
    const int magnitude = static_cast<int>(std::lround(std::fabs(signedDistance) * DENSITY_SLOPE));
    if (signedDistance >= 0.0f) {
        return static_cast<uint8_t>(std::clamp(ISOVALUE + 1 + magnitude, 128, 255));
    }
    return static_cast<uint8_t>(std::clamp(ISOVALUE - 1 - magnitude, 0, 126));
}

/// Voxel index inside a page, matching getVoxelDensityLOD() in svo_sampler.cuh.
inline size_t voxelIndex(int x, int y, int z) {
    const int dim = static_cast<int>(CHUNK_DIM);
    return static_cast<size_t>(y) * dim * dim + static_cast<size_t>(z) * dim + static_cast<size_t>(x);
}

/// Fills a CHUNK_DIM^3 page with the heightmap field.
inline std::vector<uint8_t> buildHeightmapDensities() {
    const int dim = static_cast<int>(CHUNK_DIM);
    std::vector<uint8_t> densities(static_cast<size_t>(dim) * dim * dim, 0);

    for (int z = 0; z < dim; ++z) {
        for (int x = 0; x < dim; ++x) {
            const float h = terrainHeight(x, z);
            for (int y = 0; y < dim; ++y) {
                densities[voxelIndex(x, y, z)] = encodeDensity(h - static_cast<float>(y));
            }
        }
    }
    return densities;
}

inline bool solidAt(const std::vector<uint8_t>& densities, int x, int y, int z) {
    return static_cast<int>(densities[voxelIndex(x, y, z)]) > ISOVALUE;
}

/// Reproduces the kernel's cubeIndex for a cell at its minimum corner.
inline uint32_t cubeIndexAt(const std::vector<uint8_t>& densities, int cx, int cy, int cz) {
    uint32_t mask = 0;
    for (int i = 0; i < 8; ++i) {
        if (solidAt(densities, cx + kCornerOffset[i][0], cy + kCornerOffset[i][1], cz + kCornerOffset[i][2])) {
            mask |= (1u << i);
        }
    }
    return mask;
}

/**
 * @brief Every cell the mesher would give geometry to.
 *
 * edgeTable[i] == 0 holds for i == 0 and i == 255 only, so "not all corners
 * agree" is exactly the mesher's own criterion for an active cell.
 */
inline std::vector<ShellInstance> collectActiveCells(const std::vector<uint8_t>& densities) {
    std::vector<ShellInstance> cells;
    for (int y = 0; y <= CELL_MAX; ++y) {
        for (int z = 0; z <= CELL_MAX; ++z) {
            for (int x = 0; x <= CELL_MAX; ++x) {
                const uint32_t idx = cubeIndexAt(densities, x, y, z);
                if (idx == 0u || idx == 255u) continue;
                cells.push_back({ static_cast<uint16_t>(x),
                                  static_cast<uint16_t>(y),
                                  static_cast<uint16_t>(z), 0u });
            }
        }
    }
    return cells;
}

// ===========================================================================
// GPU scene setup
// ===========================================================================

/**
 * @brief Brings up a 1x1x1-chunk SVO holding @p densities in its only page.
 *
 * Fatal-asserts on failure, so callers should wrap the call in
 * ASSERT_NO_FATAL_FAILURE.
 */
inline void uploadSinglePage(CudaManager* cuda,
                             compute::svo::SvoManager& svo,
                             const std::vector<uint8_t>& densities) {
    compute::svo::SvoWorldConfig config{};
    config.worldMin = { 0.0f, 0.0f, 0.0f };
    config.worldMax = { static_cast<float>(CHUNK_DIM),
                        static_cast<float>(CHUNK_DIM),
                        static_cast<float>(CHUNK_DIM) };
    config.gridX = config.gridY = config.gridZ = 1;

    ASSERT_TRUE(svo.initialize(cuda, /*maxPages*/ 1, config));

    compute::svo::PageHandle* page = svo.allocPage(0, 0, 0);
    ASSERT_NE(page, nullptr);

    // allocPage() clears the page on the async stream; the upload must be
    // ordered behind it or the memset would erase the densities.
    CUstream stream = cuda->getAsyncStream();
    const CUdeviceptr pagePtr = svo.getVoxelPool(0) +
        static_cast<size_t>(page->pageIndex) * compute::svo::getLodPageBytes(0);
    ASSERT_EQ(cuMemcpyHtoDAsync(pagePtr, densities.data(), densities.size(), stream), CUDA_SUCCESS);

    svo.flushTableToGPU(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
}

} // namespace mc_test_scene
