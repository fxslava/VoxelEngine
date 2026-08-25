// Device-free: Tool B's traversal.
//
// The picker exists to be an INDEPENDENT answer about what is in front of the camera, so
// the traversal has to be right on its own terms. The failures that would quietly make it
// agree with a broken renderer are all here: a Y axis stepped at getVoxelSizeY() rather
// than the uniform grid pitch, a first cell floored outside the grid because the camera is
// outside it, a chunk visited twice, and a hit list that is not ordered by distance.

#include <gtest/gtest.h>

#include "compute/svo/svoRayPicker.h"
#include "compute/svo/rockModifier.h"

#include <cmath>
#include <set>
#include <vector>

using compute::svo::ChunkGridSpace;
using compute::svo::PickRay;
using compute::svo::RayChunkHit;
using compute::svo::SvoWorldConfig;
using compute::svo::chunkGridSpaceOf;
using compute::svo::clipRayToGrid;
using compute::svo::marchChunks;
using compute::svo::rayFromNdc;

namespace {
    // Untitled.scene's world, which is the one the investigation runs against.
    SvoWorldConfig editorWorld() {
        SvoWorldConfig config;
        config.worldMin = DirectX::XMFLOAT3(-1000.0f, -50.0f, -1000.0f);
        config.worldMax = DirectX::XMFLOAT3(1000.0f, 250.0f, 1000.0f);
        config.gridX = 128;
        config.gridY = 20;
        config.gridZ = 128;
        return config;
    }

    PickRay rayOf(float ox, float oy, float oz, float dx, float dy, float dz) {
        PickRay ray;
        ray.origin    = DirectX::XMFLOAT3(ox, oy, oz);
        ray.direction = DirectX::XMFLOAT3(dx, dy, dz);
        return ray;
    }
}

// The grid is X-uniform. worldMax.y - worldMin.y is 300 m but the chunk grid covers
// 20 * 32 * 0.48828125 = 312.5 m, and every consumer in the engine steps Y by
// getVoxelSizeX(). Stepping it by getVoxelSizeY() instead misplaces every chunk on the Y
// axis by up to a whole row, which is the bug this pins.
TEST(SvoRayPickerTest, TheGridStepsEveryAxisByTheXVoxelSize) {
    const SvoWorldConfig config = editorWorld();
    const ChunkGridSpace space  = chunkGridSpaceOf(config);

    EXPECT_FLOAT_EQ(0.48828125f, space.voxelSize);
    EXPECT_FLOAT_EQ(0.48828125f * 32.0f, space.chunkWorldSize);

    EXPECT_NE(config.getVoxelSizeY(), config.getVoxelSizeX())
        << "this world no longer has the uneven Y that makes the trap reachable; pick "
           "another fixture rather than deleting the guard";

    const DirectX::XMFLOAT3 covered = space.worldMaxCovered();
    EXPECT_FLOAT_EQ(1000.0f, covered.x);
    EXPECT_FLOAT_EQ(1000.0f, covered.z);
    EXPECT_FLOAT_EQ(-50.0f + 312.5f, covered.y)
        << "the grid must cover what the CHUNKS cover, not what worldMax claims";
}

// The camera is normally outside the world box. A DDA seeded from an unclipped origin
// starts in a cell that does not exist and the walk ends before it begins.
TEST(SvoRayPickerTest, ARayFromOutsideTheGridStillEntersIt) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    const PickRay ray = rayOf(-5000.0f, 100.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    float tNear = 0.0f, tFar = 0.0f;
    ASSERT_TRUE(clipRayToGrid(space, ray, tNear, tFar));
    EXPECT_NEAR(4000.0f, tNear, 1e-2f);
    EXPECT_NEAR(6000.0f, tFar, 1e-2f);

    std::vector<RayChunkHit> hits;
    const uint32_t visited = marchChunks(space, ray, 1e9f, 4096, hits);

    EXPECT_EQ(space.gridX, visited) << "an axis-aligned crossing must visit every column";
    ASSERT_FALSE(hits.empty());
    EXPECT_EQ(0, hits.front().cx);
    EXPECT_EQ(static_cast<int32_t>(space.gridX) - 1, hits.back().cx);
}

TEST(SvoRayPickerTest, ARayThatMissesTheWorldReportsNothing) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    // Well above the grid's covered Y, travelling flat.
    const PickRay ray = rayOf(-5000.0f, 5000.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    float tNear = 0.0f, tFar = 0.0f;
    EXPECT_FALSE(clipRayToGrid(space, ray, tNear, tFar));

    std::vector<RayChunkHit> hits;
    EXPECT_EQ(0u, marchChunks(space, ray, 1e9f, 4096, hits));
    EXPECT_TRUE(hits.empty());
}

TEST(SvoRayPickerTest, HitsAreOrderedByDistanceAndNeverRepeat) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    // A deliberately awkward diagonal: no axis dominates and every step crosses a face.
    const PickRay ray = rayOf(-900.0f, 200.0f, -950.0f, 0.577f, -0.317f, 0.753f);

    std::vector<RayChunkHit> hits;
    ASSERT_GT(marchChunks(space, ray, 1e9f, 4096, hits), 0u);
    ASSERT_GT(hits.size(), 8u);

    std::set<uint32_t> seen;
    float previousEnter = -1.0f;

    for (const RayChunkHit& hit : hits) {
        EXPECT_GE(hit.tEnter, previousEnter) << "chunk " << hit.macroIdx << " goes backwards";
        previousEnter = hit.tEnter;

        EXPECT_GT(hit.tExit, hit.tEnter) << "chunk " << hit.macroIdx << " has no extent";

        EXPECT_TRUE(seen.insert(hit.macroIdx).second)
            << "chunk " << hit.macroIdx << " visited twice; a DDA that revisits a cell "
               "double-counts whatever is in it";

        EXPECT_TRUE(space.contains(hit.cx, hit.cy, hit.cz));
    }
}

// Consecutive hits must share a face: the exit of one is the entry of the next. A gap
// means the walk skipped a chunk, and a skipped chunk is exactly the matter a picker
// would fail to report.
TEST(SvoRayPickerTest, TheWalkIsContiguous) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    const PickRay ray = rayOf(-900.0f, 240.0f, -950.0f, 0.41f, -0.62f, 0.67f);

    std::vector<RayChunkHit> hits;
    ASSERT_GT(marchChunks(space, ray, 1e9f, 4096, hits), 2u);

    for (size_t i = 1; i < hits.size(); ++i) {
        EXPECT_NEAR(hits[i - 1].tExit, hits[i].tEnter, 1e-2f)
            << "gap between hit " << (i - 1) << " and " << i;

        const int32_t manhattan = std::abs(hits[i].cx - hits[i - 1].cx)
                                + std::abs(hits[i].cy - hits[i - 1].cy)
                                + std::abs(hits[i].cz - hits[i - 1].cz);
        EXPECT_EQ(1, manhattan)
            << "hit " << i << " is not face-adjacent to the one before it";
    }
}

// The t values are metres, and a caller reads them as a distance from the eye. A
// direction that is not unit length silently scales all of them.
TEST(SvoRayPickerTest, TheDistancesAreMetresEvenFromAnUnnormalisedDirection) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    std::vector<RayChunkHit> unit, scaled;
    marchChunks(space, rayOf(-5000.0f, 100.0f, 0.0f, 1.0f, 0.0f, 0.0f), 1e9f, 4096, unit);
    marchChunks(space, rayOf(-5000.0f, 100.0f, 0.0f, 37.0f, 0.0f, 0.0f), 1e9f, 4096, scaled);

    ASSERT_EQ(unit.size(), scaled.size());
    for (size_t i = 0; i < unit.size(); ++i) {
        EXPECT_NEAR(unit[i].tEnter, scaled[i].tEnter, 1e-2f) << "hit " << i;
    }
}

TEST(SvoRayPickerTest, TMaxStopsTheWalkEarly) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());
    const PickRay ray = rayOf(-5000.0f, 100.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    std::vector<RayChunkHit> hits;
    // Entry is at t = 4000; allow 100 m of world, which is 6.4 chunks.
    marchChunks(space, ray, 4100.0f, 4096, hits);

    ASSERT_FALSE(hits.empty());
    EXPECT_LE(hits.size(), 8u);
    EXPECT_LE(hits.back().tExit, 4100.0f + 1e-2f);
}

// Asserted against the ENGINE'S OWN PRODUCER, not against a restatement of the formula.
//
// The first version of this test wrote out the ordering the picker used and checked the
// picker against it, which is no test at all: the picker was Z-major, the engine is
// Y-major, the test passed, and every cache lookup in a live pick silently missed. A
// picker with the wrong ordering does not crash or warn -- it reports an empty world,
// which is indistinguishable from the bug it was built to investigate.
TEST(SvoRayPickerTest, MacroIndexAgreesWithCollectOverlappedChunks) {
    const SvoWorldConfig config = editorWorld();
    const ChunkGridSpace space  = chunkGridSpaceOf(config);

    // A box spanning several chunks on every axis, away from the origin so a transposed
    // ordering cannot coincide.
    const DirectX::XMFLOAT3 lo = space.chunkMin(7, 3, 9);
    compute::svo::WorldBounds box;
    box.min = lo;
    box.max = DirectX::XMFLOAT3(lo.x + space.chunkWorldSize * 2.5f,
                                lo.y + space.chunkWorldSize * 2.5f,
                                lo.z + space.chunkWorldSize * 2.5f);

    std::vector<compute::svo::ChunkRef> chunks;
    ASSERT_GT(compute::svo::collectOverlappedChunks(config, box, chunks), 0u);

    for (const compute::svo::ChunkRef& ref : chunks) {
        EXPECT_EQ(ref.macroIdx, space.macroIndex(ref.cx, ref.cy, ref.cz))
            << "chunk (" << ref.cx << "," << ref.cy << "," << ref.cz << ")";
    }
}

TEST(SvoRayPickerTest, MacroIndexIsYMajor) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    // Spelled out so the intent survives even if collectOverlappedChunks moves.
    EXPECT_EQ(0u, space.macroIndex(0, 0, 0));
    EXPECT_EQ(5u, space.macroIndex(5, 0, 0));
    EXPECT_EQ(128u, space.macroIndex(0, 0, 1)) << "z strides by gridX";
    EXPECT_EQ(128u * 128u, space.macroIndex(0, 1, 0)) << "y strides by gridX * gridZ";
    EXPECT_EQ(7u + 9u * 128u + 3u * 128u * 128u, space.macroIndex(7, 3, 9));
}

// The unprojection has to agree with the camera the pick came from, or every hit is for a
// ray through a different pixel. Centre of screen must come back as the forward axis.
TEST(SvoRayPickerTest, TheCentreOfTheScreenUnprojectsToTheViewForward) {
    const DirectX::XMMATRIX view =
        DirectX::XMMatrixLookAtLH(DirectX::XMVectorSet(10.0f, 20.0f, -30.0f, 1.0f),
                                  DirectX::XMVectorSet(10.0f, 20.0f, 70.0f, 1.0f),
                                  DirectX::XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f));
    const DirectX::XMMATRIX projection =
        DirectX::XMMatrixPerspectiveFovLH(DirectX::XM_PIDIV4, 16.0f / 9.0f, 0.1f, 5000.0f);

    PickRay ray;
    ASSERT_TRUE(rayFromNdc(view, projection, 0.0f, 0.0f, ray));

    EXPECT_NEAR(0.0f, ray.direction.x, 1e-4f);
    EXPECT_NEAR(0.0f, ray.direction.y, 1e-4f);
    EXPECT_NEAR(1.0f, ray.direction.z, 1e-4f);

    // The origin sits on the near plane, not at the eye.
    EXPECT_NEAR(10.0f, ray.origin.x, 1e-2f);
    EXPECT_NEAR(20.0f, ray.origin.y, 1e-2f);
    EXPECT_NEAR(-30.0f + 0.1f, ray.origin.z, 1e-2f);
}

TEST(SvoRayPickerTest, AnOffCentrePickLeansTheRightWay) {
    const DirectX::XMMATRIX view =
        DirectX::XMMatrixLookAtLH(DirectX::XMVectorSet(0.0f, 0.0f, 0.0f, 1.0f),
                                  DirectX::XMVectorSet(0.0f, 0.0f, 1.0f, 1.0f),
                                  DirectX::XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f));
    const DirectX::XMMATRIX projection =
        DirectX::XMMatrixPerspectiveFovLH(DirectX::XM_PIDIV4, 1.0f, 0.1f, 1000.0f);

    PickRay left, up;
    ASSERT_TRUE(rayFromNdc(view, projection, -0.5f, 0.0f, left));
    ASSERT_TRUE(rayFromNdc(view, projection, 0.0f, 0.5f, up));

    EXPECT_LT(left.direction.x, -1e-3f) << "negative NDC x must look left";
    EXPECT_GT(up.direction.y, 1e-3f)    << "positive NDC y must look up";
}
