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
#include "compute/svo/coarsePageSpace.h"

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

// --- AABB accuracy ---
//
// The DDA's [tEnter, tExit] is claimed to BE the slab intersection with the chunk box,
// not an approximation of it. Everything the seam hunt reads off the picker -- where the
// ray crosses a boundary, which face it came in through, how far apart two boxes are --
// rests on that claim, so it is checked directly rather than assumed from the algorithm.

namespace {
    DirectX::XMFLOAT3 pointOn(const PickRay& ray, float t) {
        DirectX::XMVECTOR d = DirectX::XMVector3Normalize(DirectX::XMLoadFloat3(&ray.direction));
        DirectX::XMFLOAT3 out{};
        DirectX::XMStoreFloat3(&out,
            DirectX::XMVectorAdd(DirectX::XMLoadFloat3(&ray.origin),
                                 DirectX::XMVectorScale(d, t)));
        return out;
    }

    bool inside(const DirectX::XMFLOAT3& p, const DirectX::XMFLOAT3& lo,
                const DirectX::XMFLOAT3& hi, float slack) {
        return p.x >= lo.x - slack && p.x <= hi.x + slack
            && p.y >= lo.y - slack && p.y <= hi.y + slack
            && p.z >= lo.z - slack && p.z <= hi.z + slack;
    }

    // Distance to the nearest face of the box, 0 when the point sits on the surface.
    float faceDistance(const DirectX::XMFLOAT3& p, const DirectX::XMFLOAT3& lo,
                       const DirectX::XMFLOAT3& hi) {
        const float d[6] = { std::fabs(p.x - lo.x), std::fabs(p.x - hi.x),
                             std::fabs(p.y - lo.y), std::fabs(p.y - hi.y),
                             std::fabs(p.z - lo.z), std::fabs(p.z - hi.z) };
        float best = d[0];
        for (int i = 1; i < 6; ++i) best = std::min(best, d[i]);
        return best;
    }
}

TEST(SvoRayPickerTest, TheReportedBoxIsTheChunkTheHitNames) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());
    const PickRay ray = rayOf(-900.0f, 200.0f, -950.0f, 0.53f, -0.29f, 0.79f);

    std::vector<RayChunkHit> hits;
    ASSERT_GT(marchChunks(space, ray, 1e9f, 4096, hits), 4u);

    for (const RayChunkHit& hit : hits) {
        const DirectX::XMFLOAT3 expected = space.chunkMin(hit.cx, hit.cy, hit.cz);
        EXPECT_FLOAT_EQ(expected.x, hit.aabbMin.x);
        EXPECT_FLOAT_EQ(expected.y, hit.aabbMin.y);
        EXPECT_FLOAT_EQ(expected.z, hit.aabbMin.z);

        EXPECT_FLOAT_EQ(space.chunkWorldSize, hit.aabbMax.x - hit.aabbMin.x);
        EXPECT_FLOAT_EQ(space.chunkWorldSize, hit.aabbMax.y - hit.aabbMin.y);
        EXPECT_FLOAT_EQ(space.chunkWorldSize, hit.aabbMax.z - hit.aabbMin.z);
    }
}

TEST(SvoRayPickerTest, TheHitSpanIsExactlyTheSlabIntersection) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());
    const PickRay ray = rayOf(-900.0f, 200.0f, -950.0f, 0.53f, -0.29f, 0.79f);

    std::vector<RayChunkHit> hits;
    ASSERT_GT(marchChunks(space, ray, 1e9f, 4096, hits), 4u);

    const float slack = space.chunkWorldSize * 1e-3f;

    for (const RayChunkHit& hit : hits) {
        // The midpoint of the span must be strictly inside the box.
        const DirectX::XMFLOAT3 mid = pointOn(ray, (hit.tEnter + hit.tExit) * 0.5f);
        EXPECT_TRUE(inside(mid, hit.aabbMin, hit.aabbMax, slack))
            << "chunk " << hit.macroIdx << " midpoint is outside the box it names";

        // Both ends must sit ON a face -- that is what makes them the slab roots rather
        // than a span that merely overlaps the box.
        EXPECT_LT(faceDistance(hit.enterPoint, hit.aabbMin, hit.aabbMax), slack)
            << "chunk " << hit.macroIdx << " enters away from any face";
        EXPECT_LT(faceDistance(hit.exitPoint, hit.aabbMin, hit.aabbMax), slack)
            << "chunk " << hit.macroIdx << " exits away from any face";

        // And a step just before entry must be outside, or the span started late.
        const DirectX::XMFLOAT3 before = pointOn(ray, hit.tEnter - slack * 4.0f);
        if (hit.tEnter > slack * 4.0f && hit.enterAxis != 3) {
            EXPECT_FALSE(inside(before, hit.aabbMin, hit.aabbMax, -slack))
                << "chunk " << hit.macroIdx << " was already entered before tEnter";
        }
    }
}

TEST(SvoRayPickerTest, TheReportedEnterPointMatchesTheReportedDistance) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());
    const PickRay ray = rayOf(-140.0f, 60.0f, -300.0f, 0.4927f, -0.0854f, 0.8660f);

    std::vector<RayChunkHit> hits;
    ASSERT_GT(marchChunks(space, ray, 1e9f, 4096, hits), 4u);

    for (const RayChunkHit& hit : hits) {
        const DirectX::XMFLOAT3 expected = pointOn(ray, hit.tEnter);
        EXPECT_NEAR(expected.x, hit.enterPoint.x, 1e-2f);
        EXPECT_NEAR(expected.y, hit.enterPoint.y, 1e-2f);
        EXPECT_NEAR(expected.z, hit.enterPoint.z, 1e-2f);
    }
}

// The face is what a seam is measured across, so a walk stepping +X must report its
// neighbour as entered through that neighbour's LOW x face, not its high one.
TEST(SvoRayPickerTest, TheEntryFaceIsTheOneTheNeighbourSharesWithIt) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    // Straight down +X: every step crosses one face and the axis is never in doubt.
    const PickRay ray = rayOf(-5000.0f, 100.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    std::vector<RayChunkHit> hits;
    ASSERT_GT(marchChunks(space, ray, 1e9f, 4096, hits), 4u);

    EXPECT_EQ(3, hits.front().enterAxis) << "the clipped entry cell has no crossed face";

    for (size_t i = 1; i < hits.size(); ++i) {
        EXPECT_EQ(0, hits[i].enterAxis) << "hit " << i;
        EXPECT_EQ(1, hits[i].enterSign) << "hit " << i;

        // The entry point is the shared plane: the previous chunk's high x face.
        EXPECT_NEAR(hits[i - 1].aabbMax.x, hits[i].enterPoint.x, 1e-2f) << "hit " << i;
        EXPECT_NEAR(hits[i].aabbMin.x,     hits[i].enterPoint.x, 1e-2f) << "hit " << i;
    }
}

TEST(SvoRayPickerTest, TheCameraOwnCellReportsThatItStartedInside) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    // Origin well inside the world, which is where a viewport pick always begins.
    const PickRay ray = rayOf(-167.8f, 39.9f, -115.3f, 0.4927f, -0.0854f, 0.8660f);

    std::vector<RayChunkHit> hits;
    ASSERT_GT(marchChunks(space, ray, 1e9f, 4096, hits), 2u);

    EXPECT_EQ(3, hits.front().enterAxis);
    EXPECT_FLOAT_EQ(0.0f, hits.front().tEnter)
        << "a ray beginning inside the grid enters its first chunk at t=0";
    EXPECT_TRUE(inside(ray.origin, hits.front().aabbMin, hits.front().aabbMax, 1e-3f));
}

// --- The unit grid the 3D cursor steps through ---
//
// The cursor addresses a UNIT of a cascade, not a chunk. A unit at L spans 2^L chunks per
// axis, so if the cursor stepped the chunk grid at a coarse cascade it would move a
// fraction of its own size and look stuck. These pin the address space against the
// engine's own producer, for the same reason the macro index is pinned against
// collectOverlappedChunks -- a picker that invents its own addressing reports a real but
// unrelated volume, and does it without ever looking wrong.

TEST(SvoRayPickerTest, TheUnitGridIsTheChunkGridAtLodZero) {
    const SvoWorldConfig config = editorWorld();
    const compute::svo::UnitGridSpace unit = compute::svo::unitGridSpaceOf(config, 0);
    const ChunkGridSpace chunks = chunkGridSpaceOf(config);

    EXPECT_EQ(1u, unit.spanChunks);
    EXPECT_EQ(chunks.gridX, unit.gx);
    EXPECT_EQ(chunks.gridY, unit.gy);
    EXPECT_EQ(chunks.gridZ, unit.gz);
    EXPECT_FLOAT_EQ(chunks.chunkWorldSize, unit.worldSize);
}

TEST(SvoRayPickerTest, AUnitGrowsWithItsCascade) {
    const SvoWorldConfig config = editorWorld();
    const ChunkGridSpace chunks = chunkGridSpaceOf(config);

    for (uint32_t lod = 0; lod < 6; ++lod) {
        const compute::svo::UnitGridSpace unit = compute::svo::unitGridSpaceOf(config, lod);

        EXPECT_EQ(1u << lod, unit.spanChunks) << "lod " << lod;
        EXPECT_FLOAT_EQ(chunks.chunkWorldSize * static_cast<float>(1u << lod), unit.worldSize)
            << "lod " << lod;

        // ceilDiv: a grid that does not divide evenly still has a partial group on the far
        // edge, and the cursor has to be able to reach it.
        const uint32_t span = 1u << lod;
        EXPECT_EQ((chunks.gridX + span - 1) / span, unit.gx) << "lod " << lod;
        EXPECT_EQ((chunks.gridY + span - 1) / span, unit.gy) << "lod " << lod;
        EXPECT_EQ((chunks.gridZ + span - 1) / span, unit.gz) << "lod " << lod;
    }
}

TEST(SvoRayPickerTest, TheUnitIndexAgreesWithCoarseGroupOf) {
    const SvoWorldConfig config = editorWorld();

    for (uint32_t lod = 0; lod < 5; ++lod) {
        const compute::svo::UnitGridSpace unit = compute::svo::unitGridSpaceOf(config, lod);
        const int32_t span = static_cast<int32_t>(unit.spanChunks);

        for (int32_t gz : { 0, 3, 7 }) {
            for (int32_t gy : { 0, 1, 2 }) {
                for (int32_t gx : { 0, 5, 11 }) {
                    if (!unit.contains(gx, gy, gz)) continue;

                    // The engine's own answer, asked about a chunk inside this unit.
                    const compute::svo::GroupRef group =
                        compute::svo::coarseGroupOf(gx * span, gy * span, gz * span, lod,
                                                    config.gridX, config.gridY, config.gridZ);
                    ASSERT_TRUE(group.valid) << "lod " << lod;

                    EXPECT_EQ(group.index, unit.unitIndex(gx, gy, gz))
                        << "lod " << lod << " unit (" << gx << "," << gy << "," << gz << ")";
                }
            }
        }
    }
}

// The box the cursor draws has to actually contain the chunks it claims, or it points at
// one volume while the readout describes another.
TEST(SvoRayPickerTest, AUnitBoxContainsEveryChunkItSpans) {
    const SvoWorldConfig config = editorWorld();
    const ChunkGridSpace chunks = chunkGridSpaceOf(config);

    for (uint32_t lod = 0; lod < 4; ++lod) {
        const compute::svo::UnitGridSpace unit = compute::svo::unitGridSpaceOf(config, lod);
        const int32_t span = static_cast<int32_t>(unit.spanChunks);

        const int32_t gx = 3, gy = 1, gz = 5;
        if (!unit.contains(gx, gy, gz)) continue;

        const DirectX::XMFLOAT3 lo = unit.unitMin(gx, gy, gz);
        const DirectX::XMFLOAT3 hi(lo.x + unit.worldSize, lo.y + unit.worldSize,
                                   lo.z + unit.worldSize);

        for (int32_t dz = 0; dz < span; ++dz) {
            for (int32_t dy = 0; dy < span; ++dy) {
                for (int32_t dx = 0; dx < span; ++dx) {
                    const DirectX::XMFLOAT3 chunkLo =
                        chunks.chunkMin(gx * span + dx, gy * span + dy, gz * span + dz);

                    EXPECT_GE(chunkLo.x, lo.x - 1e-3f) << "lod " << lod;
                    EXPECT_GE(chunkLo.y, lo.y - 1e-3f) << "lod " << lod;
                    EXPECT_GE(chunkLo.z, lo.z - 1e-3f) << "lod " << lod;

                    EXPECT_LE(chunkLo.x + chunks.chunkWorldSize, hi.x + 1e-3f) << "lod " << lod;
                    EXPECT_LE(chunkLo.y + chunks.chunkWorldSize, hi.y + 1e-3f) << "lod " << lod;
                    EXPECT_LE(chunkLo.z + chunks.chunkWorldSize, hi.z + 1e-3f) << "lod " << lod;
                }
            }
        }
    }
}

// Changing cascade must keep the cursor over the same place, not the same index. This is
// the arithmetic EditorApp::setSvoCursorLod does; getting it wrong teleports the box to a
// different part of the map every time the LOD slider moves.
TEST(SvoRayPickerTest, ChangingCascadeKeepsTheSameWorldPosition) {
    const SvoWorldConfig config = editorWorld();

    const uint32_t fromLod = 1, toLod = 3;
    const compute::svo::UnitGridSpace from = compute::svo::unitGridSpaceOf(config, fromLod);
    const compute::svo::UnitGridSpace to   = compute::svo::unitGridSpaceOf(config, toLod);

    const int32_t gx = 20, gy = 4, gz = 30;
    ASSERT_TRUE(from.contains(gx, gy, gz));

    const int32_t chunkX = gx * static_cast<int32_t>(from.spanChunks);
    const int32_t chunkY = gy * static_cast<int32_t>(from.spanChunks);
    const int32_t chunkZ = gz * static_cast<int32_t>(from.spanChunks);

    const int32_t toGx = chunkX / static_cast<int32_t>(to.spanChunks);
    const int32_t toGy = chunkY / static_cast<int32_t>(to.spanChunks);
    const int32_t toGz = chunkZ / static_cast<int32_t>(to.spanChunks);
    ASSERT_TRUE(to.contains(toGx, toGy, toGz));

    const DirectX::XMFLOAT3 fine   = from.unitMin(gx, gy, gz);
    const DirectX::XMFLOAT3 coarse = to.unitMin(toGx, toGy, toGz);

    // The coarse unit must CONTAIN the fine one, which is what "same place" means when the
    // box grows by a factor of four.
    EXPECT_LE(coarse.x, fine.x + 1e-3f);
    EXPECT_LE(coarse.y, fine.y + 1e-3f);
    EXPECT_LE(coarse.z, fine.z + 1e-3f);
    EXPECT_GE(coarse.x + to.worldSize, fine.x + from.worldSize - 1e-3f);
    EXPECT_GE(coarse.y + to.worldSize, fine.y + from.worldSize - 1e-3f);
    EXPECT_GE(coarse.z + to.worldSize, fine.z + from.worldSize - 1e-3f);
}

// ---------------------------------------------------------------------------------------
// LOD-aware Tool B. The DDA marches a CASCADE'S UNIT GRID, not the chunk grid with a
// coarser label on it: at L a cell is 2^L chunks wide, and every coordinate, index and box
// the ray reports has to be that grid's -- and has to be the same box the 3D cursor names
// for the same unit, or the two tools disagree about where they are looking.
// ---------------------------------------------------------------------------------------

TEST(SvoRayPickerTest, TheUnitGridAtL0IsTheChunkGridExactly) {
    const SvoWorldConfig config = editorWorld();

    const ChunkGridSpace chunks = chunkGridSpaceOf(config);
    const ChunkGridSpace cells  = compute::svo::unitGridSpaceOf(config, 0).asCellSpace();

    EXPECT_EQ(cells.gridX, chunks.gridX);
    EXPECT_EQ(cells.gridY, chunks.gridY);
    EXPECT_EQ(cells.gridZ, chunks.gridZ);
    EXPECT_FLOAT_EQ(cells.chunkWorldSize, chunks.chunkWorldSize);

    // And so the march is bit-identical: an L0 trace is the old trace, not a new one that
    // happens to agree.
    const PickRay ray = rayOf(-900.0f, 40.0f, -900.0f, 0.6f, 0.05f, 0.8f);

    std::vector<RayChunkHit> viaChunks, viaUnits;
    const uint32_t a = marchChunks(chunks, ray, 1.0e9f, 4096, viaChunks);
    const uint32_t b = marchChunks(cells,  ray, 1.0e9f, 4096, viaUnits);

    EXPECT_EQ(a, b);
    ASSERT_EQ(viaChunks.size(), viaUnits.size());
    for (size_t i = 0; i < viaChunks.size(); ++i) {
        EXPECT_EQ(viaUnits[i].cx, viaChunks[i].cx);
        EXPECT_EQ(viaUnits[i].cy, viaChunks[i].cy);
        EXPECT_EQ(viaUnits[i].cz, viaChunks[i].cz);
        EXPECT_EQ(viaUnits[i].macroIdx, viaChunks[i].macroIdx);
        EXPECT_FLOAT_EQ(viaUnits[i].tEnter, viaChunks[i].tEnter);
    }
}

TEST(SvoRayPickerTest, AMarchedCellIsExactlyTheCursorsUnitBox) {
    const SvoWorldConfig config = editorWorld();

    for (uint32_t lod = 0; lod <= 4; ++lod) {
        const compute::svo::UnitGridSpace units = compute::svo::unitGridSpaceOf(config, lod);
        const ChunkGridSpace cells = units.asCellSpace();

        const PickRay ray = rayOf(-900.0f, 60.0f, -880.0f, 0.7f, 0.12f, 0.7f);

        std::vector<RayChunkHit> hits;
        marchChunks(cells, ray, 1.0e9f, 4096, hits);
        ASSERT_FALSE(hits.empty()) << "L" << lod;

        for (const RayChunkHit& hit : hits) {
            ASSERT_TRUE(units.contains(hit.cx, hit.cy, hit.cz)) << "L" << lod;

            // THE ALIGNMENT CLAIM, asserted rather than left in a comment: the cell the ray
            // reports is the unit the cursor addresses, by index and by box.
            EXPECT_EQ(hit.macroIdx, units.unitIndex(hit.cx, hit.cy, hit.cz)) << "L" << lod;

            const DirectX::XMFLOAT3 cursorBox = units.unitMin(hit.cx, hit.cy, hit.cz);
            EXPECT_FLOAT_EQ(hit.aabbMin.x, cursorBox.x) << "L" << lod;
            EXPECT_FLOAT_EQ(hit.aabbMin.y, cursorBox.y) << "L" << lod;
            EXPECT_FLOAT_EQ(hit.aabbMin.z, cursorBox.z) << "L" << lod;

            EXPECT_NEAR(hit.aabbMax.x - hit.aabbMin.x, units.worldSize, 1e-3f) << "L" << lod;
            EXPECT_NEAR(hit.aabbMax.y - hit.aabbMin.y, units.worldSize, 1e-3f) << "L" << lod;
            EXPECT_NEAR(hit.aabbMax.z - hit.aabbMin.z, units.worldSize, 1e-3f) << "L" << lod;
        }
    }
}

TEST(SvoRayPickerTest, TheStepSizeScalesWithTheCascade) {
    const SvoWorldConfig config = editorWorld();

    // Straight down +X so the step between cells is exactly the cell width -- a diagonal
    // ray's steps are shorter than a cell and would prove nothing about the pitch.
    const PickRay ray = rayOf(-900.0f, 40.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    for (uint32_t lod = 0; lod <= 4; ++lod) {
        const compute::svo::UnitGridSpace units = compute::svo::unitGridSpaceOf(config, lod);

        std::vector<RayChunkHit> hits;
        marchChunks(units.asCellSpace(), ray, 1.0e9f, 4096, hits);
        ASSERT_GE(hits.size(), 3u) << "L" << lod;

        EXPECT_EQ(units.spanChunks, 1u << lod) << "L" << lod;

        // The FIRST step is short and has to be: the ray starts inside a cell rather than
        // on its face, so it only crosses the remainder of that one.
        EXPECT_GT(hits[1].tEnter - hits[0].tEnter, 0.0f) << "L" << lod;
        EXPECT_LE(hits[1].tEnter - hits[0].tEnter, units.worldSize + 1e-2f) << "L" << lod;

        // Every step after it is exactly one cell of THIS cascade -- which is the whole
        // claim: the pitch scales with 2^L rather than the labels doing so.
        for (size_t i = 2; i < hits.size(); ++i) {
            EXPECT_EQ(hits[i].cx, hits[i - 1].cx + 1) << "L" << lod;
            EXPECT_NEAR(hits[i].tEnter - hits[i - 1].tEnter, units.worldSize, 1e-2f)
                << "L" << lod << " step " << i;
        }
    }
}

TEST(SvoRayPickerTest, ACoarseTraceCoversEveryChunkTheFineTraceCrossed) {
    const SvoWorldConfig config = editorWorld();

    const PickRay ray = rayOf(-900.0f, 55.0f, -700.0f, 0.62f, 0.09f, 0.78f);

    std::vector<RayChunkHit> fine;
    marchChunks(chunkGridSpaceOf(config), ray, 1.0e9f, 8192, fine);
    ASSERT_FALSE(fine.empty());

    const uint32_t lod = 2;
    const compute::svo::UnitGridSpace units = compute::svo::unitGridSpaceOf(config, lod);

    std::vector<RayChunkHit> coarse;
    marchChunks(units.asCellSpace(), ray, 1.0e9f, 8192, coarse);
    ASSERT_FALSE(coarse.empty());

    // Coarser means FEWER cells for the same ray, never more.
    EXPECT_LT(coarse.size(), fine.size());

    std::set<uint32_t> coarseUnits;
    for (const RayChunkHit& hit : coarse) coarseUnits.insert(hit.macroIdx);

    // Nothing is lost by tracing coarsely: every chunk the fine ray crossed lies in a unit
    // the coarse ray reported. A coarse trace that skipped volumes would be a tool that
    // hides the stall it was built to find.
    for (const RayChunkHit& hit : fine) {
        const compute::svo::GroupRef group =
            compute::svo::coarseGroupOf(hit.cx, hit.cy, hit.cz, lod,
                                        config.gridX, config.gridY, config.gridZ);
        ASSERT_TRUE(group.valid);
        EXPECT_EQ(coarseUnits.count(group.index), 1u)
            << "chunk (" << hit.cx << "," << hit.cy << "," << hit.cz << ") fell outside the "
            << "coarse trace, in unit " << group.index;
    }
}

TEST(SvoRayPickerTest, ACoarseMarchStillVisitsEachCellOnceAndInOrder) {
    const SvoWorldConfig config = editorWorld();

    const PickRay ray = rayOf(-900.0f, 70.0f, -650.0f, 0.55f, 0.14f, 0.82f);

    for (uint32_t lod = 1; lod <= 4; ++lod) {
        const compute::svo::UnitGridSpace units = compute::svo::unitGridSpaceOf(config, lod);

        std::vector<RayChunkHit> hits;
        marchChunks(units.asCellSpace(), ray, 1.0e9f, 8192, hits);
        ASSERT_FALSE(hits.empty()) << "L" << lod;

        std::set<uint32_t> seen;
        float previous = -1.0f;

        for (const RayChunkHit& hit : hits) {
            EXPECT_GE(hit.tEnter, previous) << "L" << lod << ": hits out of order";
            previous = hit.tEnter;

            EXPECT_GT(hit.tExit, hit.tEnter) << "L" << lod << ": zero-length span";
            EXPECT_TRUE(seen.insert(hit.macroIdx).second)
                << "L" << lod << ": unit " << hit.macroIdx << " visited twice";
        }
    }
}

TEST(SvoRayPickerTest, TheAnchorOfAMarchedUnitIsTheChunkTheGroupIsFiledUnder) {
    const SvoWorldConfig config = editorWorld();

    for (uint32_t lod = 1; lod <= 3; ++lod) {
        const compute::svo::UnitGridSpace units = compute::svo::unitGridSpaceOf(config, lod);

        const PickRay ray = rayOf(-900.0f, 45.0f, -900.0f, 0.65f, 0.08f, 0.75f);

        std::vector<RayChunkHit> hits;
        marchChunks(units.asCellSpace(), ray, 1.0e9f, 4096, hits);
        ASSERT_FALSE(hits.empty()) << "L" << lod;

        for (const RayChunkHit& hit : hits) {
            const int32_t anchorCx = units.anchorAxis(hit.cx);
            const int32_t anchorCy = units.anchorAxis(hit.cy);
            const int32_t anchorCz = units.anchorAxis(hit.cz);

            // The anchor is a real chunk, and it maps back to the very unit that was
            // marched. This is the round trip every per-chunk oracle in the table depends
            // on: ask at the anchor, get an answer about this unit.
            ASSERT_TRUE(units.chunks.contains(anchorCx, anchorCy, anchorCz)) << "L" << lod;

            const compute::svo::GroupRef group =
                compute::svo::coarseGroupOf(anchorCx, anchorCy, anchorCz, lod,
                                            config.gridX, config.gridY, config.gridZ);
            ASSERT_TRUE(group.valid) << "L" << lod;
            EXPECT_EQ(group.index, hit.macroIdx) << "L" << lod;

            const DirectX::XMFLOAT3 anchorMin =
                units.chunks.chunkMin(anchorCx, anchorCy, anchorCz);
            EXPECT_FLOAT_EQ(anchorMin.x, hit.aabbMin.x) << "L" << lod;
            EXPECT_FLOAT_EQ(anchorMin.y, hit.aabbMin.y) << "L" << lod;
            EXPECT_FLOAT_EQ(anchorMin.z, hit.aabbMin.z) << "L" << lod;
        }
    }
}

// ---------------------------------------------------------------------------
// O(1) placement: the world point -> chunk inverse.
//
// This is what replaced marching the ray to find what was clicked. The march is still
// there and still tested above, because it answers a different question -- what the ray
// CROSSES -- but the cursor now lands by arithmetic on a point the G-buffer handed over,
// and these pin the arithmetic.
// ---------------------------------------------------------------------------

// The inverse has to be exact, not merely close: chunkMin is what the renderer places
// geometry with, so any disagreement puts the cursor box on a different volume than the
// one it names.
TEST(SvoRayPickerTest, ChunkAtInvertsChunkMinForEveryChunk) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    for (int32_t cy = 0; cy < static_cast<int32_t>(space.gridY); ++cy) {
        for (int32_t cz = 0; cz < static_cast<int32_t>(space.gridZ); cz += 7) {
            for (int32_t cx = 0; cx < static_cast<int32_t>(space.gridX); cx += 7) {
                const DirectX::XMFLOAT3 corner = space.chunkMin(cx, cy, cz);

                // The centre, not the corner: a corner sits exactly on a boundary and
                // rounding could put it either side. The centre has no such excuse.
                const DirectX::XMFLOAT3 centre(corner.x + space.chunkWorldSize * 0.5f,
                                               corner.y + space.chunkWorldSize * 0.5f,
                                               corner.z + space.chunkWorldSize * 0.5f);

                int32_t gx = 0, gy = 0, gz = 0;
                space.chunkAt(centre, gx, gy, gz);

                EXPECT_EQ(cx, gx) << "at chunk (" << cx << "," << cy << "," << cz << ")";
                EXPECT_EQ(cy, gy) << "at chunk (" << cx << "," << cy << "," << cz << ")";
                EXPECT_EQ(cz, gz) << "at chunk (" << cx << "," << cy << "," << cz << ")";
            }
        }
    }
}

// A boundary belongs to the chunk it OPENS, which is what makes the cells a partition
// rather than an overlapping set. Getting this wrong is invisible until a click lands
// exactly on an edge and the cursor appears one cell off.
TEST(SvoRayPickerTest, ChunkAtPutsABoundaryInTheChunkItOpens) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    const DirectX::XMFLOAT3 corner = space.chunkMin(4, 3, 5);

    int32_t gx = 0, gy = 0, gz = 0;
    space.chunkAt(corner, gx, gy, gz);
    EXPECT_EQ(4, gx);
    EXPECT_EQ(3, gy);
    EXPECT_EQ(5, gz);

    // A hair below the same plane is the chunk before it, on every axis independently.
    const DirectX::XMFLOAT3 under(corner.x - 0.001f, corner.y - 0.001f, corner.z - 0.001f);
    space.chunkAt(under, gx, gy, gz);
    EXPECT_EQ(3, gx);
    EXPECT_EQ(2, gy);
    EXPECT_EQ(4, gz);
}

// THE FLOOR-VERSUS-TRUNCATE TRAP, which is the one bug in this function that a casual
// test would miss entirely. A cast to int32_t rounds toward zero, so everything in
// (-chunkWorldSize, 0) collapses into chunk 0 alongside the whole first real chunk --
// and contains() then ACCEPTS a point that is outside the world.
TEST(SvoRayPickerTest, ChunkAtFloorsBelowTheWorldRatherThanTruncating) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    // Half a chunk below worldMin on each axis.
    const DirectX::XMFLOAT3 below(space.worldMin.x - space.chunkWorldSize * 0.5f,
                                  space.worldMin.y - space.chunkWorldSize * 0.5f,
                                  space.worldMin.z - space.chunkWorldSize * 0.5f);

    int32_t gx = 0, gy = 0, gz = 0;
    space.chunkAt(below, gx, gy, gz);

    EXPECT_EQ(-1, gx) << "truncation would report 0 and the point would pass contains()";
    EXPECT_EQ(-1, gy);
    EXPECT_EQ(-1, gz);

    EXPECT_FALSE(space.contains(gx, gy, gz))
        << "a point outside the world must be rejectable by the same test every other "
           "consumer uses";
}

// A point past the far edge is outside too, and for the same reason has to stay outside.
TEST(SvoRayPickerTest, ChunkAtRejectsPastTheCoveredMaximum) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());
    const DirectX::XMFLOAT3 covered = space.worldMaxCovered();

    int32_t gx = 0, gy = 0, gz = 0;
    space.chunkAt(DirectX::XMFLOAT3(covered.x + 1.0f, covered.y + 1.0f, covered.z + 1.0f),
                  gx, gy, gz);

    EXPECT_FALSE(space.contains(gx, gy, gz));

    // And the last covered chunk is still IN, so the rejection above is the edge and not
    // an off-by-one that quietly loses the final row.
    const DirectX::XMFLOAT3 inside(covered.x - 0.5f, covered.y - 0.5f, covered.z - 0.5f);
    space.chunkAt(inside, gx, gy, gz);

    EXPECT_TRUE(space.contains(gx, gy, gz));
    EXPECT_EQ(static_cast<int32_t>(space.gridX) - 1, gx);
    EXPECT_EQ(static_cast<int32_t>(space.gridY) - 1, gy);
    EXPECT_EQ(static_cast<int32_t>(space.gridZ) - 1, gz);
}

// The Y axis again, because it is the axis with the trap: this world's authored box does
// not divide evenly, so a chunkAt that used getVoxelSizeY() would drift by up to a whole
// row without ever failing an in-range check.
TEST(SvoRayPickerTest, ChunkAtStepsYByTheUniformPitch) {
    const SvoWorldConfig   config = editorWorld();
    const ChunkGridSpace   space  = chunkGridSpaceOf(config);

    ASSERT_NE(config.getVoxelSizeY(), config.getVoxelSizeX());

    const float wrongPitch = config.getVoxelSizeY() * 32.0f;

    // High enough up the column that the two pitches disagree by more than a chunk.
    const int32_t targetRow = static_cast<int32_t>(space.gridY) - 2;
    const float   y = space.worldMin.y + space.chunkWorldSize * (static_cast<float>(targetRow) + 0.5f);

    int32_t gx = 0, gy = 0, gz = 0;
    space.chunkAt(DirectX::XMFLOAT3(0.0f, y, 0.0f), gx, gy, gz);

    EXPECT_EQ(targetRow, gy);

    const int32_t wrongRow =
        static_cast<int32_t>(std::floor((y - space.worldMin.y) / wrongPitch));
    EXPECT_NE(wrongRow, gy)
        << "the Y pitch trap is no longer reachable in this world; pick a taller one or "
           "this test proves nothing";
}

// The cursor addresses a UNIT, not a chunk, and a unit at L spans 2^L chunks. This is the
// shift EditorApp::setSvoCursorFromWorld applies on top of chunkAt, asserted here where
// it needs no device -- a unit index that disagreed with the chunk it contains would put
// the box on the wrong volume at every coarse cascade.
TEST(SvoRayPickerTest, EveryChunkInAUnitMapsToThatUnit) {
    const ChunkGridSpace space = chunkGridSpaceOf(editorWorld());

    for (uint32_t lod = 0; lod < 5; ++lod) {
        const int32_t span = 1 << lod;

        for (int32_t cx = 0; cx < span && cx < static_cast<int32_t>(space.gridX); ++cx) {
            for (int32_t cz = 0; cz < span && cz < static_cast<int32_t>(space.gridZ); ++cz) {
                // Chunk (cx, 0, cz) is inside unit (0,0,0) at this cascade, whatever cx
                // and cz are, because the unit's span covers them all.
                const DirectX::XMFLOAT3 corner = space.chunkMin(cx, 0, cz);
                const DirectX::XMFLOAT3 centre(corner.x + space.chunkWorldSize * 0.5f,
                                               corner.y + space.chunkWorldSize * 0.5f,
                                               corner.z + space.chunkWorldSize * 0.5f);

                int32_t gx = 0, gy = 0, gz = 0;
                space.chunkAt(centre, gx, gy, gz);

                EXPECT_EQ(0, gx / span) << "L" << lod << " chunk x=" << cx;
                EXPECT_EQ(0, gz / span) << "L" << lod << " chunk z=" << cz;
            }
        }
    }
}
