#include <gtest/gtest.h>

#include "compute/svo/csgBounds.h"
#include "compute/svo/csgProfile.h"

#include <cmath>
#include <random>
#include <vector>

using compute::svo::Affine3x4;
using compute::svo::WorldBounds;
using compute::svo::affineCompose;
using compute::svo::affineFromTransform;
using compute::svo::affineInverse;
using compute::svo::affineLipschitz;
using compute::svo::affineMaxScale;
using compute::svo::affineTransformPoint;
using compute::svo::boundsContains;
using compute::svo::boundsDilate;
using compute::svo::boundsHull;
using compute::svo::boundsIntersection;
using compute::svo::boundsOverlap;
using compute::svo::boxSolidBounds;
using compute::svo::capsuleSolidBounds;
using compute::svo::csgInfluenceDilation;
using compute::svo::csgReach;
using compute::svo::cylinderSolidBounds;
using compute::svo::operatorSolidBounds;
using compute::svo::rockSolidBounds;
using compute::svo::sphereSolidBounds;
using core::VoxelBlendMode;

using namespace DirectX;

namespace {
core::transform makeTransform(const XMFLOAT3& position,
                              const XMFLOAT3& rotationRadians,
                              const XMFLOAT3& scale) {
    core::transform xf;
    xf.position = position;
    xf.rotation = rotationRadians;
    xf.scale    = scale;
    return xf;
}

template <typename InsidePredicate>
std::vector<XMFLOAT3> sampleInside(InsidePredicate inside,
                                   const XMFLOAT3& halfSpan,
                                   size_t count,
                                   uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);

    std::vector<XMFLOAT3> points;
    points.reserve(count);

    for (size_t attempt = 0; points.size() < count && attempt < count * 400; ++attempt) {
        const XMFLOAT3 p{ unit(rng) * halfSpan.x,
                          unit(rng) * halfSpan.y,
                          unit(rng) * halfSpan.z };
        if (inside(p)) points.push_back(p);
    }
    return points;
}

template <typename InsidePredicate>
void expectBoxCoversShape(const char* what,
                          InsidePredicate inside,
                          const XMFLOAT3& localHalfSpan,
                          const WorldBounds& bounds,
                          const Affine3x4& objectToWorld,
                          uint32_t seed) {
    ASSERT_FALSE(bounds.isEmpty()) << what << ": bounds came back empty";

    const std::vector<XMFLOAT3> points = sampleInside(inside, localHalfSpan, 4000, seed);
    ASSERT_GE(points.size(), 500u) << what << ": too few samples landed inside the shape";

    for (const XMFLOAT3& local : points) {
        const XMFLOAT3 world = affineTransformPoint(objectToWorld, local);

        EXPECT_TRUE(boundsContains(bounds, world))
            << what << ": local (" << local.x << ", " << local.y << ", " << local.z
            << ") maps to world (" << world.x << ", " << world.y << ", " << world.z
            << ") which is outside the computed box";
    }
}

Affine3x4 fromXmMatrix(const XMMATRIX& matrix) {
    XMFLOAT4X4 m;
    XMStoreFloat4x4(&m, matrix);

    Affine3x4 out;
    out.m[0]  = m._11; out.m[1]  = m._21; out.m[2]  = m._31; out.m[3]  = m._41;
    out.m[4]  = m._12; out.m[5]  = m._22; out.m[6]  = m._32; out.m[7]  = m._42;
    out.m[8]  = m._13; out.m[9]  = m._23; out.m[10] = m._33; out.m[11] = m._43;
    return out;
}

void expectAffineNear(const Affine3x4& a, const Affine3x4& b, float tolerance = 1e-4f) {
    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR(a.m[i], b.m[i], tolerance) << "element " << i;
    }
}

}

TEST(CsgAffine, MatchesDirectXMathForATrs) {
    const core::transform xf = makeTransform({ 3.0f, -2.0f, 7.5f },
                                             { 0.3f, -1.1f, 0.7f },
                                             { 2.0f, 0.5f, 1.25f });

    expectAffineNear(affineFromTransform(xf), fromXmMatrix(xf.getMatrix()));
}

TEST(CsgAffine, ComposeIsParentAppliedAfterLocal) {
    const core::transform parent = makeTransform({ 10.0f, 0.0f, -4.0f },
                                                 { 0.0f, 0.9f, 0.0f },
                                                 { 3.0f, 3.0f, 3.0f });
    const core::transform local  = makeTransform({ 1.0f, 2.0f, 3.0f },
                                                 { 0.4f, 0.0f, -0.2f },
                                                 { 0.5f, 0.5f, 0.5f });

    const Affine3x4 expected = fromXmMatrix(local.getMatrix() * parent.getMatrix());
    const Affine3x4 actual   = affineCompose(affineFromTransform(parent),
                                             affineFromTransform(local));

    expectAffineNear(expected, actual);
}

TEST(CsgAffine, NonUniformParentAboveRotatedChildProducesShear) {
    const core::transform parent = makeTransform({ 0.0f, 0.0f, 0.0f },
                                                 { 0.0f, 0.0f, 0.0f },
                                                 { 4.0f, 1.0f, 1.0f });
    const core::transform local  = makeTransform({ 0.0f, 0.0f, 0.0f },
                                                 { 0.0f, 0.0f, 0.7853981f },
                                                 { 1.0f, 1.0f, 1.0f });

    const Affine3x4 composed = affineCompose(affineFromTransform(parent),
                                             affineFromTransform(local));

    const auto column = [&](int j) {
        return XMFLOAT3{ composed.linear(0, j), composed.linear(1, j), composed.linear(2, j) };
    };

    const XMFLOAT3 x = column(0);
    const XMFLOAT3 y = column(1);
    const float dot = x.x * y.x + x.y * y.y + x.z * y.z;

    EXPECT_GT(std::fabs(dot), 0.5f)
        << "expected shear: the composed local axes should stop being perpendicular, "
           "which is exactly what a position/rotation/scale triple cannot express";
}

TEST(CsgAffine, UniformParentScaleAboveARotatedChildStaysShearFree) {
    const core::transform parent = makeTransform({ 0.0f, 0.0f, 0.0f },
                                                 { 0.2f, -0.6f, 0.0f },
                                                 { 4.0f, 4.0f, 4.0f });
    const core::transform local  = makeTransform({ 0.0f, 0.0f, 0.0f },
                                                 { 0.0f, 0.0f, 0.7853981f },
                                                 { 3.0f, 0.5f, 2.0f });

    const Affine3x4 composed = affineCompose(affineFromTransform(parent),
                                             affineFromTransform(local));

    const auto column = [&](int j) {
        return XMFLOAT3{ composed.linear(0, j), composed.linear(1, j), composed.linear(2, j) };
    };

    for (int a = 0; a < 3; ++a) {
        for (int b = a + 1; b < 3; ++b) {
            const XMFLOAT3 u = column(a);
            const XMFLOAT3 v = column(b);
            EXPECT_NEAR(u.x * v.x + u.y * v.y + u.z * v.z, 0.0f, 1e-3f)
                << "columns " << a << " and " << b << " are not perpendicular";
        }
    }
}

TEST(CsgAffine, InverseRoundTripsAPoint) {
    const core::transform xf = makeTransform({ -5.0f, 12.0f, 0.25f },
                                             { 0.2f, 0.6f, -0.9f },
                                             { 1.5f, 3.0f, 0.75f });

    const Affine3x4 toWorld = affineFromTransform(xf);
    bool singular = false;
    const Affine3x4 toLocal = affineInverse(toWorld, &singular);
    ASSERT_FALSE(singular);

    const XMFLOAT3 local{ 1.0f, -2.0f, 3.0f };
    const XMFLOAT3 back = affineTransformPoint(toLocal, affineTransformPoint(toWorld, local));

    EXPECT_NEAR(back.x, local.x, 1e-3f);
    EXPECT_NEAR(back.y, local.y, 1e-3f);
    EXPECT_NEAR(back.z, local.z, 1e-3f);
}

TEST(CsgAffine, SingularTransformIsRefusedRatherThanInfinite) {
    const core::transform flat = makeTransform({ 0.0f, 0.0f, 0.0f },
                                               { 0.0f, 0.0f, 0.0f },
                                               { 1.0f, 0.0f, 1.0f });

    bool singular = false;
    const Affine3x4 inverse = affineInverse(affineFromTransform(flat), &singular);

    EXPECT_TRUE(singular);
    for (int i = 0; i < 12; ++i) EXPECT_TRUE(std::isfinite(inverse.m[i]));
}

TEST(CsgAffine, LipschitzNeverOverstatesTheSmallestSingularValue) {
    struct Case { XMFLOAT3 rotation, scale; };
    const Case cases[] = {
        { { 0.0f, 0.0f, 0.0f },   { 1.0f, 1.0f, 1.0f } },
        { { 0.0f, 0.0f, 0.0f },   { 2.0f, 0.5f, 4.0f } },
        { { 0.3f, 0.7f, -0.2f },  { 1.0f, 1.0f, 1.0f } },
        { { 0.3f, 0.7f, -0.2f },  { 3.0f, 0.25f, 1.0f } },
    };

    for (const Case& c : cases) {
        const Affine3x4 a = affineFromTransform(makeTransform({}, c.rotation, c.scale));
        const float lipschitz = affineLipschitz(a);

        std::mt19937 rng(7u);
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f);

        for (int trial = 0; trial < 500; ++trial) {
            XMVECTOR v = XMVectorSet(unit(rng), unit(rng), unit(rng), 0.0f);
            if (XMVectorGetX(XMVector3LengthSq(v)) < 1e-6f) continue;
            v = XMVector3Normalize(v);

            XMFLOAT3 local;
            XMStoreFloat3(&local, v);

            const XMFLOAT3 zero{ 0.0f, 0.0f, 0.0f };
            const XMFLOAT3 mapped = affineTransformPoint(a, local);
            const XMFLOAT3 origin = affineTransformPoint(a, zero);

            const float dx = mapped.x - origin.x;
            const float dy = mapped.y - origin.y;
            const float dz = mapped.z - origin.z;
            const float length = std::sqrt(dx * dx + dy * dy + dz * dz);

            EXPECT_GE(length, lipschitz - 1e-4f)
                << "a unit local vector shrank below the claimed Lipschitz constant";
        }

        EXPECT_GE(affineMaxScale(a), lipschitz);
    }
}

TEST(CsgBoundsLattice, EmptyIsTheIdentityOfHullAndAbsorbsIntersection) {
    WorldBounds box;
    box.min = { -1.0f, -1.0f, -1.0f };
    box.max = {  1.0f,  1.0f,  1.0f };

    const WorldBounds empty;
    ASSERT_TRUE(empty.isEmpty());

    EXPECT_FALSE(boundsHull(empty, box).isEmpty());
    EXPECT_FALSE(boundsHull(box, empty).isEmpty());
    EXPECT_TRUE(boundsIntersection(empty, box).isEmpty());
    EXPECT_TRUE(boundsIntersection(box, empty).isEmpty());
    EXPECT_TRUE(boundsDilate(empty, 10.0f).isEmpty());
    EXPECT_FALSE(boundsOverlap(empty, box));
}

TEST(CsgBoundsLattice, DisjointIntersectionIsEmptyRatherThanInverted) {
    WorldBounds a, b;
    a.min = { 0.0f, 0.0f, 0.0f };  a.max = { 1.0f, 1.0f, 1.0f };
    b.min = { 5.0f, 5.0f, 5.0f };  b.max = { 6.0f, 6.0f, 6.0f };

    EXPECT_TRUE(boundsIntersection(a, b).isEmpty());
    EXPECT_FALSE(boundsOverlap(a, b));
}

TEST(CsgBoundsLattice, DilationNeverErodes) {
    WorldBounds box;
    box.min = { -1.0f, -1.0f, -1.0f };
    box.max = {  1.0f,  1.0f,  1.0f };

    const WorldBounds shrunk = boundsDilate(box, -5.0f);
    EXPECT_FLOAT_EQ(shrunk.min.x, box.min.x);
    EXPECT_FLOAT_EQ(shrunk.max.x, box.max.x);
}

TEST(CsgReachMirror, AgreesWithTheKernelOverASweep) {
    const auto kernelReach = [](VoxelBlendMode mode, float band, float k) {
        const bool smooth = (mode == VoxelBlendMode::SmoothUnion)
                         || (mode == VoxelBlendMode::SmoothSubtract);
        return smooth ? (band + std::fmax(k, 0.0f)) : band;
    };

    for (uint32_t modeIndex = 0; modeIndex < static_cast<uint32_t>(VoxelBlendMode::Count); ++modeIndex) {
        const auto mode = core::toVoxelBlendMode(modeIndex);

        for (float band = 0.0f; band <= 4.0f; band += 0.25f) {
            for (float k = -2.0f; k <= 8.0f; k += 0.5f) {
                EXPECT_FLOAT_EQ(csgReach(mode, band, k), kernelReach(mode, band, k))
                    << "mode " << modeIndex << " band " << band << " k " << k;
            }
        }
    }
}

TEST(CsgReachMirror, InfluenceDilationIsZeroForHardOperators) {
    EXPECT_FLOAT_EQ(csgInfluenceDilation(VoxelBlendMode::Union, 1.0f, 5.0f), 0.0f);
    EXPECT_FLOAT_EQ(csgInfluenceDilation(VoxelBlendMode::Subtract, 1.0f, 5.0f), 0.0f);
    EXPECT_FLOAT_EQ(csgInfluenceDilation(VoxelBlendMode::Intersect, 1.0f, 5.0f), 0.0f);

    EXPECT_FLOAT_EQ(csgInfluenceDilation(VoxelBlendMode::SmoothUnion, 1.0f, 5.0f), 5.0f);
    EXPECT_FLOAT_EQ(csgInfluenceDilation(VoxelBlendMode::SmoothSubtract, 1.0f, 5.0f), 5.0f);

    EXPECT_FLOAT_EQ(csgInfluenceDilation(VoxelBlendMode::SmoothUnion, 1.0f, -3.0f), 0.0f);
}

TEST(CsgPrimitiveBounds, SphereContainsEverySampledPoint) {
    core::VoxelSphereComponent sphere;
    sphere.radius       = 3.0f;
    sphere.centreOffset = { 1.0f, -0.5f, 2.0f };

    const core::transform xf = makeTransform({ 12.0f, -3.0f, 40.0f },
                                             { 0.4f, 1.2f, -0.6f },
                                             { 2.0f, 0.5f, 1.5f });
    const Affine3x4 toWorld = affineFromTransform(xf);

    const auto inside = [&](const XMFLOAT3& p) {
        const float dx = p.x - sphere.centreOffset.x;
        const float dy = p.y - sphere.centreOffset.y;
        const float dz = p.z - sphere.centreOffset.z;
        return dx * dx + dy * dy + dz * dz <= sphere.radius * sphere.radius;
    };

    expectBoxCoversShape("sphere", inside, { 5.0f, 5.0f, 6.0f },
                         sphereSolidBounds(sphere, toWorld,  0.0f), toWorld, 11u);
}

TEST(CsgPrimitiveBounds, RotatedBoxContainsItsCorners) {
    core::VoxelBoxComponent box;
    box.extents      = { 8.0f, 2.0f, 5.0f };
    box.cornerRadius = 0.0f;
    box.centreOffset = { 0.0f, 0.0f, 0.0f };

    const core::transform xf = makeTransform({ -20.0f, 6.0f, 3.0f },
                                             { 0.0f, 0.7853981f, 0.7853981f },
                                             { 1.0f, 1.0f, 1.0f });
    const Affine3x4 toWorld = affineFromTransform(xf);
    const WorldBounds bounds = boxSolidBounds(box, toWorld, 0.0f);

    for (int corner = 0; corner < 8; ++corner) {
        const XMFLOAT3 local{
            (corner & 1) ? box.extents.x * 0.5f : -box.extents.x * 0.5f,
            (corner & 2) ? box.extents.y * 0.5f : -box.extents.y * 0.5f,
            (corner & 4) ? box.extents.z * 0.5f : -box.extents.z * 0.5f,
        };
        const XMFLOAT3 world = affineTransformPoint(toWorld, local);

        EXPECT_TRUE(boundsContains(bounds, world))
            << "corner " << corner << " of a rotated box is outside its own bounds";
    }

    const auto inside = [&](const XMFLOAT3& p) {
        return std::fabs(p.x) <= box.extents.x * 0.5f
            && std::fabs(p.y) <= box.extents.y * 0.5f
            && std::fabs(p.z) <= box.extents.z * 0.5f;
    };
    expectBoxCoversShape("box", inside, { 4.0f, 1.0f, 2.5f }, bounds, toWorld, 22u);
}

TEST(CsgPrimitiveBounds, BoxSupportIsL1AndNotL2) {
    core::VoxelBoxComponent box;
    box.extents = { 2.0f, 2.0f, 2.0f };

    const core::transform xf = makeTransform({ 0.0f, 0.0f, 0.0f },
                                             { 0.0f, 0.0f, 0.7853981f },
                                             { 1.0f, 1.0f, 1.0f });
    const WorldBounds bounds = boxSolidBounds(box, affineFromTransform(xf), 0.0f);

    ASSERT_FALSE(bounds.isEmpty());
    EXPECT_NEAR(bounds.max.x, std::sqrt(2.0f), 1e-3f);
    EXPECT_GT(bounds.max.x, 1.05f) << "the box bound collapsed to the L2 (sphere) form";
}

TEST(CsgPrimitiveBounds, RoundingTheCornersDoesNotGrowTheBox) {
    core::VoxelBoxComponent hard;
    hard.extents = { 4.0f, 4.0f, 4.0f };

    core::VoxelBoxComponent rounded = hard;
    rounded.cornerRadius = 0.75f;

    const Affine3x4 identity;
    const WorldBounds hardBounds    = boxSolidBounds(hard, identity, 0.0f);
    const WorldBounds roundedBounds = boxSolidBounds(rounded, identity, 0.0f);

    EXPECT_FLOAT_EQ(roundedBounds.max.x, hardBounds.max.x);
    EXPECT_FLOAT_EQ(roundedBounds.min.x, hardBounds.min.x);
    EXPECT_FLOAT_EQ(hardBounds.max.x, 2.0f) << "extents are the FULL span, so half is 2";
}

TEST(CsgPrimitiveBounds, CylinderContainsEverySampledPoint) {
    core::VoxelCylinderComponent cylinder;
    cylinder.radius       = 2.0f;
    cylinder.height       = 12.0f;
    cylinder.cornerRadius = 0.0f;
    cylinder.centreOffset = { 0.5f, 0.0f, -1.0f };

    const core::transform xf = makeTransform({ 4.0f, 4.0f, 4.0f },
                                             { 0.9f, 0.2f, 1.4f },
                                             { 1.0f, 2.0f, 1.0f });
    const Affine3x4 toWorld = affineFromTransform(xf);

    const auto inside = [&](const XMFLOAT3& p) {
        const float dx = p.x - cylinder.centreOffset.x;
        const float dy = p.y - cylinder.centreOffset.y;
        const float dz = p.z - cylinder.centreOffset.z;
        return std::fabs(dy) <= cylinder.height * 0.5f
            && dx * dx + dz * dz <= cylinder.radius * cylinder.radius;
    };

    expectBoxCoversShape("cylinder", inside, { 3.0f, 7.0f, 4.0f },
                         cylinderSolidBounds(cylinder, toWorld, 0.0f), toWorld, 33u);
}

TEST(CsgPrimitiveBounds, CapsuleContainsEverySampledPoint) {
    core::VoxelCapsuleComponent capsule;
    capsule.radius       = 1.5f;
    capsule.height       = 10.0f;
    capsule.centreOffset = { -2.0f, 1.0f, 0.0f };

    const core::transform xf = makeTransform({ 0.0f, 0.0f, 0.0f },
                                             { -0.5f, 0.3f, 2.1f },
                                             { 1.75f, 1.0f, 0.6f });
    const Affine3x4 toWorld = affineFromTransform(xf);

    const auto inside = [&](const XMFLOAT3& p) {
        const float dx = p.x - capsule.centreOffset.x;
        const float dy = p.y - capsule.centreOffset.y;
        const float dz = p.z - capsule.centreOffset.z;

        const float half = capsule.height * 0.5f;
        const float clamped = std::fmax(-half, std::fmin(half, dy));
        const float ny = dy - clamped;
        return dx * dx + ny * ny + dz * dz <= capsule.radius * capsule.radius;
    };

    expectBoxCoversShape("capsule", inside, { 4.0f, 7.5f, 2.5f },
                         capsuleSolidBounds(capsule, toWorld, 0.0f), toWorld, 44u);
}

TEST(CsgPrimitiveBounds, CapsuleWithZeroHalfHeightIsASphere) {
    core::VoxelCapsuleComponent capsule;
    capsule.radius     = 2.0f;
    capsule.height = 0.0f;

    core::VoxelSphereComponent sphere;
    sphere.radius = 2.0f;

    const Affine3x4 identity;
    const WorldBounds fromCapsule = capsuleSolidBounds(capsule, identity, 0.0f);
    const WorldBounds fromSphere  = sphereSolidBounds(sphere, identity, 0.0f);

    EXPECT_NEAR(fromCapsule.max.x, fromSphere.max.x, 1e-5f);
    EXPECT_NEAR(fromCapsule.max.y, fromSphere.max.y, 1e-5f);
}

TEST(CsgPrimitiveBounds, RockReachesPastItsRadius) {
    core::VoxelRockComponent plain;
    plain.radius         = 5.0f;
    plain.ridgeAmplitude = 0.0f;
    plain.warpStrength   = 0.0f;

    core::VoxelRockComponent noisy = plain;
    noisy.ridgeAmplitude = 0.5f;
    noisy.warpStrength   = 2.0f;

    const Affine3x4 identity;
    const WorldBounds plainBounds = rockSolidBounds(plain, identity, 0.0f);
    const WorldBounds noisyBounds = rockSolidBounds(noisy, identity, 0.0f);

    EXPECT_NEAR(plainBounds.max.x, 5.0f, 1e-4f);

    EXPECT_NEAR(noisyBounds.max.x, 9.5f, 1e-4f);
}

TEST(CsgPrimitiveBounds, DegenerateDimensionsYieldAnEmptyBox) {
    const Affine3x4 identity;

    core::VoxelSphereComponent zeroSphere;
    zeroSphere.radius = 0.0f;
    EXPECT_TRUE(sphereSolidBounds(zeroSphere, identity, 1.0f).isEmpty());

    core::VoxelBoxComponent nanBox;
    nanBox.extents = { std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f };
    EXPECT_TRUE(boxSolidBounds(nanBox, identity, 1.0f).isEmpty());

    core::VoxelCapsuleComponent zeroCapsule;
    zeroCapsule.radius     = 0.0f;
    zeroCapsule.height = 0.0f;
    EXPECT_TRUE(capsuleSolidBounds(zeroCapsule, identity, 1.0f).isEmpty());
}

TEST(CsgPrimitiveBounds, BandDilatesEveryPrimitive) {
    core::VoxelSphereComponent sphere;
    sphere.radius = 4.0f;

    const Affine3x4 identity;
    const WorldBounds unbanded = sphereSolidBounds(sphere, identity, 0.0f);
    const WorldBounds banded   = sphereSolidBounds(sphere, identity, 0.5f);

    EXPECT_NEAR(banded.max.x - unbanded.max.x, 0.5f, 1e-5f);
    EXPECT_NEAR(unbanded.min.x - banded.min.x, 0.5f, 1e-5f);
}

namespace {
WorldBounds makeBox(float minX, float maxX) {
    WorldBounds box;
    box.min = { minX, -1.0f, -1.0f };
    box.max = { maxX,  1.0f,  1.0f };
    return box;
}

}

TEST(CsgOperatorBounds, UnionIsTheHull) {
    const WorldBounds result = operatorSolidBounds(VoxelBlendMode::Union,
                                                   makeBox(0.0f, 1.0f),
                                                   makeBox(5.0f, 6.0f), 0.5f, 0.0f);
    EXPECT_FLOAT_EQ(result.min.x, 0.0f);
    EXPECT_FLOAT_EQ(result.max.x, 6.0f);
}

TEST(CsgOperatorBounds, SmoothUnionDilatesByK) {
    const WorldBounds result = operatorSolidBounds(VoxelBlendMode::SmoothUnion,
                                                   makeBox(0.0f, 1.0f),
                                                   makeBox(5.0f, 6.0f), 0.5f, 2.0f);
    EXPECT_FLOAT_EQ(result.min.x, -2.0f);
    EXPECT_FLOAT_EQ(result.max.x,  8.0f);
}

TEST(CsgOperatorBounds, SubtractIgnoresOperandBEntirely) {
    const WorldBounds a = makeBox(0.0f, 1.0f);

    for (const WorldBounds& b : { makeBox(-1000.0f, 1000.0f), makeBox(0.4f, 0.6f), WorldBounds{} }) {
        const WorldBounds result = operatorSolidBounds(VoxelBlendMode::Subtract, a, b, 0.5f, 0.0f);
        EXPECT_FLOAT_EQ(result.min.x, a.min.x);
        EXPECT_FLOAT_EQ(result.max.x, a.max.x);
    }
}

TEST(CsgOperatorBounds, SmoothSubtractIsNotDilated) {
    const WorldBounds a = makeBox(0.0f, 1.0f);
    const WorldBounds result = operatorSolidBounds(VoxelBlendMode::SmoothSubtract,
                                                   a, makeBox(0.5f, 4.0f), 0.5f,  3.0f);
    EXPECT_FLOAT_EQ(result.min.x, a.min.x);
    EXPECT_FLOAT_EQ(result.max.x, a.max.x);
}

TEST(CsgOperatorBounds, SubtractWithAnEmptyMinuendIsEmpty) {
    const WorldBounds result = operatorSolidBounds(VoxelBlendMode::Subtract,
                                                   WorldBounds{}, makeBox(0.0f, 100.0f), 0.5f, 0.0f);
    EXPECT_TRUE(result.isEmpty()) << "carving out of nothing must leave nothing";
}

TEST(CsgOperatorBounds, IntersectOfDisjointOperandsIsEmptyNotOperandA) {
    const WorldBounds result = operatorSolidBounds(VoxelBlendMode::Intersect,
                                                   makeBox(0.0f, 1.0f),
                                                   makeBox(5.0f, 6.0f), 0.5f, 0.0f);
    EXPECT_TRUE(result.isEmpty());
}

TEST(CsgOperatorBounds, IntersectWithEitherOperandEmptyIsEmpty) {
    EXPECT_TRUE(operatorSolidBounds(VoxelBlendMode::Intersect,
                                    WorldBounds{}, makeBox(0.0f, 1.0f), 0.5f, 0.0f).isEmpty());
    EXPECT_TRUE(operatorSolidBounds(VoxelBlendMode::Intersect,
                                    makeBox(0.0f, 1.0f), WorldBounds{}, 0.5f, 0.0f).isEmpty());
}

TEST(CsgOperatorBounds, UnionWithAnEmptyOperandIsTheOther) {
    const WorldBounds a = makeBox(2.0f, 3.0f);

    const WorldBounds left  = operatorSolidBounds(VoxelBlendMode::Union, WorldBounds{}, a, 0.5f, 0.0f);
    const WorldBounds right = operatorSolidBounds(VoxelBlendMode::Union, a, WorldBounds{}, 0.5f, 0.0f);

    EXPECT_FLOAT_EQ(left.min.x, a.min.x);
    EXPECT_FLOAT_EQ(right.max.x, a.max.x);
}

TEST(CsgProfiles, ConeCapsSidesAndBothTips) {
    using compute::svo::sdCappedCone;
    EXPECT_FLOAT_EQ(sdCappedCone(0,8,8,8,0),0);
    EXPECT_FLOAT_EQ(sdCappedCone(0,-8,8,0,8),0);
    EXPECT_FLOAT_EQ(sdCappedCone(0,-9,8,8,0),1);
    EXPECT_FLOAT_EQ(sdCappedCone(0,9,8,8,0),1);
    EXPECT_FLOAT_EQ(sdCappedCone(7,-4,8,8,4),0);
    EXPECT_FLOAT_EQ(sdCappedCone(5,4,8,8,4),0);
    EXPECT_NEAR(sdCappedCone(5,0,8,8,4),-4.0f/std::sqrt(17.0f),1e-5f);
    EXPECT_NEAR(sdCappedCone(3,0,8,8,0),-2.0f/std::sqrt(5.0f),1e-5f);
    EXPECT_FLOAT_EQ(sdCappedCone(0,0,8,2,2),-2);
    for (int i = -10; i <= 10; ++i)
        EXPECT_NEAR(sdCappedCone(3,float(i),8,8,0),sdCappedCone(3,float(-i),8,0,8),1e-5f);
}

TEST(CsgProfiles, TransformedEndDiscsAndRingBoundTheSurface) {
    using namespace compute::svo;
    Affine3x4 a;
    a.m[0] = 0; a.m[1] = -3; a.m[3] = 12;
    a.m[4] = 2; a.m[5] = 0;
    const auto cone = coneSolidBounds({4,0,10},a,0.5f);
    EXPECT_FLOAT_EQ(cone.min.x,-3.5f);
    EXPECT_FLOAT_EQ(cone.max.x,27.5f);
    EXPECT_FLOAT_EQ(cone.max.y,8.5f);
    EXPECT_FLOAT_EQ(cone.max.z,4.5f);
    EXPECT_TRUE(coneSolidBounds({0,0,10},a,0.5f).isEmpty());
    EXPECT_TRUE(coneSolidBounds({4,1,0},a,0.5f).isEmpty());
    const auto ring = torusSolidBounds({6,2},a,0.5f);
    EXPECT_FLOAT_EQ(ring.min.x,5.5f);
    EXPECT_FLOAT_EQ(ring.max.y,16.5f);
    EXPECT_FLOAT_EQ(ring.max.z,8.5f);
}
