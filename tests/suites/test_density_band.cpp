// Device-free: what a density byte MEANS.
//
// A vertex count cannot tell "the mesher failed" from "the surface is not in this box",
// and that is the only question a unit reported as measured-empty ever raises. The
// quantisation is what settles it: density is a signed distance, folded into a band and
// clamped, so a page of zeroes is not merely "no matter" -- it is "no matter, and the
// nearest surface is at least a band away from every sample I hold".
//
// These are the steps of that argument, each on its own, because the argument is only as
// good as the encoding it assumes. If any of this drifts from src/kernels/density_csg.cuh,
// every [UnitProbe] reading in the log becomes fiction.

#include <gtest/gtest.h>

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/svoManager.h"

#include <cmath>

using compute::svo::SvoWorldConfig;
using compute::svo::coarsePageWorldSpan;
using compute::svo::coarseWorldStep;
using compute::svo::densityFromDistance;
using compute::svo::densityToDistance;
using compute::svo::kCoarsePageDim;
using compute::svo::kDensityBandVoxels;
using compute::svo::kDensityIsovalue;

namespace {
    // Untitled.scene's world -- the one the ghost-chunk investigation ran against.
    SvoWorldConfig editorWorld() {
        SvoWorldConfig config;
        config.worldMin = DirectX::XMFLOAT3(-1000.0f, -50.0f, -1000.0f);
        config.worldMax = DirectX::XMFLOAT3(1000.0f, 250.0f, 1000.0f);
        config.gridX = 128;
        config.gridY = 20;
        config.gridZ = 128;
        return config;
    }
}

TEST(DensityBandTest, TheIsovalueIsTheOneTheMesherCutsAt) {
    // MC_ISOVALUE in src/kernels/mc.cu and DENSITY_ISOVALUE in density_csg.cuh are the
    // same number seen from both ends: one decides what a byte means, the other where the
    // surface is. A host reader that used a different one would mis-report every page.
    EXPECT_EQ(kDensityIsovalue, 127u);
    EXPECT_FLOAT_EQ(densityToDistance(kDensityIsovalue, 4.0f), 0.0f);
}

TEST(DensityBandTest, TheMesherTestIsStrictlyGreaterSoTheIsovalueItselfIsOutside) {
    // mcCubeIndex sets a corner bit on `d > MC_ISOVALUE`. A sample sitting exactly on the
    // surface therefore counts as OUTSIDE, which is why a probe reports `at iso` apart
    // from `above iso` rather than folding the two together.
    EXPECT_FALSE(kDensityIsovalue > kDensityIsovalue);
    EXPECT_TRUE(static_cast<uint8_t>(kDensityIsovalue + 1) > kDensityIsovalue);
}

TEST(DensityBandTest, ZeroMeansAtLeastAWholeBandOutside) {
    const float band = 3.90625f;

    EXPECT_FLOAT_EQ(densityToDistance(0, band), band);

    // Anything further than the band away saturates to the same 0, so the reading is a
    // LOWER bound on the distance and never an equality. That is exactly what the probe
    // claims and no more.
    EXPECT_EQ(densityFromDistance(band, band), 0u);
    EXPECT_EQ(densityFromDistance(band * 4.0f, band), 0u);
    EXPECT_EQ(densityFromDistance(band * 1000.0f, band), 0u);
}

TEST(DensityBandTest, TwoFiftyFiveMeansAtLeastAWholeBandInside) {
    const float band = 3.90625f;

    // THE SCALE IS NOT SYMMETRIC, because 127 is not 128. Outside saturates exactly at the
    // band (127 steps of band/127); inside has one step more before it clips, so a full
    // band in encodes 254 and 255 needs band * 128/127. Worth stating rather than
    // rounding over: a reader that assumed symmetry would mis-report solid interiors.
    EXPECT_FLOAT_EQ(densityToDistance(255, band), band * (128.0f / 127.0f) * -1.0f);

    EXPECT_EQ(densityFromDistance(-band, band), 254u);
    EXPECT_EQ(densityFromDistance(-band * (128.0f / 127.0f), band), 255u);
    EXPECT_EQ(densityFromDistance(-band * 9.0f, band), 255u);

    // Either way, both saturated readings are LOWER bounds on the distance and nothing more.
    EXPECT_LE(densityToDistance(255, band), -band);
    EXPECT_GE(densityToDistance(0, band), band);
}

TEST(DensityBandTest, DecodeInvertsEncodeInsideTheBand) {
    const float band = 3.90625f;

    // One quantisation step is band/127 metres; a round trip may not lose more than half
    // of one, or a probe's "the surface is N metres away" is not a measurement.
    const float step = band / static_cast<float>(kDensityIsovalue);

    for (int i = -120; i <= 120; ++i) {
        const float distance = band * static_cast<float>(i) / 127.0f;
        const uint8_t encoded = densityFromDistance(distance, band);
        const float decoded = densityToDistance(encoded, band);

        EXPECT_NEAR(decoded, distance, step * 0.5f + 1e-5f) << "at d = " << distance;
    }
}

TEST(DensityBandTest, SignSurvivesTheRoundTripWhichIsWhatTheMesherReads) {
    const float band = 2.0f;

    // The one property the mesher actually depends on: matter encodes above the isovalue,
    // empty space encodes at or below it. A half-step at the surface is allowed to land
    // either way; anything past that must not.
    for (int i = 1; i <= 100; ++i) {
        const float inside  = -band * static_cast<float>(i) / 100.0f;
        const float outside =  band * static_cast<float>(i) / 100.0f;

        EXPECT_GT(densityFromDistance(inside, band), kDensityIsovalue) << "d = " << inside;
        EXPECT_LE(densityFromDistance(outside, band), kDensityIsovalue) << "d = " << outside;
    }
}

TEST(DensityBandTest, TheBandAndTheSampleStepBothGrowWithTheCascade) {
    const SvoWorldConfig config = editorWorld();
    const float base = config.getVoxelSizeX();

    // 2000 m over 128 chunks of 32 voxels.
    EXPECT_FLOAT_EQ(base, 2000.0f / (128.0f * 32.0f));

    const float expected[3] = { base, base * 2.0f, base * 4.0f };
    for (uint32_t lod = 0; lod < 3; ++lod) {
        EXPECT_FLOAT_EQ(coarseWorldStep(base, lod), expected[lod]) << "L" << lod;

        // A page is always 32^3 samples, so a coarser cascade is a bigger box at the same
        // cost -- which is the whole reason the surface can pass between two samples.
        EXPECT_FLOAT_EQ(coarsePageWorldSpan(base, lod),
                        expected[lod] * static_cast<float>(kCoarsePageDim)) << "L" << lod;
    }

    EXPECT_FLOAT_EQ(coarseWorldStep(base, 2), 1.953125f);
    EXPECT_FLOAT_EQ(coarsePageWorldSpan(base, 2), 62.5f);
}

TEST(DensityBandTest, APageOfZeroesCannotHideMatterBetweenItsSamples) {
    // THE ARGUMENT THE GHOST-CHUNK FINDING RESTS ON.
    //
    // Samples sit on a lattice of pitch `step`, so no point of the page is further than
    // half a cell diagonal from one of them. The band is kDensityBandVoxels * step, and a
    // sample reading 0 means the surface is at least a band away from THAT SAMPLE. If the
    // half-diagonal is smaller than the band, a solid feature anywhere inside the page --
    // however thin, wherever placed -- would have to raise some sample above 0.
    //
    // So "every sample is 0" is not "the samples missed it". It is "there is nothing here".
    for (uint32_t lod = 0; lod < 4; ++lod) {
        const float step = coarseWorldStep(0.48828125f, lod);
        const float halfDiagonal = step * std::sqrt(3.0f) * 0.5f;
        const float band = kDensityBandVoxels * step;

        EXPECT_LT(halfDiagonal, band) << "L" << lod;

        // And the clearance that leaves: an SDF is 1-Lipschitz, so every point of the page
        // is at least (band - halfDiagonal) metres from the surface.
        EXPECT_GT(band - halfDiagonal, 0.0f) << "L" << lod;
    }

    // At L0 on Untitled.scene that clearance is over half a metre, in a box 62.5 m across.
    const float l0Step = 0.48828125f;
    const float clearance = kDensityBandVoxels * l0Step - l0Step * std::sqrt(3.0f) * 0.5f;
    EXPECT_NEAR(clearance, 0.5546f, 1e-3f);
}
