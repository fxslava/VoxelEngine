/**
 * @file test_voxel_layer_reconcile.cpp
 * @brief The rule that decides whether a voxelized layer is kept or destroyed.
 *
 * ══ WHY THIS SUITE EXISTS, AND WHAT IT IS GUARDING ══════════════════════════
 *
 * `EditorVoxelWorld::syncVoxelLayers()` unregisters every engine VoxelLayer no
 * scene entity claims, and repaints its footprint back to whatever the CSG
 * stack says. That is a DELETE, and it is the only one in the voxel path that
 * is driven by an absence rather than by a user action -- so the way it fails
 * is that something else forgets to register a claim and the reconcile looks
 * like it worked.
 *
 * That is exactly what shift 23 shipped. "Voxelize Procedural Layer" mints two
 * uuids -- the SOURCE layer being migrated and the BAKED uuid the engine keys
 * the result by -- and the completion callback was handed the baked one through
 * a parameter named `sourceUuid`. Both are uint64_t, so it compiled and ran; the
 * callback looked the baked uuid up in the scene, found nothing (creating that
 * entity is the callback's own job), and returned before registering anything.
 * One frame later:
 *
 *     [Editor] Voxel layer <uuid> has no entity in the scene any more;
 *              unregistering it and repainting its footprint.
 *
 * The rule was right. The claim it was given was wrong, and the log line for a
 * total loss of the pass's output reads like a tidy-up.
 *
 * The tests below therefore assert BOTH halves: that the rule collects what
 * nothing claims, and that a claim built from the baked uuid -- which is the
 * only one that can ever match -- is what keeps a layer alive.
 *
 * Device-free by construction: the rule is two vectors and an exemption.
 */

#include <gtest/gtest.h>

#include "editor/voxelLayerReconcile.h"

using editor::planVoxelLayerReconcile;

namespace {

    /// Stand-ins with no numeric relationship to one another, because the bug
    /// this suite guards is two uuids being confused for each other and
    /// consecutive values would let an off-by-one pass.
    constexpr uint64_t kSourceLayer = 0xA11CE0000000001ull;
    constexpr uint64_t kBakedLayer  = 0xB0B0000000000002ull;
    constexpr uint64_t kOtherLayer  = 0xC0FFEE0000000003ull;

} // namespace

// ---------------------------------------------------------------------------
// THE BASELINE: nothing registered, nothing to do.
// ---------------------------------------------------------------------------
TEST(VoxelLayerReconcileTest, AnEmptyRegistryCollectsNothing) {
    EXPECT_TRUE(planVoxelLayerReconcile({}, {}, 0).empty());
    EXPECT_TRUE(planVoxelLayerReconcile({}, { kBakedLayer }, 0).empty());
}

// ---------------------------------------------------------------------------
// THE ORDINARY CASE the reconcile exists for: Ctrl+Z destroyed the baked
// entity, so nothing names the layer and it must go.
// ---------------------------------------------------------------------------
TEST(VoxelLayerReconcileTest, ALayerNoEntityClaimsIsCollected) {
    const std::vector<uint64_t> orphans =
        planVoxelLayerReconcile({ kBakedLayer }, {}, /*inFlight*/ 0);

    ASSERT_EQ(orphans.size(), 1u);
    EXPECT_EQ(orphans[0], kBakedLayer);
}

TEST(VoxelLayerReconcileTest, AClaimedLayerSurvives) {
    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer }, { kBakedLayer }, 0).empty());
}

// ---------------------------------------------------------------------------
// ⚠️ THE SHIFT-24 REGRESSION, STATED AS AN ASSERTION THAT TWO UUIDS DIFFER.
//
// The engine keys the layer by the BAKED uuid. An entity carrying the SOURCE
// uuid -- which is what the broken callback would have produced, had it got as
// far as creating one -- claims nothing, and the layer is collected on the very
// next frame with its bytes dropped.
//
// This is the whole bug in three lines. If the completion path is ever wired to
// hand `sourceUuid` back to the entity again, this is what fails.
// ---------------------------------------------------------------------------
TEST(VoxelLayerReconcileTest, AClaimUnderTheSourceUuidDoesNotSaveTheBakedLayer) {
    const std::vector<uint64_t> orphans =
        planVoxelLayerReconcile({ kBakedLayer }, { kSourceLayer }, /*inFlight*/ 0);

    ASSERT_EQ(orphans.size(), 1u)
        << "a layer keyed by the baked uuid is not claimed by an entity carrying the source uuid";
    EXPECT_EQ(orphans[0], kBakedLayer);

    // ...and the same registry with the CORRECT claim keeps it. Both arms in one
    // test on purpose: the assertion is that the two uuids are not
    // interchangeable, which needs the passing arm to mean anything.
    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer }, { kBakedLayer }, 0).empty());
}

// ---------------------------------------------------------------------------
// THE IN-FLIGHT EXEMPTION. Between beginVoxelize() and the completion callback
// the layer exists and its entity does not, and collecting it there would
// delete the destination the encoder is still filing sectors into.
// ---------------------------------------------------------------------------
TEST(VoxelLayerReconcileTest, TheLayerBeingWrittenIsUnbornRatherThanOrphaned) {
    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer }, {}, /*inFlight*/ kBakedLayer).empty());

    // ...and the exemption is for THAT layer only. A second registered layer
    // that nothing claims is still collected while a pass is running, because
    // "a voxelize is in progress" is not a reason to stop reconciling the rest
    // of the scene.
    const std::vector<uint64_t> orphans =
        planVoxelLayerReconcile({ kBakedLayer, kOtherLayer }, {}, /*inFlight*/ kBakedLayer);

    ASSERT_EQ(orphans.size(), 1u);
    EXPECT_EQ(orphans[0], kOtherLayer);
}

// ---------------------------------------------------------------------------
// A ZERO IN EITHER LIST IS NOT A WILDCARD.
//
// UUIDComponent defaults to 0 ("not yet assigned"), so an entity mid-creation
// can appear in the claim list carrying one. It must not match a layer, and a
// zero `inFlight` must not exempt anything -- 0 is the "no pass running"
// sentinel, and reading it as a layer uuid would make every reconcile a no-op
// for whichever layer happened to be keyed by zero.
// ---------------------------------------------------------------------------
TEST(VoxelLayerReconcileTest, ZeroIsNeitherAClaimNorAnExemption) {
    const std::vector<uint64_t> claimedByAZero =
        planVoxelLayerReconcile({ kBakedLayer }, { 0ull }, /*inFlight*/ 0);
    ASSERT_EQ(claimedByAZero.size(), 1u);
    EXPECT_EQ(claimedByAZero[0], kBakedLayer);

    // A layer keyed by zero cannot exist -- beginVoxelize() refuses one -- but
    // if one ever did, "no pass is running" must not be what keeps it alive.
    const std::vector<uint64_t> zeroKeyed =
        planVoxelLayerReconcile({ 0ull }, {}, /*inFlight*/ 0);
    ASSERT_EQ(zeroKeyed.size(), 1u);
    EXPECT_EQ(zeroKeyed[0], 0ull);
}

// ---------------------------------------------------------------------------
// REGISTRY ORDER SURVIVES, because the caller pairs each orphan with the
// footprint it has to repaint and then raises a dirty rect per one. An order
// that depended on a hash set's iteration would make which region is repainted
// first arbitrary between runs -- which is the sort of thing that turns a
// reproducible artefact into an intermittent one.
// ---------------------------------------------------------------------------
TEST(VoxelLayerReconcileTest, OrphansComeBackInRegistryOrder) {
    const std::vector<uint64_t> registered{ kOtherLayer, kBakedLayer, kSourceLayer };
    const std::vector<uint64_t> orphans = planVoxelLayerReconcile(registered, {}, 0);

    ASSERT_EQ(orphans.size(), 3u);
    EXPECT_EQ(orphans[0], kOtherLayer);
    EXPECT_EQ(orphans[1], kBakedLayer);
    EXPECT_EQ(orphans[2], kSourceLayer);
}

// ---------------------------------------------------------------------------
// A duplicated claim is not an error. The claim list is built by walking every
// entity carrying a VoxelLayerComponent, and nothing stops two entities being
// given the same uuid by a bad scene file -- which must not turn into a layer
// being collected because the lookup was written as "exactly one match".
// ---------------------------------------------------------------------------
TEST(VoxelLayerReconcileTest, DuplicateClaimsAreHarmless) {
    EXPECT_TRUE(planVoxelLayerReconcile({ kBakedLayer },
                                        { kBakedLayer, kBakedLayer, kOtherLayer }, 0).empty());
}
