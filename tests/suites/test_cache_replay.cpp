// Device-free replay of a recorded headless run. The trace is captured by
// `EditorApp --trace-geometry <path>`; this suite reconstructs two things from it
// and neither needs a GPU, a camera or a CSG tree:
//
//   1. The four-phase frame, re-derived from the recorded needed set against a ledger
//      built from the recorded record table. This is the half people assume is guilty.
//   2. The draw walk, re-run over a reconstructed MeshResolution with the recorded
//      camera and cascade bands. This is the half that actually reports the holes.
//
// The assertions below are the forensic claim, not a smoke test: a hole is a record
// that HOLDS a resolvable run at a grouped cascade whose group was disqualified, and
// whose own-run fallback can only ever reach LOD0.

#include <gtest/gtest.h>

#include "compute/svo/geometryTrace.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/virtualGeometryFrame.h"
#include "editor/editorCamera.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

using compute::render::IMeshRunSource;
using compute::render::MeshResolution;
using compute::render::MeshRun;
using compute::render::PendingResolution;
using compute::render::ReleasedRun;
using compute::svo::AdditionCandidate;
using compute::svo::GeometryTrace;
using compute::svo::GeometryTraceFrame;
using compute::svo::IGeometryLedger;
using compute::svo::makePageKey;
using compute::svo::MatchBound;
using compute::svo::NeededChunk;
using compute::svo::PageKey;
using compute::svo::readGeometryTrace;
using compute::svo::ResidentPageView;
using compute::svo::SVO_MAX_LODS;
using compute::svo::TraceDrawHole;
using compute::svo::TraceRecord;
using compute::svo::VirtualGeometryFrame;

namespace {

    // Resolves exactly the runs the recording said resolved. Everything else comes back
    // invalid, which is how a run that outlived its block is reproduced without a pool.
    class ReplayRunSource final : public IMeshRunSource {
    public:
        std::unordered_set<uint64_t> resolvable;

        static uint64_t slot(uint32_t macroIdx, uint32_t lod) {
            return (static_cast<uint64_t>(macroIdx) << 8) | lod;
        }

        MeshRun resolveRun(const MeshRun& stored) const override {
            if (!stored.valid()) return MeshRun{};
            if (resolvable.count(slot(stored.storageTag, stored.storageKey)) == 0) return MeshRun{};
            return stored;
        }
    };

    class ReplayLedger final : public IGeometryLedger {
    public:
        std::unordered_set<PageKey>   keys;
        std::vector<ResidentPageView> pages;

        bool isResident(PageKey key) const override { return keys.count(key) != 0; }

        void collectResidentPages(std::vector<ResidentPageView>& out) const override {
            out = pages;
        }
    };

    std::string traceDirectory() {
        if (const char* fromEnv = std::getenv("DX12_GEOMETRY_TRACE_DIR")) return fromEnv;
#ifdef DX12_TEST_DATA_DIR
        return DX12_TEST_DATA_DIR;
#else
        return "tests/data";
#endif
    }

    // Loaded once. A trace is tens of megabytes and every test in the suite reads the
    // same one.
    const GeometryTrace* trace() {
        static GeometryTrace loaded;
        static bool          attempted = false;

        if (!attempted) {
            attempted = true;
            readGeometryTrace(traceDirectory() + "/big_scene.trace", loaded);
        }
        return loaded.frames.empty() ? nullptr : &loaded;
    }

    const GeometryTraceFrame* firstHoledFrame(const GeometryTrace& data) {
        for (const GeometryTraceFrame& frame : data.frames) {
            if (frame.drawHoleUnits != 0 && !frame.records.empty()) return &frame;
        }
        return nullptr;
    }

    // Rebuilds the cache exactly as the draw walk saw it: the same records, the same
    // stored runs, and the same subset of them still resolvable.
    void reconstruct(const GeometryTraceFrame& frame, MeshResolution& cache,
                     ReplayRunSource& source) {
        source.resolvable.clear();
        cache.clear();
        cache.setRunSource(&source);

        std::vector<ReleasedRun> released;

        for (const TraceRecord& record : frame.records) {
            PendingResolution pending;
            pending.macroIdx = record.macroIdx;
            pending.cx = record.cx; pending.cy = record.cy; pending.cz = record.cz;
            pending.lodMask      = static_cast<uint16_t>((1u << SVO_MAX_LODS) - 1u);
            pending.fallbackMask = record.fallbackMask;

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                const uint16_t bit = static_cast<uint16_t>(1u << lod);
                if ((record.storedMask & bit) == 0) continue;

                // The vertex count is not recorded per cascade and does not matter here:
                // the walk only ever asks whether a run is valid and resolvable.
                pending.lod[lod] = MeshRun{ 0u, 1u, 1u, record.macroIdx, lod };

                if (record.resolvedMask & bit) {
                    source.resolvable.insert(ReplayRunSource::slot(record.macroIdx, lod));
                }
            }

            released.clear();
            cache.publish(pending, released);
        }
    }

    MeshResolution::CoarseDrawGrid gridFor(const GeometryTrace& data,
                                           const GeometryTraceFrame& frame) {
        MeshResolution::CoarseDrawGrid grid;
        grid.gridX = data.gridX;
        grid.gridY = data.gridY;
        grid.gridZ = data.gridZ;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            grid.coarse[lod] = (frame.coarseMask & (1u << lod)) != 0;
        }
        return grid;
    }

}

#define REQUIRE_TRACE(name)                                                              \
    const GeometryTrace* name = trace();                                                 \
    if (!name) {                                                                         \
        GTEST_SKIP() << "No trace at " << traceDirectory() << "/big_scene.trace. "        \
                     << "Record one with: EditorApp --scene Big.scene --voxel-smooth "    \
                     << "--exit-after-frame 900 --render-list --no-feedback "             \
                     << "--trace-geometry <path>";                         \
    }

TEST(CacheReplayTest, TheTraceCarriesAHoledFrame) {
    REQUIRE_TRACE(data);

    EXPECT_GT(data->gridX, 0u);
    EXPECT_GT(data->frames.size(), 0u);

    const GeometryTraceFrame* holed = firstHoledFrame(*data);
    ASSERT_NE(holed, nullptr) << "the recorded run reported no draw hole on any frame";

    EXPECT_GT(holed->records.size(), 0u);
    EXPECT_GT(holed->drawHoleUnits, 0u);
}

// Replay half one. If the holes were a queue fault this is where it would show, and it
// does not: with the budget removed entirely the frame still asks for nothing, because
// every holed chunk is already resident as far as the ledger is concerned.
TEST(CacheReplayTest, AnInfiniteBudgetFrameNeverAsksForAHoledChunk) {
    REQUIRE_TRACE(data);

    const GeometryTraceFrame* holed = firstHoledFrame(*data);
    ASSERT_NE(holed, nullptr);

    ReplayLedger ledger;
    for (const TraceRecord& record : holed->records) {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((record.resolvedMask & (1u << lod)) == 0) continue;

            const PageKey key = makePageKey((int32_t)record.cx, (int32_t)record.cy,
                                            (int32_t)record.cz, lod);
            ledger.keys.insert(key);
            ledger.pages.push_back({ key, record.macroIdx, 0u, 0u });
        }
    }

    std::vector<NeededChunk> needed;
    needed.reserve(holed->needed.size());
    for (const auto& entry : holed->needed) {
        needed.push_back({ entry.key, entry.distSq, entry.guaranteed != 0 });
    }

    VirtualGeometryFrame frame;
    frame.phase1(needed, ledger);

    std::vector<uint32_t> freeSlots;
    freeSlots.reserve(4096);
    for (uint32_t i = 0; i < 4096u; ++i) freeSlots.push_back(i + 1u);

    frame.phase2(freeSlots, UINT32_MAX);

    EXPECT_NE(frame.stats().bound, MatchBound::Budget)
        << "with UINT32_MAX budget the match must never be budget-bound";

    std::unordered_set<PageKey> queued;
    for (const AdditionCandidate& candidate : frame.additions()) queued.insert(candidate.key);

    for (const TraceDrawHole& hole : holed->holes) {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if ((hole.storedMask & (1u << lod)) == 0) continue;

            const PageKey key = makePageKey((int32_t)hole.cx, (int32_t)hole.cy,
                                            (int32_t)hole.cz, lod);
            EXPECT_EQ(queued.count(key), 0u)
                << "chunk (" << hole.cx << "," << hole.cy << "," << hole.cz << ") L" << lod
                << " is a hole AND is queued -- that would make it a temporal fault";
        }
    }
}

// Replay half two, and the regression test the whole harness exists for. The trace was
// recorded BEFORE the group-split fix and every holed frame in it holed. Replaying that
// same recorded state -- the same records, the same camera, no device -- must now draw
// every one of them. A single hole here is the poisoned-group veto coming back.
TEST(CacheReplayTest, NoRecordedFrameHolesUnderTheCurrentDrawWalk) {
    REQUIRE_TRACE(data);

    MeshResolution  cache;
    ReplayRunSource source;

    uint32_t replayed = 0, recordedHoles = 0, stillHoled = 0;

    for (const GeometryTraceFrame& frame : data->frames) {
        if (frame.drawHoleUnits == 0 || frame.records.empty()) continue;

        ++replayed;
        recordedHoles += frame.drawHoleUnits;

        reconstruct(frame, cache, source);
        cache.buildDrawLists(frame.camVoxX, frame.camVoxY, frame.camVoxZ,
                             frame.lodMinDist, frame.lodMaxDist, 0.0f, gridFor(*data, frame));

        const uint32_t holes = cache.drawResolution().holeUnits;
        stillHoled += holes;

        EXPECT_EQ(holes, 0u)
            << "frame " << frame.frame << " recorded " << frame.drawHoleUnits
            << " hole(s) and still reports " << holes
            << " -- a record holding a resolvable run is being refused the screen";
    }

    ASSERT_GT(replayed, 0u) << "the trace carried no holed frame to replay";

    std::cout << "[ REPLAY   ] " << replayed << " holed frame(s), "
              << recordedHoles << " recorded hole(s) -> " << stillHoled << " under the fix" << std::endl;
}

// The fix trades detail for coverage: a group that cannot be split wholly draws at its own
// cascade instead of letting its members go finer. This pins the size of that trade so a
// later change to the split rule cannot quietly turn the whole world coarse.
TEST(CacheReplayTest, HoldingAGroupCoarseCostsBoundedDetail) {
    REQUIRE_TRACE(data);

    MeshResolution  cache;
    ReplayRunSource source;

    uint64_t exact = 0, coarser = 0;

    for (const GeometryTraceFrame& frame : data->frames) {
        if (frame.drawHoleUnits == 0 || frame.records.empty()) continue;

        reconstruct(frame, cache, source);
        cache.buildDrawLists(frame.camVoxX, frame.camVoxY, frame.camVoxZ,
                             frame.lodMinDist, frame.lodMaxDist, 0.0f, gridFor(*data, frame));

        exact   += cache.drawResolution().exactUnits;
        coarser += cache.drawResolution().coarserUnits;
    }

    const uint64_t total = exact + coarser;
    ASSERT_GT(total, 0u);

    const double coarseShare = 100.0 * (double)coarser / (double)total;
    std::cout << "[ REPLAY   ] drawn units: " << exact << " exact, " << coarser
              << " coarser than asked (" << coarseShare << "%)" << std::endl;

    EXPECT_LT(coarseShare, 60.0)
        << "more than 60% of drawn units are coarser than asked -- the split rule has "
        << "become too conservative to be worth the coverage";
}

// What the recorded holes WERE, kept as the description of the defect this suite guards
// against. Every one of them held geometry the pool still resolved -- not an eviction, not
// an allocation refusal, and not a resolveRun() failure.
TEST(CacheReplayTest, EveryRecordedHoleHeldARunThePoolStillResolved) {
    REQUIRE_TRACE(data);

    const GeometryTraceFrame* holed = firstHoledFrame(*data);
    ASSERT_NE(holed, nullptr);
    ASSERT_FALSE(holed->holes.empty());

    for (const TraceDrawHole& hole : holed->holes) {
        EXPECT_NE(hole.storedMask, 0u)
            << "macro " << hole.macroIdx << " has no run at any cascade";
        EXPECT_EQ(hole.resolvedMask, hole.storedMask)
            << "macro " << hole.macroIdx << " names a run the pool no longer holds";
    }
}

// ...and the mechanism, stated as arithmetic on the masks. Every cascade a hole holds
// geometry at is GROUPED and its group was marked needsFiner, so the grouped-cover path
// skipped it; and LOD0 -- the only cascade the own-run fallback can reach, because that
// loop breaks on and skips every coarse cascade -- is empty.
TEST(CacheReplayTest, EveryRecordedHoleWasAGroupedCascadeRefusal) {
    REQUIRE_TRACE(data);

    const GeometryTraceFrame* holed = firstHoledFrame(*data);
    ASSERT_NE(holed, nullptr);
    ASSERT_FALSE(holed->holes.empty());

    for (const TraceDrawHole& hole : holed->holes) {
        EXPECT_EQ(hole.storedMask & 1u, 0u)
            << "macro " << hole.macroIdx << " holds an L0 run, which the own-run fallback "
            << "would have drawn -- the mechanism would not apply";

        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            const uint16_t bit = static_cast<uint16_t>(1u << lod);
            if ((hole.storedMask & bit) == 0) continue;

            EXPECT_NE(hole.coarseMask & bit, 0)
                << "macro " << hole.macroIdx << " L" << lod << " is not grouped";
            EXPECT_NE(hole.needsFinerMask & bit, 0)
                << "macro " << hole.macroIdx << " L" << lod << " holds a run and its group "
                << "was NOT disqualified -- the grouped-cover path should have drawn it";
        }
    }
}

// --- The recorded camera pose (trace version 2) ---
//
// `camVox*` alone cannot drive a replay: it is a position with no orientation, so a camera
// restored from it looks wherever it happened to be looking. Version 2 records the pose,
// and the claim this section exists to hold is that the pose was derived in the EDITOR
// CAMERA's convention -- if the writer and the camera ever disagree about which way yaw
// turns, a replay flies the right route facing the wrong way and nothing says so.
//
// Recorded by `EditorApp --headless --exit-after-frame N --trace-geometry tests/data/pose.trace`.
// Absent, this skips, exactly as the big-scene fixture above does.

namespace {
    const GeometryTrace* poseTrace() {
        static GeometryTrace loaded;
        static bool          attempted = false;

        if (!attempted) {
            attempted = true;
            readGeometryTrace(traceDirectory() + "/pose.trace", loaded);
        }
        return loaded.frames.empty() ? nullptr : &loaded;
    }
}

#define REQUIRE_POSE_TRACE(name)                                                             \
    const GeometryTrace* name = poseTrace();                                                 \
    if (!name) {                                                                             \
        GTEST_SKIP() << "No trace at " << traceDirectory() << "/pose.trace. Record one with " \
                     << "EditorApp --headless --exit-after-frame 300 "                        \
                     << "--trace-geometry tests/data/pose.trace";                             \
    }

TEST(CacheReplayTest, ARecordedTraceCarriesACameraPose) {
    REQUIRE_POSE_TRACE(data);

    ASSERT_TRUE(data->frames.front().hasCamera)
        << "the recorder wrote a version-1 trace, so nothing can be flown from it";

    for (const GeometryTraceFrame& frame : data->frames) {
        const compute::svo::TraceCameraPose& pose = frame.camera;

        ASSERT_TRUE(std::isfinite(pose.eyeX) && std::isfinite(pose.eyeY)
                    && std::isfinite(pose.eyeZ)) << "frame " << frame.frame;
        ASSERT_TRUE(std::isfinite(pose.yaw) && std::isfinite(pose.pitch))
            << "frame " << frame.frame;

        EXPECT_GT(pose.fovY, 0.0f)      << "frame " << frame.frame;
        EXPECT_GT(pose.farPlane, pose.nearPlane) << "frame " << frame.frame;
        EXPECT_GT(pose.pivotDistance, 0.0f)      << "frame " << frame.frame;
    }
}

// A default-constructed pose is all zeroes and constant, which is exactly what a writer
// that forgot to fill it in produces -- and it would still pass every finiteness check.
TEST(CacheReplayTest, TheRecordedPoseActuallyFollowsTheCamera) {
    REQUIRE_POSE_TRACE(data);
    ASSERT_TRUE(data->frames.front().hasCamera);

    const compute::svo::TraceCameraPose& first = data->frames.front().camera;

    bool moved = false;
    for (const GeometryTraceFrame& frame : data->frames) {
        const compute::svo::TraceCameraPose& pose = frame.camera;
        if (std::fabs(pose.eyeX - first.eyeX) > 1.0f
            || std::fabs(pose.eyeY - first.eyeY) > 1.0f
            || std::fabs(pose.eyeZ - first.eyeZ) > 1.0f) {
            moved = true;
            break;
        }
    }

    EXPECT_TRUE(moved) << "every frame recorded the same eye over " << data->frames.size()
                       << " frames; the pose is not being filled in";
}

// The load-bearing one. Restore each recorded pose into the editor camera and re-derive
// yaw and pitch from the forward vector it produces: the two must agree, or the writer and
// the camera hold different conventions and a replay faces the wrong way.
TEST(CacheReplayTest, TheRecordedPoseRestoresIntoTheEditorCameraExactly) {
    REQUIRE_POSE_TRACE(data);
    ASSERT_TRUE(data->frames.front().hasCamera);

    editor::EditorCamera camera;
    camera.setViewportSize(1920, 1080);

    for (const GeometryTraceFrame& frame : data->frames) {
        const compute::svo::TraceCameraPose& pose = frame.camera;

        camera.setPose(DirectX::XMFLOAT3(pose.eyeX, pose.eyeY, pose.eyeZ),
                       pose.yaw, pose.pitch, pose.pivotDistance);
        camera.setLens(pose.fovY, pose.nearPlane, pose.farPlane);

        const DirectX::XMFLOAT3 eye = camera.getPosition();
        ASSERT_FLOAT_EQ(pose.eyeX, eye.x) << "frame " << frame.frame;
        ASSERT_FLOAT_EQ(pose.eyeY, eye.y) << "frame " << frame.frame;
        ASSERT_FLOAT_EQ(pose.eyeZ, eye.z) << "frame " << frame.frame;

        // getPivot() is what extractForCamera is handed as the look-at point, so this is
        // the vector the recorder derived yaw and pitch back out of.
        const DirectX::XMFLOAT3 pivot = camera.getPivot();

        const float dx = pivot.x - eye.x;
        const float dy = pivot.y - eye.y;
        const float dz = pivot.z - eye.z;
        const float length = std::sqrt(dx * dx + dy * dy + dz * dz);
        ASSERT_GT(length, 1e-4f) << "frame " << frame.frame;

        const float derivedPitch = -std::asin(std::clamp(dy / length, -1.0f, 1.0f));
        const float derivedYaw   = std::atan2(dx / length, dz / length);

        EXPECT_NEAR(pose.pitch, derivedPitch, 1e-3f) << "frame " << frame.frame;
        EXPECT_NEAR(pose.yaw,   derivedYaw,   1e-3f) << "frame " << frame.frame;

        EXPECT_NEAR(pose.pivotDistance, length, 1e-2f) << "frame " << frame.frame;
    }
}
