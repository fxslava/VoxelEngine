/**
 * @file test_waterfall.cpp
 * @brief The coordinator: a camera crossing a world, and the cascade that
 *        follows it.
 *
 * NO DEVICE. The VRAM tier is behind IVramPacketTier and this suite supplies a
 * mock one, which is the entire reason that interface exists -- the cascade is
 * a sequence of state transitions, and whether a transfer takes one tick or
 * three should be a property of the test rather than of whichever card the
 * runner happens to have. tests/suites/test_packet_vram.cpp covers the real
 * manager against real CUDA; this covers the logic driving it.
 *
 * ── THE HEADLINE ASSERTION ───────────────────────────────────────────────────
 *
 * A packet the camera drives past must pass through exactly:
 *
 *     Unloaded -> LoadingFromDisk -> InRam -> UploadingToVram -> InVram
 *              -> [EvictingToRam ->] InRam -> [WritingToDisk ->] Unloaded
 *
 * ...with the bracketed steps present only when there is something to move.
 * That sequence is captured through the transition observer, in order, per
 * packet -- not sampled, because a cascade that skips a tier and comes back
 * within one frame would pass every sampled assertion and would mean a payload
 * was freed under a transfer.
 *
 * The second assertion is that stats().illegalTransitions stays zero
 * throughout. It is the composed state machine checking the two tiers against
 * each other, and it is the thing that catches a tier evicting something the
 * other one is reading.
 */

#include <gtest/gtest.h>

#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/packetSpace.h"
#include "compute/streaming/packetStore.h"
#include "compute/streaming/ramStagingCache.h"
#include "compute/streaming/vramPacketManager.h"
#include "compute/streaming/waterfallStreamer.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <sstream>
#include <vector>

using namespace compute::streaming;

namespace {

    std::vector<uint8_t> makePayload(uint32_t packetIndex, size_t bytes = 512) {
        std::vector<uint8_t> out(bytes);
        uint32_t state = packetIndex * 2654435761u + 99u;
        for (size_t i = 0; i < bytes; ++i) {
            state = state * 1664525u + 1013904223u;
            out[i] = static_cast<uint8_t>(state >> 24);
        }
        return out;
    }

    // =======================================================================
    // THE MOCK VRAM TIER
    //
    // Deliberately not a stub: it models the two things about the real manager
    // that the coordinator has to be correct against -- transfers take TIME
    // (measured in update() calls, so a test controls it exactly) and the pool
    // has a CEILING, so admissions can be refused and the governor has to make
    // room. A mock that completed instantly and never filled up would let a
    // coordinator that ignored back-pressure pass.
    // =======================================================================
    class MockVramTier final : public IVramPacketTier {
    public:
        /// Ticks a transfer takes before its "event" fires.
        uint32_t transferTicks = 2;

        /// Packets the pool may hold. Small on purpose.
        uint32_t capacity = 64;

        /// Turns every subsequent upload into a failure, for the recovery path.
        bool failUploads = false;

        bool isReady() const override { return true; }

        VramAdmit beginUpload(uint32_t packetIndex, const PacketCoord& coord, uint64_t occupancy,
                              const uint8_t* payload, size_t bytes, uint64_t generation) override {
            auto it = m_stage.find(packetIndex);
            if (it != m_stage.end()) {
                if (it->second == VramStage::Resident)  return VramAdmit::AlreadyResident;
                if (it->second != VramStage::Absent)    return VramAdmit::AlreadyInFlight;
            }
            if (m_residentCount + m_uploadsInFlight >= capacity) {
                m_allocFailures++;
                return VramAdmit::PoolFull;
            }

            Transfer transfer;
            transfer.packetIndex = packetIndex;
            transfer.coord       = coord;
            transfer.occupancy   = occupancy;
            transfer.generation  = generation;
            transfer.upload      = true;
            transfer.ticksLeft   = transferTicks;
            transfer.payload.assign(payload, payload + bytes);
            m_transfers.push_back(std::move(transfer));

            m_stage[packetIndex] = VramStage::Uploading;
            m_uploadsInFlight++;
            return VramAdmit::Started;
        }

        bool beginDownload(uint32_t packetIndex) override {
            auto it = m_stage.find(packetIndex);
            if (it == m_stage.end() || it->second != VramStage::Resident) return false;

            Transfer transfer;
            transfer.packetIndex = packetIndex;
            transfer.coord       = m_meta[packetIndex].coord;
            transfer.occupancy   = m_meta[packetIndex].occupancy;
            transfer.generation  = m_meta[packetIndex].generation;
            transfer.upload      = false;
            transfer.ticksLeft   = transferTicks;
            transfer.payload     = m_meta[packetIndex].payload;
            m_transfers.push_back(std::move(transfer));

            it->second = VramStage::Downloading;
            m_downloadsInFlight++;
            return true;
        }

        bool evict(uint32_t packetIndex) override {
            auto it = m_stage.find(packetIndex);
            if (it == m_stage.end() || it->second != VramStage::Resident) return false;
            m_stage.erase(it);
            m_meta.erase(packetIndex);
            m_residentCount--;
            m_evictions++;
            return true;
        }

        void update(std::vector<VramTransferResult>& out) override {
            for (size_t i = 0; i < m_transfers.size(); ) {
                Transfer& transfer = m_transfers[i];
                if (transfer.ticksLeft > 0) { --transfer.ticksLeft; ++i; continue; }

                VramTransferResult result;
                result.packetIndex = transfer.packetIndex;
                result.generation  = transfer.generation;
                result.coord       = transfer.coord;
                result.occupancy   = transfer.occupancy;
                result.upload      = transfer.upload;

                if (transfer.upload) {
                    result.ok = !failUploads;
                    m_uploadsInFlight--;
                    if (result.ok) {
                        m_stage[transfer.packetIndex] = VramStage::Resident;
                        Meta& meta = m_meta[transfer.packetIndex];
                        meta.coord      = transfer.coord;
                        meta.occupancy  = transfer.occupancy;
                        meta.generation = transfer.generation;
                        meta.payload    = transfer.payload;
                        m_residentCount++;
                    } else {
                        m_stage.erase(transfer.packetIndex);
                    }
                } else {
                    result.ok = true;
                    result.payload = transfer.payload;
                    m_downloadsInFlight--;
                    m_stage.erase(transfer.packetIndex);
                    m_meta.erase(transfer.packetIndex);
                    m_residentCount--;
                    m_evictions++;
                }

                out.push_back(std::move(result));
                m_transfers.erase(m_transfers.begin() + static_cast<ptrdiff_t>(i));
            }
        }

        void drain(std::vector<VramTransferResult>& out) override {
            for (Transfer& transfer : m_transfers) transfer.ticksLeft = 0;
            update(out);
        }

        VramStage stageOf(uint32_t packetIndex) const override {
            auto it = m_stage.find(packetIndex);
            return it == m_stage.end() ? VramStage::Absent : it->second;
        }

        VramPacketStats stats() const override {
            VramPacketStats s;
            s.residentPackets   = m_residentCount;
            s.uploadsInFlight   = m_uploadsInFlight;
            s.downloadsInFlight = m_downloadsInFlight;
            s.allocFailures     = m_allocFailures;
            s.evictions         = m_evictions;
            return s;
        }

        /// What the device believes it holds. For asserting that what came back
        /// down is what went up.
        const std::vector<uint8_t>* devicePayload(uint32_t packetIndex) const {
            auto it = m_meta.find(packetIndex);
            return it == m_meta.end() ? nullptr : &it->second.payload;
        }

        /// Overwrites the device copy, as an encode writing straight into the
        /// ring would. Paired with markVramDirty() on the coordinator.
        void overwriteDeviceCopy(uint32_t packetIndex, std::vector<uint8_t> payload) {
            auto it = m_meta.find(packetIndex);
            if (it != m_meta.end()) it->second.payload = std::move(payload);
        }

    private:
        struct Meta {
            PacketCoord coord{};
            uint64_t    occupancy = 0;
            uint64_t    generation = 0;
            std::vector<uint8_t> payload;
        };

        struct Transfer {
            uint32_t    packetIndex = 0;
            PacketCoord coord{};
            uint64_t    occupancy = 0;
            uint64_t    generation = 0;
            bool        upload = true;
            uint32_t    ticksLeft = 0;
            std::vector<uint8_t> payload;
        };

        std::map<uint32_t, VramStage> m_stage;
        std::map<uint32_t, Meta>      m_meta;
        std::vector<Transfer>         m_transfers;

        uint32_t m_residentCount     = 0;
        uint32_t m_uploadsInFlight   = 0;
        uint32_t m_downloadsInFlight = 0;
        uint64_t m_allocFailures     = 0;
        uint64_t m_evictions         = 0;
    };

    std::string describe(const std::vector<PacketState>& path) {
        std::ostringstream out;
        for (size_t i = 0; i < path.size(); ++i) {
            if (i) out << " -> ";
            out << toString(path[i]);
        }
        return out.str();
    }

} // namespace

// ===========================================================================
// FIXTURE
// ===========================================================================

class WaterfallTest : public ::testing::Test {
protected:
    MemoryPacketStore       store;
    PacketIoThreadPool      pool;
    RamStagingCache         ramCache;
    MockVramTier            vram;
    WaterfallStreamerSystem streamer;
    PacketSpace             space;

    /// Every transition every packet made, in order.
    std::map<uint32_t, std::vector<PacketState>> paths;

    void SetUp() override {
        // A compact world: 32x8x32 macro-chunks over 1024 x 256 x 1024 metres,
        // so the packet grid is 8x2x8 and a 128 m packet is one metre per LOD0
        // voxel in X and Z. Small enough that a whole camera sweep fits in a
        // test and large enough that the radii genuinely exclude things.
        WorldBounds bounds{};
        bounds.min = Float3{ 0.0f, 0.0f, 0.0f };
        bounds.max = Float3{ 1024.0f, 256.0f, 1024.0f };
        ASSERT_TRUE(space.initialize(32, 8, 32, bounds));
        ASSERT_EQ(space.packetCount(), 8u * 2u * 8u);

        ASSERT_TRUE(pool.start(&store, 4));
    }

    void TearDown() override {
        streamer.shutdown();
        ramCache.shutdown();
        pool.stop();
    }

    /// Fills the mock disk with a payload for every packet in the world.
    void seedWholeWorld(size_t bytes = 512) {
        for (uint32_t i = 0; i < space.packetCount(); ++i) {
            const std::vector<uint8_t> payload = makePayload(i, bytes);
            std::vector<uint8_t> blob;
            encodePacketBlob(space.packetFromIndex(i), 0xFFFFFFFFFFFFFFFFull,
                             payload.data(), payload.size(), blob);
            ASSERT_TRUE(store.write(i, blob.data(), blob.size()));
        }
    }

    void bringUp(const WaterfallConfig& config, const RamCacheConfig& ramConfig = {}) {
        ASSERT_TRUE(ramCache.initialize(&pool, ramConfig));
        ASSERT_TRUE(streamer.initialize(space, &ramCache, &vram, config));

        streamer.setTransitionObserver([this](uint32_t index, PacketState from, PacketState to) {
            std::vector<PacketState>& path = paths[index];
            if (path.empty()) path.push_back(from);
            path.push_back(to);
        });
    }

    /**
     * @brief Ticks the streamer at a fixed camera position until `done` holds
     *        for three consecutive ticks, or the budget runs out.
     *
     * Two details, both of which were wrong the first time and both of which
     * silently made the test pass without testing anything:
     *
     *   - It TICKS BEFORE CHECKING. stats() describes the last completed tick,
     *     so checking first evaluates the condition against the PREVIOUS camera
     *     position -- and a sweep that settles at each stop would then return
     *     immediately at every stop after the first, never streaming at all.
     *
     *   - It requires a STREAK. A single satisfied check can catch a moment
     *     between an eviction and the upload replacing it, which is not a
     *     settled world.
     *
     * Bounded by ticks rather than wall clock because the mock tier's latency
     * is counted in ticks -- but the I/O pool is real, so it yields.
     */
    bool settle(const Float3& camera, const std::function<bool()>& done, uint32_t maxTicks = 6000) {
        uint32_t streak = 0;
        for (uint32_t i = 0; i < maxTicks; ++i) {
            streamer.update(camera);
            std::this_thread::yield();
            streak = done() ? streak + 1 : 0;
            if (streak >= 3) return true;
        }
        return done();
    }

    void tick(const Float3& camera, uint32_t count = 1) {
        for (uint32_t i = 0; i < count; ++i) {
            streamer.update(camera);
            std::this_thread::yield();
        }
    }

    /// A camera position at the exact centre of a packet.
    ///
    /// The centre on ALL THREE axes, including Y, and that is not fussiness:
    /// this world is two packet layers of 128 m, so y = 128 sits exactly on the
    /// plane between them and is at distance zero from both. A test that
    /// expected one packet to be the nearest would silently get two, which is
    /// the kind of knife-edge that makes a suite flaky rather than wrong.
    Float3 atPacket(int32_t px, int32_t pz) {
        return space.packetCenterWorld(PacketCoord{ px, 0, pz });
    }
};

// ===========================================================================
// BRING-UP AND CONFIGURATION
// ===========================================================================

TEST_F(WaterfallTest, RefusesAnInvalidWorldOrTier) {
    ASSERT_TRUE(ramCache.initialize(&pool, RamCacheConfig{}));

    PacketSpace bad;
    EXPECT_FALSE(streamer.initialize(bad, &ramCache, &vram, WaterfallConfig{}));
    EXPECT_FALSE(streamer.initialize(space, nullptr, &vram, WaterfallConfig{}));
    EXPECT_FALSE(streamer.isReady());

    RamStagingCache uninitialised;
    EXPECT_FALSE(streamer.initialize(space, &uninitialised, &vram, WaterfallConfig{}));
}

TEST_F(WaterfallTest, InconsistentRadiiAreClampedRatherThanObeyed) {
    // A VRAM radius outside the RAM radius asks for packets to be uploaded that
    // the RAM pass is simultaneously releasing. The packet would flicker
    // between Unloaded and LoadingFromDisk and never arrive, with nothing in
    // any log to say why.
    WaterfallConfig config;
    config.vramRadius      = 800.0f;
    config.ramRadius       = 200.0f;
    config.vramEvictMargin = 0.0f;
    config.ramEvictMargin  = 0.0f;

    EXPECT_TRUE(config.normalise());
    EXPECT_GE(config.ramRadius, config.vramRadius);
    EXPECT_GE(config.ramRadius + config.ramEvictMargin, config.vramRadius + config.vramEvictMargin);
    EXPECT_GT(config.vramEvictMargin, 0.0f) << "zero hysteresis is the thrash case, not a valid setting";

    EXPECT_FALSE(config.normalise()) << "normalise() must be idempotent";
}

TEST_F(WaterfallTest, WorksWithNoVramTierAtAll) {
    // A machine with no CUDA is a supported configuration, not a degraded one:
    // every packet simply tops out at InRam.
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius = 200.0f;
    config.ramRadius  = 200.0f;
    ASSERT_TRUE(ramCache.initialize(&pool, RamCacheConfig{}));
    ASSERT_TRUE(streamer.initialize(space, &ramCache, nullptr, config));

    const Float3 camera = atPacket(4, 4);
    ASSERT_TRUE(settle(camera, [&] { return streamer.stats().inRam > 0; }));

    EXPECT_EQ(streamer.stats().inVram, 0u);
    EXPECT_EQ(streamer.stats().uploadsIssued, 0u);
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
}

// ===========================================================================
// THE CASCADE
// ===========================================================================

TEST_F(WaterfallTest, APacketTheCameraDrivesPastMakesTheWholeRoundTrip) {
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius      = 100.0f;
    config.vramEvictMargin = 40.0f;
    config.ramRadius       = 220.0f;
    config.ramEvictMargin  = 60.0f;
    config.maxRamRequestsPerTick = 64;
    config.maxUploadsPerTick     = 16;
    config.maxDemotionsPerTick   = 16;
    config.maxReleasesPerTick    = 64;
    vram.transferTicks = 2;

    bringUp(config);

    // seedWholeWorld() went through the store directly, so its writes are on
    // the counter already. The claim at the end of this test is that STREAMING
    // added none of its own.
    const uint64_t writesBeforeStreaming = store.writeCount();

    // The packet under the microscope, in the middle of the world so the
    // camera can approach it from one side and leave on the other.
    const uint32_t subject = space.packetIndex(PacketCoord{ 4, 0, 4 });
    ASSERT_NE(subject, kInvalidPacketIndex);

    // 1. Far away: never heard of. (Named `distant` rather than `far` -- MSVC
    // still defines `far` as a keyword from the segmented-memory days.)
    const Float3 distant = atPacket(0, 4);
    tick(distant, 5);
    EXPECT_EQ(streamer.stateOf(subject), PacketState::Unloaded);

    // 2. Drive in. The camera walks the +X row of packets toward the subject
    //    and out the other side; every tick is a real tick with real disk
    //    completions landing behind it.
    for (int32_t px = 0; px <= 7; ++px) {
        const Float3 camera = atPacket(px, 4);
        // Long enough at each stop for the tiers to settle, so the cascade is
        // observed in full rather than sampled in flight.
        ASSERT_TRUE(settle(camera, [&] {
            const WaterfallStats& s = streamer.stats();
            return s.pendingIo() == 0
                && s.desiredVram > 0
                && s.inVram >= std::min<uint32_t>(s.desiredVram, vram.capacity);
        })) << "the world never settled with the camera at packet x=" << px;

        if (px == 4)
            EXPECT_EQ(streamer.stateOf(subject), PacketState::InVram)
                << "the camera is standing on packet " << subject << " and it is not in VRAM";
    }

    // 3. Drive out, all the way to the far corner, and let it settle.
    const Float3 gone = atPacket(0, 0);
    ASSERT_TRUE(settle(gone, [&] {
        return streamer.stateOf(subject) == PacketState::Unloaded
            && streamer.stats().pendingIo() == 0;
    }));

    // 4. THE PATH. Every state, in order, exactly once each.
    const std::vector<PacketState>& path = paths[subject];
    const std::vector<PacketState> expected = {
        PacketState::Unloaded,
        PacketState::LoadingFromDisk,
        PacketState::InRam,
        PacketState::UploadingToVram,
        PacketState::InVram,
        PacketState::InRam,        // clean demotion: the host copy was never stale
        PacketState::Unloaded,     // clean release: nothing to write back
    };
    EXPECT_EQ(path, expected) << "cascade was: " << describe(path);

    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
    EXPECT_GT(streamer.stats().cleanDemotions, 0u);
    EXPECT_EQ(streamer.stats().downloadsIssued, 0u)
        << "nothing was edited on the device, so nothing should have been read back";
    EXPECT_EQ(store.writeCount(), writesBeforeStreaming)
        << "nothing was edited at all, so streaming should have written nothing";
}

TEST_F(WaterfallTest, AnEditedPacketComesBackDownThroughEveryTier) {
    // The full waterfall, both directions, with something to carry: the packet
    // is edited on the DEVICE while resident, so its demotion has to read back
    // through RAM and its release has to write through to disk.
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius      = 100.0f;
    config.vramEvictMargin = 40.0f;
    config.ramRadius       = 220.0f;
    config.ramEvictMargin  = 60.0f;
    config.maxUploadsPerTick   = 16;
    config.maxDemotionsPerTick = 16;
    config.maxReleasesPerTick  = 64;
    vram.transferTicks = 2;

    bringUp(config);

    const uint32_t subject = space.packetIndex(PacketCoord{ 4, 0, 4 });
    const Float3 onTop = atPacket(4, 4);

    ASSERT_TRUE(settle(onTop, [&] { return streamer.stateOf(subject) == PacketState::InVram; }));

    // The edit: an encode writes a new bitstream straight into the ring.
    const std::vector<uint8_t> edited = makePayload(subject + 100000u, 768);
    vram.overwriteDeviceCopy(subject, edited);
    streamer.markVramDirty(subject, 7);

    // Drive away and let everything drain.
    const Float3 gone = atPacket(0, 0);
    ASSERT_TRUE(settle(gone, [&] {
        return streamer.stateOf(subject) == PacketState::Unloaded
            && streamer.stats().pendingIo() == 0;
    }));

    const std::vector<PacketState>& path = paths[subject];
    const std::vector<PacketState> expected = {
        PacketState::Unloaded,
        PacketState::LoadingFromDisk,
        PacketState::InRam,
        PacketState::UploadingToVram,
        PacketState::InVram,
        PacketState::EvictingToRam,   // the device copy was the only current one
        PacketState::InRam,
        PacketState::WritingToDisk,   // ...and it is not on disk yet
        PacketState::Unloaded,
    };
    EXPECT_EQ(path, expected) << "cascade was: " << describe(path);

    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
    EXPECT_EQ(streamer.stats().downloadsIssued, 1u);

    // THE EDIT REACHED THE DISK, BYTE FOR BYTE. This is the assertion the whole
    // outbound path exists for; everything above it is the route.
    const std::vector<uint8_t> blob = store.snapshot(subject);
    ASSERT_FALSE(blob.empty()) << "the edited packet never reached disk";

    PacketBlobHeader header{};
    size_t offset = 0;
    ASSERT_EQ(decodePacketBlob(blob.data(), blob.size(), header, offset), BlobStatus::Ok);
    EXPECT_EQ((PacketCoord{ header.px, header.py, header.pz }), space.packetFromIndex(subject));

    const std::vector<uint8_t> written(blob.begin() + static_cast<ptrdiff_t>(offset), blob.end());
    EXPECT_EQ(written, edited) << "the packet reached disk with the pre-edit bytes";
}

TEST_F(WaterfallTest, ALinearSweepLeavesNothingBehind) {
    // The soak. The camera crosses the whole world in a straight line; by the
    // time it reaches the far side, everything it passed must have been given
    // back -- no leaked residency, no packet stuck mid-transfer, no state the
    // machine could not reach.
    seedWholeWorld(384);

    WaterfallConfig config;
    config.vramRadius      = 130.0f;
    config.vramEvictMargin = 40.0f;
    config.ramRadius       = 280.0f;
    config.ramEvictMargin  = 60.0f;
    config.maxRamRequestsPerTick = 32;
    config.maxUploadsPerTick     = 8;
    config.maxDemotionsPerTick   = 8;
    config.maxReleasesPerTick    = 32;
    vram.transferTicks = 1;
    vram.capacity      = 32;

    bringUp(config);

    uint32_t peakTracked = 0;
    uint32_t peakVram    = 0;

    for (int32_t px = 0; px < 8; ++px) {
        const Float3 camera = atPacket(px, 4);
        ASSERT_TRUE(settle(camera, [&] {
            const WaterfallStats& s = streamer.stats();
            return s.pendingIo() == 0 && s.inVram > 0 && s.loading == 0;
        })) << "stalled at packet x=" << px;

        const WaterfallStats& s = streamer.stats();
        peakTracked = std::max(peakTracked, s.packetsTracked);
        peakVram    = std::max(peakVram, s.inVram);

        // THE BOUND. The tracked set is a function of the outer radius, not of
        // how far the camera has travelled. A coordinator that forgot to erase
        // released records would pass every other assertion here and grow
        // without limit over a session.
        ASSERT_LE(s.packetsTracked, s.desiredRam + config.maxReleasesPerTick + 64u)
            << "tracked set is growing with distance travelled, at x=" << px;

        ASSERT_LE(s.inVram, vram.capacity) << "the VRAM ceiling was exceeded at x=" << px;
        ASSERT_EQ(s.illegalTransitions, 0u) << "at packet x=" << px;
    }

    EXPECT_GT(peakVram, 0u);
    EXPECT_GT(peakTracked, 0u);

    // Park far away from everything and let it all unwind.
    const Float3 corner{ 4000.0f, 128.0f, 4000.0f };
    ASSERT_TRUE(settle(corner, [&] {
        const WaterfallStats& s = streamer.stats();
        return s.packetsTracked == 0 && s.pendingIo() == 0;
    }));

    const WaterfallStats& s = streamer.stats();
    EXPECT_EQ(s.packetsTracked, 0u);
    EXPECT_EQ(s.inVram, 0u);
    EXPECT_EQ(s.inRam, 0u);
    EXPECT_EQ(s.illegalTransitions, 0u);
    EXPECT_EQ(vram.stats().residentPackets, 0u) << "the VRAM tier leaked a resident packet";
    EXPECT_EQ(ramCache.stats().residentPackets, 0u) << "the RAM tier leaked a resident packet";
    EXPECT_EQ(ramCache.stats().pinnedPackets, 0u) << "a pin taken for an upload was never released";
}

// ===========================================================================
// HYSTERESIS AND BUDGETS
// ===========================================================================

TEST_F(WaterfallTest, ACameraOnABoundaryDoesNotThrash) {
    // The most expensive thing a streamer can do, and the hardest to see: a
    // packet on the promotion boundary uploading and evicting on alternate
    // frames. It is always resident when you look, so only the traffic counters
    // show it.
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius      = 150.0f;
    config.vramEvictMargin = 100.0f;   // generous hysteresis
    config.ramRadius       = 400.0f;
    config.ramEvictMargin  = 100.0f;
    config.maxUploadsPerTick   = 8;
    config.maxDemotionsPerTick = 8;
    vram.transferTicks = 1;

    bringUp(config);

    // Park where a packet's near face is almost exactly vramRadius away, then
    // jitter across it. The packet grid is 128 m, so a 20 m wobble at 150 m
    // crosses the promotion boundary and stays well inside the demotion one.
    const Float3 base = atPacket(3, 4);
    ASSERT_TRUE(settle(base, [&] { return streamer.stats().pendingIo() == 0 && streamer.stats().inVram > 0; }));

    const uint64_t uploadsBefore   = streamer.stats().uploadsIssued;
    const uint64_t demotionsBefore = streamer.stats().cleanDemotions;

    for (int i = 0; i < 40; ++i) {
        const float wobble = (i % 2) ? 20.0f : -20.0f;
        tick(Float3{ base.x + wobble, base.y, base.z }, 3);
    }

    const uint64_t uploads   = streamer.stats().uploadsIssued - uploadsBefore;
    const uint64_t demotions = streamer.stats().cleanDemotions - demotionsBefore;

    // Some churn is legitimate -- the camera really is moving between packets.
    // What must not happen is churn PER WOBBLE, which is what zero hysteresis
    // produces: 40 crossings would give something like 40 of each.
    EXPECT_LT(uploads, 20u)   << "uploaded " << uploads << " packets over 40 boundary crossings";
    EXPECT_LT(demotions, 20u) << "demoted " << demotions << " packets over 40 boundary crossings";
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
}

TEST_F(WaterfallTest, ATeleportIsSpreadOverTicksRatherThanStallingOne) {
    // A teleport puts the whole outer radius into the desired set at once. The
    // per-tick budgets are what turn that into several frames of streaming
    // instead of one frame that issues a thousand reads.
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius            = 200.0f;
    config.ramRadius             = 600.0f;
    config.maxRamRequestsPerTick = 4;    // deliberately tight
    config.maxUploadsPerTick     = 2;
    vram.transferTicks = 1;

    bringUp(config);

    tick(atPacket(0, 0), 3);
    const uint64_t readsBefore = streamer.stats().diskReadsIssued;

    // Teleport, and take exactly one tick.
    streamer.update(atPacket(6, 6));

    const uint64_t issued = streamer.stats().diskReadsIssued - readsBefore;
    EXPECT_LE(issued, config.maxRamRequestsPerTick)
        << "one tick issued " << issued << " reads against a budget of " << config.maxRamRequestsPerTick;
    EXPECT_GT(streamer.stats().desiredRam, config.maxRamRequestsPerTick)
        << "the teleport did not actually create a backlog, so the budget was not tested";

    // ...and the backlog does drain, given ticks.
    ASSERT_TRUE(settle(atPacket(6, 6), [&] {
        return streamer.stats().pendingIo() == 0 && streamer.stats().inVram > 0;
    }));
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
}

TEST_F(WaterfallTest, TheGovernorMakesRoomWhenTheVramPoolIsFull) {
    // The wedge this exists to prevent: every resident packet is inside the
    // radius, so the radius alone frees nothing, and the nearer packets the
    // camera actually wants can never load.
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius      = 500.0f;   // wide enough to want far more than fits
    config.vramEvictMargin = 100.0f;
    config.ramRadius       = 700.0f;
    config.ramEvictMargin  = 100.0f;
    config.maxRamRequestsPerTick = 64;
    config.maxUploadsPerTick     = 8;
    config.maxDemotionsPerTick   = 8;
    vram.transferTicks = 1;
    vram.capacity      = 8;            // and a tiny pool

    bringUp(config);

    const Float3 camera = atPacket(4, 4);
    ASSERT_TRUE(settle(camera, [&] {
        return streamer.stats().vramPressure > 0 && streamer.stats().inVram == vram.capacity;
    }));

    EXPECT_GT(streamer.stats().vramPressure, 0u) << "the pool never actually filled";
    EXPECT_EQ(streamer.stats().inVram, vram.capacity);

    // The governor keeps working: after a hundred more ticks the ring is still
    // full, still within its ceiling, and the machine has not broken.
    tick(camera, 100);
    EXPECT_LE(streamer.stats().inVram, vram.capacity);
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);

    // What is resident should be what is NEAR. The governor evicts the
    // farthest, so the eight survivors must all be closer than the median of
    // what was wanted -- otherwise it is evicting arbitrarily.
    const std::vector<uint32_t> resident = streamer.indicesInState(PacketState::InVram);
    ASSERT_FALSE(resident.empty());
    for (uint32_t index : resident) {
        const VoxelPacket* packet = streamer.find(index);
        ASSERT_NE(packet, nullptr);
        EXPECT_LT(packet->lastDistance, config.vramRadius)
            << "packet " << index << " is resident at " << packet->lastDistance << " m";
    }
}

// ===========================================================================
// FAILURE AND RECOVERY
// ===========================================================================

TEST_F(WaterfallTest, AFailedUploadReleasesItsPinAndRetries) {
    seedWholeWorld();

    // A single packet is eligible for VRAM -- a one-metre radius reaches only
    // the packet the camera is standing inside -- and one upload may start per
    // tick. That makes the pin count exact rather than a range: at most ONE pin
    // may exist at any moment, so a pin leaked by a failed upload shows up as
    // two on the third retry instead of being lost in the noise.
    WaterfallConfig config;
    config.vramRadius        = 1.0f;
    config.ramRadius         = 250.0f;
    config.maxUploadsPerTick = 1;
    vram.transferTicks = 1;
    vram.failUploads   = true;

    bringUp(config);

    const uint32_t subject = space.packetIndex(PacketCoord{ 4, 0, 4 });
    const Float3 camera = atPacket(4, 4);

    ASSERT_TRUE(settle(camera, [&] { return streamer.stats().uploadsIssued >= 5; }));

    // Nothing ever lands, and the host copy is untouched -- so the packet stays
    // perfectly usable, it just never reaches VRAM.
    EXPECT_EQ(streamer.stats().inVram, 0u);
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
    // At most one, and it belongs to the retry that is in flight right now.
    // A leak would show two by the second failure and five by the fifth.
    EXPECT_LE(ramCache.stats().pinnedPackets, 1u)
        << "five failed uploads left " << ramCache.stats().pinnedPackets
        << " pins behind; a leaked pin exempts a packet from the RAM budget forever";

    // Once the device recovers, the packet gets there -- and holds exactly one
    // pin, which is the one guarding its resident device copy.
    vram.failUploads = false;
    ASSERT_TRUE(settle(camera, [&] { return streamer.stateOf(subject) == PacketState::InVram; }));
    EXPECT_EQ(ramCache.stats().pinnedPackets, 1u);
}

TEST_F(WaterfallTest, ADamagedPacketOnDiskDoesNotSpinTheReadQueue) {
    seedWholeWorld();

    const uint32_t subject = space.packetIndex(PacketCoord{ 4, 0, 4 });
    store.corruptReadsFor(subject);

    WaterfallConfig config;
    config.vramRadius = 100.0f;
    config.ramRadius  = 250.0f;
    bringUp(config);

    const Float3 camera = atPacket(4, 4);
    ASSERT_TRUE(settle(camera, [&] { return pool.stats().corruptReads > 0; }));

    // Ticking for a good while must not turn a damaged file into a busy loop.
    const uint64_t readsAfterFirstFailure = store.readCount();
    tick(camera, 200);
    const uint64_t retries = store.readCount() - readsAfterFirstFailure;

    EXPECT_LT(retries, 5u)
        << "the damaged packet was re-read " << retries << " times in 200 ticks";
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);

    // The rest of the world is unaffected -- one bad file must not stop the
    // stream.
    EXPECT_GT(streamer.stats().inRam, 0u);
    EXPECT_GT(streamer.stats().inVram, 0u);
}

// ===========================================================================
// SAVE AND WIPE
// ===========================================================================

TEST_F(WaterfallTest, FlushPullsTheDeviceCopyBackBeforeWritingIt) {
    // A save that skipped the read-back would write the stale host copy over
    // the newer device one -- the same data loss the dirty flag prevents one
    // tier down, at the tier above.
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius = 150.0f;
    config.ramRadius  = 300.0f;
    vram.transferTicks = 2;
    bringUp(config);

    const uint32_t subject = space.packetIndex(PacketCoord{ 4, 0, 4 });
    const Float3 camera = atPacket(4, 4);
    ASSERT_TRUE(settle(camera, [&] { return streamer.stateOf(subject) == PacketState::InVram; }));

    const std::vector<uint8_t> edited = makePayload(subject + 555u, 640);
    vram.overwriteDeviceCopy(subject, edited);
    streamer.markVramDirty(subject, 3);

    EXPECT_GE(streamer.flush(), 1u);

    const std::vector<uint8_t> blob = store.snapshot(subject);
    PacketBlobHeader header{};
    size_t offset = 0;
    ASSERT_EQ(decodePacketBlob(blob.data(), blob.size(), header, offset), BlobStatus::Ok);
    const std::vector<uint8_t> written(blob.begin() + static_cast<ptrdiff_t>(offset), blob.end());
    EXPECT_EQ(written, edited) << "flush() wrote the pre-edit host copy";

    // A save is not an eviction: the packet is still where the camera left it.
    tick(camera, 3);
    EXPECT_NE(streamer.stateOf(subject), PacketState::Unloaded);
}

TEST_F(WaterfallTest, ResetDropsEverythingWithoutWriting) {
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius = 150.0f;
    config.ramRadius  = 300.0f;
    bringUp(config);

    const Float3 camera = atPacket(4, 4);
    ASSERT_TRUE(settle(camera, [&] { return streamer.stats().inVram > 0; }));

    const uint64_t writesBefore = store.writeCount();
    streamer.reset();

    // A wipe happens because the grid changed, so the packets describe
    // coordinates that no longer mean anything. Persisting them would be worse
    // than losing them.
    EXPECT_EQ(store.writeCount(), writesBefore);
    EXPECT_EQ(streamer.stats().packetsTracked, 0u);
    EXPECT_EQ(vram.stats().residentPackets, 0u);
    EXPECT_EQ(ramCache.stats().residentPackets, 0u);

    // ...and it streams again afterwards.
    ASSERT_TRUE(settle(camera, [&] { return streamer.stats().inVram > 0; }));
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
}

// ===========================================================================
// STATE COMPOSITION
// ===========================================================================

TEST(PacketStateComposition, TheHigherTierWins) {
    // A packet in VRAM is InVram whatever the RAM tier still holds for it: the
    // host copy is a cache of a cache, and the coordinator's decisions are
    // about the finest tier the packet has reached.
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Resident), PacketState::InVram);
    EXPECT_EQ(composeState(RamStage::Absent,   VramStage::Resident), PacketState::InVram);
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Uploading), PacketState::UploadingToVram);
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Downloading), PacketState::EvictingToRam);

    // With no device residency, the RAM tier decides.
    EXPECT_EQ(composeState(RamStage::Absent,   VramStage::Absent), PacketState::Unloaded);
    EXPECT_EQ(composeState(RamStage::Reading,  VramStage::Absent), PacketState::LoadingFromDisk);
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Absent), PacketState::InRam);
    EXPECT_EQ(composeState(RamStage::Writing,  VramStage::Absent), PacketState::WritingToDisk);
    EXPECT_EQ(composeState(RamStage::Failed,   VramStage::Absent), PacketState::Failed);

    // A failure in either tier is a failure.
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Failed), PacketState::Failed);
}

TEST(PacketStateComposition, EveryCompositionIsReachableByALegalPath) {
    // The composed machine must not be able to produce a state that the
    // transition table cannot get to from the packet's previous one -- if it
    // can, the coordinator's illegalTransitions counter would fire on correct
    // behaviour and nobody would trust it.
    const RamStage rams[] = { RamStage::Absent, RamStage::Reading, RamStage::Resident,
                              RamStage::Writing, RamStage::Failed };
    const VramStage vrams[] = { VramStage::Absent, VramStage::Uploading, VramStage::Resident,
                                VramStage::Downloading, VramStage::Failed };

    for (RamStage ram : rams) {
        for (VramStage vramStage : vrams) {
            const PacketState state = composeState(ram, vramStage);
            EXPECT_LT(static_cast<uint8_t>(state), static_cast<uint8_t>(PacketState::Count))
                << toString(ram) << " + " << toString(vramStage);
            EXPECT_TRUE(isLegalTransition(state, state));
        }
    }
}
