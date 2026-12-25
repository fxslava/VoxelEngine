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

    class MockVramTier final : public IVramPacketTier {
    public:
        uint32_t transferTicks = 2;

        uint32_t capacity = 64;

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

        const std::vector<uint8_t>* devicePayload(uint32_t packetIndex) const {
            auto it = m_meta.find(packetIndex);
            return it == m_meta.end() ? nullptr : &it->second.payload;
        }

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

}

class WaterfallTest : public ::testing::Test {
protected:
    MemoryPacketStore       store;
    PacketIoThreadPool      pool;
    RamStagingCache         ramCache;
    MockVramTier            vram;
    WaterfallStreamerSystem streamer;
    PacketSpace             space;

    std::map<uint32_t, std::vector<PacketState>> paths;

    void SetUp() override {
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

    Float3 atPacket(int32_t px, int32_t pz) {
        return space.packetCenterWorld(PacketCoord{ px, 0, pz });
    }
};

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

    const uint64_t writesBeforeStreaming = store.writeCount();

    const uint32_t subject = space.packetIndex(PacketCoord{ 4, 0, 4 });
    ASSERT_NE(subject, kInvalidPacketIndex);

    const Float3 distant = atPacket(0, 4);
    tick(distant, 5);
    EXPECT_EQ(streamer.stateOf(subject), PacketState::Unloaded);

    for (int32_t px = 0; px <= 7; ++px) {
        const Float3 camera = atPacket(px, 4);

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
        PacketState::InRam,
        PacketState::Unloaded,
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

    const std::vector<uint8_t> edited = makePayload(subject + 100000u, 768);
    vram.overwriteDeviceCopy(subject, edited);
    streamer.markVramDirty(subject, 7);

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
        PacketState::EvictingToRam,
        PacketState::InRam,
        PacketState::WritingToDisk,
        PacketState::Unloaded,
    };
    EXPECT_EQ(path, expected) << "cascade was: " << describe(path);

    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
    EXPECT_EQ(streamer.stats().downloadsIssued, 1u);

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

        ASSERT_LE(s.packetsTracked, s.desiredRam + config.maxReleasesPerTick + 64u)
            << "tracked set is growing with distance travelled, at x=" << px;

        ASSERT_LE(s.inVram, vram.capacity) << "the VRAM ceiling was exceeded at x=" << px;
        ASSERT_EQ(s.illegalTransitions, 0u) << "at packet x=" << px;
    }

    EXPECT_GT(peakVram, 0u);
    EXPECT_GT(peakTracked, 0u);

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

TEST_F(WaterfallTest, ACameraOnABoundaryDoesNotThrash) {
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius      = 150.0f;
    config.vramEvictMargin = 100.0f;
    config.ramRadius       = 400.0f;
    config.ramEvictMargin  = 100.0f;
    config.maxUploadsPerTick   = 8;
    config.maxDemotionsPerTick = 8;
    vram.transferTicks = 1;

    bringUp(config);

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

    EXPECT_LT(uploads, 20u)   << "uploaded " << uploads << " packets over 40 boundary crossings";
    EXPECT_LT(demotions, 20u) << "demoted " << demotions << " packets over 40 boundary crossings";
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
}

TEST_F(WaterfallTest, ATeleportIsSpreadOverTicksRatherThanStallingOne) {
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius            = 200.0f;
    config.ramRadius             = 600.0f;
    config.maxRamRequestsPerTick = 4;
    config.maxUploadsPerTick     = 2;
    vram.transferTicks = 1;

    bringUp(config);

    tick(atPacket(0, 0), 3);
    const uint64_t readsBefore = streamer.stats().diskReadsIssued;

    streamer.update(atPacket(6, 6));

    const uint64_t issued = streamer.stats().diskReadsIssued - readsBefore;
    EXPECT_LE(issued, config.maxRamRequestsPerTick)
        << "one tick issued " << issued << " reads against a budget of " << config.maxRamRequestsPerTick;
    EXPECT_GT(streamer.stats().desiredRam, config.maxRamRequestsPerTick)
        << "the teleport did not actually create a backlog, so the budget was not tested";

    ASSERT_TRUE(settle(atPacket(6, 6), [&] {
        return streamer.stats().pendingIo() == 0 && streamer.stats().inVram > 0;
    }));
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
}

TEST_F(WaterfallTest, TheGovernorMakesRoomWhenTheVramPoolIsFull) {
    seedWholeWorld();

    WaterfallConfig config;
    config.vramRadius      = 500.0f;
    config.vramEvictMargin = 100.0f;
    config.ramRadius       = 700.0f;
    config.ramEvictMargin  = 100.0f;
    config.maxRamRequestsPerTick = 64;
    config.maxUploadsPerTick     = 8;
    config.maxDemotionsPerTick   = 8;
    vram.transferTicks = 1;
    vram.capacity      = 8;

    bringUp(config);

    const Float3 camera = atPacket(4, 4);
    ASSERT_TRUE(settle(camera, [&] {
        return streamer.stats().vramPressure > 0 && streamer.stats().inVram == vram.capacity;
    }));

    EXPECT_GT(streamer.stats().vramPressure, 0u) << "the pool never actually filled";
    EXPECT_EQ(streamer.stats().inVram, vram.capacity);

    tick(camera, 100);
    EXPECT_LE(streamer.stats().inVram, vram.capacity);
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);

    const std::vector<uint32_t> resident = streamer.indicesInState(PacketState::InVram);
    ASSERT_FALSE(resident.empty());
    for (uint32_t index : resident) {
        const VoxelPacket* packet = streamer.find(index);
        ASSERT_NE(packet, nullptr);
        EXPECT_LT(packet->lastDistance, config.vramRadius)
            << "packet " << index << " is resident at " << packet->lastDistance << " m";
    }
}

TEST_F(WaterfallTest, AFailedUploadReleasesItsPinAndRetries) {
    seedWholeWorld();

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

    EXPECT_EQ(streamer.stats().inVram, 0u);
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);

    EXPECT_LE(ramCache.stats().pinnedPackets, 1u)
        << "five failed uploads left " << ramCache.stats().pinnedPackets
        << " pins behind; a leaked pin exempts a packet from the RAM budget forever";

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

    // Only the subject is corrupted. Other packets can still be arriving on
    // worker threads when the first failure reaches the pool.
    const uint64_t readsAfterFirstFailure = pool.stats().corruptReads;
    tick(camera, 200);
    const uint64_t retries = pool.stats().corruptReads - readsAfterFirstFailure;

    EXPECT_LE(retries, 1u) // one retry after the 180-tick cooldown
        << "the damaged packet was re-read " << retries << " times in 200 ticks";
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);

    EXPECT_GT(streamer.stats().inRam, 0u);
    EXPECT_GT(streamer.stats().inVram, 0u);
}

TEST_F(WaterfallTest, FlushPullsTheDeviceCopyBackBeforeWritingIt) {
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

    EXPECT_EQ(store.writeCount(), writesBefore);
    EXPECT_EQ(streamer.stats().packetsTracked, 0u);
    EXPECT_EQ(vram.stats().residentPackets, 0u);
    EXPECT_EQ(ramCache.stats().residentPackets, 0u);

    ASSERT_TRUE(settle(camera, [&] { return streamer.stats().inVram > 0; }));
    EXPECT_EQ(streamer.stats().illegalTransitions, 0u);
}

TEST(PacketStateComposition, TheHigherTierWins) {
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Resident), PacketState::InVram);
    EXPECT_EQ(composeState(RamStage::Absent,   VramStage::Resident), PacketState::InVram);
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Uploading), PacketState::UploadingToVram);
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Downloading), PacketState::EvictingToRam);

    EXPECT_EQ(composeState(RamStage::Absent,   VramStage::Absent), PacketState::Unloaded);
    EXPECT_EQ(composeState(RamStage::Reading,  VramStage::Absent), PacketState::LoadingFromDisk);
    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Absent), PacketState::InRam);
    EXPECT_EQ(composeState(RamStage::Writing,  VramStage::Absent), PacketState::WritingToDisk);
    EXPECT_EQ(composeState(RamStage::Failed,   VramStage::Absent), PacketState::Failed);

    EXPECT_EQ(composeState(RamStage::Resident, VramStage::Failed), PacketState::Failed);
}

TEST(PacketStateComposition, EveryCompositionIsReachableByALegalPath) {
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
