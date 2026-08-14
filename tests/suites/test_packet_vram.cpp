/**
 * @file test_packet_vram.cpp
 * @brief Tier 1: the compressed packet ring in VRAM and its transfer queue.
 *
 * NEEDS A CUDA DEVICE, and it is the only suite in the waterfall that does --
 * everything below it is host bookkeeping. No D3D12 though: the ring is a plain
 * device allocation, because nothing in the rasteriser reads a bitstream and
 * importing a shared buffer would buy an interop dependency and no capability.
 *
 * THE CENTRAL CLAIM is the round trip. A payload pushed into the manager and
 * pulled back out again must be byte-identical, through a pinned staging slot
 * in each direction and a size-class allocation in between. Everything else
 * here is about the ways that can go wrong without changing the bytes:
 *
 *   - a slot reused while a transfer is still reading it,
 *   - a block freed while a download is still sourcing from it,
 *   - a completion polled with cuStreamSynchronize instead of cuEventQuery,
 *     which would pass every correctness assertion and stall the editor.
 *
 * The last one cannot be asserted directly, so it is approached from the side:
 * update() is called immediately after a burst of transfers is queued and must
 * return with work still outstanding.
 */

#include <gtest/gtest.h>

#include "compute/cudaManager.h"
#include "compute/streaming/vramPacketManager.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>

using namespace compute::streaming;
using Clock = std::chrono::steady_clock;

namespace {

    std::vector<uint8_t> makePayload(uint32_t packetIndex, size_t bytes) {
        std::vector<uint8_t> out(bytes);
        uint32_t state = packetIndex * 2654435761u + 12345u;
        for (size_t i = 0; i < bytes; ++i) {
            state = state * 1664525u + 1013904223u;
            out[i] = static_cast<uint8_t>(state >> 24);
        }
        return out;
    }

    PacketCoord coordFor(uint32_t packetIndex) {
        return PacketCoord{ static_cast<int32_t>(packetIndex % 32),
                            static_cast<int32_t>((packetIndex / 32) % 5),
                            static_cast<int32_t>(packetIndex / 160) };
    }

} // namespace

class VramPacketTest : public ::testing::Test {
protected:
    CudaManager*      cuda = nullptr;
    VramPacketManager manager;

    void SetUp() override {
        cuda = new CudaManager();
        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device.";
        }
    }

    void TearDown() override {
        manager.destroy();
        if (cuda) {
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
    }

    /// A small ring, so the pool ceiling and the staging ceiling are both
    /// reachable inside a test rather than only in a real session.
    VramPacketConfig smallConfig() const {
        VramPacketConfig config;
        config.poolBytes            = 1ull * 1024 * 1024;   // 1 MiB
        config.stagingSlots         = 4;
        config.stagingSlotBytes     = 64ull * 1024;
        config.maxUploadsInFlight   = 3;
        config.maxDownloadsInFlight = 1;
        return config;
    }

    /// Pumps update() until `done`, with a wall-clock deadline so a lost event
    /// fails the test rather than hanging the suite.
    bool pumpUntil(const std::function<bool()>& done, std::vector<VramTransferResult>& out,
                   double timeoutMs = 10000.0) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<long long>(timeoutMs));
        while (Clock::now() < deadline) {
            if (done()) return true;
            manager.update(out);
        }
        return done();
    }
};

// ===========================================================================
// BRING-UP
// ===========================================================================

TEST_F(VramPacketTest, RefusesDegenerateConfigurations) {
    VramPacketConfig config = smallConfig();
    config.poolBytes = 0;
    EXPECT_FALSE(manager.initialize(cuda, config));
    EXPECT_FALSE(manager.isReady());

    config = smallConfig();
    config.stagingSlots = 0;
    EXPECT_FALSE(manager.initialize(cuda, config));

    EXPECT_FALSE(manager.initialize(nullptr, smallConfig()));
}

TEST_F(VramPacketTest, ClampsConcurrencyToTheStagingRing) {
    // A transfer holds its slot until its event fires, so promising more
    // concurrent transfers than there are slots would starve permanently --
    // and would present as a streaming rate quietly below its own ceiling.
    VramPacketConfig config = smallConfig();
    config.stagingSlots         = 4;
    config.maxUploadsInFlight   = 8;
    config.maxDownloadsInFlight = 8;

    ASSERT_TRUE(manager.initialize(cuda, config));
    EXPECT_LE(manager.config().maxUploadsInFlight + manager.config().maxDownloadsInFlight,
              manager.config().stagingSlots);
    EXPECT_GE(manager.config().maxUploadsInFlight, 1u);
    EXPECT_GE(manager.config().maxDownloadsInFlight, 1u);
}

// ===========================================================================
// THE ROUND TRIP
// ===========================================================================

TEST_F(VramPacketTest, RamToVramToRamIsByteIdentical) {
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    const std::vector<uint8_t> payload = makePayload(17, 40 * 1024);
    const PacketCoord coord = coordFor(17);

    ASSERT_EQ(manager.beginUpload(17, coord, 0xABCDEF01ull, payload.data(), payload.size(), 5),
              VramAdmit::Started);
    EXPECT_EQ(manager.stageOf(17), VramStage::Uploading);
    EXPECT_FALSE(manager.isResident(17)) << "a packet mid-upload is not readable";

    std::vector<VramTransferResult> results;
    ASSERT_TRUE(pumpUntil([&] { return manager.isResident(17); }, results));

    ASSERT_EQ(results.size(), 1u);
    EXPECT_TRUE(results[0].upload);
    EXPECT_TRUE(results[0].ok);
    EXPECT_EQ(results[0].packetIndex, 17u);
    EXPECT_EQ(results[0].generation, 5u);
    EXPECT_EQ(results[0].coord, coord);
    EXPECT_EQ(results[0].occupancy, 0xABCDEF01ull);

    const VramSlot slot = manager.slotOf(17);
    EXPECT_TRUE(slot.valid());
    EXPECT_EQ(slot.bytes, payload.size());
    EXPECT_GE(slot.capacity, slot.bytes) << "the size class must never be smaller than the payload";
    EXPECT_NE(manager.addressOf(17), 0u);

    // ...and back down.
    results.clear();
    ASSERT_TRUE(manager.beginDownload(17));
    EXPECT_EQ(manager.stageOf(17), VramStage::Downloading);

    ASSERT_TRUE(pumpUntil([&] { return !results.empty(); }, results));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_FALSE(results[0].upload);
    EXPECT_TRUE(results[0].ok);
    EXPECT_EQ(results[0].packetIndex, 17u);
    EXPECT_EQ(results[0].coord, coord) << "identity must survive the round trip, not just the bytes";
    EXPECT_EQ(results[0].occupancy, 0xABCDEF01ull);

    EXPECT_EQ(results[0].payload, payload) << "the round trip changed the payload";

    // A download exists so the packet can leave; the block goes with it.
    EXPECT_EQ(manager.stageOf(17), VramStage::Absent);
    EXPECT_EQ(manager.addressOf(17), 0u);
    EXPECT_EQ(manager.stats().residentPackets, 0u);
}

TEST_F(VramPacketTest, ManyPacketsRoundTripWithoutCrossContamination) {
    // The failure this exists for is a staging slot recycled one transfer too
    // early: every packet still arrives, and some of them carry another
    // packet's bytes. Counters cannot see it; content can.
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    constexpr uint32_t kPackets = 24;
    std::vector<std::vector<uint8_t>> payloads(kPackets);
    for (uint32_t i = 0; i < kPackets; ++i)
        payloads[i] = makePayload(i, 8 * 1024 + (i * 137) % 4096);

    std::vector<VramTransferResult> results;

    // Upload everything, retrying the back-pressure refusals. The unexpected
    // refusal is recorded rather than asserted here: a GTest ASSERT_ expands to
    // `return;` and cannot live in a predicate that has to return a bool.
    uint32_t admitted = 0;
    VramAdmit unexpected = VramAdmit::Started;
    ASSERT_TRUE(pumpUntil([&] {
        while (admitted < kPackets && unexpected == VramAdmit::Started) {
            const VramAdmit admit = manager.beginUpload(admitted, coordFor(admitted), admitted,
                                                        payloads[admitted].data(), payloads[admitted].size(),
                                                        admitted);
            if (admit == VramAdmit::Started) { ++admitted; continue; }
            if (admit != VramAdmit::NoStagingSlot) unexpected = admit;
            break;
        }
        return unexpected != VramAdmit::Started
            || (admitted == kPackets && manager.stats().uploadsInFlight == 0);
    }, results));
    ASSERT_EQ(unexpected, VramAdmit::Started) << "unexpected refusal: " << toString(unexpected);
    ASSERT_EQ(admitted, kPackets);

    EXPECT_EQ(manager.stats().residentPackets, kPackets);
    EXPECT_EQ(manager.residentIndices().size(), kPackets);
    for (const auto& r : results) EXPECT_TRUE(r.ok);

    // Blocks do not overlap. Checked here rather than trusted from the
    // allocator's own suite, because the byte offset is this file's arithmetic
    // (granule * 64) and the allocator's unit is granules.
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (uint32_t i = 0; i < kPackets; ++i) {
        const VramSlot slot = manager.slotOf(i);
        ASSERT_TRUE(slot.valid()) << "packet " << i;
        ranges.emplace_back(slot.offset, slot.offset + slot.capacity);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        ASSERT_GE(ranges[i].first, ranges[i - 1].second)
            << "block " << i << " overlaps its predecessor in the pool";

    // Pull them all back and compare byte for byte.
    results.clear();
    std::vector<bool> requested(kPackets, false);
    uint32_t downloaded = 0;
    std::vector<std::vector<uint8_t>> got(kPackets);

    ASSERT_TRUE(pumpUntil([&] {
        for (uint32_t i = 0; i < kPackets; ++i)
            if (!requested[i] && manager.isResident(i) && manager.beginDownload(i))
                requested[i] = true;

        for (auto& r : results) {
            if (r.upload || r.packetIndex >= kPackets) continue;
            if (got[r.packetIndex].empty() && !r.payload.empty()) {
                got[r.packetIndex] = std::move(r.payload);
                ++downloaded;
            }
        }
        results.clear();
        return downloaded == kPackets;
    }, results, 20000.0));

    for (uint32_t i = 0; i < kPackets; ++i)
        EXPECT_EQ(got[i], payloads[i]) << "packet " << i << " came back with the wrong bytes";

    EXPECT_EQ(manager.stats().residentPackets, 0u);
    EXPECT_EQ(manager.stats().stagingSlotsFree, manager.config().stagingSlots)
        << "a staging slot was leaked by a completed transfer";
}

TEST_F(VramPacketTest, AnEmptyPacketRoundTripsWithoutACopy) {
    // "Known to be all air" is a real, storable state and it must survive the
    // VRAM tier without a zero-byte cuMemcpy, which some drivers reject.
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    ASSERT_EQ(manager.beginUpload(3, coordFor(3), 0, nullptr, 0, 1), VramAdmit::Started);

    std::vector<VramTransferResult> results;
    ASSERT_TRUE(pumpUntil([&] { return manager.isResident(3); }, results));
    EXPECT_EQ(manager.slotOf(3).bytes, 0u);
    EXPECT_GT(manager.slotOf(3).capacity, 0u) << "even an empty packet takes a minimum-class block";

    results.clear();
    ASSERT_TRUE(manager.beginDownload(3));
    ASSERT_TRUE(pumpUntil([&] { return !results.empty(); }, results));
    EXPECT_TRUE(results[0].ok);
    EXPECT_TRUE(results[0].payload.empty());
    EXPECT_EQ(results[0].occupancy, 0u);
}

// ===========================================================================
// ADMISSION AND BACK-PRESSURE
// ===========================================================================

TEST_F(VramPacketTest, RefusalsAreDistinguishedFromEachOther) {
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    const std::vector<uint8_t> payload = makePayload(1, 4096);

    // Too large is permanent -- a bigger staging slot is a configuration
    // change, not something a later tick will fix.
    const std::vector<uint8_t> huge = makePayload(2, manager.config().stagingSlotBytes + 1);
    EXPECT_EQ(manager.beginUpload(2, coordFor(2), 1, huge.data(), huge.size(), 1), VramAdmit::TooLarge);

    ASSERT_EQ(manager.beginUpload(1, coordFor(1), 1, payload.data(), payload.size(), 1), VramAdmit::Started);
    EXPECT_EQ(manager.beginUpload(1, coordFor(1), 1, payload.data(), payload.size(), 1),
              VramAdmit::AlreadyInFlight);

    std::vector<VramTransferResult> results;
    ASSERT_TRUE(pumpUntil([&] { return manager.isResident(1); }, results));
    EXPECT_EQ(manager.beginUpload(1, coordFor(1), 1, payload.data(), payload.size(), 1),
              VramAdmit::AlreadyResident);

    VramPacketManager cold;
    EXPECT_EQ(cold.beginUpload(0, PacketCoord{}, 0, payload.data(), payload.size(), 0), VramAdmit::NotReady);
}

TEST_F(VramPacketTest, AFullPoolRefusesRatherThanOverwriting) {
    VramPacketConfig config = smallConfig();
    config.poolBytes        = 256ull * 1024;   // room for four 64 KiB packets and no more
    config.stagingSlotBytes = 64ull * 1024;
    ASSERT_TRUE(manager.initialize(cuda, config));

    const std::vector<uint8_t> payload = makePayload(0, 64 * 1024);

    uint32_t accepted = 0;
    bool sawPoolFull = false;
    std::vector<VramTransferResult> results;

    for (uint32_t i = 0; i < 16 && !sawPoolFull; ++i) {
        for (;;) {
            const VramAdmit admit = manager.beginUpload(i, coordFor(i), 1, payload.data(), payload.size(), 1);
            if (admit == VramAdmit::Started) { ++accepted; break; }
            if (admit == VramAdmit::PoolFull) { sawPoolFull = true; break; }
            ASSERT_EQ(admit, VramAdmit::NoStagingSlot) << toString(admit);
            manager.update(results);
        }
    }

    EXPECT_TRUE(sawPoolFull) << "the pool accepted more than it can hold";
    EXPECT_GT(manager.stats().allocFailures, 0u);
    EXPECT_GT(accepted, 0u);

    ASSERT_TRUE(pumpUntil([&] { return manager.stats().uploadsInFlight == 0; }, results));

    // Every block that WAS accepted is still intact and inside the pool.
    for (uint32_t i = 0; i < accepted; ++i) {
        const VramSlot slot = manager.slotOf(i);
        ASSERT_TRUE(slot.valid()) << "packet " << i;
        EXPECT_LE(slot.offset + slot.capacity, config.poolBytes) << "packet " << i << " runs past the pool";
    }

    // Evicting makes room again -- the refusal is a signal to the governor,
    // not a dead end.
    EXPECT_TRUE(manager.evict(0));
    EXPECT_EQ(manager.stageOf(0), VramStage::Absent);
    EXPECT_EQ(manager.beginUpload(100, coordFor(100), 1, payload.data(), payload.size(), 1),
              VramAdmit::Started);
}

TEST_F(VramPacketTest, UpdateReturnsWithTransfersStillOutstanding) {
    // The property that cannot be asserted directly: update() polls with
    // cuEventQuery rather than waiting on the stream. A cuStreamSynchronize
    // here would satisfy every correctness assertion in this file and stall
    // the editor, so it is caught from the side -- work is still in flight
    // when update() returns, and update() itself is far too fast to have
    // waited for a megabyte of PCIe traffic.
    VramPacketConfig config = smallConfig();
    config.stagingSlotBytes   = 512ull * 1024;
    config.poolBytes          = 8ull * 1024 * 1024;
    config.stagingSlots       = 4;
    config.maxUploadsInFlight = 3;
    ASSERT_TRUE(manager.initialize(cuda, config));

    const std::vector<uint8_t> payload = makePayload(0, 512 * 1024);

    uint32_t started = 0;
    for (uint32_t i = 0; i < 3; ++i)
        if (manager.beginUpload(i, coordFor(i), 1, payload.data(), payload.size(), 1) == VramAdmit::Started)
            ++started;
    ASSERT_EQ(started, 3u);

    std::vector<VramTransferResult> results;
    const auto start = Clock::now();
    manager.update(results);
    const double updateMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();

    EXPECT_LT(updateMs, 5.0) << "update() took " << updateMs << " ms; it is waiting on the stream";

    // Drain properly so teardown does not free a staging slot the device is
    // still reading.
    ASSERT_TRUE(pumpUntil([&] { return manager.stats().uploadsInFlight == 0; }, results));
    EXPECT_EQ(manager.stats().residentPackets, 3u);
}

// ===========================================================================
// LIFETIME
// ===========================================================================

TEST_F(VramPacketTest, ADownloadHoldsItsBlockUntilTheCopyLands) {
    // Freeing the block when the download is REQUESTED rather than when it
    // COMPLETES would let the next upload be handed the same range and
    // overwrite bytes the copy has not read yet. The observable form of that
    // rule is that the packet is not evictable while the download is in
    // flight, and its capacity is still counted against the pool.
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    const std::vector<uint8_t> payload = makePayload(9, 32 * 1024);
    ASSERT_EQ(manager.beginUpload(9, coordFor(9), 1, payload.data(), payload.size(), 1), VramAdmit::Started);

    std::vector<VramTransferResult> results;
    ASSERT_TRUE(pumpUntil([&] { return manager.isResident(9); }, results));

    const size_t reservedBefore = manager.stats().bytesReserved;
    ASSERT_GT(reservedBefore, 0u);

    ASSERT_TRUE(manager.beginDownload(9));
    EXPECT_EQ(manager.stageOf(9), VramStage::Downloading);
    EXPECT_FALSE(manager.evict(9)) << "a packet mid-download must not be evictable";
    EXPECT_FALSE(manager.beginDownload(9)) << "a second download of the same packet must be refused";

    results.clear();
    ASSERT_TRUE(pumpUntil([&] { return !results.empty(); }, results));
    EXPECT_EQ(results[0].payload, payload);
    EXPECT_EQ(manager.stats().bytesReserved, 0u) << "the block was not returned when the copy landed";
}

TEST_F(VramPacketTest, EvictionFreesTheBlockForReuse) {
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    const std::vector<uint8_t> payload = makePayload(4, 16 * 1024);
    ASSERT_EQ(manager.beginUpload(4, coordFor(4), 1, payload.data(), payload.size(), 1), VramAdmit::Started);

    std::vector<VramTransferResult> results;
    ASSERT_TRUE(pumpUntil([&] { return manager.isResident(4); }, results));

    const VramSlot slot = manager.slotOf(4);
    EXPECT_TRUE(manager.evict(4));
    EXPECT_FALSE(manager.evict(4)) << "evicting twice must be refused, not double-free the block";
    EXPECT_EQ(manager.stats().bytesReserved, 0u);

    // The freed block goes back to its own size class, so an identical request
    // gets the same range. Not a requirement of the design, but it is the
    // cheapest available evidence that free() returned it to the right list.
    ASSERT_EQ(manager.beginUpload(5, coordFor(5), 1, payload.data(), payload.size(), 1), VramAdmit::Started);
    results.clear();
    ASSERT_TRUE(pumpUntil([&] { return manager.isResident(5); }, results));
    EXPECT_EQ(manager.slotOf(5).offset, slot.offset);
}

TEST_F(VramPacketTest, DrainCompletesEverythingBeforeTeardown) {
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    const std::vector<uint8_t> payload = makePayload(0, 32 * 1024);
    uint32_t started = 0;
    for (uint32_t i = 0; i < 3; ++i)
        if (manager.beginUpload(i, coordFor(i), 1, payload.data(), payload.size(), 1) == VramAdmit::Started)
            ++started;

    std::vector<VramTransferResult> results;
    manager.drain(results);

    EXPECT_EQ(results.size(), started);
    EXPECT_EQ(manager.stats().uploadsInFlight, 0u);
    EXPECT_EQ(manager.stats().stagingSlotsFree, manager.config().stagingSlots);
    for (uint32_t i = 0; i < started; ++i) EXPECT_TRUE(manager.isResident(i));
}

TEST_F(VramPacketTest, StatsTrackTrafficAndOccupancy) {
    ASSERT_TRUE(manager.initialize(cuda, smallConfig()));

    const std::vector<uint8_t> payload = makePayload(6, 20 * 1024);
    ASSERT_EQ(manager.beginUpload(6, coordFor(6), 1, payload.data(), payload.size(), 1), VramAdmit::Started);

    std::vector<VramTransferResult> results;
    ASSERT_TRUE(pumpUntil([&] { return manager.isResident(6); }, results));

    VramPacketStats s = manager.stats();
    EXPECT_EQ(s.uploadsCompleted, 1u);
    EXPECT_EQ(s.uploadBytes, payload.size());
    EXPECT_EQ(s.bytesResident, payload.size());
    EXPECT_GE(s.bytesReserved, s.bytesResident) << "reserved must include the size-class rounding";
    EXPECT_EQ(s.bytesPool, manager.config().poolBytes);
    EXPECT_GT(s.utilisation(), 0.0f);

    results.clear();
    ASSERT_TRUE(manager.beginDownload(6));
    ASSERT_TRUE(pumpUntil([&] { return !results.empty(); }, results));

    s = manager.stats();
    EXPECT_EQ(s.downloadsCompleted, 1u);
    EXPECT_EQ(s.downloadBytes, payload.size());
    EXPECT_EQ(s.bytesResident, 0u);
    EXPECT_EQ(s.evictions, 1u);
}
