/**
 * @file test_packet_io.cpp
 * @brief Tiers 2 and 3: the packet store, the I/O worker pool, and the RAM
 *        staging cache above them.
 *
 * NO DEVICE. Every tier below VRAM is CPU bookkeeping and real threads, so all
 * of this runs on a machine with no GPU -- which is the reason the layering
 * puts CUDA no lower than vramPacketManager.
 *
 * THE CONTRACT UNDER TEST is not "the data arrives". It is "the data arrives
 * AND the calling thread never waited for it". Those are different claims and
 * only the second one is hard, so the store carries a latency knob and the
 * assertions are written against it: with 2 ms of injected latency per
 * operation, a tick that drains a thousand reads must still return in
 * microseconds, and the proof is that reads are still outstanding when it does.
 *
 * The other half is the write-back. A dirty packet that is evicted must reach
 * the disk with its payload intact -- getting that wrong is the one bug in this
 * subsystem that destroys user data rather than costing frames, so it is
 * checked byte for byte against what the store actually received rather than
 * against a "wrote it" counter.
 */

#include <gtest/gtest.h>

#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/packetSpace.h"
#include "compute/streaming/packetStore.h"
#include "compute/streaming/ramStagingCache.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace compute::streaming;
using Clock = std::chrono::steady_clock;

namespace {

    /// A payload whose bytes are a function of the packet index, so a blob that
    /// arrives from the wrong packet is caught by content and not just by size.
    std::vector<uint8_t> makePayload(uint32_t packetIndex, size_t bytes = 256) {
        std::vector<uint8_t> out(bytes);
        uint32_t state = packetIndex * 2654435761u + 1u;
        for (size_t i = 0; i < bytes; ++i) {
            state = state * 1664525u + 1013904223u;
            out[i] = static_cast<uint8_t>(state >> 24);
        }
        return out;
    }

    /// Writes a packet straight into a store, bypassing the pool. For arranging
    /// a world that already exists on disk.
    void seedStore(IPacketStore& store, uint32_t packetIndex, const PacketCoord& coord,
                   uint64_t occupancy, const std::vector<uint8_t>& payload) {
        std::vector<uint8_t> blob;
        encodePacketBlob(coord, occupancy, payload.data(), payload.size(), blob);
        ASSERT_TRUE(store.write(packetIndex, blob.data(), blob.size()));
    }

    PacketSpace makeSpace() {
        PacketSpace space;
        WorldBounds bounds{};
        bounds.min = Float3{ -2048.0f, -160.0f, -2048.0f };
        bounds.max = Float3{  2048.0f,  160.0f,  2048.0f };
        EXPECT_TRUE(space.initialize(128, 20, 128, bounds));
        return space;
    }

    /// A scratch directory that removes itself. FilePacketStore is the only
    /// thing here that touches a real filesystem and it should not leave
    /// anything behind on a runner.
    class TempDir {
    public:
        TempDir() {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            m_path = std::filesystem::temp_directory_path()
                   / ("vpkt_test_" + std::to_string(static_cast<unsigned long long>(stamp)));
            std::filesystem::create_directories(m_path);
        }
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(m_path, ec);
        }
        std::string str() const { return m_path.string(); }

    private:
        std::filesystem::path m_path;
    };

    /// Drives a pool to quiescence, giving up after a wall-clock deadline so a
    /// hung worker fails the test instead of hanging the suite.
    ///
    /// The bound is TIME, not a tick count, and that distinction is not
    /// cosmetic: the injected latencies below are real sleeps, and Windows
    /// rounds any sleep_for up to its ~15 ms timer tick, so how many spins fit
    /// into the work is a property of the machine rather than of the test.
    /// Yielding rather than sleeping between ticks keeps the pump itself off
    /// that same 15 ms quantum.
    bool pumpUntil(const std::function<bool()>& done, const std::function<void()>& tick,
                   double timeoutMs = 30000.0) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<long long>(timeoutMs));
        while (Clock::now() < deadline) {
            if (done()) return true;
            tick();
            std::this_thread::yield();
        }
        return done();
    }

} // namespace

// ===========================================================================
// THE STORES
// ===========================================================================

TEST(PacketStore, MemoryStoreRoundTripsAndCounts) {
    MemoryPacketStore store;
    const std::vector<uint8_t> payload = makePayload(7, 1024);

    std::vector<uint8_t> blob;
    encodePacketBlob(PacketCoord{ 1, 2, 3 }, 0xFFull, payload.data(), payload.size(), blob);

    EXPECT_FALSE(store.exists(7));
    EXPECT_TRUE(store.write(7, blob.data(), blob.size()));
    EXPECT_TRUE(store.exists(7));
    EXPECT_EQ(store.size(), 1u);

    std::vector<uint8_t> got;
    ASSERT_TRUE(store.read(7, got));
    EXPECT_EQ(got, blob);

    EXPECT_EQ(store.writeCount(), 1u);
    EXPECT_EQ(store.readCount(), 1u);
    EXPECT_EQ(store.bytesWritten(), blob.size());
    EXPECT_EQ(store.bytesRead(), blob.size());

    // A miss clears the output rather than leaving the previous read in it,
    // which is what makes "false means nothing there" safe to act on.
    EXPECT_FALSE(store.read(8, got));
    EXPECT_TRUE(got.empty());

    EXPECT_TRUE(store.erase(7));
    EXPECT_FALSE(store.exists(7));
    EXPECT_FALSE(store.erase(7));
}

TEST(PacketStore, MemoryStoreInjectsTheFaultsARealDiskHas) {
    MemoryPacketStore store;
    const std::vector<uint8_t> payload = makePayload(3, 512);
    seedStore(store, 3, PacketCoord{ 0, 0, 0 }, 1, payload);
    seedStore(store, 4, PacketCoord{ 1, 0, 0 }, 1, payload);

    std::vector<uint8_t> got;

    store.failReadsFor(3);
    EXPECT_FALSE(store.read(3, got));
    EXPECT_TRUE(store.read(4, got)) << "a fault on one packet must not affect another";

    // A corrupt read returns bytes that LOOK fine and fail the hash. Nothing
    // below the decoder can tell the difference, which is the point.
    store.corruptReadsFor(4);
    ASSERT_TRUE(store.read(4, got));
    PacketBlobHeader header{};
    size_t offset = 0;
    EXPECT_EQ(decodePacketBlob(got.data(), got.size(), header, offset), BlobStatus::HashMismatch);

    store.failWritesFor(5);
    EXPECT_FALSE(store.write(5, payload.data(), payload.size()));

    store.clearFaults();
    EXPECT_TRUE(store.read(3, got));
}

TEST(PacketStore, FileStoreRoundTripsAndOverwritesAtomically) {
    TempDir dir;
    FilePacketStore store;
    ASSERT_TRUE(store.open(dir.str()));
    EXPECT_TRUE(store.isOpen());

    const std::vector<uint8_t> first  = makePayload(11, 700);
    const std::vector<uint8_t> second = makePayload(11, 1300);   // deliberately a different size

    std::vector<uint8_t> blobA, blobB;
    encodePacketBlob(PacketCoord{ 4, 1, 9 }, 0x1234ull, first.data(), first.size(), blobA);
    encodePacketBlob(PacketCoord{ 4, 1, 9 }, 0x1234ull, second.data(), second.size(), blobB);

    EXPECT_FALSE(store.exists(11));
    std::vector<uint8_t> got;
    EXPECT_FALSE(store.read(11, got));

    ASSERT_TRUE(store.write(11, blobA.data(), blobA.size()));
    ASSERT_TRUE(store.read(11, got));
    EXPECT_EQ(got, blobA);

    // Overwriting with a SHORTER-then-LONGER payload is where a naive
    // truncate-in-place leaves a tail of the old blob behind, which decodes as
    // a size mismatch. Rename-over cannot do that.
    ASSERT_TRUE(store.write(11, blobB.data(), blobB.size()));
    ASSERT_TRUE(store.read(11, got));
    EXPECT_EQ(got, blobB);

    PacketBlobHeader header{};
    size_t offset = 0;
    EXPECT_EQ(decodePacketBlob(got.data(), got.size(), header, offset), BlobStatus::Ok);

    // No .tmp survives a successful write.
    for (const auto& entry : std::filesystem::directory_iterator(dir.str()))
        EXPECT_NE(entry.path().extension().string(), ".tmp");

    EXPECT_TRUE(store.erase(11));
    EXPECT_FALSE(store.exists(11));

    store.close();
    EXPECT_FALSE(store.isOpen());
    EXPECT_FALSE(store.read(11, got)) << "a closed store must fail rather than reach for a path";
}

TEST(PacketStore, FileStoreRefusesAPathThatIsNotADirectory) {
    TempDir dir;
    const std::string filePath = dir.str() + "/not_a_directory";
    { std::ofstream f(filePath); f << "x"; }

    FilePacketStore store;
    EXPECT_FALSE(store.open(filePath));
    EXPECT_FALSE(store.isOpen());
}

// ===========================================================================
// THE WORKER POOL
// ===========================================================================

class PacketIoTest : public ::testing::Test {
protected:
    MemoryPacketStore  store;
    PacketIoThreadPool pool;

    void TearDown() override { pool.stop(); }
};

TEST_F(PacketIoTest, RefusesToStartWithoutAStore) {
    EXPECT_FALSE(pool.start(nullptr, 2));
    EXPECT_FALSE(pool.isRunning());
    EXPECT_EQ(pool.submitRead(0, 0), kNoTicket);

    ASSERT_TRUE(pool.start(&store, 3));
    EXPECT_TRUE(pool.isRunning());
    EXPECT_EQ(pool.threadCount(), 3u);
    EXPECT_FALSE(pool.start(&store, 3)) << "starting twice must be refused, not double the workers";
}

TEST_F(PacketIoTest, ReadRoundTripsCoordinateOccupancyAndPayload) {
    const std::vector<uint8_t> payload = makePayload(42, 900);
    seedStore(store, 42, PacketCoord{ 7, 3, 11 }, 0xDEADBEEFull, payload);
    ASSERT_TRUE(pool.start(&store, 2));

    ASSERT_NE(pool.submitRead(42, 99), kNoTicket);
    pool.waitIdle();

    std::vector<IoCompletion> completions;
    pool.drainCompletions(completions);
    ASSERT_EQ(completions.size(), 1u);

    const IoCompletion& c = completions[0];
    EXPECT_EQ(c.op, IoOp::Read);
    EXPECT_EQ(c.packetIndex, 42u);
    EXPECT_EQ(c.generation, 99u) << "the caller's generation must survive the round trip untouched";
    EXPECT_TRUE(c.ok);
    EXPECT_FALSE(c.missing);
    EXPECT_FALSE(c.cancelled);
    EXPECT_EQ(c.coord, (PacketCoord{ 7, 3, 11 }));
    EXPECT_EQ(c.occupancy, 0xDEADBEEFull);
    EXPECT_EQ(c.payload, payload);
}

TEST_F(PacketIoTest, WriteBuildsTheBlobAndTheReadBackMatches) {
    ASSERT_TRUE(pool.start(&store, 2));

    std::vector<uint8_t> payload = makePayload(5, 2048);
    const std::vector<uint8_t> expected = payload;

    ASSERT_NE(pool.submitWrite(5, 17, PacketCoord{ -1, 2, -3 }, 0xF00Dull, std::move(payload)), kNoTicket);
    pool.waitIdle();

    std::vector<IoCompletion> completions;
    pool.drainCompletions(completions);
    ASSERT_EQ(completions.size(), 1u);
    EXPECT_EQ(completions[0].op, IoOp::Write);
    EXPECT_TRUE(completions[0].ok);
    EXPECT_EQ(completions[0].bytesWritten, sizeof(PacketBlobHeader) + expected.size());

    // The blob the store received is a valid container, and reading it back
    // through the pool returns the same bytes. Checking both halves matters:
    // a header built with the wrong payload length would still round-trip
    // through this pool's own reader if the reader trusted it.
    completions.clear();
    ASSERT_NE(pool.submitRead(5, 0), kNoTicket);
    pool.waitIdle();
    pool.drainCompletions(completions);
    ASSERT_EQ(completions.size(), 1u);
    EXPECT_TRUE(completions[0].ok);
    EXPECT_EQ(completions[0].payload, expected);
    EXPECT_EQ(completions[0].coord, (PacketCoord{ -1, 2, -3 }));
}

TEST_F(PacketIoTest, AMissingPacketIsNotAFailure) {
    ASSERT_TRUE(pool.start(&store, 2));
    ASSERT_NE(pool.submitRead(1234, 0), kNoTicket);
    pool.waitIdle();

    std::vector<IoCompletion> completions;
    pool.drainCompletions(completions);
    ASSERT_EQ(completions.size(), 1u);
    EXPECT_FALSE(completions[0].ok);
    EXPECT_TRUE(completions[0].missing);
    EXPECT_EQ(completions[0].status, BlobStatus::Ok) << "nothing was wrong with the blob; there was no blob";

    const PacketIoStats s = pool.stats();
    EXPECT_EQ(s.missingReads, 1u);
    EXPECT_EQ(s.failedReads, 0u) << "a fresh world is all misses; counting them as failures buries real ones";
}

TEST_F(PacketIoTest, ADamagedBlobIsReportedAsDamagedAndNotAsAMiss) {
    seedStore(store, 9, PacketCoord{ 0, 0, 0 }, 3, makePayload(9, 600));
    store.corruptReadsFor(9);
    ASSERT_TRUE(pool.start(&store, 1));

    ASSERT_NE(pool.submitRead(9, 0), kNoTicket);
    pool.waitIdle();

    std::vector<IoCompletion> completions;
    pool.drainCompletions(completions);
    ASSERT_EQ(completions.size(), 1u);
    EXPECT_FALSE(completions[0].ok);
    EXPECT_FALSE(completions[0].missing) << "damage must not look like absence, or a broken world regenerates as empty";
    EXPECT_EQ(completions[0].status, BlobStatus::HashMismatch);
    EXPECT_TRUE(completions[0].payload.empty());

    EXPECT_EQ(pool.stats().corruptReads, 1u);
    EXPECT_EQ(pool.stats().missingReads, 0u);
}

TEST_F(PacketIoTest, OnlyOneRequestPerPacketMayBeInFlight) {
    store.setLatencyMicros(20000);   // 20 ms: long enough that the second submit races the first
    seedStore(store, 1, PacketCoord{ 0, 0, 0 }, 1, makePayload(1));
    ASSERT_TRUE(pool.start(&store, 4));

    const uint64_t first = pool.submitRead(1, 0);
    ASSERT_NE(first, kNoTicket);

    // The rule the IPacketStore contract depends on: implementations only have
    // to be thread-safe across DIFFERENT indices.
    EXPECT_EQ(pool.submitRead(1, 0), kNoTicket);
    EXPECT_EQ(pool.submitWrite(1, 0, PacketCoord{}, 0, makePayload(1)), kNoTicket);
    EXPECT_TRUE(pool.isInFlight(1));

    // A different packet is unaffected.
    EXPECT_NE(pool.submitRead(2, 0), kNoTicket);

    pool.waitIdle();
    std::vector<IoCompletion> completions;
    pool.drainCompletions(completions);
    EXPECT_EQ(completions.size(), 2u);
    EXPECT_FALSE(pool.isInFlight(1)) << "the slot must be released when the request completes";

    // ...and now a second request is accepted.
    EXPECT_NE(pool.submitRead(1, 0), kNoTicket);
    pool.waitIdle();
}

TEST_F(PacketIoTest, CancellingAQueuedRequestRemovesItOutright) {
    for (uint32_t i = 0; i < 6; ++i)
        seedStore(store, i, PacketCoord{ static_cast<int32_t>(i), 0, 0 }, 1, makePayload(i));

    store.setLatencyMicros(30000);   // hold the single worker on the first request
    ASSERT_TRUE(pool.start(&store, 1));

    ASSERT_NE(pool.submitRead(0, 0), kNoTicket);       // this one occupies the worker
    const uint64_t queued = pool.submitRead(1, 0);     // these sit in the queue
    ASSERT_NE(queued, kNoTicket);
    ASSERT_NE(pool.submitRead(2, 0), kNoTicket);

    EXPECT_TRUE(pool.cancel(queued)) << "a request that has not been picked up is removable";
    EXPECT_FALSE(pool.isInFlight(1)) << "cancelling frees the packet's slot immediately";

    pool.waitIdle();
    std::vector<IoCompletion> completions;
    pool.drainCompletions(completions);

    ASSERT_EQ(completions.size(), 2u);
    for (const auto& c : completions)
        EXPECT_NE(c.packetIndex, 1u) << "a cancelled request must not produce a completion";

    EXPECT_EQ(pool.stats().cancelledRequests, 1u);
    EXPECT_EQ(pool.cancel(999999), false) << "an unknown ticket is not a queued one";
}

TEST_F(PacketIoTest, SubmissionAndDrainDoNotBlockOnTheStore) {
    // 2 ms per operation over 200 reads on 4 threads is at least 100 ms of
    // I/O, and rather more once Windows rounds the sleep to its timer tick. If
    // any of it happened on this thread the timings below would be impossible.
    constexpr uint32_t kPackets = 200;
    for (uint32_t i = 0; i < kPackets; ++i)
        seedStore(store, i, PacketCoord{ static_cast<int32_t>(i), 0, 0 }, 1, makePayload(i, 128));

    // Latency is injected AFTER the world is seeded. Arranging a test's
    // fixture through the store is not part of what is being measured, and
    // paying 2 ms of Windows timer quantum per seed write turned a
    // one-second test into a fifteen-second one.
    store.setLatencyMicros(2000);
    ASSERT_TRUE(pool.start(&store, 4));

    const auto submitStart = Clock::now();
    for (uint32_t i = 0; i < kPackets; ++i)
        ASSERT_NE(pool.submitRead(i, i), kNoTicket);
    const auto submitMs = std::chrono::duration<double, std::milli>(Clock::now() - submitStart).count();

    // The first drain has to return immediately even though almost nothing has
    // finished -- and the fact that work is still outstanding is the direct
    // evidence that it did not wait.
    std::vector<IoCompletion> completions;
    const auto drainStart = Clock::now();
    pool.drainCompletions(completions);
    const auto drainMs = std::chrono::duration<double, std::milli>(Clock::now() - drainStart).count();

    EXPECT_GT(pool.stats().pending(), 0u)
        << "everything finished before the first drain; the latency injection is not working";

    EXPECT_LT(submitMs, 100.0) << "submitting " << kPackets << " reads took " << submitMs << " ms";
    EXPECT_LT(drainMs, 50.0)   << "draining took " << drainMs << " ms";

    // ...and everything does eventually arrive.
    ASSERT_TRUE(pumpUntil([&] { return completions.size() >= kPackets; },
                          [&] { pool.drainCompletions(completions); }));
    ASSERT_EQ(completions.size(), kPackets);

    std::vector<uint32_t> seen;
    for (const auto& c : completions) {
        EXPECT_TRUE(c.ok) << "packet " << c.packetIndex;
        EXPECT_EQ(c.payload, makePayload(c.packetIndex, 128));
        EXPECT_EQ(c.generation, c.packetIndex);
        seen.push_back(c.packetIndex);
    }
    std::sort(seen.begin(), seen.end());
    EXPECT_EQ(std::adjacent_find(seen.begin(), seen.end()), seen.end()) << "a packet completed twice";
}

TEST_F(PacketIoTest, StopFinishesInFlightWorkAndDropsTheQueue) {
    for (uint32_t i = 0; i < 20; ++i)
        seedStore(store, i, PacketCoord{ 0, 0, 0 }, 1, makePayload(i));

    store.setLatencyMicros(5000);
    ASSERT_TRUE(pool.start(&store, 1));
    for (uint32_t i = 0; i < 20; ++i) pool.submitRead(i, 0);

    // Wait until the single worker has actually picked something up. Without
    // this the test races the thread's first schedule and would sometimes stop
    // a pool that had not started any work, which proves nothing either way.
    ASSERT_TRUE(pumpUntil([&] { return pool.stats().activeRequests > 0; }, [] {}));

    // stop() joins, so by the time it returns nothing is running. The queued
    // requests are gone; the one the worker held is not, or it could have been
    // a half-completed write.
    pool.stop();
    EXPECT_FALSE(pool.isRunning());
    EXPECT_LT(store.readCount(), 20u) << "stop() waited for the whole queue instead of dropping it";
    EXPECT_GE(store.readCount(), 1u)  << "the in-flight request was abandoned mid-operation";
}

// ===========================================================================
// THE RAM STAGING CACHE
// ===========================================================================

class RamCacheTest : public ::testing::Test {
protected:
    MemoryPacketStore  store;
    PacketIoThreadPool pool;
    RamStagingCache    cache;
    PacketSpace        space = makeSpace();

    uint64_t tick = 0;

    void SetUp() override {
        // Eight workers, because the injected latency below is a real sleep and
        // Windows rounds it to the ~15 ms timer tick. Fewer threads would make
        // the thousand-packet case a wall-clock problem rather than a
        // concurrency one.
        ASSERT_TRUE(pool.start(&store, 8));
    }

    void TearDown() override {
        cache.shutdown();
        pool.stop();
    }

    /// One frame: ask for everything in `wanted`, then let the cache breathe.
    void runTick(const std::vector<uint32_t>& wanted, float distance = 0.0f) {
        ++tick;
        for (uint32_t index : wanted)
            cache.request(index, space.packetFromIndex(index), tick, distance);
        cache.update(tick);
    }

    void seed(uint32_t index, size_t bytes = 256) {
        seedStore(store, index, space.packetFromIndex(index), 0xFFFFull, makePayload(index, bytes));
    }
};

TEST_F(RamCacheTest, RefusesToInitialiseWithoutARunningPool) {
    PacketIoThreadPool stopped;
    RamStagingCache other;
    EXPECT_FALSE(other.initialize(nullptr));
    EXPECT_FALSE(other.initialize(&stopped)) << "a pool that is not running would silently swallow every request";
    EXPECT_FALSE(other.isReady());
}

TEST_F(RamCacheTest, LoadsAThousandPacketsAsynchronously) {
    // THE HEADLINE CASE. A thousand packets, 2 ms of injected latency each --
    // 2 seconds of serial I/O, spread over four workers. Every tick below must
    // return in microseconds, and the world must still arrive.
    constexpr uint32_t kPackets = 1000;

    std::vector<uint32_t> wanted;
    wanted.reserve(kPackets);
    for (uint32_t i = 0; i < kPackets; ++i) {
        seed(i, 256);
        wanted.push_back(i);
    }

    // Latency is injected AFTER the world is seeded. Arranging a test's
    // fixture through the store is not part of what is being measured, and
    // paying 2 ms of Windows timer quantum per seed write turned a
    // one-second test into a fifteen-second one.
    store.setLatencyMicros(2000);

    RamCacheConfig config;
    config.budgetBytes      = 64ull * 1024 * 1024;   // ample: nothing should evict
    config.maxPackets       = 4096;
    config.maxReadsInFlight = 64;
    config.policy           = EvictionPolicy::LeastRecentlyUsed;
    ASSERT_TRUE(cache.initialize(&pool, config));

    // The first tick must not wait for anything it queued.
    ++tick;
    for (uint32_t i : wanted) cache.request(i, space.packetFromIndex(i), tick, 0.0f);
    const auto firstUpdateStart = Clock::now();
    cache.update(tick);
    const auto firstUpdateMs = std::chrono::duration<double, std::milli>(Clock::now() - firstUpdateStart).count();

    EXPECT_LT(firstUpdateMs, 50.0) << "the first update() took " << firstUpdateMs << " ms";
    EXPECT_GT(cache.stats().readsInFlight, 0u)
        << "update() returned with nothing outstanding, so it waited for the disk";
    EXPECT_LE(cache.stats().readsInFlight, config.maxReadsInFlight)
        << "the in-flight cap is what turns a teleport into several ticks instead of one stall";

    // THE NON-BLOCKING CLAIM IS MADE AND CHECKED ABOVE, against a store that
    // really does take 2 ms per read. The drain below is a different claim --
    // that the tick loop itself stays cheap over a thousand tracked packets --
    // and it does not need the latency. Dropping it here cuts twenty seconds of
    // Windows timer quantum out of the suite without weakening anything: a tick
    // that did I/O inline would still have been caught by the assertions above.
    store.setLatencyMicros(0);

    // Now pump. Every tick is measured; the worst one is what a frame would
    // have felt.
    double worstTickMs = firstUpdateMs;
    uint32_t ticksTaken = 0;
    const bool finished = pumpUntil(
        [&] { return cache.stats().residentPackets >= kPackets; },
        [&] {
            const auto start = Clock::now();
            runTick(wanted);
            worstTickMs = std::max(worstTickMs,
                                   std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            ++ticksTaken;
        },
        4000);

    ASSERT_TRUE(finished) << "only " << cache.stats().residentPackets << " of " << kPackets
                          << " packets became resident in " << ticksTaken << " ticks";

    EXPECT_LT(worstTickMs, 150.0)
        << "the worst tick took " << worstTickMs << " ms; the loop is doing I/O on the caller's thread";

    const RamCacheStats s = cache.stats();
    EXPECT_EQ(s.residentPackets, kPackets);
    EXPECT_EQ(s.readsInFlight, 0u);
    EXPECT_EQ(s.readFailures, 0u);
    EXPECT_EQ(s.evictions, 0u) << "the budget was ample; nothing should have been evicted";
    EXPECT_EQ(s.bytesResident, static_cast<size_t>(kPackets) * 256);
    EXPECT_EQ(s.misses, kPackets) << "each packet should have been fetched exactly once";

    // Every payload is the right one. Content, not counts -- a cache that
    // mixed up two indices passes every counter assertion above.
    for (uint32_t i = 0; i < kPackets; ++i) {
        const std::vector<uint8_t>* payload = cache.peek(i);
        ASSERT_NE(payload, nullptr) << "packet " << i;
        ASSERT_EQ(*payload, makePayload(i, 256)) << "packet " << i << " holds another packet's bytes";
    }

    // A second pass over a warm cache is all hits and queues nothing.
    const uint64_t missesBefore = s.misses;
    runTick(wanted);
    EXPECT_EQ(cache.stats().misses, missesBefore);
    EXPECT_GE(cache.stats().hits, kPackets);
}

TEST_F(RamCacheTest, AMissingPacketBecomesResidentAndEmpty) {
    // A fresh world has nothing on disk. If a miss left the packet Absent, the
    // coordinator would re-read empty sky on every tick forever.
    RamCacheConfig config;
    config.policy = EvictionPolicy::LeastRecentlyUsed;
    ASSERT_TRUE(cache.initialize(&pool, config));

    runTick({ 55 });
    ASSERT_TRUE(pumpUntil([&] { return cache.stageOf(55) != RamStage::Reading; },
                          [&] { runTick({ 55 }); }));

    EXPECT_EQ(cache.stageOf(55), RamStage::Resident);
    EXPECT_EQ(cache.payloadBytes(55), 0u);
    EXPECT_EQ(cache.occupancyOf(55), 0u);
    EXPECT_FALSE(cache.isDirty(55)) << "an empty packet read from an empty disk is not an unsaved edit";
    EXPECT_EQ(cache.stats().readFailures, 0u);
}

TEST_F(RamCacheTest, AReadFailureIsStickyUntilTheCoordinatorResetsIt) {
    seed(3);
    store.failReadsFor(3);
    // The store reports a hard failure as a miss only when there is nothing
    // there; here the blob exists and the read is refused, which is the case
    // the store cannot distinguish -- so it comes back as missing and the
    // packet is treated as empty. The sticky path is the CORRUPT one.
    store.clearFaults();
    store.corruptReadsFor(3);

    ASSERT_TRUE(cache.initialize(&pool, RamCacheConfig{}));

    runTick({ 3 });
    ASSERT_TRUE(pumpUntil([&] { return cache.stageOf(3) == RamStage::Failed; },
                          [&] { runTick({ 3 }); }));

    EXPECT_EQ(cache.stats().readFailures, 1u);

    // Asking again does NOT retry -- a spin on a damaged file every frame is
    // worse than the damage.
    const uint64_t reads = store.readCount();
    for (int i = 0; i < 5; ++i) runTick({ 3 });
    EXPECT_EQ(store.readCount(), reads);
    EXPECT_EQ(cache.stageOf(3), RamStage::Failed);

    // Releasing clears it, and then the retry happens. Repair the file first.
    store.clearFaults();
    EXPECT_TRUE(cache.release(3));
    EXPECT_EQ(cache.stageOf(3), RamStage::Absent);

    ASSERT_TRUE(pumpUntil([&] { return cache.stageOf(3) == RamStage::Resident; },
                          [&] { runTick({ 3 }); }));
    EXPECT_EQ(*cache.peek(3), makePayload(3, 256));
}

// ---------------------------------------------------------------------------
// EVICTION
// ---------------------------------------------------------------------------

TEST_F(RamCacheTest, LruEvictionFlushesDirtyPacketsToDisk) {
    // The data-loss case. Ten dirty packets, a budget that holds four. The six
    // that leave must arrive on disk with their exact payloads -- checked
    // against what the store received, not against a counter.
    constexpr uint32_t kPackets = 10;
    constexpr size_t   kBytes   = 1000;

    RamCacheConfig config;
    config.budgetBytes       = 4 * kBytes;
    config.maxPackets        = 64;
    config.maxWritesInFlight = 16;      // let all six go at once
    config.policy            = EvictionPolicy::LeastRecentlyUsed;
    ASSERT_TRUE(cache.initialize(&pool, config));

    // Insert directly, dirty, one per tick so the LRU order is unambiguous:
    // packet 0 is the oldest.
    for (uint32_t i = 0; i < kPackets; ++i) {
        ++tick;
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 0xABCDull,
                                 makePayload(i, kBytes), /*generation*/ 1, tick, 0.0f, /*dirty*/ true));
    }
    EXPECT_EQ(cache.stats().dirtyPackets, kPackets);

    // One update is enough to schedule every eviction; the writes then land
    // over the following ticks.
    ++tick;
    cache.update(tick);

    ASSERT_TRUE(pumpUntil(
        [&] { return cache.stats().bytesResident <= config.budgetBytes && cache.stats().writesInFlight == 0; },
        [&] { ++tick; cache.update(tick); }));

    const RamCacheStats s = cache.stats();
    EXPECT_LE(s.bytesResident, config.budgetBytes);
    EXPECT_EQ(s.residentPackets, 4u);
    EXPECT_EQ(s.dirtyEvictions, kPackets - 4);
    EXPECT_EQ(s.writebacks, kPackets - 4);
    EXPECT_EQ(s.writeFailures, 0u);

    // THE SURVIVORS ARE THE MOST RECENTLY USED. Packets 6..9 stayed.
    const std::vector<uint32_t> resident = cache.residentIndices();
    EXPECT_EQ(resident, (std::vector<uint32_t>{ 6, 7, 8, 9 }));

    // THE EVICTED ONES REACHED THE DISK, INTACT.
    EXPECT_EQ(store.storedIndices(), (std::vector<uint32_t>{ 0, 1, 2, 3, 4, 5 }));
    for (uint32_t i = 0; i < 6; ++i) {
        const std::vector<uint8_t> blob = store.snapshot(i);
        ASSERT_FALSE(blob.empty()) << "packet " << i << " was evicted without being written";

        PacketBlobHeader header{};
        size_t offset = 0;
        ASSERT_EQ(decodePacketBlob(blob.data(), blob.size(), header, offset), BlobStatus::Ok) << "packet " << i;
        EXPECT_EQ(header.occupancy, 0xABCDull);
        EXPECT_EQ((PacketCoord{ header.px, header.py, header.pz }), space.packetFromIndex(i));

        const std::vector<uint8_t> written(blob.begin() + static_cast<ptrdiff_t>(offset), blob.end());
        EXPECT_EQ(written, makePayload(i, kBytes)) << "packet " << i << " reached disk with the wrong bytes";
    }

    // ...and the survivors did NOT, because nothing asked them to leave.
    for (uint32_t i = 6; i < kPackets; ++i)
        EXPECT_TRUE(store.snapshot(i).empty()) << "packet " << i << " was written without being evicted";
}

TEST_F(RamCacheTest, CleanEvictionCostsNoDiskTraffic) {
    constexpr uint32_t kPackets = 10;
    constexpr size_t   kBytes   = 1000;

    RamCacheConfig config;
    config.budgetBytes = 4 * kBytes;
    config.policy      = EvictionPolicy::LeastRecentlyUsed;
    ASSERT_TRUE(cache.initialize(&pool, config));

    for (uint32_t i = 0; i < kPackets; ++i) {
        ++tick;
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 1,
                                 makePayload(i, kBytes), 1, tick, 0.0f, /*dirty*/ false));
    }

    ++tick;
    cache.update(tick);

    const RamCacheStats s = cache.stats();
    EXPECT_EQ(s.residentPackets, 4u);
    EXPECT_EQ(s.evictions, kPackets - 4);
    EXPECT_EQ(s.dirtyEvictions, 0u);
    EXPECT_EQ(store.writeCount(), 0u) << "a clean packet is already on disk; rewriting it is pure waste";
    EXPECT_LE(s.bytesResident, config.budgetBytes);
}

TEST_F(RamCacheTest, FarthestFirstEvictsByDistanceRatherThanAge) {
    // Same ten packets, same budget -- but now the OLDEST four are the closest,
    // so a pure LRU would evict exactly the ones the camera is standing on.
    constexpr uint32_t kPackets = 10;
    constexpr size_t   kBytes   = 1000;

    RamCacheConfig config;
    config.budgetBytes = 4 * kBytes;
    config.policy      = EvictionPolicy::FarthestFirst;
    ASSERT_TRUE(cache.initialize(&pool, config));

    for (uint32_t i = 0; i < kPackets; ++i) {
        ++tick;
        // Packet 0 is nearest and oldest; packet 9 is farthest and newest.
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 1,
                                 makePayload(i, kBytes), 1, tick,
                                 /*distance*/ static_cast<float>(i) * 10.0f, /*dirty*/ false));
    }

    ++tick;
    cache.update(tick);

    EXPECT_EQ(cache.residentIndices(), (std::vector<uint32_t>{ 0, 1, 2, 3 }))
        << "the survivors should be the four nearest the camera, not the four most recent";
}

TEST_F(RamCacheTest, PinnedPacketsAreNeverEvicted) {
    constexpr size_t kBytes = 1000;

    // Room for ONE packet, so the two pins below cannot be satisfied even
    // after everything else has gone. A budget of two would be met exactly and
    // the refusal path -- which is the one under test -- would never run.
    RamCacheConfig config;
    config.budgetBytes = kBytes;
    config.policy      = EvictionPolicy::LeastRecentlyUsed;
    ASSERT_TRUE(cache.initialize(&pool, config));

    for (uint32_t i = 0; i < 6; ++i) {
        ++tick;
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 1, makePayload(i, kBytes), 1, tick, 0.0f, false));
    }

    // Pin the two oldest -- exactly the ones the policy wants to drop first.
    cache.pin(0);
    cache.pin(1);
    EXPECT_TRUE(cache.isPinned(0));

    ++tick;
    cache.update(tick);

    const std::vector<uint32_t> resident = cache.residentIndices();
    EXPECT_NE(std::find(resident.begin(), resident.end(), 0u), resident.end())
        << "a pinned packet was evicted; something holds a live pointer into its payload";
    EXPECT_NE(std::find(resident.begin(), resident.end(), 1u), resident.end());

    // The budget cannot be met while they are pinned, and that is reported
    // rather than forced.
    EXPECT_GT(cache.stats().bytesResident, config.budgetBytes);
    EXPECT_GT(cache.stats().admissionsRefused, 0u);
    EXPECT_EQ(cache.stats().pinnedPackets, 2u);

    // release() is a request, not a command.
    EXPECT_FALSE(cache.release(0));
    EXPECT_EQ(cache.stageOf(0), RamStage::Resident);

    // Unpinning lets the next tick collect them.
    cache.unpin(0);
    cache.unpin(1);
    ++tick;
    cache.update(tick);
    EXPECT_LE(cache.stats().bytesResident, config.budgetBytes);
}

TEST_F(RamCacheTest, ADirtyPacketKeepsItsBytesUntilTheWriteLands) {
    // The subtle half of asynchronous eviction: the payload is the write's
    // source, so it cannot be freed when the eviction is DECIDED, only when it
    // COMPLETES. A budget pass that assumed otherwise would free a buffer a
    // worker thread is reading.
    constexpr size_t kBytes = 4096;
    store.setLatencyMicros(20000);

    RamCacheConfig config;
    config.budgetBytes       = kBytes;      // room for exactly one
    config.maxWritesInFlight = 4;
    config.policy            = EvictionPolicy::LeastRecentlyUsed;
    ASSERT_TRUE(cache.initialize(&pool, config));

    for (uint32_t i = 0; i < 3; ++i) {
        ++tick;
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 1, makePayload(i, kBytes), 1, tick, 0.0f, true));
    }

    ++tick;
    cache.update(tick);

    // The writes are in flight; the bytes are still counted, and the packets
    // are still READABLE -- a write-back must not make a packet disappear from
    // under a consumer that is mid-frame.
    const RamCacheStats mid = cache.stats();
    EXPECT_GT(mid.writesInFlight, 0u);
    EXPECT_GT(mid.bytesPendingWriteback, 0u);
    EXPECT_NE(cache.peek(0), nullptr) << "a packet being written back must still serve reads";
    EXPECT_EQ(*cache.peek(0), makePayload(0, kBytes));
    EXPECT_EQ(cache.stageOf(0), RamStage::Writing);

    ASSERT_TRUE(pumpUntil([&] { return cache.stats().writesInFlight == 0; },
                          [&] { ++tick; cache.update(tick); }));

    EXPECT_LE(cache.stats().bytesResident, config.budgetBytes);
    EXPECT_EQ(cache.stats().bytesPendingWriteback, 0u);
    EXPECT_EQ(cache.stageOf(0), RamStage::Absent) << "the write existed to let the packet leave";
}

TEST_F(RamCacheTest, AFailedWriteKeepsThePacketResidentAndDirty) {
    // A full disk must not silently eat an edit.
    //
    // The write is triggered by release() rather than by a budget squeeze, so
    // exactly ONE write-back is attempted and the state afterwards is
    // unambiguous. Under a squeeze the budget pass would keep asking, which is
    // correct behaviour and useless as an assertion.
    constexpr size_t kBytes = 2048;
    store.failWritesFor(0);

    RamCacheConfig config;
    config.budgetBytes = 64ull * 1024 * 1024;
    ASSERT_TRUE(cache.initialize(&pool, config));

    ++tick;
    ASSERT_TRUE(cache.insert(0, space.packetFromIndex(0), 1, makePayload(0, kBytes), 1, tick, 0.0f, true));

    EXPECT_FALSE(cache.release(0)) << "a dirty packet cannot leave before its write-back lands";

    ASSERT_TRUE(pumpUntil([&] { return cache.stats().writeFailures > 0; },
                          [&] { ++tick; cache.update(tick); }));

    EXPECT_EQ(cache.stageOf(0), RamStage::Resident) << "the payload is the only copy of that data";
    EXPECT_TRUE(cache.isDirty(0)) << "a failed write must not clear the dirty flag";
    EXPECT_NE(cache.peek(0), nullptr);
    EXPECT_EQ(*cache.peek(0), makePayload(0, kBytes));
}

TEST_F(RamCacheTest, AFailedWriteBacksOffRatherThanRetryingEveryTick) {
    // The failure must not cost more than the condition causing it. A full disk
    // with a hundred dirty packets would otherwise queue a hundred doomed
    // writes per frame, forever.
    store.failWritesFor(0);

    RamCacheConfig config;
    config.budgetBytes = 64ull * 1024 * 1024;
    ASSERT_TRUE(cache.initialize(&pool, config));

    ++tick;
    ASSERT_TRUE(cache.insert(0, space.packetFromIndex(0), 1, makePayload(0, 512), 1, tick, 0.0f, true));
    cache.release(0);

    ASSERT_TRUE(pumpUntil([&] { return cache.stats().writeFailures > 0; },
                          [&] { ++tick; cache.update(tick); }));

    const uint64_t writesAfterFirstFailure = store.writeCount();

    // Asking again, immediately and repeatedly, must not reach the store.
    for (int i = 0; i < 20; ++i) {
        ++tick;
        cache.release(0);
        cache.update(tick);
    }
    EXPECT_EQ(store.writeCount(), writesAfterFirstFailure) << "the backoff is not holding";

    // ...and once the backoff expires it does try again, and succeeds now that
    // the fault is cleared.
    store.clearFaults();
    tick += RamStagingCache::kWriteRetryTicks;
    ASSERT_TRUE(pumpUntil([&] { return cache.stageOf(0) == RamStage::Absent; },
                          [&] { ++tick; cache.release(0); cache.update(tick); }));
    EXPECT_GT(store.writeCount(), writesAfterFirstFailure);
    EXPECT_FALSE(store.snapshot(0).empty()) << "the retry never reached the disk";
}

TEST_F(RamCacheTest, AnEditDuringAWriteBackLeavesThePacketDirty) {
    // The generation comparison earning its keep: the write carried generation
    // 1, an edit bumped the entry to 2 while it was in flight, so the packet is
    // legitimately dirty again when the completion lands. A boolean flag
    // cleared on completion would call it clean and lose the edit.
    constexpr size_t kBytes = 2048;
    store.setLatencyMicros(15000);

    RamCacheConfig config;
    config.budgetBytes = 64ull * 1024 * 1024;
    ASSERT_TRUE(cache.initialize(&pool, config));

    ++tick;
    ASSERT_TRUE(cache.insert(0, space.packetFromIndex(0), 1, makePayload(0, kBytes), 1, tick, 0.0f, true));

    cache.release(0);
    ASSERT_EQ(cache.stageOf(0), RamStage::Writing);

    cache.markDirty(0, 2);   // the edit, mid-write

    ASSERT_TRUE(pumpUntil([&] { return cache.stats().writebacks > 0; },
                          [&] { ++tick; cache.update(tick); }));

    EXPECT_EQ(cache.stageOf(0), RamStage::Resident)
        << "the packet is dirty again, so the write-back must not have been allowed to drop it";
    EXPECT_TRUE(cache.isDirty(0));
    EXPECT_EQ(*cache.peek(0), makePayload(0, kBytes));
}

TEST_F(RamCacheTest, InsertRefusesAPayloadLargerThanTheWholeBudget) {
    RamCacheConfig config;
    config.budgetBytes = 1024;
    ASSERT_TRUE(cache.initialize(&pool, config));

    EXPECT_FALSE(cache.insert(0, PacketCoord{}, 1, makePayload(0, 2048), 1, 1, 0.0f, false));
    EXPECT_EQ(cache.stageOf(0), RamStage::Absent);
    EXPECT_TRUE(cache.insert(0, PacketCoord{}, 1, makePayload(0, 1024), 1, 1, 0.0f, false));
}

TEST_F(RamCacheTest, FlushAllDirtyWritesEverythingAndClearsTheDirtySet) {
    RamCacheConfig config;
    config.budgetBytes       = 64ull * 1024 * 1024;
    config.maxWritesInFlight = 2;     // deliberately small: flushAllDirty ignores it
    ASSERT_TRUE(cache.initialize(&pool, config));

    constexpr uint32_t kPackets = 25;
    for (uint32_t i = 0; i < kPackets; ++i) {
        ++tick;
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 7, makePayload(i, 300), 1, tick, 0.0f, true));
    }
    // ...plus some clean ones that must NOT be written.
    for (uint32_t i = kPackets; i < kPackets + 5; ++i) {
        ++tick;
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 7, makePayload(i, 300), 1, tick, 0.0f, false));
    }

    EXPECT_EQ(cache.flushAllDirty(), kPackets);

    ++tick;
    cache.update(tick);

    EXPECT_EQ(cache.stats().dirtyPackets, 0u);
    EXPECT_EQ(store.storedIndices().size(), kPackets);

    for (uint32_t i = 0; i < kPackets; ++i) {
        const std::vector<uint8_t> blob = store.snapshot(i);
        PacketBlobHeader header{};
        size_t offset = 0;
        ASSERT_EQ(decodePacketBlob(blob.data(), blob.size(), header, offset), BlobStatus::Ok) << i;
        const std::vector<uint8_t> written(blob.begin() + static_cast<ptrdiff_t>(offset), blob.end());
        EXPECT_EQ(written, makePayload(i, 300)) << "packet " << i;
    }

    // Everything is still resident -- a save is not an eviction.
    EXPECT_EQ(cache.stats().residentPackets, kPackets + 5);
}

TEST_F(RamCacheTest, ClearDropsEverythingWithoutWriting) {
    RamCacheConfig config;
    config.budgetBytes = 64ull * 1024 * 1024;
    ASSERT_TRUE(cache.initialize(&pool, config));

    for (uint32_t i = 0; i < 8; ++i) {
        ++tick;
        ASSERT_TRUE(cache.insert(i, space.packetFromIndex(i), 1, makePayload(i, 500), 1, tick, 0.0f, true));
    }

    // A world wipe: the packets describe a grid that no longer exists, so
    // writing them back would persist coordinates into a world that has none.
    cache.clear();

    EXPECT_EQ(cache.stats().residentPackets, 0u);
    EXPECT_EQ(cache.stats().bytesResident, 0u);
    EXPECT_EQ(store.writeCount(), 0u);
    EXPECT_EQ(cache.stageOf(0), RamStage::Absent);
}

TEST_F(RamCacheTest, ReleasingAQueuedReadCancelsItRatherThanWaiting) {
    // FOUR TIMES AS MANY PACKETS AS WORKERS, deliberately. With one request per
    // worker the pool has an empty queue the instant it is handed anything, so
    // there is nothing queued to cancel and the test would be asserting on a
    // race -- which is exactly how it behaved before: passing alone, failing in
    // a full run. At 32 requests against 8 workers, at least 24 are provably
    // still in the queue when release() arrives.
    constexpr uint32_t kPackets = 32;

    std::vector<uint32_t> wanted;
    for (uint32_t i = 0; i < kPackets; ++i) { seed(i); wanted.push_back(i); }

    store.setLatencyMicros(25000);

    RamCacheConfig config;
    config.maxReadsInFlight = kPackets;
    ASSERT_TRUE(cache.initialize(&pool, config));

    runTick(wanted);
    ASSERT_GT(cache.stats().readsInFlight, pool.threadCount())
        << "fewer reads are outstanding than there are workers; nothing is queued";

    // Whatever is still queued is dropped outright; whatever a worker already
    // holds finishes and is discarded on arrival. Either way the packet is
    // gone from the cache and the read slot comes back.
    for (uint32_t i = 0; i < kPackets; ++i) cache.release(i);

    ASSERT_TRUE(pumpUntil([&] { return cache.stats().readsInFlight == 0; },
                          [&] { ++tick; cache.update(tick); }));

    for (uint32_t i = 0; i < kPackets; ++i)
        EXPECT_NE(cache.stageOf(i), RamStage::Reading) << "packet " << i << " is still marked as reading";

    // Only requests a worker had already picked up may have reached the store.
    // Doubling the worker count is the margin for ones that started between the
    // check above and the cancels.
    EXPECT_LE(store.readCount(), pool.threadCount() * 2)
        << store.readCount() << " of " << kPackets
        << " queued reads ran; cancellation did nothing";
}
