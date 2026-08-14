/**
 * @file packetIoThread.h
 * @brief The only place in the streaming system that blocks.
 *
 * A fixed pool of worker threads sitting on a request queue, and a completion
 * queue the editor thread drains once per tick. Every file read, every file
 * write, every blob encode and every hash lives behind it. The contract the
 * rest of the design is written against is one sentence:
 *
 *     submit* and drainCompletions() NEVER block on I/O.
 *
 * ── WHY THE BLOB IS BUILT ON THE WORKER ──────────────────────────────────────
 *
 * submitWrite() takes the packet's coordinate, occupancy and payload, not a
 * finished blob. Wrapping a payload costs a header, a copy and an FNV pass over
 * ~180 KiB, and paying that on the editor thread would put a measurable stall
 * into every eviction -- the exact thing the pool exists to prevent. The
 * payload is moved into the request, so the submit itself is a pointer swap.
 *
 * Reads are symmetric: the worker validates the blob and hands back a payload,
 * so a corrupt file is a failed completion rather than something the caller has
 * to remember to check.
 *
 * ── ONE OUTSTANDING REQUEST PER PACKET ───────────────────────────────────────
 *
 * The pool refuses a second request for a packet that already has one in
 * flight, and returns kNoTicket. That single rule is what lets IPacketStore
 * implementations be thread-safe only across DIFFERENT indices, and it is also
 * what stops a read racing its own write-back. The caller does not have to
 * track it -- the refusal is the tracking.
 *
 * ── CANCELLATION IS BEST-EFFORT AND SAYS SO ──────────────────────────────────
 *
 * cancel() drops a request that has not been picked up yet. One already in a
 * worker's hands runs to completion and is delivered with `cancelled` set,
 * because the alternative is a thread that can be interrupted mid-write. The
 * caller discards it; nothing is lost either way, because a cancelled read
 * published nothing and a cancelled write had already been superseded.
 */

#pragma once

#include "compute/streaming/packetSpace.h"
#include "compute/streaming/packetStore.h"
#include "compute/streaming/voxelPacket.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::streaming {

    enum class IoOp : uint8_t { Read, Write };

    const char* toString(IoOp op);

    /// Returned by submitRead()/submitWrite() when the request was refused --
    /// the pool is not running, or the packet already has one in flight.
    constexpr uint64_t kNoTicket = 0;

    /// One finished operation, as the editor thread sees it.
    struct IoCompletion {
        IoOp     op          = IoOp::Read;
        uint64_t ticket      = kNoTicket;
        uint32_t packetIndex = kInvalidPacketIndex;

        /// Carried through untouched from the submit. The caller's own
        /// generation, so a completion that landed after a newer edit can be
        /// recognised as stale without a side table.
        uint64_t generation = 0;

        bool ok        = false;  ///< The store call succeeded AND the blob validated.
        bool cancelled = false;  ///< Ran anyway; the caller asked for it to be dropped.
        bool missing   = false;  ///< Read only: nothing stored for this packet. Not an error.

        /// Read only: why a blob was refused. Ok when there was nothing wrong
        /// with it or the read never got that far.
        BlobStatus status = BlobStatus::Ok;

        // ── Read results ─────────────────────────────────────────────────────
        PacketCoord          coord{};
        uint64_t             occupancy = 0;
        std::vector<uint8_t> payload;

        /// Write only: bytes actually put on disk, header included.
        size_t bytesWritten = 0;
    };

    struct PacketIoStats {
        uint32_t queuedReads    = 0;  ///< Submitted, not yet picked up.
        uint32_t queuedWrites   = 0;
        uint32_t activeRequests = 0;  ///< In a worker's hands right now.
        uint32_t readyCount     = 0;  ///< Completed, not yet drained.

        uint64_t completedReads   = 0;
        uint64_t completedWrites  = 0;
        uint64_t failedReads      = 0;
        uint64_t failedWrites     = 0;
        uint64_t missingReads     = 0;  ///< Packet was not on disk. Normal for a fresh world.
        uint64_t corruptReads     = 0;  ///< Blob was there and did not validate. Never normal.
        uint64_t cancelledRequests = 0;

        /// Total outstanding work -- what a "pending I/O" readout should show.
        uint32_t pending() const { return queuedReads + queuedWrites + activeRequests; }
    };

    class PacketIoThreadPool {
    public:
        ~PacketIoThreadPool();

        /**
         * @brief Starts @p threadCount workers against @p store.
         *
         * @param threadCount Clamped to at least 1. Two is a sensible default
         *        for a spinning disk and four for an NVMe; more than that and
         *        the queue is not the bottleneck any more.
         * @return false if @p store is null or the pool is already running.
         */
        bool start(IPacketStore* store, uint32_t threadCount = 2);

        /// Stops the workers, joining them. Requests still queued are dropped;
        /// requests in flight run to completion first, because a worker in the
        /// middle of a write must not be abandoned there.
        void stop();

        bool isRunning() const { return m_running.load(); }
        uint32_t threadCount() const { return static_cast<uint32_t>(m_workers.size()); }

        // ── Submission ───────────────────────────────────────────────────────

        /// @return A ticket, or kNoTicket if the packet already has a request
        ///         in flight or the pool is stopped.
        uint64_t submitRead(uint32_t packetIndex, uint64_t generation);

        /**
         * @brief Queues a write-back. @p payload is MOVED FROM.
         *
         * The header is built and the payload hashed on the worker, so this
         * call is a queue push and a vector move and nothing else.
         */
        uint64_t submitWrite(uint32_t packetIndex, uint64_t generation,
                             const PacketCoord& coord, uint64_t occupancy,
                             std::vector<uint8_t>&& payload);

        /// Drops @p ticket if it has not been picked up. Returns true if it was
        /// removed from the queue outright; false means it is already running
        /// and will arrive with `cancelled` set.
        bool cancel(uint64_t ticket);

        /// True if the packet has a request queued or running.
        bool isInFlight(uint32_t packetIndex) const;

        // ── Completion ───────────────────────────────────────────────────────

        /**
         * @brief Moves every finished request into @p out. Never blocks.
         *
         * Appends rather than replaces, so a caller can drain several pools
         * into one buffer. The pool holds no reference to what it hands over.
         */
        void drainCompletions(std::vector<IoCompletion>& out);

        /// Blocks until nothing is queued or running. TEARDOWN AND TESTS ONLY
        /// -- the editor tick must never call it.
        void waitIdle();

        PacketIoStats stats() const;

    private:
        struct Request {
            IoOp        op = IoOp::Read;
            uint64_t    ticket = kNoTicket;
            uint32_t    packetIndex = kInvalidPacketIndex;
            uint64_t    generation = 0;
            PacketCoord coord{};
            uint64_t    occupancy = 0;
            std::vector<uint8_t> payload;   ///< Write only.
        };

        void workerMain();
        void runRequest(Request& request, IoCompletion& out);

        IPacketStore* m_store = nullptr;

        std::vector<std::thread> m_workers;
        std::atomic<bool> m_running{ false };

        mutable std::mutex      m_mutex;
        std::condition_variable m_wake;      ///< Workers wait here for requests.
        std::condition_variable m_idle;      ///< waitIdle() waits here.

        std::deque<Request>       m_queue;
        std::vector<IoCompletion> m_ready;

        /// Packets with a request queued or running. The one-per-packet rule.
        std::unordered_set<uint32_t> m_inFlight;

        /// Tickets asked to stop. Checked when a request is dequeued and again
        /// after it runs, so a cancel that arrives mid-flight still marks the
        /// completion rather than being silently lost.
        std::unordered_set<uint64_t> m_cancelled;

        uint32_t m_active = 0;
        uint64_t m_nextTicket = 1;

        PacketIoStats m_counters;   ///< The cumulative half; guarded by m_mutex.
    };

} // namespace compute::streaming
