/**
 * @file ramStagingCache.h
 * @brief Tier 2. The compressed packets held in system memory.
 *
 * Between a disk that is milliseconds away and a GPU pool that is measured in
 * hundreds of megabytes, this is where the world actually lives. It holds
 * COMPRESSED payloads -- a packet is ~2 MiB of raw LOD0 density and roughly a
 * tenth of that encoded -- so a budget in the low hundreds of megabytes covers
 * a streaming window several times larger than VRAM ever could.
 *
 * ── WHAT IT OWNS ─────────────────────────────────────────────────────────────
 *
 * The host payload bytes, and only those. It does not own the packet's identity
 * (that is the coordinator's table), it does not know about VRAM, and it does
 * not decide what the camera wants. It answers three questions:
 *
 *     request()   make this packet resident, whatever that takes
 *     peek()      is it here right now, and where
 *     release()   I no longer need it; write it back if it is dirty
 *
 * ...and enforces one budget.
 *
 * ── THE TWO EVICTION POLICIES, AND WHY BOTH ──────────────────────────────────
 *
 * FarthestFirst is what the editor runs: the packet furthest from the camera
 * goes first, because distance is what the next tick is going to ask for and
 * recency is only a proxy for it. LeastRecentlyUsed is what a headless consumer
 * with no camera runs -- a bake sweep, a save, the test suite -- where every
 * packet's distance is zero and a distance-ranked policy degenerates into
 * arbitrary order.
 *
 * They are the same code path with a different comparator, and having both is
 * not indecision: a cache that only knew about distance would evict a packet a
 * background job was working through for no reason other than that the camera
 * had moved.
 *
 * ── DIRTY EVICTION IS ASYNCHRONOUS, AND THE BUDGET WAITS FOR IT ──────────────
 *
 * Evicting a clean packet frees its bytes immediately. Evicting a DIRTY one
 * cannot: the payload is the write's source and has to stay alive until the
 * worker is done with it. So a dirty eviction moves the packet to Writing,
 * leaves its bytes counted against the budget, and frees them when the
 * completion arrives. A tick that cannot get under budget because everything in
 * it is being written back is not an error -- it is back-pressure, and
 * `stats().bytesPendingWriteback` is where you see it.
 *
 * ── THREAD SAFETY ────────────────────────────────────────────────────────────
 *
 * Every public method takes the cache's mutex. The tick thread drives it; a
 * bake worker or the metrics UI may read it concurrently.
 *
 * What the mutex does NOT protect is the payload behind a pointer peek() has
 * already returned. That pointer outlives the lock, and update() may evict the
 * entry under it on the next tick. Pinning is what makes it safe, and pinning
 * is the CALLER's job -- peek() deliberately does not pin, because the common
 * case reads the payload and is done with it before update() runs, and a peek
 * that pinned would need an unpin on every early return in every caller.
 */

#pragma once

#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/packetSpace.h"
#include "compute/streaming/voxelPacket.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace compute::streaming {

    enum class EvictionPolicy : uint8_t {
        FarthestFirst = 0,  ///< Rank by distance from the camera, then by age.
        LeastRecentlyUsed,  ///< Rank by age alone. For consumers with no camera.
    };

    struct RamCacheConfig {
        /**
         * @brief Payload bytes the cache may hold.
         *
         * The default is 384 MiB. Sized from the measured codec ratio: the
         * volumetric benchmark reports 11.76x on heightmap terrain, so a packet
         * of 64 chunks (2 MiB raw) is ~178 KiB encoded, and 384 MiB is roughly
         * 2,200 packets -- about 140,000 macro-chunks, which is a streaming
         * window several times wider than the VRAM tier can hold and still a
         * small fraction of a workstation's RAM.
         */
        size_t budgetBytes = 384ull * 1024 * 1024;

        /// Hard ceiling on entries, independent of bytes. Stops a world of
        /// pathologically small packets from costing a million map nodes.
        uint32_t maxPackets = 8192;

        /// Reads that may be outstanding at once. The queue is what turns a
        /// teleport into several ticks of streaming instead of ten thousand
        /// queued reads, and it is the number to raise if the world is visibly
        /// filling in behind the camera.
        uint32_t maxReadsInFlight = 24;

        /// Write-backs that may be outstanding at once. Lower than the read
        /// budget on purpose: reads are on the critical path for what the user
        /// is looking at, writes are not.
        uint32_t maxWritesInFlight = 8;

        EvictionPolicy policy = EvictionPolicy::FarthestFirst;
    };

    struct RamCacheStats {
        uint32_t residentPackets = 0;
        uint32_t readsInFlight   = 0;
        uint32_t writesInFlight  = 0;
        uint32_t pinnedPackets   = 0;
        uint32_t dirtyPackets    = 0;
        uint32_t failedPackets   = 0;

        size_t   bytesResident = 0;
        size_t   bytesBudget   = 0;

        /// Bytes belonging to packets that are being written back. Counted
        /// against the budget and not yet reclaimable -- see the header.
        size_t   bytesPendingWriteback = 0;

        uint64_t hits            = 0;  ///< request() found it already resident.
        uint64_t misses          = 0;  ///< request() had to go to disk.
        uint64_t evictions       = 0;
        uint64_t dirtyEvictions  = 0;
        uint64_t writebacks      = 0;  ///< Completed successfully.
        uint64_t readFailures    = 0;
        uint64_t writeFailures   = 0;
        uint64_t admissionsRefused = 0; ///< Budget could not be made; see update().

        float utilisation() const {
            return bytesBudget ? static_cast<float>(bytesResident) / static_cast<float>(bytesBudget) : 0.0f;
        }
    };

    /// What request() decided to do. The coordinator drives the packet's state
    /// machine off this rather than re-deriving it.
    enum class RamRequestResult : uint8_t {
        Resident = 0,   ///< Already here. Use it now.
        Queued,         ///< A read was submitted this call.
        AlreadyQueued,  ///< A read was already in flight.
        Refused,        ///< No read slot free this tick. Ask again next tick.
        Failed,         ///< The last attempt failed; the coordinator must reset it.
    };

    const char* toString(RamRequestResult result);

    class RamStagingCache {
    public:
        /// Ticks a packet waits after a FAILED write-back before it is retried.
        /// One second at 60 Hz: long enough that a full disk is not a busy loop,
        /// short enough that a transient failure heals within a save. Public
        /// because it is a policy figure, and because a test that guessed it
        /// would silently stop testing the backoff the day it changed.
        static constexpr uint64_t kWriteRetryTicks = 60;

        /**
         * @param io Must already be started. The cache submits into it and
         *           drains it in update(); nothing else may drain the same pool
         *           or completions will go missing.
         */
        bool initialize(PacketIoThreadPool* io, const RamCacheConfig& config = {});
        void shutdown();

        bool isReady() const { return m_io != nullptr; }

        void setConfig(const RamCacheConfig& config);
        RamCacheConfig config() const;

        // ── The three questions ──────────────────────────────────────────────

        /**
         * @brief Wants @p packetIndex in RAM, and says what that will take.
         *
         * Records the tick and distance whether or not it does any work, so a
         * packet that is already resident stays ranked correctly. Safe and
         * cheap to call every tick for every packet in the prefetch radius --
         * that is the intended use.
         */
        RamRequestResult request(uint32_t packetIndex, const PacketCoord& coord,
                                 uint64_t tick, float distance);

        /// Re-ranks a resident packet without ever scheduling a read. What a
        /// consumer that does not want to *cause* loading uses.
        void touch(uint32_t packetIndex, uint64_t tick, float distance);

        /**
         * @brief The resident payload, or null.
         *
         * THE POINTER IS ONLY VALID WHILE THE PACKET IS PINNED. update() may
         * evict on any tick, and an eviction frees the vector. Anything holding
         * the pointer across a tick boundary -- an upload, a decode, an encode
         * -- must pin() first and unpin() when it is done. Anything reading it
         * within the same tick, before update(), does not need to.
         */
        const std::vector<uint8_t>* peek(uint32_t packetIndex) const;

        /// The packet's residency, as this tier sees it.
        RamStage stageOf(uint32_t packetIndex) const;

        /// Payload bytes held for a packet, 0 if not resident.
        size_t payloadBytes(uint32_t packetIndex) const;

        uint64_t occupancyOf(uint32_t packetIndex) const;

        /**
         * @brief Puts a payload into the cache directly, bypassing the disk.
         *
         * The inbound half of every producer that is not a file read: a fresh
         * encode from the bake pipeline, or a packet coming back down out of
         * VRAM. @p payload is MOVED FROM.
         *
         * @param dirty True when the payload differs from what is on disk,
         *        which is the case for everything except a VRAM download of a
         *        packet that was never edited. Getting this wrong in the false
         *        direction silently discards user edits, so the default is true
         *        and callers opt out explicitly.
         * @return false if the payload alone exceeds the whole budget.
         */
        bool insert(uint32_t packetIndex, const PacketCoord& coord, uint64_t occupancy,
                    std::vector<uint8_t>&& payload, uint64_t generation,
                    uint64_t tick, float distance, bool dirty = true);

        /**
         * @brief Says the packet is no longer wanted resident.
         *
         * Clean packets are dropped immediately. Dirty ones move to Writing and
         * their bytes stay counted until the write-back lands. Pinned packets
         * are ignored -- release() is a request, not a command, and something
         * holding a pin has a live pointer into the payload.
         *
         * @return true if the packet is gone from the cache right now.
         */
        bool release(uint32_t packetIndex);

        // ── Pins and dirt ────────────────────────────────────────────────────

        void pin(uint32_t packetIndex);
        void unpin(uint32_t packetIndex);
        bool isPinned(uint32_t packetIndex) const;

        /// Marks the payload as differing from disk, at @p generation. One-way
        /// until a write-back completes carrying that same generation.
        void markDirty(uint32_t packetIndex, uint64_t generation);
        bool isDirty(uint32_t packetIndex) const;

        // ── The tick ─────────────────────────────────────────────────────────

        /**
         * @brief Harvest completions, enforce the budget, issue write-backs.
         *
         * Call once per frame. In order, and the order matters:
         *
         *   1. Drain the I/O pool. Reads become resident, writes clear dirt and
         *      free bytes. Doing this first means the budget pass below sees
         *      the memory that was just reclaimed.
         *   2. Evict down to the budget, ranked by the configured policy.
         *      Pinned and in-flight packets are skipped, never forced.
         *   3. Nothing else. Reads are submitted by request(), not here, so a
         *      tick that nobody asked anything of costs one drain.
         *
         * @param outCompletions Optional. Receives the drained completions so a
         *        coordinator can update its own packet table from the same
         *        events, rather than polling this class for changes.
         */
        void update(uint64_t tick, std::vector<IoCompletion>* outCompletions = nullptr);

        /**
         * @brief Queues a write-back for every dirty packet and waits for the
         *        pool to go idle.
         *
         * TEARDOWN AND EXPLICIT SAVES ONLY. It blocks, which is exactly what
         * the rest of this class exists to avoid, and it ignores
         * maxWritesInFlight because a save that respected the streaming budget
         * would take minutes.
         *
         * @return Packets written.
         */
        uint32_t flushAllDirty();

        /// Drops everything, dirty included, without writing. For a world wipe,
        /// where the packets describe a grid that no longer exists.
        void clear();

        RamCacheStats stats() const;

        /// Resident packet indices, ascending. For tests and the metrics panel.
        std::vector<uint32_t> residentIndices() const;

    private:
        struct Entry {
            PacketCoord coord{};
            uint64_t    occupancy = 0;

            std::vector<uint8_t> payload;

            RamStage stage = RamStage::Absent;

            uint64_t generation     = 0;
            uint64_t diskGeneration = 0;

            uint64_t lastTouchTick = 0;
            float    lastDistance  = 0.0f;
            uint32_t pins          = 0;

            /// Ticket of the read or write in flight, so a cancel can name it.
            uint64_t ticket = kNoTicket;

            /**
             * @brief Whether the write-back in flight exists so the packet can
             *        LEAVE, or merely so it is safe on disk.
             *
             * The two look identical from the store's side and mean opposite
             * things here. An eviction's write is followed by a drop; a save's
             * write is followed by nothing, because flushAllDirty() is not an
             * eviction and a save that emptied the cache would stall the next
             * frame reloading everything the user is looking at.
             */
            bool evictAfterWrite = false;

            /// Set after a failed write. No further write-back is attempted
            /// until the tick counter passes it. Without a backoff, a full disk
            /// makes every tick resubmit every dirty packet forever -- the
            /// failure would cost more than the condition causing it.
            uint64_t retryAfterTick = 0;

            bool dirty() const { return generation != diskGeneration; }
        };

        // All of these assume the caller already holds m_mutex.
        void applyCompletion(const IoCompletion& completion);
        void enforceBudget(uint64_t tick);
        bool submitWriteback(uint32_t packetIndex, Entry& entry, bool evictAfterWrite);
        void dropEntry(uint32_t packetIndex, Entry& entry);

        /// Bytes the cache will hold once every write-back in flight has landed
        /// and its packet has been dropped. THE FIGURE THE BUDGET PASS RANKS
        /// AGAINST -- using bytesResident instead makes the pass evict the whole
        /// cache, because a dirty eviction frees nothing until it completes and
        /// the loop would go round again for every packet it had already
        /// scheduled.
        size_t effectiveBytes() const {
            return m_bytesResident > m_bytesPendingWriteback
                 ? m_bytesResident - m_bytesPendingWriteback : 0;
        }

        PacketIoThreadPool* m_io = nullptr;

        mutable std::mutex m_mutex;
        RamCacheConfig     m_config;
        RamCacheStats      m_counters;   ///< The cumulative half only.

        std::unordered_map<uint32_t, Entry> m_entries;

        size_t   m_bytesResident = 0;

        /// Bytes belonging to entries whose write-back is in flight AND whose
        /// completion will drop them. Not simply "bytes in Writing": a save's
        /// write leaves the packet resident and so reclaims nothing.
        size_t   m_bytesPendingWriteback = 0;

        uint32_t m_readsInFlight  = 0;
        uint32_t m_writesInFlight = 0;

        /// The tick update() was last called with. Held because completions are
        /// applied deep inside the drain, where the tick is not a parameter,
        /// and the write-failure backoff needs it.
        uint64_t m_currentTick = 0;

        /// Scratch reused across ticks so the eviction pass does not allocate.
        std::vector<IoCompletion> m_drained;
        std::vector<uint32_t>     m_evictionOrder;
    };

} // namespace compute::streaming
