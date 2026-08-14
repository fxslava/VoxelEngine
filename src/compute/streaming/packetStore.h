/**
 * @file packetStore.h
 * @brief Tier 3. Where a packet lives when it is nowhere else.
 *
 * An interface plus two implementations, and the interface is the point: every
 * method here is BLOCKING and is called only from a PacketIoThreadPool worker.
 * Nothing on the editor thread may touch a store directly. That is not a
 * convention -- it is the only reason the rest of the system can be written
 * without a single file handle in it.
 *
 * FilePacketStore is the real one: a directory, one file per packet, written
 * through a temporary and renamed into place. MemoryPacketStore is the mock the
 * suites run against, and it is a first-class citizen rather than a test double
 * bolted on afterwards -- it can inject latency, refuse reads, refuse writes and
 * corrupt payloads on the way out, because every one of those is a real disk
 * behaviour that the tiers above have to survive and none of them can be
 * provoked reliably from a real filesystem.
 *
 * WHAT A STORE DOES NOT DO
 *
 * It does not validate blobs. read() hands back whatever bytes it found, and
 * decodePacketBlob() in the I/O worker decides whether they are a packet. The
 * split matters: a store that silently swallowed a corrupt blob would report a
 * miss, and a miss is indistinguishable from "never written", so a damaged
 * world would quietly regenerate as empty rather than reporting damage.
 */

#pragma once

#include "compute/streaming/voxelPacket.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::streaming {

    /**
     * @brief Blocking persistent storage for packet blobs, keyed by linear
     *        packet index.
     *
     * Implementations must be safe to call from several worker threads at once
     * on DIFFERENT packet indices. Concurrent calls naming the SAME index are
     * the caller's problem, and PacketIoThreadPool guarantees they do not
     * happen by never having two requests outstanding for one packet.
     */
    class IPacketStore {
    public:
        virtual ~IPacketStore() = default;

        /// Reads the whole blob for @p packetIndex. False means "not there" or
        /// "could not be read"; @p outBlob is left empty either way.
        virtual bool read(uint32_t packetIndex, std::vector<uint8_t>& outBlob) = 0;

        /// Writes @p bytes as the whole content of @p packetIndex, replacing
        /// whatever was there. Must be atomic against a concurrent read: a
        /// reader sees either the old blob or the new one, never a torn one.
        virtual bool write(uint32_t packetIndex, const uint8_t* blob, size_t bytes) = 0;

        virtual bool exists(uint32_t packetIndex) = 0;
        virtual bool erase(uint32_t packetIndex) = 0;

        /// Cumulative traffic, for the metrics readout. Implementations update
        /// these atomically because several workers report into them at once.
        virtual uint64_t bytesRead() const = 0;
        virtual uint64_t bytesWritten() const = 0;
        virtual uint64_t readCount() const = 0;
        virtual uint64_t writeCount() const = 0;
    };

    // =========================================================================
    // THE MOCK
    // =========================================================================

    /**
     * @brief An in-memory store with the failure modes of a real one.
     *
     * The suites' Tier 3. Everything the tiers above must survive is
     * reproducible here and reproducible nowhere else: a read that takes 5 ms,
     * a read that fails, a write that fails, a blob that comes back with a bit
     * flipped. A test that only ever sees a perfect disk is a test of the happy
     * path with extra steps.
     */
    class MemoryPacketStore final : public IPacketStore {
    public:
        bool read(uint32_t packetIndex, std::vector<uint8_t>& outBlob) override;
        bool write(uint32_t packetIndex, const uint8_t* blob, size_t bytes) override;
        bool exists(uint32_t packetIndex) override;
        bool erase(uint32_t packetIndex) override;

        uint64_t bytesRead() const override    { return m_bytesRead.load(); }
        uint64_t bytesWritten() const override { return m_bytesWritten.load(); }
        uint64_t readCount() const override    { return m_readCount.load(); }
        uint64_t writeCount() const override   { return m_writeCount.load(); }

        // ── Fault and latency injection ──────────────────────────────────────

        /// Microseconds every read and write sleeps for. The knob that turns
        /// "did the request complete" into "did the request complete WITHOUT
        /// the caller waiting for it", which is the actual contract.
        void setLatencyMicros(uint32_t micros) { m_latencyMicros.store(micros); }

        /// Reads of this packet fail until cleared. Sticky, per index.
        void failReadsFor(uint32_t packetIndex);
        void failWritesFor(uint32_t packetIndex);

        /// Reads of this packet return a blob with one payload byte flipped, so
        /// the hash check in decodePacketBlob() is what has to catch it.
        void corruptReadsFor(uint32_t packetIndex);

        void clearFaults();

        // ── Direct access, for arranging a test's world ──────────────────────

        /// Packets currently stored.
        size_t size() const;

        /// Copy of a stored blob, or empty. For asserting what a write-back
        /// actually put on disk.
        std::vector<uint8_t> snapshot(uint32_t packetIndex) const;

        /// Every stored index. Sorted ascending.
        std::vector<uint32_t> storedIndices() const;

        void clear();

    private:
        mutable std::mutex m_mutex;
        std::unordered_map<uint32_t, std::vector<uint8_t>> m_blobs;

        std::unordered_set<uint32_t> m_failReads;
        std::unordered_set<uint32_t> m_failWrites;
        std::unordered_set<uint32_t> m_corruptReads;

        std::atomic<uint32_t> m_latencyMicros{ 0 };
        std::atomic<uint64_t> m_bytesRead{ 0 };
        std::atomic<uint64_t> m_bytesWritten{ 0 };
        std::atomic<uint64_t> m_readCount{ 0 };
        std::atomic<uint64_t> m_writeCount{ 0 };
    };

    // =========================================================================
    // THE REAL ONE
    // =========================================================================

    /**
     * @brief One directory, one file per packet.
     *
     * Not one big file with an index, and the reason is recovery rather than
     * speed. A packed file needs its index to be correct to find anything, so a
     * crash between the payload write and the index write loses the whole
     * world; with a file per packet the unit of loss is the packet that was
     * being written, and a half-written file never becomes visible because the
     * write goes to a temporary and is renamed.
     *
     * The cost is an inode per packet -- 5,120 files for the shipping grid,
     * which is nothing -- and a path build per operation, which happens on a
     * worker thread.
     */
    class FilePacketStore final : public IPacketStore {
    public:
        /**
         * @brief Points the store at @p directory, creating it if needed.
         * @return false if the directory could not be created or is not a
         *         directory, in which case every subsequent call fails.
         */
        bool open(const std::string& directory);
        void close();

        bool isOpen() const { return m_open; }
        const std::string& directory() const { return m_directory; }

        bool read(uint32_t packetIndex, std::vector<uint8_t>& outBlob) override;
        bool write(uint32_t packetIndex, const uint8_t* blob, size_t bytes) override;
        bool exists(uint32_t packetIndex) override;
        bool erase(uint32_t packetIndex) override;

        uint64_t bytesRead() const override    { return m_bytesRead.load(); }
        uint64_t bytesWritten() const override { return m_bytesWritten.load(); }
        uint64_t readCount() const override    { return m_readCount.load(); }
        uint64_t writeCount() const override   { return m_writeCount.load(); }

        /// Deletes every packet file in the directory. For a world wipe.
        void eraseAll();

    private:
        std::string pathFor(uint32_t packetIndex) const;
        std::string tempPathFor(uint32_t packetIndex) const;

        std::string m_directory;
        bool        m_open = false;

        std::atomic<uint64_t> m_bytesRead{ 0 };
        std::atomic<uint64_t> m_bytesWritten{ 0 };
        std::atomic<uint64_t> m_readCount{ 0 };
        std::atomic<uint64_t> m_writeCount{ 0 };
    };

} // namespace compute::streaming
