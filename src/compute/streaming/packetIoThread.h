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

    // WHAT A READ BLOB IS SUPPOSED TO LOOK LIKE.
    //
    // `Packet` is the waterfall's: a PacketBlobHeader with a magic, a coord and an
    // occupancy, validated on the worker so a damaged file is caught before its bytes reach
    // a decoder. `Raw` is the sector path's: a VoxelBitstream container read straight out of
    // a `.voxel` sidecar, which carries its own header and would fail the packet check for
    // the simple reason that it is not a packet.
    //
    // Per POOL, not per request, because a pool serves one hierarchy. StreamingManager owns
    // its own instance; the waterfall owns another and is untouched by this.
    enum class BlobFormat : uint8_t { Packet = 0, Raw };

    const char* toString(IoOp op);

    constexpr uint64_t kNoTicket = 0;

    struct IoCompletion {
        IoOp     op          = IoOp::Read;
        uint64_t ticket      = kNoTicket;
        uint32_t packetIndex = kInvalidPacketIndex;

        uint64_t generation = 0;

        bool ok        = false;
        bool cancelled = false;
        bool missing   = false;

        BlobStatus status = BlobStatus::Ok;

        PacketCoord          coord{};
        uint64_t             occupancy = 0;
        std::vector<uint8_t> payload;

        size_t bytesWritten = 0;
    };

    struct PacketIoStats {
        uint32_t queuedReads    = 0;
        uint32_t queuedWrites   = 0;
        uint32_t activeRequests = 0;
        uint32_t readyCount     = 0;

        uint64_t completedReads   = 0;
        uint64_t completedWrites  = 0;
        uint64_t failedReads      = 0;
        uint64_t failedWrites     = 0;
        uint64_t missingReads     = 0;
        uint64_t corruptReads     = 0;
        uint64_t cancelledRequests = 0;

        uint32_t pending() const { return queuedReads + queuedWrites + activeRequests; }
    };

    class PacketIoThreadPool {
    public:
        ~PacketIoThreadPool();

        bool start(IPacketStore* store, uint32_t threadCount = 2);

        // Must be set before start(), or between stop() and the next start(): a worker
        // reads it without a lock.
        void setBlobFormat(BlobFormat format) { m_format = format; }
        BlobFormat blobFormat() const { return m_format; }

        void stop();

        bool isRunning() const { return m_running.load(); }
        uint32_t threadCount() const { return static_cast<uint32_t>(m_workers.size()); }

        uint64_t submitRead(uint32_t packetIndex, uint64_t generation);

        uint64_t submitWrite(uint32_t packetIndex, uint64_t generation,
                             const PacketCoord& coord, uint64_t occupancy,
                             std::vector<uint8_t>&& payload);

        bool cancel(uint64_t ticket);

        bool isInFlight(uint32_t packetIndex) const;

        void drainCompletions(std::vector<IoCompletion>& out);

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
            std::vector<uint8_t> payload;
        };

        void workerMain();
        void runRequest(Request& request, IoCompletion& out);

        IPacketStore* m_store = nullptr;
        BlobFormat    m_format = BlobFormat::Packet;

        std::vector<std::thread> m_workers;
        std::atomic<bool> m_running{ false };

        mutable std::mutex      m_mutex;
        std::condition_variable m_wake;
        std::condition_variable m_idle;

        std::deque<Request>       m_queue;
        std::vector<IoCompletion> m_ready;

        std::unordered_set<uint32_t> m_inFlight;

        std::unordered_set<uint64_t> m_cancelled;

        uint32_t m_active = 0;
        uint64_t m_nextTicket = 1;

        PacketIoStats m_counters;
    };

}
