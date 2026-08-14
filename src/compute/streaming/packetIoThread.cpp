#include "compute/streaming/packetIoThread.h"

#include "core/logger.h"

#include <algorithm>

namespace compute::streaming {

    const char* toString(IoOp op) {
        return op == IoOp::Read ? "Read" : "Write";
    }

    PacketIoThreadPool::~PacketIoThreadPool() {
        stop();
    }

    bool PacketIoThreadPool::start(IPacketStore* store, uint32_t threadCount) {
        if (m_running.load() || !store) return false;

        m_store = store;
        m_running.store(true);

        const uint32_t count = std::max(1u, threadCount);
        m_workers.reserve(count);
        for (uint32_t i = 0; i < count; ++i)
            m_workers.emplace_back([this] { workerMain(); });

        return true;
    }

    void PacketIoThreadPool::stop() {
        if (!m_running.load()) {
            // Still join anything left over from a failed start, so stop() is
            // safe to call twice and safe to call after a partial bring-up.
            for (auto& t : m_workers) if (t.joinable()) t.join();
            m_workers.clear();
            return;
        }

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_running.store(false);
            // Queued work is dropped. Work already in a worker's hands is not:
            // the loop below checks m_running only between requests, so a write
            // in progress finishes rather than leaving a half-written file.
            m_queue.clear();
            m_inFlight.clear();
        }
        m_wake.notify_all();

        for (auto& t : m_workers) if (t.joinable()) t.join();
        m_workers.clear();

        m_store = nullptr;
    }

    // ── Submission ───────────────────────────────────────────────────────────

    uint64_t PacketIoThreadPool::submitRead(uint32_t packetIndex, uint64_t generation) {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (!m_running.load()) return kNoTicket;
        if (!m_inFlight.insert(packetIndex).second) return kNoTicket;

        Request request;
        request.op          = IoOp::Read;
        request.ticket      = m_nextTicket++;
        request.packetIndex = packetIndex;
        request.generation  = generation;

        const uint64_t ticket = request.ticket;
        m_queue.push_back(std::move(request));
        lock.unlock();

        m_wake.notify_one();
        return ticket;
    }

    uint64_t PacketIoThreadPool::submitWrite(uint32_t packetIndex, uint64_t generation,
                                             const PacketCoord& coord, uint64_t occupancy,
                                             std::vector<uint8_t>&& payload) {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (!m_running.load()) return kNoTicket;
        if (!m_inFlight.insert(packetIndex).second) return kNoTicket;

        Request request;
        request.op          = IoOp::Write;
        request.ticket      = m_nextTicket++;
        request.packetIndex = packetIndex;
        request.generation  = generation;
        request.coord       = coord;
        request.occupancy   = occupancy;
        request.payload     = std::move(payload);

        const uint64_t ticket = request.ticket;
        m_queue.push_back(std::move(request));
        lock.unlock();

        m_wake.notify_one();
        return ticket;
    }

    bool PacketIoThreadPool::cancel(uint64_t ticket) {
        if (ticket == kNoTicket) return false;

        std::lock_guard<std::mutex> lock(m_mutex);

        auto it = std::find_if(m_queue.begin(), m_queue.end(),
                               [ticket](const Request& r) { return r.ticket == ticket; });
        if (it != m_queue.end()) {
            m_inFlight.erase(it->packetIndex);
            m_counters.cancelledRequests++;
            m_queue.erase(it);
            m_idle.notify_all();
            return true;
        }

        // Already running, or already finished. Recording it is still worth
        // doing: if it is running, the worker stamps the completion; if it has
        // finished, the entry is harmless and is cleared on the next drain.
        m_cancelled.insert(ticket);
        return false;
    }

    bool PacketIoThreadPool::isInFlight(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_inFlight.count(packetIndex) != 0;
    }

    // ── Completion ───────────────────────────────────────────────────────────

    void PacketIoThreadPool::drainCompletions(std::vector<IoCompletion>& out) {
        std::vector<IoCompletion> taken;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            taken.swap(m_ready);
            // Cancellation records only matter until the completion they refer
            // to has been handed over. Clearing here bounds the set by one
            // tick's cancels rather than by the session's.
            m_cancelled.clear();
        }

        if (out.empty()) {
            out = std::move(taken);
        } else {
            out.reserve(out.size() + taken.size());
            for (auto& c : taken) out.push_back(std::move(c));
        }
    }

    void PacketIoThreadPool::waitIdle() {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_idle.wait(lock, [this] { return m_queue.empty() && m_active == 0; });
    }

    PacketIoStats PacketIoThreadPool::stats() const {
        std::lock_guard<std::mutex> lock(m_mutex);

        PacketIoStats s = m_counters;
        s.queuedReads = s.queuedWrites = 0;
        for (const Request& r : m_queue) {
            if (r.op == IoOp::Read) s.queuedReads++;
            else                    s.queuedWrites++;
        }
        s.activeRequests = m_active;
        s.readyCount     = static_cast<uint32_t>(m_ready.size());
        return s;
    }

    // ── The worker ───────────────────────────────────────────────────────────

    void PacketIoThreadPool::workerMain() {
        for (;;) {
            Request request;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_wake.wait(lock, [this] { return !m_running.load() || !m_queue.empty(); });

                if (!m_running.load() && m_queue.empty()) return;
                if (m_queue.empty()) continue;

                request = std::move(m_queue.front());
                m_queue.pop_front();
                m_active++;
            }

            IoCompletion completion;
            runRequest(request, completion);

            {
                std::lock_guard<std::mutex> lock(m_mutex);

                if (m_cancelled.erase(request.ticket) != 0)
                    completion.cancelled = true;

                if (completion.cancelled)     m_counters.cancelledRequests++;
                if (request.op == IoOp::Read) {
                    m_counters.completedReads++;
                    if (completion.missing)                             m_counters.missingReads++;
                    else if (!completion.ok && completion.status != BlobStatus::Ok) m_counters.corruptReads++;
                    else if (!completion.ok)                            m_counters.failedReads++;
                } else {
                    m_counters.completedWrites++;
                    if (!completion.ok) m_counters.failedWrites++;
                }

                m_ready.push_back(std::move(completion));
                m_inFlight.erase(request.packetIndex);
                m_active--;

                if (m_queue.empty() && m_active == 0) m_idle.notify_all();
            }
        }
    }

    void PacketIoThreadPool::runRequest(Request& request, IoCompletion& out) {
        out.op          = request.op;
        out.ticket      = request.ticket;
        out.packetIndex = request.packetIndex;
        out.generation  = request.generation;
        out.coord       = request.coord;

        if (!m_store) return;

        if (request.op == IoOp::Read) {
            std::vector<uint8_t> blob;
            if (!m_store->read(request.packetIndex, blob)) {
                // "Not there" and "could not be read" both land here. They are
                // separated by the store, not by us: a store that has the file
                // returns its bytes, so an empty result is a miss.
                out.missing = true;
                return;
            }

            PacketBlobHeader header{};
            size_t payloadOffset = 0;
            out.status = decodePacketBlob(blob.data(), blob.size(), header, payloadOffset);
            if (out.status != BlobStatus::Ok) {
                LOG_WARN("Packet {} on disk is damaged ({})", request.packetIndex, toString(out.status));
                return;
            }

            out.coord     = PacketCoord{ header.px, header.py, header.pz };
            out.occupancy = header.occupancy;
            out.payload.assign(blob.begin() + static_cast<ptrdiff_t>(payloadOffset), blob.end());
            out.ok = true;
            return;
        }

        // Write. The header build and the hash happen HERE, on the worker --
        // see the file header for why that placement is the whole point.
        std::vector<uint8_t> blob;
        blob.reserve(sizeof(PacketBlobHeader) + request.payload.size());
        encodePacketBlob(request.coord, request.occupancy,
                         request.payload.data(), request.payload.size(), blob);

        out.ok = m_store->write(request.packetIndex, blob.data(), blob.size());
        out.bytesWritten = out.ok ? blob.size() : 0;
        out.occupancy = request.occupancy;
    }

} // namespace compute::streaming
