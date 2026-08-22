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
    class IPacketStore {
    public:
        virtual ~IPacketStore() = default;

        virtual bool read(uint32_t packetIndex, std::vector<uint8_t>& outBlob) = 0;

        virtual bool write(uint32_t packetIndex, const uint8_t* blob, size_t bytes) = 0;

        virtual bool exists(uint32_t packetIndex) = 0;
        virtual bool erase(uint32_t packetIndex) = 0;

        virtual uint64_t bytesRead() const = 0;
        virtual uint64_t bytesWritten() const = 0;
        virtual uint64_t readCount() const = 0;
        virtual uint64_t writeCount() const = 0;
    };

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

        void setLatencyMicros(uint32_t micros) { m_latencyMicros.store(micros); }

        void failReadsFor(uint32_t packetIndex);
        void failWritesFor(uint32_t packetIndex);

        void corruptReadsFor(uint32_t packetIndex);

        void clearFaults();

        size_t size() const;

        std::vector<uint8_t> snapshot(uint32_t packetIndex) const;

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

    class FilePacketStore final : public IPacketStore {
    public:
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

}
