#include "compute/streaming/packetStore.h"

#include "core/logger.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>

namespace compute::streaming {

    // =========================================================================
    // MEMORY STORE
    // =========================================================================

    namespace {
        void sleepMicros(uint32_t micros) {
            if (micros == 0) return;
            std::this_thread::sleep_for(std::chrono::microseconds(micros));
        }
    }

    bool MemoryPacketStore::read(uint32_t packetIndex, std::vector<uint8_t>& outBlob) {
        outBlob.clear();

        // Outside the lock: the whole point of the latency knob is that it
        // holds a WORKER thread, not the store, so several workers still
        // overlap. Holding the mutex across the sleep would serialise them and
        // the concurrency the tests are checking would quietly not exist.
        sleepMicros(m_latencyMicros.load());

        std::lock_guard<std::mutex> lock(m_mutex);
        m_readCount.fetch_add(1);

        if (m_failReads.count(packetIndex)) return false;

        auto it = m_blobs.find(packetIndex);
        if (it == m_blobs.end()) return false;

        outBlob = it->second;
        m_bytesRead.fetch_add(outBlob.size());

        if (m_corruptReads.count(packetIndex) && outBlob.size() > sizeof(PacketBlobHeader)) {
            // Flip a payload bit, not a header one. A damaged header is caught
            // by the magic or the size and is the easy case; a damaged payload
            // is only caught by the hash, which is the check worth testing.
            outBlob[sizeof(PacketBlobHeader)] ^= 0x01;
        }

        return true;
    }

    bool MemoryPacketStore::write(uint32_t packetIndex, const uint8_t* blob, size_t bytes) {
        sleepMicros(m_latencyMicros.load());

        std::lock_guard<std::mutex> lock(m_mutex);
        m_writeCount.fetch_add(1);

        if (m_failWrites.count(packetIndex)) return false;

        std::vector<uint8_t>& slot = m_blobs[packetIndex];
        slot.assign(blob, blob + bytes);
        m_bytesWritten.fetch_add(bytes);
        return true;
    }

    bool MemoryPacketStore::exists(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_blobs.count(packetIndex) != 0;
    }

    bool MemoryPacketStore::erase(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_blobs.erase(packetIndex) != 0;
    }

    void MemoryPacketStore::failReadsFor(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_failReads.insert(packetIndex);
    }

    void MemoryPacketStore::failWritesFor(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_failWrites.insert(packetIndex);
    }

    void MemoryPacketStore::corruptReadsFor(uint32_t packetIndex) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_corruptReads.insert(packetIndex);
    }

    void MemoryPacketStore::clearFaults() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_failReads.clear();
        m_failWrites.clear();
        m_corruptReads.clear();
        m_latencyMicros.store(0);
    }

    size_t MemoryPacketStore::size() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_blobs.size();
    }

    std::vector<uint8_t> MemoryPacketStore::snapshot(uint32_t packetIndex) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_blobs.find(packetIndex);
        return it == m_blobs.end() ? std::vector<uint8_t>{} : it->second;
    }

    std::vector<uint32_t> MemoryPacketStore::storedIndices() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        std::vector<uint32_t> out;
        out.reserve(m_blobs.size());
        for (const auto& kv : m_blobs) out.push_back(kv.first);
        std::sort(out.begin(), out.end());
        return out;
    }

    void MemoryPacketStore::clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_blobs.clear();
    }

    // =========================================================================
    // FILE STORE
    // =========================================================================

    bool FilePacketStore::open(const std::string& directory) {
        close();

        std::error_code ec;
        std::filesystem::path dir(directory);

        if (!std::filesystem::exists(dir, ec)) {
            if (!std::filesystem::create_directories(dir, ec) || ec) {
                LOG_ERROR("FilePacketStore: cannot create '{}': {}", directory, ec.message());
                return false;
            }
        } else if (!std::filesystem::is_directory(dir, ec)) {
            LOG_ERROR("FilePacketStore: '{}' exists and is not a directory", directory);
            return false;
        }

        m_directory = std::filesystem::absolute(dir, ec).string();
        if (ec) m_directory = directory;
        m_open = true;
        return true;
    }

    void FilePacketStore::close() {
        m_open = false;
        m_directory.clear();
    }

    std::string FilePacketStore::pathFor(uint32_t packetIndex) const {
        // Fixed-width so the directory sorts numerically in a file browser,
        // which is the only interface anybody will ever debug this through.
        char name[32];
        std::snprintf(name, sizeof(name), "/p%08u.vpk", packetIndex);
        return m_directory + name;
    }

    std::string FilePacketStore::tempPathFor(uint32_t packetIndex) const {
        char name[32];
        std::snprintf(name, sizeof(name), "/p%08u.tmp", packetIndex);
        return m_directory + name;
    }

    bool FilePacketStore::read(uint32_t packetIndex, std::vector<uint8_t>& outBlob) {
        outBlob.clear();
        if (!m_open) return false;

        m_readCount.fetch_add(1);

        std::ifstream file(pathFor(packetIndex), std::ios::binary | std::ios::ate);
        if (!file) return false;

        const std::streampos end = file.tellg();
        if (end <= 0) return false;

        outBlob.resize(static_cast<size_t>(end));
        file.seekg(0, std::ios::beg);
        if (!file.read(reinterpret_cast<char*>(outBlob.data()), end)) {
            // A short read is a damaged file, not an empty packet. Clearing the
            // buffer is what makes the difference visible: the caller sees a
            // failure rather than a zero-length blob that would decode as
            // "TooShort" and mean the same thing by accident.
            outBlob.clear();
            return false;
        }

        m_bytesRead.fetch_add(outBlob.size());
        return true;
    }

    bool FilePacketStore::write(uint32_t packetIndex, const uint8_t* blob, size_t bytes) {
        if (!m_open) return false;

        m_writeCount.fetch_add(1);

        // Write-then-rename. A crash mid-write leaves a .tmp nobody reads,
        // rather than a .vpk whose header promises bytes that are not there --
        // and rename over an existing file is atomic on NTFS, so a concurrent
        // reader sees one version or the other and never a mixture.
        const std::string tmp = tempPathFor(packetIndex);
        {
            std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
            if (!file) return false;
            if (bytes && !file.write(reinterpret_cast<const char*>(blob), static_cast<std::streamsize>(bytes)))
                return false;
            file.flush();
            if (!file) return false;
        }

        std::error_code ec;
        std::filesystem::rename(tmp, pathFor(packetIndex), ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }

        m_bytesWritten.fetch_add(bytes);
        return true;
    }

    bool FilePacketStore::exists(uint32_t packetIndex) {
        if (!m_open) return false;
        std::error_code ec;
        return std::filesystem::exists(pathFor(packetIndex), ec) && !ec;
    }

    bool FilePacketStore::erase(uint32_t packetIndex) {
        if (!m_open) return false;
        std::error_code ec;
        return std::filesystem::remove(pathFor(packetIndex), ec);
    }

    void FilePacketStore::eraseAll() {
        if (!m_open) return;

        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(m_directory, ec)) {
            if (ec) break;
            const auto ext = entry.path().extension().string();
            if (ext == ".vpk" || ext == ".tmp") {
                std::error_code removeEc;
                std::filesystem::remove(entry.path(), removeEc);
            }
        }
    }

} // namespace compute::streaming
