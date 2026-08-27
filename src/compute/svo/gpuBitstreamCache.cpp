#include "compute/svo/gpuBitstreamCache.h"

#include "core/logger.h"
#include "core/profiler.h"

namespace compute::svo {
    bool GpuBitstreamCache::initialize(CudaManager* cuda, const GpuBitstreamCacheConfig& config) {
        if (!cuda || !cuda->isAvailable()) return false;

        m_capacity = align(config.bytes);
        if (m_capacity == 0) return false;

        if (cuMemAlloc(&m_base, m_capacity) != CUDA_SUCCESS) {
            LOG_ERROR("[GpuBitstreamCache] Could not reserve {:.1f} MiB of VRAM for compressed "
                      "containers; the decoder will keep staging through its own transfer "
                      "buffer.", m_capacity / (1024.0 * 1024.0));
            m_base = 0;
            m_capacity = 0;
            return false;
        }

        CUDA_CHECK(cuEventCreate(&m_fence, CU_EVENT_DISABLE_TIMING));

        m_cuda    = cuda;
        m_written = 0;
        m_stats   = GpuBitstreamCacheStats{};

        LOG_INFO("[GpuBitstreamCache] Ready: {:.1f} MiB ring for compressed sector containers.",
                 m_capacity / (1024.0 * 1024.0));
        return true;
    }

    void GpuBitstreamCache::destroy() {
        if (m_cuda && m_cuda->isAvailable()) CUDA_CHECK(cuCtxSynchronize());

        if (m_fence) { cuEventDestroy(m_fence); m_fence = nullptr; }
        if (m_base)  { cuMemFree(m_base); m_base = 0; }

        m_capacity = 0;
        m_written  = 0;
        m_order.clear();
        m_index.clear();
        m_cuda = nullptr;
    }

    CUdeviceptr GpuBitstreamCache::find(uint64_t key, size_t& outBytes,
                                        uint32_t& outChunks) const {
        outBytes = 0;
        outChunks = 0;
        if (!isReady() || key == 0) return 0;

        const auto it = m_index.find(key);
        if (it == m_index.end()) return 0;

        outBytes  = it->second->bytes;
        outChunks = it->second->chunks;
        return m_base + it->second->offset;
    }

    void GpuBitstreamCache::noteRead(uint64_t key, CUstream stream) {
        const auto it = m_index.find(key);
        if (it == m_index.end()) return;
        it->second->lastRead = stream;
    }

    void GpuBitstreamCache::retirePassed(CUstream writer) {
        while (!m_order.empty()) {
            Record& front = m_order.front();

            // POSITION DECIDES THIS, NOT REACHABILITY. A tombstone owns its ring bytes
            // exactly as long as a live record does, and it is the only thing still holding
            // the reader stream those bytes have to be fenced against. Dropping one the
            // moment it leaves the map would hand a later upload a region it believes
            // nobody is reading.
            if ((m_written - front.writtenAt) <= m_capacity) break;

            // A decode that read this region was queued on some stream. If that is the
            // stream doing the writing, the copy is already ordered behind the kernel and
            // nothing is needed; if it is not, the two are unordered and the copy could
            // land underneath a decode that is still running.
            if (front.lastRead && front.lastRead != writer) {
                CUDA_CHECK(cuEventSynchronize(m_fence));
                CUDA_CHECK(cuEventRecord(m_fence, front.lastRead));
                CUDA_CHECK(cuStreamWaitEvent(writer, m_fence, 0));
                ++m_stats.crossStreamFences;
            }

            const auto it = m_index.find(front.key);
            if (it != m_index.end() && it->second == &front) {
                m_index.erase(it);
                ++m_stats.evictions;
            }

            m_order.pop_front();
        }
    }

    CUdeviceptr GpuBitstreamCache::upload(uint64_t key, const void* src, size_t bytes,
                                          uint32_t chunks, CUstream stream) {
        if (!isReady() || !src || bytes == 0 || key == 0) return 0;

        const size_t need = align(bytes);
        if (need > m_capacity) {
            // Nothing can be done with a container larger than the whole ring, and pretending
            // otherwise would scribble past the end of it.
            ++m_stats.refusals;
            LOG_ERROR("[GpuBitstreamCache] A {:.2f} MiB container does not fit a {:.1f} MiB "
                      "ring; refusing rather than truncating it.",
                      bytes / (1024.0 * 1024.0), m_capacity / (1024.0 * 1024.0));
            return 0;
        }

        // A key re-uploaded gets a new region. The old record stays in the order deque as
        // a tombstone -- it still owns its bytes and still knows its reader.
        m_index.erase(key);

        size_t offset = static_cast<size_t>(m_written % m_capacity);
        if (offset + need > m_capacity) {
            // Pad to the end rather than splitting the container -- a decode reads it as one
            // contiguous block. The padding is counted so liveness stays exact.
            m_written += (m_capacity - offset);
            offset = 0;
            ++m_stats.wraps;
        }

        const uint64_t writtenAt = m_written;
        m_written += need;

        retirePassed(stream);

        Record record;
        record.key       = key;
        record.writtenAt = writtenAt;
        record.offset    = offset;
        record.bytes     = bytes;
        record.chunks    = chunks;
        record.lastRead  = nullptr;

        m_order.push_back(record);
        m_index[key] = &m_order.back();

        const CUdeviceptr dst = m_base + offset;
        CUDA_CHECK(cuMemcpyHtoDAsync(dst, src, bytes, stream));

        ++m_stats.uploads;
        m_stats.uploadedBytes += bytes;
        return dst;
    }

    void GpuBitstreamCache::invalidate(uint64_t key) {
        // The record stays in the deque as a tombstone; retirement will drop it when the
        // cursor reaches its bytes. Cutting it out of the middle would cost a scan and buy
        // nothing -- the region is not reusable before then either way -- and would throw
        // away the reader the overwrite still has to fence against.
        m_index.erase(key);
    }

    void GpuBitstreamCache::clear() {
        // Every consumer of these addresses has to be done with them, which only the
        // caller can know; this is why destroy() synchronises and clear() does not.
        m_order.clear();
        m_index.clear();
    }

    GpuBitstreamCacheStats GpuBitstreamCache::snapshot() const {
        GpuBitstreamCacheStats out = m_stats;
        out.liveEntries = static_cast<uint32_t>(m_index.size());

        size_t live = 0;
        for (const auto& entry : m_index) live += entry.second->bytes;
        out.liveBytes = live;

        return out;
    }

}
