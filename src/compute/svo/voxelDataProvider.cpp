#include "compute/svo/voxelDataProvider.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "terrainStore.h"
namespace compute::svo {
    namespace {
        namespace fs = std::filesystem;
        using Page = std::array<uint8_t, VoxelDataProvider::pageBytes>;
        using Clock = std::chrono::steady_clock;
        constexpr auto journalName = "edits.vxd";
        constexpr uint32_t magic = 0x31445856; // VXD1, little endian
        constexpr uint64_t footer = 0x3174696d6d6f4356ull;

        // A VXD2 preamble binds all following VXD1 transactions to a single grid.
        constexpr uint32_t gridMagic = 0x32445856;
        struct GridHeader {
            uint32_t format;
            VoxelEditGrid grid;
            uint64_t checksum;
        };
        static_assert(sizeof(VoxelEditGrid) == 28 && sizeof(GridHeader) == 40);

        bool validGrid(const VoxelEditGrid& grid) {
            return grid.x && grid.y && grid.z && grid.pitch > 0 && std::isfinite(grid.pitch)
                && std::isfinite(grid.originX) && std::isfinite(grid.originY) && std::isfinite(grid.originZ);
        }

        uint64_t gridChecksum(const VoxelEditGrid& grid) {
            uint64_t hash = gridMagic;
            const auto* bytes = reinterpret_cast<const unsigned char*>(&grid);
            for (size_t i = 0; i < sizeof(grid); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
            return hash;
        }

        struct KeyHash {
            size_t operator()(const VoxelChunkKey& k) const {
                uint64_t h = k.lod;
                for (int32_t n : { k.x, k.y, k.z }) h = (h ^ uint32_t(n)) * 1099511628211ull;
                return size_t(h);
            }
        };

        // Append one transaction per publication. Partial tails can be discarded without
        // ever overwriting the last valid payload. Snapshots contain only live records.
        struct Transaction {
            uint32_t format;
            uint32_t count;
            uint64_t generation;
        };
        struct Record {
            VoxelChunkKey key;
            uint64_t checksum;
        };
        static_assert(sizeof(Transaction) == 16 && sizeof(Record) == 24);
        struct Location {
            uint64_t revision = 0;
            uint64_t offset = 0;
            uint64_t checksum = 0;
            bool pending = false;
            bool failed = false;
        };
        using Index = std::unordered_map<VoxelChunkKey, Location, KeyHash>;

        uint64_t checksum(VoxelChunkKey key, uint64_t revision, const Page& data) {
            uint64_t sum = KeyHash{}(key) ^ revision;
            for (auto v : data) sum = (sum ^ v) * 1099511628211ull;
            return sum;
        }

        using File = std::unique_ptr<FILE, int(*)(FILE*)>;
        File openFile(const fs::path& path, bool write) {
#ifdef _WIN32
            FILE* file = nullptr;
            _wfopen_s(&file, path.c_str(), write ? L"ab" : L"rb");
#else
            FILE* file = std::fopen(path.c_str(), write ? "ab" : "rb");
#endif
            return File(file, std::fclose);
        }

        bool seek(FILE* file, uint64_t offset) {
#ifdef _WIN32
            return _fseeki64(file, static_cast<int64_t>(offset), SEEK_SET) == 0;
#else
            return fseeko(file, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
        }

        bool sync(File& file) {
            if (std::fflush(file.get()) != 0) return false;
#ifdef _WIN32
            if (_commit(_fileno(file.get())) != 0) return false;
#else
            if (fsync(fileno(file.get())) != 0) return false;
#endif
            return std::fclose(file.release()) == 0;
        }

        template<typename T>
        bool put(FILE* file, const T& t) {
            return std::fwrite(&t, sizeof(T), 1, file) == 1;
        }

        template<typename T>
        bool get(FILE* file, T& t) {
            return std::fread(&t, sizeof(T), 1, file) == 1;
        }

        bool load(FILE* file, VoxelChunkKey key, const Location& where, Page& page) {
            return file && seek(file, where.offset) && get(file, page)
                && checksum(key, where.revision, page) == where.checksum;
        }

        bool scan(const fs::path& path, size_t maxKeys, Index& index,
                  uint64_t& version, uint64_t& end, bool strict = false, VoxelEditGrid* restored = nullptr) {
            std::error_code ec;
            if (!fs::exists(path, ec)) return !ec && openFile(path, true) != nullptr;
            const uint64_t size = fs::file_size(path, ec);
            if (ec) return false;
            auto in = openFile(path, false);
            if (!in) return false;
            if (size >= sizeof(uint32_t)) {
                uint32_t format;
                if (!get(in.get(), format) || !seek(in.get(), 0)) return false;
                if (format == gridMagic) {
                    GridHeader header;
                    if (!get(in.get(), header) || !validGrid(header.grid)
                        || gridChecksum(header.grid) != header.checksum) return false;
                    if (restored) *restored = header.grid;
                    end = sizeof(header);
                }
            }
            while (end < size) {
                if (size - end < sizeof(Transaction)) break;
                Transaction t;
                if (!get(in.get(), t) || t.format != magic || !t.count || !t.generation
                    || t.count > maxKeys) return false;
                const uint64_t bytes = sizeof(t) + uint64_t(t.count) * (sizeof(Record) + sizeof(Page))
                                     + sizeof(footer);
                if (size - end < bytes) break;
                uint64_t cursor = end + sizeof(t);
                for (uint32_t i = 0; i < t.count; ++i) {
                    Record entry;
                    if (!get(in.get(), entry)) return false;
                    cursor += sizeof(entry);
                    auto& loc = index[entry.key];
                    if (index.size() > maxKeys || loc.revision >= t.generation) return false;
                    loc = { t.generation, cursor, entry.checksum };
                    if (strict) {
                        Page decoded;
                        if (!get(in.get(), decoded) || checksum(entry.key, t.generation, decoded) != entry.checksum)
                            return false;
                    }
                    cursor += sizeof(Page);
                    if (!seek(in.get(), cursor)) return false;
                }
                uint64_t marker;
                if (!get(in.get(), marker) || marker != (footer ^ t.generation)) return false;
                version = (std::max)(version, t.generation);
                end += bytes;
            }
            in.reset();
            if (end < size && strict) return false;
            if (end < size) fs::resize_file(path, end, ec);
            return !ec;
        }

        struct Change {
            VoxelChunkKey key;
            std::shared_ptr<Page> page;
            Location location;
        };
        struct Job {
            bool writing;
            std::vector<Change> changes;
        };

        bool append(const fs::path& path, uint64_t end, Job& job, const VoxelEditGrid& grid) {
            std::error_code ec;
            // An interrupted previous attempt may have left an uncommitted suffix.
            const uint64_t size = fs::file_size(path, ec);
            if (ec || size < end) return false;
            if (size > end) fs::resize_file(path, end, ec);
            if (ec) return false;
            auto out = openFile(path, true);
            if (!end && grid.x) {
                if (!out || !put(out.get(), GridHeader{gridMagic, grid, gridChecksum(grid)})) return false;
                end += sizeof(GridHeader);
            }
            const uint64_t rev = job.changes.front().location.revision;
            if (!out || !put(out.get(), Transaction{magic, uint32_t(job.changes.size()), rev}))
                return false;
            uint64_t at = end + sizeof(Transaction);
            for (Change& item : job.changes) {
                item.location.offset = at + sizeof(Record);
                item.location.checksum = checksum(item.key, rev, *item.page);
                if (!put(out.get(), Record{item.key, item.location.checksum})
                    || !put(out.get(), *item.page)) return false;
                at = item.location.offset + sizeof(Page);
            }
            return put(out.get(), footer ^ rev) && sync(out);
        }

        // Reads and writes here are lifecycle operations on worker threads. Keep one
        // page in flight regardless of scene size and never replace a good save on error.
        template<class Cache>
        bool snapshot(const fs::path& source, const fs::path& target, const Index& index,
                      const Cache& cache, bool drained, const VoxelEditGrid& grid) {
            std::error_code ec;
            if (source == target || (fs::equivalent(source, target, ec) && !ec)) return drained;
            fs::create_directories(target.parent_path(), ec);
            if (ec) return false;
            auto tmp = target;
            tmp += ".saving";
            fs::remove(tmp, ec);
            if (ec) return false;
            auto in = openFile(source, false);
            auto out = openFile(tmp, true);
            if (!out) return false;
            if (!index.empty() && grid.x && !put(out.get(), GridHeader{gridMagic, grid, gridChecksum(grid)}))
                return false;
            Page page;
            for (const auto& pair : index) {
                const auto& loc = pair.second;

                // A failed journal write leaves the dirty pages resident. Save As
                // can still recover on a different volume without a successful retry.
                auto held = cache.find(pair.first);
                if (held != cache.end()) page = *held->second.page;
                else if (!load(in.get(), pair.first, loc, page)) return false;
                if (!put(out.get(), Transaction{magic, 1, loc.revision})
                    || !put(out.get(), Record{pair.first, checksum(pair.first, loc.revision, page)})
                    || !put(out.get(), page) || !put(out.get(), footer ^ loc.revision)) return false;
            }
            if (!sync(out)) return false;
            fs::rename(tmp, target, ec);
            return !ec;
        }
    }

    struct VoxelDataProvider::Impl {
        struct Resident {
            std::shared_ptr<Page> page;
            uint64_t touched;
            bool dirty;
        };

        mutable std::mutex mutex;
        std::mutex lifecycle;
        std::condition_variable cv;
        std::thread worker;
        fs::path path;
        Index index;
        std::unordered_map<VoxelChunkKey, Resident, KeyHash> cache;
        std::deque<Job> jobs;
        size_t capacity = 0, depth = 0, keyLimit = 0;
        uint64_t version = 0, tick = 0, end = 0;
        uint64_t recovered = 0, session = 0, saved = 0;
        bool compacting = false, compactPending = false, compactFailed = false;

        bool needsCompaction() const {
            constexpr uint64_t compactSlack = 32 * sizeof(Page);
            return end > 2 * index.size() * sizeof(Page) + compactSlack;
        }
        static inline std::mutex recoveryMutex;
        static inline std::vector<std::unique_ptr<Impl>> recoveries;
        bool active = false, barrier = false, writeError = false;
        VoxelEditGrid grid;
        VoxelProviderStats stats;

        uint64_t revision(VoxelChunkKey key) const {
            auto it = index.find(key);
            return it == index.end() ? 0 : it->second.revision;
        }

        void enqueue(Job&& job) {
            stats.queueDepth += job.changes.size();
            stats.peakQueueDepth = (std::max)(stats.queueDepth, stats.peakQueueDepth);
            jobs.push_back(std::move(job));
            cv.notify_all();
        }

        // Never evict dirty data. Protect keys of the transaction currently reserving
        // room so a replaced key cannot be counted twice against available capacity.
        bool makeRoom(size_t count, const VoxelEdit* edits = nullptr, size_t n = 0) {
            while (cache.size() + count > capacity) {
                auto oldest = cache.end();
                for (auto it = cache.begin(); it != cache.end(); ++it) {
                    if (it->second.dirty) continue;
                    size_t i = 0;
                    while (i < n && !(edits[i].key == it->first)) ++i;
                    if (i < n) continue;
                    if (oldest == cache.end() || it->second.touched < oldest->second.touched)
                        oldest = it;
                }
                if (oldest == cache.end()) return false;
                cache.erase(oldest);
                ++stats.evictions;
            }
            return true;
        }

        enum class Admission { Accepted, Retry, Rejected };
        Admission publish(const VoxelEdit* edits, size_t count, bool check) {
            if (!active || writeError || compactFailed || !edits || !count || count > capacity || count > depth
                || version == UINT64_MAX) return Admission::Rejected;
            if (barrier || compactPending || stats.queueDepth + count > depth) return Admission::Retry;
            size_t added = 0, newKeys = 0;
            for (size_t i = 0; i < count; ++i) {
                const auto& e = edits[i];
                if (!e.data) return Admission::Rejected;
                for (size_t j = 0; j < i; ++j)
                    if (edits[j].key == e.key) return Admission::Rejected;
                auto rev = revision(e.key);
                if (check && e.expectedRevision != rev) {
                    ++stats.conflicts;
                    return Admission::Rejected;
                }
                added += cache.count(e.key) == 0;
                newKeys += rev == 0;
            }
            if (index.size() + newKeys > keyLimit) return Admission::Rejected;
            if (!makeRoom(added, edits, count)) return Admission::Retry;

            Job job{true, {}};
            job.changes.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                auto data = std::make_shared<Page>();
                std::memcpy(data->data(), edits[i].data, data->size());
                job.changes.push_back({edits[i].key, std::move(data), {version + 1}});
            }
            ++version;
            for (const auto& c : job.changes) {
                index[c.key] = c.location;
                auto& slot = cache[c.key];
                if (!slot.dirty) ++stats.dirtyChunks;
                slot = {c.page, ++tick, true};
            }
            stats.commits += count;
            enqueue(std::move(job));
            return Admission::Accepted;
        }

        VoxelRead fetch(VoxelChunkKey key, void* dst, uint64_t* rev) {
            if (rev) *rev = 0;
            if (!active || !dst) return VoxelRead::Failed;
            auto found = index.find(key);
            if (found == index.end()) return VoxelRead::Missing;
            auto& loc = found->second;
            auto hit = cache.find(key);
            if (hit != cache.end()) {
                std::memcpy(dst, hit->second.page->data(), pageBytes);
                hit->second.touched = ++tick;
                if (rev) *rev = loc.revision;
                return VoxelRead::Ready;
            }
            if (loc.failed || writeError) return VoxelRead::Failed;
            if (!loc.pending && !barrier && !compactPending && stats.queueDepth < depth) {
                loc.pending = true;
                enqueue({false, {{key, {}, loc}}});
            }
            return VoxelRead::Pending;
        }


        // Run only under a publication barrier, after the last in-flight operation.
        // Build and validate the replacement index before replacing the live file.
        bool rewrite(std::unique_lock<std::mutex>& lock) {
            auto tmp = path;
            tmp += ".compact";
            Index replacement;
            uint64_t latest = 0, position = 0;
            lock.unlock();
            std::error_code ec;
            bool ok = false;
            try {
                ok = snapshot(path, tmp, index, cache, true, grid)
                  && scan(tmp, keyLimit, replacement, latest, position, true)
                  && replacement.size() == index.size() && latest == version;
                if (ok) {
                    fs::rename(tmp, path, ec);
                    ok = !ec;
                }
            } catch (...) { ok = false; }
            if (!ok) {
                fs::remove(tmp, ec);
                tmp += ".saving";
                fs::remove(tmp, ec);
            }
            lock.lock();
            if (ok) {
                index.swap(replacement);
                end = position;
                ++stats.compactions;
                compactFailed = false;
            } else {
                ++stats.compactionErrors;
                // Keep serving reads and Save As. More appends could otherwise
                // grow the journal indefinitely on a failed replacement.
                compactFailed = needsCompaction();
            }
            return ok;
        }

        void run() {
            std::unique_lock lock(mutex);
            while (true) {
                cv.wait(lock, [&]{ return !active || (!jobs.empty() && !writeError); });
                if (!active) return;
                // Leave the immutable job counted and owned until its I/O completes.
                // deque push_back preserves references even as producers enqueue.
                Job& job = jobs.front();
                lock.unlock();
                const auto start = Clock::now();
                bool ok;
                if (job.writing) {
                    ok = append(path, end, job, grid);
                } else {
                    auto& c = job.changes.front();
                    c.page = std::make_shared<Page>();
                    auto file = openFile(path, false);
                    ok = load(file.get(), c.key, c.location, *c.page);
                }
                const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                    Clock::now() - start).count();
                lock.lock();
                if (!ok) ++stats.ioErrors;
                if (job.writing && !ok) {
                    writeError = true;
                    cv.notify_all();
                    continue;
                }
                if (job.writing) {
                    end = job.changes.back().location.offset + sizeof(Page) + sizeof(footer);
                    stats.writeMicros += micros;
                    stats.writtenBytes += pageBytes * job.changes.size();
                } else if (ok) {
                    stats.readBytes += pageBytes;
                }
                for (const auto& c : job.changes) {
                    auto& loc = index.at(c.key);
                    if (loc.revision != c.location.revision) {
                        ++stats.staleCompletions;
                        continue;
                    }
                    if (job.writing) {
                        loc = c.location;
                        cache.at(c.key).dirty = false;
                        --stats.dirtyChunks;
                    } else {
                        loc.pending = false;
                        loc.failed = !ok;
                        if (ok && makeRoom(1)) cache[c.key] = {c.page, ++tick, false};
                    }
                }
                stats.queueDepth -= job.changes.size();
                jobs.pop_front();

                // Stop admitting new work while existing jobs drain. Otherwise an
                // uninterrupted stroke can prevent an idle-only compaction forever.
                compactPending = !barrier && !compactFailed && needsCompaction();
                if (compactPending && jobs.empty()) {
                    compactPending = false;
                    compacting = barrier = true;
                    rewrite(lock);
                    compacting = barrier = false;
                }
                cv.notify_all();
            }
        }

        bool drain(std::unique_lock<std::mutex>& lock, bool autoCompact = true) {
            cv.wait(lock, [&]{ return !compacting; });
            barrier = true;
            compactPending = false;
            writeError = false; // retry the same retained write after a prior failure
            cv.notify_all();
            cv.wait(lock, [&]{ return jobs.empty() || writeError; });
            // A flush after every commit can keep the worker under a barrier
            // continuously. Enforce the same limit on that path as well.
            if (autoCompact && !writeError && needsCompaction()) rewrite(lock);
            return !writeError;
        }

        void resume() {
            barrier = false;
            cv.notify_all();
        }
    };

    VoxelDataProvider::VoxelDataProvider() : m(std::make_unique<Impl>()), atlas(std::make_unique<TerrainStore>()) {}

    uint64_t VoxelDataProvider::contentGeneration() const {
        return generation() + atlas->viewGeneration();
    }

    void VoxelDataProvider::markTerrainSaved(uint64_t revision) {
        std::lock_guard lock(m->mutex);
        savedTerrain = revision;
    }

    VoxelDataProvider::~VoxelDataProvider() {

        if (close()) return;
        // Last resort when a scene owner destroys a provider after a failed close.
        // Never silently release the only copy of a dirty page.
        std::error_code ec;
        const auto recovery = fs::temp_directory_path(ec)
            / ("voxel-recovery-" + std::to_string(Clock::now().time_since_epoch().count()));
        if (!ec && fs::create_directory(recovery, ec)) {
            if (saveTo(recovery) && close()) {
                std::fprintf(stderr, "Recovered unsaved voxel edits in %s\n", recovery.string().c_str());
                return;
            }
            fs::remove(recovery / "edits.vxd.saving", ec);
            fs::remove(recovery, ec);
        }

        std::fputs("Voxel journal unavailable. Retained unsaved pages for retryRecoveries.\n", stderr);
        {
            std::lock_guard lock(m->mutex);
            m->active = false;
            m->cv.notify_all();
        }
        m->worker.join();
        m->jobs.clear(); // only the latest dirty versions need retention
        std::lock_guard recoveryLock(Impl::recoveryMutex);
        Impl::recoveries.push_back(std::move(m));
    }

    size_t VoxelDataProvider::pendingRecoveries() {
        std::lock_guard lock(Impl::recoveryMutex);
        return Impl::recoveries.size();
    }

    size_t VoxelDataProvider::retryRecoveries(const fs::path& directory) {
        std::lock_guard lock(Impl::recoveryMutex);
        size_t count = 0;
        for (auto it = Impl::recoveries.begin(); it != Impl::recoveries.end();) {
            auto& data = **it;
            auto folder = directory / ("unsaved-" + std::to_string(Clock::now().time_since_epoch().count()));
            std::error_code ec;
            if (fs::create_directories(folder, ec)
                && snapshot(data.path, folder / journalName, data.index, data.cache, false, data.grid)) {
                it = Impl::recoveries.erase(it);
                ++count;
            } else ++it;
        }
        return count;
    }

    bool VoxelDataProvider::open(const fs::path& directory, size_t ramChunks,
                                 size_t queueDepth, size_t maxKeys, const fs::path& terrainBase) {
        std::lock_guard lifecycle(m->lifecycle);
        if (m->active || directory.empty() || !ramChunks || !queueDepth || !maxKeys
            || queueDepth > UINT32_MAX || ramChunks > UINT32_MAX) return false;
        std::error_code ec;
        fs::create_directories(directory, ec);
        if (ec) return false;
        Index index;
        uint64_t rev = 0, end = 0;
        const auto path = directory / journalName;
        VoxelEditGrid grid;
        if (!scan(path, maxKeys, index, rev, end, false, &grid)) return false;
        if (!atlas->open(directory, 16<<20, 64, terrainBase)) return false;
        savedTerrain = atlas->generation();
        std::lock_guard lock(m->mutex);
        m->index = std::move(index);
        m->grid = grid;
        m->version = rev;
        m->end = end;
        m->tick = 0;
        m->path = path;
        m->capacity = ramChunks;
        m->depth = queueDepth;
        m->keyLimit = maxKeys;
        m->compactFailed = false;
        m->stats = {};
        m->active = true;
        ++m->session;
        m->saved = m->recovered = 0;
        m->worker = std::thread([this]{ m->run(); });
        return true;
    }

    bool VoxelDataProvider::openSnapshot(const fs::path& sourceDirectory,
                                         const fs::path& freshDirectory, size_t ramChunks,
                                         size_t queueDepth, size_t maxKeys, const fs::path& terrainBase) {
        if (sourceDirectory.empty() || freshDirectory.empty()) return false;
        std::error_code ec;
        fs::create_directories(freshDirectory, ec);
        if (ec || !fs::copy_file(sourceDirectory / journalName, freshDirectory / journalName,
                                 fs::copy_options::none, ec)) return false;
        Index verified;
        uint64_t version = 0, end = 0;
        if (!scan(freshDirectory / journalName, maxKeys, verified, version, end, true)) return false;
        verified.clear();
        if (!open(freshDirectory, ramChunks, queueDepth, maxKeys, terrainBase)) return false;
        markSaved(version);
        return true;
    }

    bool VoxelDataProvider::bindGrid(const VoxelEditGrid& grid) {
        if (!validGrid(grid)) return false;
        std::lock_guard lock(m->mutex);
        if (!m->active) return false;
        const auto& prior = m->grid;
        if (prior.x && (m->version || m->end))
            return prior.x == grid.x && prior.y == grid.y && prior.z == grid.z
                && prior.originX == grid.originX && prior.originY == grid.originY
                && prior.originZ == grid.originZ && prior.pitch == grid.pitch && atlas->bindGrid(grid);
        // A VXD1 clone acquires the only known grid from the accompanying scene.
        // Leave the original untouched and emit a tagged header on snapshot/compaction.
        if (m->barrier || !m->jobs.empty() || !atlas->bindGrid(grid)) return false;
        m->grid = grid;
        return true;
    }

    bool VoxelDataProvider::flush() {
        std::lock_guard lifecycle(m->lifecycle);
        std::unique_lock lock(m->mutex);
        if (!m->active) return true;
        bool ok = m->drain(lock) && !m->compactFailed;
        m->resume();
        return ok;
    }

    bool VoxelDataProvider::saveTo(const fs::path& directory, uint64_t expectedRevision) {
        std::lock_guard lifecycle(m->lifecycle);
        std::unique_lock lock(m->mutex);
        if (!m->active || directory.empty()) return false;
        if (expectedRevision != UINT64_MAX && m->version != expectedRevision) return false;

        const bool drained = m->drain(lock);
        lock.unlock();
        bool ok = false;
        try {
            ok = snapshot(m->path, directory / journalName, m->index, m->cache, drained, m->grid);
        } catch (...) {
            // Always release the admission barrier, including exceptional I/O failures.
        }
        lock.lock();
        if (ok && !drained && expectedRevision == UINT64_MAX) m->recovered = m->version;
        m->resume();
        return ok;
    }


    bool VoxelDataProvider::compact() {
        std::lock_guard lifecycle(m->lifecycle);
        std::unique_lock lock(m->mutex);
        if (!m->active) return false;
        const bool ok = m->drain(lock, false) && m->rewrite(lock);
        m->resume();
        return ok;
    }

    void VoxelDataProvider::markSaved(uint64_t revision) {
        std::lock_guard lock(m->mutex);
        if (m->version == revision) {
            m->saved = revision;
            if (m->writeError) m->recovered = revision;
        }
    }

    bool VoxelDataProvider::hasUnsavedChanges() const {
        std::lock_guard lock(m->mutex);
        return m->active && (m->saved != m->version || savedTerrain != atlas->generation());
    }

    bool VoxelDataProvider::close() {
        std::lock_guard lifecycle(m->lifecycle);
        std::unique_lock lock(m->mutex);
        if (!m->active) return true;
        bool ok = m->drain(lock);
        if (!ok && m->recovered == m->version && m->recovered != 0) ok = true;
        if (ok) m->active = false;
        m->resume();
        if (!ok) return false;
        lock.unlock();
        m->worker.join();
        atlas->close();
        lock.lock();
        m->jobs.clear();
        m->writeError = false;
        m->stats.dirtyChunks = m->stats.queueDepth = 0;
        m->cache.clear();
        m->index.clear();
        m->version = 0;
        return true;
    }

    VoxelRead VoxelDataProvider::read(VoxelChunkKey key, void* dst, uint64_t* rev) {
        std::lock_guard lock(m->mutex);
        return m->fetch(key, dst, rev);
    }

    VoxelRead VoxelDataProvider::readBlocking(VoxelChunkKey key, void* dst, uint64_t* rev) {
        std::unique_lock lock(m->mutex);
        const auto session = m->session;
        while (true) {
            if (session != m->session) return VoxelRead::Failed;
            auto result = m->fetch(key, dst, rev);
            if (result != VoxelRead::Pending) return result;
            m->cv.wait(lock);
        }
    }

    uint64_t VoxelDataProvider::revision(VoxelChunkKey key) const {
        std::lock_guard lock(m->mutex);
        return m->revision(key);
    }

    uint64_t VoxelDataProvider::generation() const {
        std::lock_guard lock(m->mutex);
        return m->version;
    }

    bool VoxelDataProvider::commit(VoxelChunkKey key, const void* bytes) {
        auto gate = atlas->holdPublication();
        std::lock_guard lock(m->mutex);
        const VoxelEdit edit{key, bytes, 0};
        const auto result = m->publish(&edit, 1, false);
        if (result == Impl::Admission::Retry) ++m->stats.backpressure;
        return result == Impl::Admission::Accepted;
    }

    bool VoxelDataProvider::commitBlocking(VoxelChunkKey key, const void* bytes) {
        auto gate = atlas->holdPublication();
        std::unique_lock lock(m->mutex);
        const VoxelEdit edit{key, bytes, 0};
        const auto session = m->session;
        while (true) {
            if (session != m->session) return false;
            auto result = m->publish(&edit, 1, false);
            if (result != Impl::Admission::Retry) return result == Impl::Admission::Accepted;
            ++m->stats.backpressure;
            gate.unlock();
            m->cv.wait(lock);
            lock.unlock();
            gate.lock();
            lock.lock();
        }
    }

    bool VoxelDataProvider::commitIfRevision(VoxelChunkKey key, const void* bytes,
                                              uint64_t expectedRevision) {
        const VoxelEdit edit{key, bytes, expectedRevision};
        return commitBatch(&edit, 1);
    }

    bool VoxelDataProvider::commitBatch(const VoxelEdit* edits, size_t count, uint64_t* outRevision) {
        auto gate = atlas->holdPublication();
        std::lock_guard lock(m->mutex);
        auto result = m->publish(edits, count, true);
        if (outRevision) *outRevision = result == Impl::Admission::Accepted ? m->version : 0;
        if (result == Impl::Admission::Retry) ++m->stats.backpressure;
        return result == Impl::Admission::Accepted;
    }

    VoxelProviderStats VoxelDataProvider::stats() const {
        std::lock_guard lock(m->mutex);
        auto out = m->stats;
        out.journalBytes = m->end;
        out.residentChunks = m->cache.size();
        out.indexedChunks = m->index.size();
        // One immutable payload per outstanding write plus every clean resident.
        // Reserve one page for the single I/O worker or snapshot transfer.
        size_t writes = 0;
        for (auto& job : m->jobs) if (job.writing) writes += job.changes.size();
        out.allocatedBytes = pageBytes * (out.residentChunks - out.dirtyChunks + writes
                                       + size_t(m->active));
        return out;
    }

    void VoxelDataProvider::filterChild(VoxelChunkKey child, const void* childData, void* parentData) {
        const auto* src = static_cast<const uint8_t*>(childData);
        auto* dst = static_cast<uint8_t*>(parentData);
        const int base = 16 * ((child.x & 1) + (child.z & 1) * 32 + (child.y & 1) * 1024);
        for (int y = 0; y < 16; ++y) {
            for (int z = 0; z < 16; ++z) {
                for (int x = 0; x < 16; ++x) {
                    const int at = x + z * 32 + y * 1024;
                    const auto* p = src + 2 * at;
                    const int sum = p[0] + p[1] + p[32] + p[33]
                                  + p[1024] + p[1025] + p[1056] + p[1057];
                    dst[base + at] = uint8_t((sum + 4) / 8);
                }
            }
        }
    }
}
