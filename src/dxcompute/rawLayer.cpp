#include "dxcompute/rawLayer.h"
#include "compute/streaming/portableVoxelDecoder.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <thread>
#include <cstring>
#include <stdexcept>

namespace dxcompute {
    using namespace compute::svo;
    namespace io = compute::streaming;
    namespace fs = std::filesystem;

    namespace {
        uint32_t pageIndex(const SectorSpace& grid, const Page& p, unsigned halo = 0) {
            const auto x = unsigned(p.x) + (halo & 1);
            const auto z = unsigned(p.z) + ((halo >> 1) & 1);
            const auto y = unsigned(p.y) + ((halo >> 2) & 1);
            if (x >= grid.pageGridX() || y >= grid.pageGridY() || z >= grid.pageGridZ())
                return UINT32_MAX;
            return (y * grid.pageGridZ() + z) * grid.pageGridX() + x;
        }

        // Halo bits X,Z,Y select the neighbor's low face, edge or corner.
        // Marking every page below a mountain as meshable would exhaust the budget.
        std::array<uint8_t, 8> classify(const uint8_t* data) {
            std::array<uint8_t, 8> result{};
            for (unsigned h = 0; h != 8; ++h) {
                unsigned signs = 0;
                for (unsigned y = 0; y != ((h & 4) ? 1u : 32u) && signs != 3; ++y)
                    for (unsigned z = 0; z != ((h & 2) ? 1u : 32u) && signs != 3; ++z) {
                        auto row = data + y * 1024 + z * 32;
                        if (h & 1) signs |= 1u << (row[0] >> 7);
                        else {
                            uint32_t anyHigh = 0, anyLow = 0;
                            for (unsigned i = 0; i != 32; i += 4) {
                                uint32_t word;
                                std::memcpy(&word, row + i, sizeof(word));
                                anyHigh |= word;
                                anyLow |= ~word;
                            }
                            if (anyHigh & 0x80808080u) signs |= 2;
                            if (anyLow & 0x80808080u) signs |= 1;
                        }
                    }
                result[h] = uint8_t(signs);
                if (h == 0 && signs != 3) {
                    result.fill(uint8_t(signs));
                    break;
                }
            }
            return result;
        }
    }

    RawLayerWriter::RawLayerWriter(const fs::path& target, const SvoWorldConfig& config,
                                   uint64_t uuid, const std::string& name)
        : target_(target), temp_(target.wstring() + L".tmp") {
        if (!space_.initialize(config.gridX, config.gridY, config.gridZ))
            throw std::runtime_error("Invalid import grid");
        header_.uuid = uuid;
        header_.name = name;
        header_.storage = VoxelStorageMode::Raw;
        header_.gridX = config.gridX;
        header_.gridY = config.gridY;
        header_.gridZ = config.gridZ;
        header_.minCx = header_.minCy = header_.minCz = 0;
        header_.maxCx = config.gridX - 1;
        header_.maxCy = config.gridY - 1;
        header_.maxCz = config.gridZ - 1;
        if (target.has_parent_path()) fs::create_directories(target.parent_path());
        file_.exceptions(std::ios::failbit | std::ios::badbit);
        file_.open(temp_, std::ios::binary | std::ios::trunc);
        // Reserve room for the largest possible directory. Payload offsets are
        // absolute, so the unused tail needs no rewrite or relocation.
        file_.seekp(VoxelLayerFile::encodeHeader(header_, 0).size()
                    + space_.totalSectors() * VoxelLayerFile::directoryEntryBytes);
        sector_.resize(size_t(kPagesPerSector) * SVO_PAGE_BYTES);
    }

    RawLayerWriter::~RawLayerWriter() {
        if (temp_.empty()) return;
        file_.exceptions(std::ios::goodbit);
        file_.close();
        std::error_code ignored;
        fs::remove(temp_, ignored);
    }

    void RawLayerWriter::setBlend(core::VoxelBlendMode blend, float radius, int32_t order) {
        if (key_ != kInvalidSector || blend >= core::VoxelBlendMode::Count ||
            !std::isfinite(radius) || radius < 0) throw std::invalid_argument("Invalid blend");
        header_.blend = blend;
        header_.blendRadius = radius;
        header_.order = order;
    }

    void RawLayerWriter::setFootprint(uint32_t x0, uint32_t y0, uint32_t z0,
                                      uint32_t x1, uint32_t y1, uint32_t z1) {
        if (key_ != kInvalidSector || x0 > x1 || y0 > y1 || z0 > z1 ||
            x1 >= header_.gridX || y1 >= header_.gridY || z1 >= header_.gridZ)
            throw std::invalid_argument("Invalid layer footprint");
        header_.minCx = x0; header_.minCy = y0; header_.minCz = z0;
        header_.maxCx = x1; header_.maxCy = y1; header_.maxCz = z1;
    }

    void RawLayerWriter::setStorage(VoxelStorageMode storage) {
        if (key_ != kInvalidSector || storage > VoxelStorageMode::Inherit)
            throw std::invalid_argument("Invalid storage mode");
        header_.storage = storage == VoxelStorageMode::Inherit ? VoxelStorageMode::Raw : storage;
    }

    void RawLayerWriter::add(const Page& p, const uint8_t* bytes) {
        const auto* grid = space_.cascade(p.lod);
        if (!grid || !bytes || !file_.is_open()) throw std::runtime_error("Invalid import page");
        const auto index = pageIndex(*grid, p);
        if (index == UINT32_MAX) throw std::runtime_error("Import page outside grid");
        const auto key = space_.keyFor(p.lod, index);
        if (key != key_) {
            if (key_ != kInvalidSector && key < key_)
                throw std::runtime_error("Expecting sector-major import order");
            flushSector();
            key_ = key;
        }
        const auto slot = grid->slotOf(index);
        if (mask_ & (1ull << slot)) throw std::runtime_error("Duplicate imported page");
        mask_ |= 1ull << slot;
        std::memcpy(sector_.data() + slot * SVO_PAGE_BYTES, bytes, SVO_PAGE_BYTES);
    }

    void RawLayerWriter::flushSector() {
        if (!mask_) return;
        const auto format = header_.storage == VoxelStorageMode::Raw
                          ? compute::VOXEL_FORMAT_RAW : compute::VOXEL_FORMAT_CA;
        std::array<std::vector<uint8_t>, kPagesPerSector> encoded;
        std::vector<io::ContainerChunkView> views;
        for (uint32_t slot = 0; slot != kPagesPerSector; ++slot) {
            if (!(mask_ & (1ull << slot))) continue;
            io::ContainerChunkView view{};
            view.slot = slot;
            view.data = sector_.data() + slot * SVO_PAGE_BYTES;
            view.payloadCount = SVO_PAGE_BYTES / 2;
            view.bytes = SVO_PAGE_BYTES;
            if (format == compute::VOXEL_FORMAT_CA)
                view = io::encodeVoxelChunk(slot, view.data, encoded[slot]);
            views.push_back(view);
        }
        std::vector<uint8_t> bytes;
        if (io::buildContainer(views, bytes, format) != io::ContainerStatus::Ok)
            throw std::runtime_error("Failed to encode voxel sector");
        VoxelLayerFile::appendEntry(directory_, {sectorKeyLod(key_), sectorKeyIndex(key_), mask_,
            static_cast<uint64_t>(file_.tellp()), static_cast<uint32_t>(bytes.size())});
        file_.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        mask_ = 0;
    }

    void RawLayerWriter::finish() {
        flushSector();
        if (directory_.empty()) throw std::runtime_error("Empty voxel import");
        auto header = VoxelLayerFile::encodeHeader(header_,
            static_cast<uint32_t>(directory_.size() / VoxelLayerFile::directoryEntryBytes));
        file_.seekp(0);
        file_.write(reinterpret_cast<const char*>(header.data()), header.size());
        file_.write(reinterpret_cast<const char*>(directory_.data()), directory_.size());
        file_.close();
        fs::rename(temp_, target_);
        temp_.clear();
    }

    namespace {
        struct SectorBuffer {
            uint32_t key = kInvalidSector;
            std::vector<uint8_t> bytes;
            std::vector<io::ContainerChunkView> views;
            uint32_t format = 0;

            bool load(const VoxelLayerFile& file, uint32_t sector) {
                if (key == sector) return true;
                key = kInvalidSector;
                const auto lod = sectorKeyLod(sector), index = sectorKeyIndex(sector);
                if (!file.readSector(lod, index, bytes)) return false;
                // The CUDA codec bypass can produce RAW inside a compressed layer.
                // The container's versioned format tag governs decoding.
                format = io::containerFormat(bytes.data(), bytes.size());
                if (!io::parseVoxelSector(bytes, format, file.occupancyOf(lod, index), views))
                    return false;
                key = sector;
                return true;
            }
        };
    }

    // One consumer, FIFO across requests, a single encoded sector of scratch and
    // fixed decoded RAM per immutable layer. Queue entries reserve a page before
    // submission. Borrowed snapshots cannot be evicted until their caller releases them.
    struct RawLayer::Reader {
        struct Entry {
            Snapshot snapshot;
            VoxelRead state = VoxelRead::Pending;
            uint64_t stamp = 0;
        };
        const VoxelLayerFile& file;
        std::mutex mutex;
        std::condition_variable changed;
        std::unordered_map<uint64_t, Entry> entries;
        std::deque<uint64_t> queue;
        uint64_t stamp = 0;
        Stats stats;
        bool stop = false;
        std::thread worker;

        explicit Reader(const VoxelLayerFile& source)
            : file(source), worker([this] { run(); }) {}

        ~Reader() {
            {
                std::lock_guard lock(mutex);
                stop = true;
            }
            changed.notify_all();
            worker.join();
        }

        bool reserve() {
            if (entries.size() < maxPages) return true;
            auto victim = entries.end();
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                const auto& entry = it->second;
                if (entry.state == VoxelRead::Pending || entry.snapshot.use_count() > 1) continue;
                if (victim == entries.end() || entry.stamp < victim->second.stamp) victim = it;
            }
            if (victim == entries.end()) return false;
            if (victim->second.snapshot) --stats.resident;
            entries.erase(victim);
            ++stats.evictions;
            return true;
        }

        VoxelRead get(uint64_t id, Snapshot& out, bool wait) {
            std::unique_lock lock(mutex);
            while (!stop) {
                const auto it = entries.find(id);
                if (it != entries.end()) {
                    auto& entry = it->second;
                    entry.stamp = ++stamp;
                    if (entry.state != VoxelRead::Pending || !wait) {
                        out = entry.snapshot;
                        return entry.state;
                    }
                } else if (stats.pending == maxPending) {
                    ++stats.backpressure;
                    if (!wait) return VoxelRead::Pending;
                } else if (!reserve()) {
                    // A blocking caller might itself hold all snapshots.
                    ++stats.backpressure;
                    return wait ? VoxelRead::Failed : VoxelRead::Pending;
                } else {
                    entries[id].stamp = ++stamp;
                    queue.push_back(id);
                    ++stats.pending;
                    changed.notify_all();
                    if (!wait) return VoxelRead::Pending;
                }
                changed.wait(lock);
            }
            return VoxelRead::Failed;
        }

        void run() {
            SectorBuffer buffer;
            std::unique_lock lock(mutex);
            for (;;) {
                changed.wait(lock, [&] { return stop || !queue.empty(); });
                if (stop) return;
                const uint64_t id = queue.front();
                queue.pop_front();
                lock.unlock();

                const auto key = uint32_t(id >> 6), slot = uint32_t(id & 63);
                const bool newSector = buffer.key != key;
                Snapshot snapshot;
                try {
                    if (buffer.load(file, key)) {
                        for (const auto& view : buffer.views) {
                            if (view.slot != slot) continue;
                            auto page = std::make_shared<io::VoxelPage>();
                            if (io::decodeVoxelChunk(view, buffer.format, *page))
                                snapshot = std::move(page);
                            break;
                        }
                    }
                } catch (...) {
                    // A failed allocation/read must wake all waiters with Failed.
                    buffer.key = kInvalidSector;
                }

                lock.lock();
                auto& entry = entries.at(id);
                if (newSector) stats.readBytes += buffer.bytes.size();
                if (snapshot) ++stats.resident;
                else ++stats.failures;
                --stats.pending;
                entry.state = snapshot ? VoxelRead::Ready : VoxelRead::Failed;
                entry.snapshot = std::move(snapshot);
                entry.stamp = ++stamp;
                changed.notify_all();
            }
        }
    };

    struct RawLayer::Summary {
        std::unordered_map<uint32_t, std::array<uint8_t, 8>> sides[SVO_MAX_LODS];
    };

    RawLayer::RawLayer(const fs::path& path, const SvoWorldConfig& config, uint64_t uuid) {
        if (!file_.open(path.string())) throw std::runtime_error("Missing or invalid " + path.string());
        const auto& desc = header();
        if (desc.uuid != uuid || desc.gridX != config.gridX || desc.gridY != config.gridY ||
            desc.gridZ != config.gridZ || !space_.initialize(desc.gridX, desc.gridY, desc.gridZ))
            throw std::runtime_error("Wrong grid or layer UUID in " + path.string());
        if (desc.blend >= core::VoxelBlendMode::Count || !std::isfinite(desc.blendRadius))
            throw std::runtime_error("Invalid blend in " + path.string());

        uint64_t minOffset = VoxelLayerFile::encodeHeader(desc, 0).size()
                           + file_.entries().size() * VoxelLayerFile::directoryEntryBytes;
        uint32_t previous = 0;
        for (const auto& entry : file_.entries()) {
            const auto key = makeSectorKey(entry.lod, entry.sectorIndex);
            auto* grid = space_.cascade(entry.lod);
            if (!grid || key == kInvalidSector || key <= previous ||
                entry.sectorIndex >= grid->sectorCount() || !entry.occupancy ||
                (entry.occupancy & ~grid->validSlotMask(entry.sectorIndex)) ||
                entry.offset < minOffset || entry.bytes > 8u * 1024 * 1024)
                throw std::runtime_error("Invalid layer directory in " + path.string());
            previous = key;
            minOffset = entry.offset + entry.bytes;
        }
        reader_ = std::make_unique<Reader>(file_);
    }

    RawLayer::~RawLayer() = default;

    RawLayer::Stats RawLayer::stats() const {
        std::lock_guard lock(reader_->mutex);
        return reader_->stats;
    }

    VoxelRead RawLayer::request(const Page& p, unsigned halo, Snapshot& out, bool wait) const {
        out.reset();
        const auto* grid = space_.cascade(p.lod);
        if (!grid || halo >= 8) return VoxelRead::Failed;
        const auto index = pageIndex(*grid, p, halo);
        if (index == UINT32_MAX) return VoxelRead::Missing;
        const auto sector = grid->sectorOf(index), slot = grid->slotOf(index);
        if (!(file_.occupancyOf(p.lod, sector) & (1ull << slot))) return VoxelRead::Missing;
        return reader_->get((uint64_t(makeSectorKey(p.lod, sector)) << 6) | slot, out, wait);
    }

    VoxelRead RawLayer::read(const Page& p, unsigned halo, Snapshot& out) const {
        return request(p, halo, out, false);
    }

    VoxelRead RawLayer::readBlocking(const Page& p, unsigned halo, Snapshot& out) const {
        return request(p, halo, out, true);
    }

    bool RawLayer::preflight() {
        auto summary = std::make_shared<Summary>();
        SectorBuffer buffer;
        io::VoxelPage page;
        for (const auto& entry : file_.entries()) {
            if (!buffer.load(file_, makeSectorKey(entry.lod, entry.sectorIndex))) return false;
            const auto* grid = space_.cascade(entry.lod);
            for (const auto& view : buffer.views) {
                if (!io::decodeVoxelChunk(view, buffer.format, page)) return false;
                const auto index = grid->pageAt(entry.sectorIndex, view.slot);
                summary->sides[entry.lod].emplace(index, classify(page.data()));
            }
        }
        std::shared_ptr<const Summary> complete = std::move(summary);
        std::atomic_store(&summary_, std::move(complete));
        return true;
    }

    bool RawLayer::occupied(const Page& p, bool includeSolid) const {
        const auto* grid = space_.cascade(p.lod);
        if (!grid) return false;
        const auto summary = std::atomic_load(&summary_);
        unsigned signs = 0;
        for (unsigned h = 0; h != 8; ++h) {
            const auto index = pageIndex(*grid, p, h);
            if (!summary) {
                // Do not tie residency to async cache completion or eviction.
                if (index != UINT32_MAX &&
                    (file_.occupancyOf(p.lod, grid->sectorOf(index)) & (1ull << grid->slotOf(index))))
                    return true;
                continue;
            }
            const auto& sides = summary->sides[p.lod];
            const auto it = sides.find(index);
            signs |= it == sides.end() ? 1 : it->second[h];
            if (signs == 3 || (includeSolid && (signs & 2))) return true;
        }
        return false;
    }
}
