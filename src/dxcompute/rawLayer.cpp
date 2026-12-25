#include "dxcompute/rawLayer.h"
#include "compute/streaming/packetContainer.h"

#include <windows.h>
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
        std::vector<io::ContainerChunkView> views;
        for (uint32_t slot = 0; slot != kPagesPerSector; ++slot) {
            if (!(mask_ & (1ull << slot))) continue;
            io::ContainerChunkView view{};
            view.slot = slot;
            view.data = sector_.data() + slot * SVO_PAGE_BYTES;
            view.payloadCount = SVO_PAGE_BYTES / 2;
            view.bytes = SVO_PAGE_BYTES;
            views.push_back(view);
        }
        std::vector<uint8_t> bytes;
        if (io::buildContainer(views, bytes, compute::VOXEL_FORMAT_RAW) != io::ContainerStatus::Ok)
            throw std::runtime_error("Failed to encode raw sector");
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

    RawLayer::RawLayer(const fs::path& path, const SvoWorldConfig& config, uint64_t uuid) {
        if (!file_.open(path.string())) throw std::runtime_error("Missing or invalid " + path.string());
        const auto& desc = header();
        if (desc.uuid != uuid || desc.gridX != config.gridX || desc.gridY != config.gridY ||
            desc.gridZ != config.gridZ || !space_.initialize(desc.gridX, desc.gridY, desc.gridZ))
            throw std::runtime_error("Wrong grid or layer UUID in " + path.string());
        if (desc.storage != VoxelStorageMode::Raw)
            throw std::runtime_error("DX12 requires RAW voxel layers: " + path.string());

        HANDLE input = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (input == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open " + path.string());
        HANDLE map = CreateFileMappingW(input, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(input);
        if (!map) throw std::runtime_error("Cannot create layer mapping");
        const auto* ptr = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(map);
        if (!ptr) throw std::runtime_error("Cannot map " + path.string());
        mapped_.reset(ptr, [](const uint8_t* p) { UnmapViewOfFile(p); });

        std::vector<io::ContainerChunkView> views;
        for (const auto& entry : file_.entries()) {
            auto* data = ptr + entry.offset;
            if (io::containerFormat(data, entry.bytes) != compute::VOXEL_FORMAT_RAW ||
                io::containerOccupancy(data, entry.bytes) != entry.occupancy ||
                io::readContainer(data, entry.bytes, views) != io::ContainerStatus::Ok)
                throw std::runtime_error("Malformed raw container in " + path.string());
            auto* grid = space_.cascade(entry.lod);
            for (const auto& view : views) {
                const auto index = grid->pageAt(entry.sectorIndex, view.slot);
                if (index == UINT32_MAX || view.bytes != SVO_PAGE_BYTES ||
                    !chunks_[entry.lod].emplace(index, Chunk{view.data, classify(view.data)}).second)
                    throw std::runtime_error("Invalid or duplicate raw chunk in " + path.string());
            }
        }
    }

    const RawLayer::Chunk* RawLayer::lookup(const Page& p, unsigned halo) const {
        const auto index = pageIndex(*space_.cascade(p.lod), p, halo);
        const auto& chunks = chunks_[p.lod];
        const auto it = chunks.find(index);
        return it == chunks.end() ? nullptr : &it->second;
    }

    const uint8_t* RawLayer::data(const Page& p, unsigned halo) const {
        const auto* chunk = lookup(p, halo);
        return chunk ? chunk->data : nullptr;
    }

    bool RawLayer::occupied(const Page& p) const {
        unsigned sides = 0;
        for (unsigned h = 0; h != 8; ++h) {
            const auto* chunk = lookup(p, h);
            sides |= chunk ? chunk->sides[h] : 1;
            if (sides == 3) return true;
        }
        return false;
    }
}
