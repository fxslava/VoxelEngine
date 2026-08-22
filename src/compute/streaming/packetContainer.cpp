#include "compute/streaming/packetContainer.h"

#include "compute/cuda/voxelCodec.h"

#include <algorithm>
#include <cstring>

namespace compute::streaming {
    using compute::kVoxelBitstreamHeaderSize;
    using compute::kVoxelTOCEntrySize;
    using compute::VoxelBitstreamHeader;

    const char* toString(ContainerStatus status) {
        switch (status) {
            case ContainerStatus::Ok:              return "Ok";
            case ContainerStatus::TooShort:        return "TooShort";
            case ContainerStatus::BadStreamTag:    return "BadStreamTag";
            case ContainerStatus::CountMismatch:   return "CountMismatch";
            case ContainerStatus::BlockOutOfRange: return "BlockOutOfRange";
            case ContainerStatus::SlotOutOfRange:  return "SlotOutOfRange";
            case ContainerStatus::NotPresent:      return "NotPresent";
            case ContainerStatus::FormatMismatch:  return "FormatMismatch";
        }
        return "?";
    }

    namespace {
        constexpr uint32_t kTocWordIndex        = 0;
        constexpr uint32_t kTocWordVolumeCount  = 1;
        constexpr uint32_t kTocWordVolumeOffset = 2;
        constexpr uint32_t kTocWordDataOffset   = 3;
        constexpr uint32_t kTocWordCounts       = 4;

        static_assert(kVoxelTOCEntrySize == 20, "the TOC is five uint32 words");

        const uint32_t* tocAt(const uint8_t* container, uint32_t index) {
            return reinterpret_cast<const uint32_t*>(
                container + kVoxelBitstreamHeaderSize + static_cast<size_t>(index) * kVoxelTOCEntrySize);
        }

        uint32_t* mutableTocAt(uint8_t* container, uint32_t index) {
            return reinterpret_cast<uint32_t*>(
                container + kVoxelBitstreamHeaderSize + static_cast<size_t>(index) * kVoxelTOCEntrySize);
        }

    }

    uint64_t containerOccupancy(const uint8_t* container, size_t bytes) {
        if (!container || bytes < kVoxelBitstreamHeaderSize) return 0;
        const auto* header = reinterpret_cast<const VoxelBitstreamHeader*>(container);
        if (!compute::isVoxelContainerTag(header->reserved[0])) return 0;
        return compute::packetOccupancy(*header);
    }

    uint32_t containerFormat(const uint8_t* container, size_t bytes) {
        if (!container || bytes < kVoxelBitstreamHeaderSize) return 0;
        const auto* header = reinterpret_cast<const VoxelBitstreamHeader*>(container);
        if (!compute::isVoxelContainerTag(header->reserved[0])) return 0;
        return compute::voxelStreamTagFormat(header->reserved[0]);
    }

    ContainerStatus readContainer(const uint8_t* container, size_t bytes,
                                  std::vector<ContainerChunkView>& out) {
        out.clear();

        if (!container || bytes < kVoxelBitstreamHeaderSize) return ContainerStatus::TooShort;

        const auto* header = reinterpret_cast<const VoxelBitstreamHeader*>(container);

        if (!compute::isVoxelContainerTag(header->reserved[0])) {
            return ContainerStatus::BadStreamTag;
        }

        const uint64_t occupancy = compute::packetOccupancy(*header);
        if (compute::voxelOccupancyCount(occupancy) != header->chunkCount) {
            return ContainerStatus::CountMismatch;
        }
        if (header->chunkCount == 0) return ContainerStatus::Ok;

        const size_t tocBytes = static_cast<size_t>(header->chunkCount) * kVoxelTOCEntrySize;
        if (bytes < kVoxelBitstreamHeaderSize + tocBytes) return ContainerStatus::TooShort;

        out.reserve(header->chunkCount);

        uint32_t index = 0;
        for (uint32_t slot = 0; slot < kChunksPerPacket; ++slot) {
            if ((occupancy & (1ull << slot)) == 0) continue;

            const uint32_t* toc = tocAt(container, index);
            const uint32_t counts = toc[kTocWordCounts];

            ContainerChunkView view;
            view.slot         = slot;
            view.seedCount    = static_cast<uint16_t>(counts & 0xFFFFu);
            view.payloadCount = static_cast<uint16_t>(counts >> 16);
            view.volumeCount  = toc[kTocWordVolumeCount];
            view.volumeOffset = toc[kTocWordVolumeOffset];
            view.bytes        = containerBlockBytes(view.seedCount, view.payloadCount,
                                                    view.volumeCount);

            const uint32_t dataOffset = toc[kTocWordDataOffset];

            if (dataOffset > bytes || static_cast<size_t>(dataOffset) + view.bytes > bytes) {
                out.clear();
                return ContainerStatus::BlockOutOfRange;
            }

            if (view.volumeCount > 0 &&
                static_cast<size_t>(view.volumeOffset) + static_cast<size_t>(view.volumeCount) * 4u
                    > view.bytes) {
                out.clear();
                return ContainerStatus::BlockOutOfRange;
            }

            view.data = container + dataOffset;
            out.push_back(view);
            ++index;
        }

        return ContainerStatus::Ok;
    }

    ContainerStatus buildContainer(const std::vector<ContainerChunkView>& chunks,
                                   std::vector<uint8_t>& out, uint32_t format) {
        out.clear();

        if (format != compute::VOXEL_FORMAT_CA && format != compute::VOXEL_FORMAT_RAW) {
            return ContainerStatus::BadStreamTag;
        }

        uint64_t occupancy = 0;
        for (const ContainerChunkView& c : chunks) {
            if (c.slot >= kChunksPerPacket) return ContainerStatus::SlotOutOfRange;

            const uint64_t bit = 1ull << c.slot;
            if (occupancy & bit) return ContainerStatus::CountMismatch;
            occupancy |= bit;
        }

        const uint32_t chunkCount = static_cast<uint32_t>(chunks.size());

        std::vector<const ContainerChunkView*> ordered;
        ordered.reserve(chunkCount);
        for (const ContainerChunkView& c : chunks) ordered.push_back(&c);
        std::sort(ordered.begin(), ordered.end(),
                  [](const ContainerChunkView* a, const ContainerChunkView* b) {
                      return a->slot < b->slot;
                  });

        const size_t tocBytes  = static_cast<size_t>(chunkCount) * kVoxelTOCEntrySize;
        const size_t dataStart = kVoxelBitstreamHeaderSize + tocBytes;

        size_t dataBytes = 0;
        for (const ContainerChunkView* c : ordered) dataBytes += c->bytes;

        out.assign(dataStart + dataBytes, 0);

        auto* header = reinterpret_cast<VoxelBitstreamHeader*>(out.data());
        header->chunkCount     = chunkCount;
        header->totalSizeBytes = static_cast<uint32_t>(out.size());
        header->reserved[0]    = compute::makeVoxelStreamTag(format);
        header->reserved[1]    = 0;
        compute::setPacketOccupancy(*header, occupancy);

        size_t cursor = dataStart;
        for (uint32_t i = 0; i < chunkCount; ++i) {
            const ContainerChunkView* c = ordered[i];

            uint32_t* toc = mutableTocAt(out.data(), i);
            toc[kTocWordIndex]        = i;
            toc[kTocWordVolumeCount]  = c->volumeCount;
            toc[kTocWordVolumeOffset] = c->volumeCount ? c->volumeOffset : 0u;
            toc[kTocWordDataOffset]   = static_cast<uint32_t>(cursor);
            toc[kTocWordCounts]       = static_cast<uint32_t>(c->seedCount)
                                      | (static_cast<uint32_t>(c->payloadCount) << 16);

            if (c->bytes > 0) {
                if (!c->data) { out.clear(); return ContainerStatus::BlockOutOfRange; }
                std::memcpy(out.data() + cursor, c->data, c->bytes);
            }
            cursor += c->bytes;
        }

        if ((dataStart % 2u) != 0u || (out.size() % 2u) != 0u) {
            out.clear();
            return ContainerStatus::BlockOutOfRange;
        }

        return ContainerStatus::Ok;
    }

    ContainerStatus mergeContainers(const uint8_t* base, size_t baseBytes,
                                    const uint8_t* incoming, size_t incomingBytes,
                                    std::vector<uint8_t>& out) {
        out.clear();

        std::vector<ContainerChunkView> baseChunks;
        if (base && baseBytes > 0) {
            const ContainerStatus st = readContainer(base, baseBytes, baseChunks);
            if (st != ContainerStatus::Ok) return st;
        }

        std::vector<ContainerChunkView> incomingChunks;
        if (incoming && incomingBytes > 0) {
            const ContainerStatus st = readContainer(incoming, incomingBytes, incomingChunks);
            if (st != ContainerStatus::Ok) return st;
        }

        const uint32_t baseFormat     = containerFormat(base, baseBytes);
        const uint32_t incomingFormat = containerFormat(incoming, incomingBytes);
        const uint32_t format = incomingFormat ? incomingFormat : baseFormat;

        if (!baseChunks.empty() && !incomingChunks.empty() && baseFormat != incomingFormat) {
            return ContainerStatus::FormatMismatch;
        }

        uint64_t replaced = 0;
        for (const ContainerChunkView& c : incomingChunks) {
            if (c.slot >= kChunksPerPacket) return ContainerStatus::SlotOutOfRange;
            replaced |= (1ull << c.slot);
        }

        std::vector<ContainerChunkView> merged;
        merged.reserve(baseChunks.size() + incomingChunks.size());
        for (const ContainerChunkView& c : baseChunks) {
            if (replaced & (1ull << c.slot)) continue;
            merged.push_back(c);
        }
        for (const ContainerChunkView& c : incomingChunks) merged.push_back(c);

        return buildContainer(merged, out, format ? format : compute::VOXEL_FORMAT_CA);
    }

    ContainerStatus retagSingleChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                     std::vector<uint8_t>& out) {
        out.clear();
        if (slot >= kChunksPerPacket) return ContainerStatus::SlotOutOfRange;

        std::vector<ContainerChunkView> chunks;
        const ContainerStatus st = readContainer(container, bytes, chunks);
        if (st != ContainerStatus::Ok) return st;

        if (chunks.size() != 1) return ContainerStatus::CountMismatch;

        chunks[0].slot = slot;
        const uint32_t format = containerFormat(container, bytes);

        return buildContainer(chunks, out, format);
    }

    ContainerStatus removeChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                std::vector<uint8_t>& out) {
        out.clear();
        if (slot >= kChunksPerPacket) return ContainerStatus::SlotOutOfRange;

        std::vector<ContainerChunkView> chunks;
        const ContainerStatus st = readContainer(container, bytes, chunks);
        if (st != ContainerStatus::Ok) return st;

        const auto it = std::find_if(chunks.begin(), chunks.end(),
                                     [slot](const ContainerChunkView& c) { return c.slot == slot; });
        if (it == chunks.end()) return ContainerStatus::NotPresent;

        chunks.erase(it);
        return buildContainer(chunks, out, containerFormat(container, bytes));
    }

    ContainerStatus extractChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                 std::vector<uint8_t>& out) {
        out.clear();
        if (slot >= kChunksPerPacket) return ContainerStatus::SlotOutOfRange;

        std::vector<ContainerChunkView> chunks;
        const ContainerStatus st = readContainer(container, bytes, chunks);
        if (st != ContainerStatus::Ok) return st;

        for (const ContainerChunkView& c : chunks) {
            if (c.slot != slot) continue;
            const std::vector<ContainerChunkView> one{ c };
            return buildContainer(one, out, containerFormat(container, bytes));
        }
        return ContainerStatus::NotPresent;
    }

}
