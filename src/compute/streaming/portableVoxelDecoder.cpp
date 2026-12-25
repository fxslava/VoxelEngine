#include "compute/streaming/portableVoxelDecoder.h"

#include <algorithm>
#include <bitset>
#include <cstring>

namespace compute::streaming {
    namespace {
        constexpr unsigned kVoxels = 32768;
        using Columns = std::array<uint32_t, 1024>;
        using Visited = std::bitset<kVoxels>;

        uint16_t load16(const uint8_t* src) {
            return uint16_t(src[0] | (uint16_t(src[1]) << 8));
        }

        void put16(std::vector<uint8_t>& dst, unsigned value) {
            dst.push_back(uint8_t(value));
            dst.push_back(uint8_t(value >> 8));
        }

        // Match mega_cellular_decoder_kernel_256's per-wave payload scan exactly:
        // increasing CUDA thread, its four 16x16 tiles, then increasing column bit.
        template<class Visit>
        bool visitWave(const Columns& wave, Visit visit) {
            for (unsigned tid = 0; tid < 256; ++tid) {
                for (unsigned tile = 0; tile < 4; ++tile) {
                    const unsigned col = (tid / 16 + (tile / 2) * 16) * 32
                                       + tid % 16 + (tile % 2) * 16;
                    uint32_t bits = wave[col];
                    for (unsigned x = 0; bits; ++x, bits >>= 1)
                        if ((bits & 1u) && !visit(col * 32 + x)) return false;
                }
            }
            return true;
        }

        // Wire directions use CUDA column coordinates. Page offsets are Y*1024+Z*32+X.
        template<class Visit>
        void neighbors(unsigned i, unsigned mask, Visit visit) {
            if ((mask & 1)  && (i & 992) < 992) visit(i + 32);
            if ((mask & 2)  && (i & 992) > 0)   visit(i - 32);
            if ((mask & 4)  && i < 31744)       visit(i + 1024);
            if ((mask & 8)  && i >= 1024)       visit(i - 1024);
            if ((mask & 16) && (i & 31) < 31)   visit(i + 1);
            if ((mask & 32) && (i & 31) > 0)    visit(i - 1);
        }

        // Only a shell or a previously claimed volume can stop the six-connected fill.
        // A written zero-density shell sample is still a barrier.
        template<class Visit>
        void flood(unsigned seed, Visited& written, Visit visit) {
            if (written[seed]) return;
            std::array<uint16_t, kVoxels> queue;
            unsigned tail = 0;
            auto add = [&](unsigned i) {
                if (written[i]) return;
                written.set(i);
                queue[tail++] = uint16_t(i);
                visit(i);
            };
            add(seed);
            for (unsigned head = 0; head < tail; ++head) neighbors(queue[head], 63, add);
        }

        bool validShape(const ContainerChunkView& view, uint32_t format) {
            if (view.bytes != containerBlockBytes(view.seedCount, view.payloadCount, view.volumeCount)
                || (view.bytes && !view.data)) return false;
            if (format == VOXEL_FORMAT_RAW)
                return view.seedCount == 0 && view.volumeCount == 0 && view.volumeOffset == 0
                    && view.payloadCount == kVoxels / 2;
            return format == VOXEL_FORMAT_CA && view.volumeCount <= kVoxels
                && view.seedCount <= kVoxels && view.payloadCount <= kVoxels
                && view.volumeOffset == (view.volumeCount
                    ? 2u * (view.seedCount + view.payloadCount) : 0u);
        }
    }

    bool parseVoxelSector(const std::vector<uint8_t>& bytes, uint32_t format, uint64_t occupancy,
                          std::vector<ContainerChunkView>& views) {
        views.clear();
        if (!occupancy || containerFormat(bytes.data(), bytes.size()) != format ||
            containerOccupancy(bytes.data(), bytes.size()) != occupancy ||
            readContainer(bytes.data(), bytes.size(), views) != ContainerStatus::Ok) return false;

        VoxelBitstreamHeader header;
        std::memcpy(&header, bytes.data(), sizeof(header));
        if (header.totalSizeBytes != bytes.size()) return false;
        size_t cursor = sizeof(header) + views.size() * sizeof(VoxelChunkTOCEntry);
        for (const auto& view : views) {
            if (view.data != bytes.data() + cursor || !validShape(view, format)) return false;
            cursor += view.bytes;
        }
        return cursor == bytes.size();
    }

    bool decodeVoxelChunk(const ContainerChunkView& view, uint32_t format, VoxelPage& page) {
        if (!validShape(view, format)) return false;
        if (format == VOXEL_FORMAT_RAW) {
            std::memcpy(page.data(), view.data, page.size());
            return true;
        }
        page.fill(0);
        if (!view.bytes) return true;
        Visited written;
        Columns wave{};
        for (unsigned s = 0; s < view.seedCount; ++s) {
            const unsigned i = load16(view.data + 2 * s);
            if (i >= kVoxels) return false;
            wave[i / 32] |= 1u << (i % 32);
        }

        const auto* masks = view.data + 2 * view.seedCount;
        const auto* densities = masks + view.payloadCount;
        unsigned cursor = 0;
        bool active = view.seedCount != 0;
        while (active) {
            Columns next{};
            active = false;
            const bool valid = visitWave(wave, [&](unsigned i) {
                if (cursor >= view.payloadCount || written[i] || masks[cursor] > 63) return false;
                written.set(i);
                page[i] = densities[cursor];
                neighbors(i, masks[cursor++], [&](unsigned child) {
                    next[child / 32] |= 1u << (child % 32);
                    active = true;
                });
                return true;
            });
            if (!valid) return false;
            wave = next;
        }
        if (cursor != view.payloadCount) return false;

        // Phase B claims components in ascending density order regardless of record order.
        std::vector<std::pair<uint8_t, unsigned>> seeds;
        const auto* volumes = view.data + view.volumeOffset;
        for (unsigned v = 0; v < view.volumeCount; ++v) {
            const unsigned word = load16(volumes + v * 4);
            const uint8_t d = volumes[v * 4 + 2];
            if (d && (word & 0x8000)) seeds.emplace_back(d, word & 0x7fff);
        }
        std::sort(seeds.begin(), seeds.end());
        for (const auto& seed : seeds)
            flood(seed.second, written, [&](unsigned i) { page[i] = seed.first; });
        return true;
    }

    ContainerChunkView encodeVoxelChunk(uint32_t slot, const uint8_t* page,
                                        std::vector<uint8_t>& bytes) {
        ContainerChunkView view{};
        view.slot = slot;
        bytes.clear();
        // Keep a shell around every nonzero density transition. Every other nonzero
        // connected component is now homogeneous and isolated from unwritten air.
        Columns shell{};
        Visited excluded;
        for (unsigned i = 0; i < kVoxels; ++i) {
            if (!page[i]) {
                excluded.set(i);
                continue;
            }
            bool edge = false;
            neighbors(i, 63, [&](unsigned j) { edge |= page[i] != page[j]; });
            if (edge) {
                excluded.set(i);
                shell[i / 32] |= 1u << (i % 32);
                ++view.payloadCount;
            }
        }
        // Each contiguous X run needs only one seed. Reuse the decoder's traversal
        // to emit the child masks and densities in GPU consumption order.
        Columns wave{};
        for (unsigned col = 0; col < shell.size(); ++col) {
            wave[col] = shell[col] & ~(shell[col] << 1);
            for (unsigned x = 0; x < 32; ++x) {
                if (wave[col] & (1u << x)) put16(bytes, col * 32 + x);
            }
        }
        view.seedCount = uint16_t(bytes.size() / 2);
        bytes.resize(bytes.size() + 2u * view.payloadCount);
        unsigned cursor = 2u * view.seedCount;
        bool active = view.seedCount != 0;
        while (active) {
            Columns next{};
            active = false;
            visitWave(wave, [&](unsigned i) {
                const auto col = i / 32;
                const auto child = ((1u << (i % 32)) << 1) & shell[col];
                next[col] |= child;
                active |= child != 0;
                bytes[cursor + view.payloadCount] = page[i];
                bytes[cursor++] = child ? 16 : 0;
                return true;
            });
            wave = next;
        }
        for (unsigned i = 0; i < kVoxels; ++i) {
            if (excluded[i]) continue;
            if (!view.volumeCount) view.volumeOffset = uint32_t(bytes.size());
            put16(bytes, i | 0x8000);
            put16(bytes, page[i]);
            ++view.volumeCount;
            flood(i, excluded, [](unsigned) {});
        }
        view.bytes = bytes.size();
        view.data = bytes.data();
        return view;
    }
}
