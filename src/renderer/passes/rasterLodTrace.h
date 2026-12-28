#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <vector>

namespace renderer {
    inline const char* rasterLodPath() {
        static const char* path = std::getenv("ISOLITH_RASTER_TRACE");
        return path && *path ? path : nullptr;
    }

    // Only the renderer owns this diagnostic. The residency scheduler never sees it.
    class RasterLodTrace {
    public:
        struct Source {
            uint64_t frame = 0, epoch = 0;
            uint32_t width = 0, height = 0, phase = 0;
            std::array<float, 32> camera{};
        };

        bool open() {
            if (output.is_open()) return true;
            const char* path = rasterLodPath();
            if (!path) return false;
            output.open(path);
            output << "frame,width,height,epoch,phase,reference,sameView,terrain,untagged,changed,gained,lost,"
                      "adjacentChanged,adjacentGained,adjacentLost,firstX,firstY,fromLod,toLod";
            for (int l = 0; l <= 10; ++l) output << ",lod" << l;
            output << ",centerX,centerY,centerZ,centerMarker";
            output << '\n';
            return output.good();
        }

        // Each nibble is zero for background, 1..11 for a terrain LOD and 15 for
        // terrain without a mesh tag. Never count a silhouette as an LOD change.
        void record(const Source& source, const uint32_t* words) {
            if (!output) return;
            const auto pitch = (source.width + 7u) / 8u;
            const auto count = size_t(pitch) * source.height;
            auto& previous = history[source.phase];
            const auto* adjacent = lastPhase < history.size() ? &history[lastPhase] : nullptr;
            const bool valid = previous.matches(source, source.phase == 16 ? 1 : 16);
            const bool consecutive = adjacent && adjacent->matches(source, 1);
            Delta aligned{}, next{};
            uint32_t bins[16]{};
            int firstX = -1, firstY = -1, from = -1, to = -1;
            for (size_t i = 0; i < count; ++i) {
                uint32_t now = words[i];
                uint32_t prior = valid ? previous.words[i] : now;
                uint32_t last = consecutive ? adjacent->words[i] : now;
                if (!(now | prior | last)) continue;
                if (now == prior && now == last && now == (now & 15u) * 0x11111111u) {
                    bins[now & 15u] += 8;
                    continue;
                }
                for (uint32_t lane = 0; lane < 8; ++lane) {
                    const auto value = now & 15u;
                    ++bins[value];
                    if (aligned.add(prior & 15u, value) && firstX < 0) {
                        firstX = int((i % pitch) * 8 + lane);
                        firstY = int(i / pitch);
                        from = int(prior & 15u) - 1;
                        to = int(value) - 1;
                    }
                    next.add(last & 15u, value);
                    prior >>= 4;
                    last >>= 4;
                    now >>= 4;
                }
            }

            uint32_t terrain = 0;
            for (int i = 1; i <= 11; ++i) terrain += bins[i];
            output << source.frame << ',' << source.width << ',' << source.height << ',' << source.epoch
                   << ',' << source.phase << ',' << (valid ? int64_t(previous.source.frame) : -1)
                   << ',' << (valid && previous.source.camera == source.camera)
                   << ',' << terrain << ',' << bins[15];
            aligned.write(output, valid);
            next.write(output, consecutive);
            output << ',' << firstX << ',' << firstY << ',' << from << ',' << to;
            for (int i = 1; i <= 11; ++i) output << ',' << bins[i];
            // Four words appended by CSRastLod. Match the same camera and
            // jitter phase when comparing successive surface positions.
            float center[4];
            std::memcpy(center, words + count, sizeof(center));
            for (float value : center) output << ',' << std::setprecision(9) << value;
            output << '\n';

            previous.words.assign(words, words + count);
            previous.source = source;
            lastPhase = source.phase;
        }

    private:
        struct Delta {
            int changed = 0, gained = 0, lost = 0;
            bool add(unsigned before, unsigned after) {
                if (before == after) return false;
                const bool a = before && before <= 11;
                const bool b = after && after <= 11;
                if (a && b) { ++changed; return true; }
                gained += !a && b;
                lost += a && !b;
                return false;
            }
            void write(std::ostream& out, bool valid) const {
                if (valid) out << ',' << changed << ',' << gained << ',' << lost;
                else out << ",-1,-1,-1";
            }
        };
        struct Snapshot {
            Source source;
            std::vector<uint32_t> words;
            bool matches(const Source& sample, uint64_t age) const {
                return !words.empty() && source.width == sample.width && source.height == sample.height &&
                       source.epoch == sample.epoch && source.frame + age == sample.frame;
            }
        };
        std::ofstream output;
        // Match the projection sequence in core::getJitter. Phase 16 is unjittered.
        std::array<Snapshot, 17> history{};
        size_t lastPhase = 17;
    };
}
