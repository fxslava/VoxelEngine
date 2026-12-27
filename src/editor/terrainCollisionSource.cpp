#include "editor/terrainCollisionSource.h"
#include "compute/svo/terrainStore.h"
#include "compute/svo/svoWorldConfig.h"

#include <cmath>
#include <cstring>

namespace editor {
    using namespace compute::svo;

    namespace {
        bool validKey(physics::ChunkKey k) {
            // Reserve the positive neighbor in each signed coordinate.
            return k.lod < SVO_MAX_LODS && k.x >= 0 && k.y >= 0 && k.z >= 0 &&
                   k.x < INT32_MAX && k.y < INT32_MAX && k.z < INT32_MAX;
        }

        VoxelChunkKey owner(physics::ChunkKey key, int h) {
            return {key.lod, key.x + (h & 1), key.y + ((h >> 2) & 1), key.z + ((h >> 1) & 1)};
        }
    }

    uint64_t collisionRevision(VoxelDataProvider& provider, physics::ChunkKey key) {
        if (!validKey(key)) return UINT64_MAX;
        uint64_t edits = 0, terrain = 0;
        // The live index includes preview publications and withdrawal stamps.
        // Each stream stamps changed owners with its own increasing watermark.
        for (int h = 0; h < 8; ++h) {
            const auto k = owner(key, h);
            edits = (std::max)(edits, provider.revision(k));
            terrain = (std::max)(terrain, provider.terrain().revision(k));
        }
        return edits + terrain;
    }

    bool collisionSamples(VoxelDataProvider& provider, physics::ChunkKey key,
                          uint64_t expectedRevision, std::array<uint8_t, 33*33*33>& density,
                          const TerrainSampler& composed) {
        auto& store = provider.terrain();
        const auto grid = store.grid();
        if (!validKey(key) || !(grid.pitch > 0) ||
            (uint64_t(key.x) << key.lod) >= grid.x ||
            (uint64_t(key.y) << key.lod) >= grid.y ||
            (uint64_t(key.z) << key.lod) >= grid.z ||
            collisionRevision(provider, key) != expectedRevision) return false;

        const float step = std::ldexp(grid.pitch, int(key.lod));
        if (!std::isfinite(step)) return false;
        // Blocking reads bypass the terrain residency cache and pin immutable
        // authoring payloads. Each owner contributes one disjoint subvolume.
        TerrainStack stack;
        std::array<uint8_t, VoxelDataProvider::pageBytes> legacy;
        for (int h = 0; h < 8; ++h) {
            const auto k = owner(key, h);
            if (composed) {
                // Use the owning 32-cubed page even at positive seams. A
                // neighbour beyond the world contributes the exterior air.
                if ((uint64_t(k.x) << key.lod) >= grid.x ||
                    (uint64_t(k.y) << key.lod) >= grid.y ||
                    (uint64_t(k.z) << key.lod) >= grid.z) legacy.fill(0);
                else if (!composed(k,legacy.data())) return false;
                const int x0=(h&1)?32:0, z0=(h&2)?32:0, y0=(h&4)?32:0;
                for (int y=y0; y<(y0?33:32); ++y)
                    for (int z=z0; z<(z0?33:32); ++z)
                        std::memcpy(&density[x0+33*z+1089*y],
                                    &legacy[(z&31)*32+(y&31)*1024],x0?1:32);
                continue;
            }
            const auto status = store.read(k, stack, true);
            if ((status != VoxelRead::Ready && status != VoxelRead::Missing) ||
                stack.size() > TerrainMaxLayers) return false;
            for (const auto& layer : stack) {
                if (!layer || layer->bytes.size() !=
                    (layer->desc.kind == TerrainKind::Height ? 1024*sizeof(float) : 2*legacy.size()))
                    return false;
            }
            const auto edit = provider.readBlocking(k, legacy.data());
            if (edit != VoxelRead::Ready && edit != VoxelRead::Missing) return false;

            // Match Density::record and computeDensity.hlsl terrainRow. A missing
            // sparse record contributes nothing. It is never a failed read.
            const int x0 = (h & 1) ? 32 : 0;
            const int z0 = (h & 2) ? 32 : 0;
            const int y0 = (h & 4) ? 32 : 0;
            for (int y = y0; y < (y0 ? 33 : 32); ++y) {
                const float worldY = grid.originY + float(int64_t(key.y)*32 + y)*step;
                if (!std::isfinite(worldY)) return false;
                for (int z = z0; z < (z0 ? 33 : 32); ++z)
                    for (int x = x0; x < (x0 ? 33 : 32); ++x) {
                        const int pos = (x & 31) + 32*(z & 31) + 1024*(y & 31);
                        uint8_t value = edit == VoxelRead::Ready ? legacy[pos] : 0;
                        for (const auto& layer : stack) {
                            const auto& d = layer->desc;
                            const auto& data = layer->bytes;
                            uint8_t sample;
                            if (d.kind == TerrainKind::Height) {
                                float height;
                                std::memcpy(&height, data.data() + (pos & 1023)*sizeof(float), sizeof(float));
                                if (!std::isfinite(height)) return false;
                                if (height == TerrainHole || worldY < d.bottom) continue;
                                sample = terrainHeight(height, worldY, step);
                            } else {
                                if (!data[legacy.size() + pos]) continue;
                                sample = data[pos];
                            }
                            value = terrainBlend(value, sample, d.op);
                        }
                        density[x + 33*z + 1089*y] = value;
                    }
            }
        }
        // Never hold the publication gate across I/O or composition. Unrelated
        // edits elsewhere in the scene do not invalidate this footprint.
        return collisionRevision(provider, key) == expectedRevision;
    }

    namespace {
        using Samples = std::array<uint8_t, 33*33*33>;
        constexpr int strideX = 1, strideY = 1089, strideZ = 33;

        // Sample coordinates on the finer line. Each crossing ends one run.
        struct Run { float low, high; bool solid; };
        struct Runs {
            std::array<Run, 33> data;
            int count = 0;

            template<class Sample>
            void scan(int step, Sample sample) {
                float start = 0, prior = sample(0);
                for (int i = step; i <= 32; i += step) {
                    const float value = sample(i);
                    if ((value > 127) != (prior > 127)) {
                        const float edge = float(i - step) + step * ((127.f - prior) / (value - prior));
                        data[count++] = {start, edge, prior > 127};
                        start = edge;
                    }
                    prior = value;
                }
                data[count++] = {start, 32, prior > 127};
            }
        };

        // Compare identical world lines. The two transverse child coordinates
        // select exact parent samples or their half-step bilinear interpolation.
        bool lostOnAxis(const Samples& parent, const Samples& child, int origin, float pitch,
                        int axis, int u, int v) {
            const bool vertical = axis == strideY;
            for (int a = 0; a <= 32; ++a) for (int b = 0; b <= 32; ++b) {
                const int base = u*a + v*b;
                Runs fine;
                fine.scan(1, [&](int i) { return float(child[base + axis*i]); });
                if (fine.count < 3) continue; // An open slope can shift without losing topology.

                const int du = (a & 1)*u, dv = (b & 1)*v;
                Runs coarse;
                coarse.scan(2, [&](int i) {
                    const int p = origin + u*(a/2) + v*(b/2) + axis*(i/2);
                    return 0.25f * (parent[p] + parent[p+du] + parent[p+dv] + parent[p+du+dv]);
                });
                int next = 0;
                for (int i = 1; i + 1 < fine.count; ++i) {
                    const auto run = fine.data[i];
                    // Vertical air must accommodate the camera. For a solid
                    // separator, retain even a wall just one radius thick.
                    if (!vertical && !run.solid) continue;
                    const float minimum = run.solid ? 0.35f : 1.8f;
                    if ((run.high - run.low)*pitch < minimum) continue;
                    if (!vertical) {
                        // Require wall support across a capsule height. A single
                        // horizontal cut through a ridge tip is inconclusive.
                        const float rows = std::ceil(1.8f / pitch);
                        if (rows > 32) continue;
                        const int delta = int(rows);
                        const int mid = int(std::round(0.5f * (run.low + run.high)));
                        const int p = base + axis*mid;
                        if ((b < delta || child[p - delta*strideY] <= 127) &&
                            (b + delta > 32 || child[p + delta*strideY] <= 127)) continue;
                    }
                    bool retained = false;
                    for (int j = next; j < coarse.count; ++j) {
                        const auto candidate = coarse.data[j];
                        if (candidate.solid != run.solid || (candidate.high - candidate.low)*pitch < minimum)
                            continue;
                        // Allow a one-parent-step translation, including an
                        // interval clipped by the child boundary.
                        if (std::abs(candidate.low - run.low) <= 2.f &&
                            std::abs(candidate.high - run.high) <= 2.f) {
                            retained = true;
                            next = j + 1;
                            break;
                        }
                    }
                    if (!retained) return true;
                }
            }
            return false;
        }
    }

    bool collisionTopologyLoss(const Samples& parent, const Samples& child,
                               unsigned childIndex, float childPitch) {
        if (childIndex >= 8 || !(childPitch > 0) || !std::isfinite(childPitch)) return false;
        const int offset = 16 * (int(childIndex & 1)*strideX + int((childIndex >> 1) & 1)*strideY +
                                 int(childIndex >> 2)*strideZ);
        return lostOnAxis(parent, child, offset, childPitch, strideY, strideX, strideZ) ||
               lostOnAxis(parent, child, offset, childPitch, strideX, strideZ, strideY) ||
               lostOnAxis(parent, child, offset, childPitch, strideZ, strideX, strideY);
    }

    bool collisionTopologyLoss(VoxelDataProvider& provider, physics::ChunkKey key,
                               const Samples& density, unsigned childIndex) {
        if (!validKey(key) || !key.lod || childIndex >= 8 || key.x >= INT32_MAX/2 ||
            key.y >= INT32_MAX/2 || key.z >= INT32_MAX/2) return false;
        const physics::ChunkKey finer{2*key.x + int(childIndex & 1), 2*key.y + int((childIndex >> 1) & 1),
                                      2*key.z + int(childIndex >> 2), key.lod - 1};
        const auto revision = collisionRevision(provider, finer);
        Samples child;
        if (!collisionSamples(provider, finer, revision, child)) return false;
        const float pitch = std::ldexp(provider.terrain().grid().pitch, int(finer.lod));
        return collisionTopologyLoss(density, child, childIndex, pitch) &&
               collisionRevision(provider, finer) == revision;
    }
}
