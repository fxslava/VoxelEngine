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
                          uint64_t expectedRevision, std::array<uint8_t, 33*33*33>& density) {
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
}
