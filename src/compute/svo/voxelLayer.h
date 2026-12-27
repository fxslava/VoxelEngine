#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/voxelLayerCache.h"
#include "compute/svo/voxelLayerFile.h"
#include "compute/cuda/voxelCodec.h"
#include "compute/svo/voxelizeFootprint.h"
#include "scene/sceneComponents.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace compute::svo {
    // What one chunk costs stored raw: the dense page plus its table-of-contents entry.
    // This is the denominator of every compression ratio AND exactly what a raw bake
    // writes, so the two are the same number by construction rather than by agreement.
    constexpr uint64_t rawBytesPerChunk() {
        return uint64_t(SVO_PAGE_VOXELS) + kVoxelTOCEntrySize;
    }

    struct VoxelLayerDesc {
        uint64_t uuid = 0;

        std::string name;

        core::VoxelBlendMode blend = core::VoxelBlendMode::Union;
        float blendRadius = 0.0f;

        int32_t order = 0;

        VoxelStorageMode storage = VoxelStorageMode::Inherit;

        uint32_t minCx = 1, minCy = 1, minCz = 1;
        uint32_t maxCx = 0, maxCy = 0, maxCz = 0;

        bool footprintEmpty() const {
            return minCx > maxCx || minCy > maxCy || minCz > maxCz;
        }

        bool covers(int32_t cx, int32_t cy, int32_t cz) const {
            if (cx < 0 || cy < 0 || cz < 0) return false;
            const uint32_t ux = (uint32_t)cx, uy = (uint32_t)cy, uz = (uint32_t)cz;
            return ux >= minCx && ux <= maxCx
                && uy >= minCy && uy <= maxCy
                && uz >= minCz && uz <= maxCz;
        }

        // Does ANY chunk in [min..max] fall inside the footprint? Strict octree inclusion:
        // a coarse cell exists if at least one of the cells under it does, so anything
        // asking on behalf of a whole group must ask about the group's SPAN. Asking
        // covers() about the group's corner chunk instead judges a parent by one of its
        // eight children and drops the other seven.
        bool overlapsChunkRange(int32_t minX, int32_t minY, int32_t minZ,
                                int32_t maxX, int32_t maxY, int32_t maxZ) const {
            if (footprintEmpty()) return false;
            if (maxX < 0 || maxY < 0 || maxZ < 0) return false;

            const uint32_t loX = (uint32_t)(minX > 0 ? minX : 0);
            const uint32_t loY = (uint32_t)(minY > 0 ? minY : 0);
            const uint32_t loZ = (uint32_t)(minZ > 0 ? minZ : 0);

            return loX <= maxCx && (uint32_t)maxX >= minCx
                && loY <= maxCy && (uint32_t)maxY >= minCy
                && loZ <= maxCz && (uint32_t)maxZ >= minCz;
        }

        uint64_t chunkCount() const {
            if (footprintEmpty()) return 0;
            return (uint64_t)(maxCx - minCx + 1) * (maxCy - minCy + 1) * (maxCz - minCz + 1);
        }
    };

    // The world box a layer's chunk footprint covers. A baked layer is world even
    // though no AST describes it any more, so anything that culls empty space has to
    // be able to ask this as well as the CSG tree.
    WorldBounds layerFootprintBounds(const VoxelLayerDesc& desc, const SvoWorldConfig& config);

    // "Could this box hold anything?" -- the whole of the empty-space culling policy, kept
    // in one named place so a second caller cannot re-derive it differently. Two reaches,
    // because the world has two sources: the live CSG tree, and the layers already baked
    // out of it. Voxelizing destroys the primitives it baked, so a fully baked world has an
    // EMPTY astReach and is not empty at all -- answering from the AST alone culls every
    // root and the geometry vanishes the instant the bake publishes.
    bool worldMayHoldGeometry(const WorldBounds& astReach, const WorldBounds& bakedReach,
                              const WorldBounds& box);

    struct VoxelLayerSectorRef {
        uint32_t lod = 0;
        uint32_t sectorIndex = kInvalidSector;
        uint64_t occupancy = 0;
    };

    struct VoxelLayerStats {
        uint32_t storedChunks = 0;

        // Every cascade, not just LOD0. storedBytes is the whole pool, so a ratio taken
        // against storedChunks alone would divide all-cascade bytes by fine-cascade pages.
        uint64_t totalChunks  = 0;

        uint64_t storedBytes  = 0;
        uint32_t sectors      = 0;

        uint32_t fileSectors = 0;
        uint64_t fileBytes   = 0;

        uint64_t sectorFaults  = 0;
        uint64_t sectorMisses  = 0;
    };

    class VoxelLayer {
    public:
        static constexpr size_t kDefaultLayerBudgetBytes = 1024ull * 1024 * 1024;

        static constexpr size_t kFileBackedBudgetBytes = 128ull * 1024 * 1024;

        static BitstreamArenaConfig inMemoryPoolConfig() {
            BitstreamArenaConfig c;
            c.budgetBytes = kDefaultLayerBudgetBytes;
            return c;
        }

        static BitstreamArenaConfig fileBackedPoolConfig() {
            BitstreamArenaConfig c;
            c.budgetBytes = kFileBackedBudgetBytes;
            return c;
        }

        VoxelLayer();
        ~VoxelLayer();

        VoxelLayer(const VoxelLayer&) = delete;
        VoxelLayer& operator=(const VoxelLayer&) = delete;

        bool initialize(CudaManager* cuda, const VoxelLayerDesc& desc,
                        uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                        BitstreamArenaConfig poolConfig = inMemoryPoolConfig(),
                        const VoxelLayerCacheConfig& cacheConfig = {});

        bool openFile(CudaManager* cuda, const std::string& path,
                      uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                      BitstreamArenaConfig poolConfig = fileBackedPoolConfig(),
                      const VoxelLayerCacheConfig& cacheConfig = {});

        bool saveTo(const std::string& path);

        // Only on a private, initialized target before registry publication.
        bool adoptBake(const std::string& path);

        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        const VoxelLayerDesc& desc() const { return m_desc; }
        VoxelLayerDesc& desc() { return m_desc; }

        uint64_t uuid() const { return m_desc.uuid; }
        uint64_t publication() const { return m_publication; }

        VoxelStorageMode storageMode() const { return m_store.storageMode(); }

        // ---- WHICH OF THE TWO PATHS THIS LAYER'S DENSITY TAKES ------------------------
        //
        // ⚠️ THE ONE PLACE THAT DECIDES, and it is asked by both ends of the split. The
        // streamer asks it to know whether to file an I/O ticket for a sector; the
        // composer's authority predicate (VoxelLayerRegistry::anyStreamedCovers) asks it
        // to know whether a LOD0 miss should WAIT for a window or fall through. Those two
        // answers have to be the same answer or the layer is unreachable from both sides:
        // a RAW layer the streamer skips while the window is still called authoritative
        // over it is a permanent hole, not a slow one.
        //
        // PATH A -- COMPRESSED. Disk -> GpuBitstreamCache (VRAM containers) -> one batched
        // sector decode -> the unified density cache. The container is a bitstream the
        // device decode kernel can parse, so it is worth holding in VRAM: a second decode
        // of the same sector uploads nothing at all.
        //
        // PATH B -- RAW. Straight into VoxelLayerCache, demand-faulted by DensityCompositor,
        // and it bypasses the bitstream cache COMPLETELY. Not a policy choice: a RAW
        // container has no table of contents the decode kernel can read
        // (SectorDecoder::decodeRaw memcpys it chunk by chunk on the host), so bytes filed
        // in the ring under a key that says "bitstream" could only ever be re-read on the
        // host anyway. Holding them in VRAM buys nothing and costs the ring.
        bool streamsCompressed() const {
            return m_store.storageMode() != VoxelStorageMode::Raw;
        }

        SectorBitstreamStore& store() { return m_store; }
        const SectorBitstreamStore& store() const { return m_store; }

        const SectorSpace& space() const { return m_space; }

        const BitstreamArena& pool() const { return m_pool; }

        // Called only for a camera-demanded contribution by the renderer.
        // Registry publication, telemetry and authoring have no GPU side effects.
        bool prepareDecode();

        VoxelLayerCache& cache() { return m_cache; }
        const VoxelLayerCache& cache() const { return m_cache; }

        bool holds(uint32_t macroIdx) const;

        // Render preflight only. On false, retry on the next demand without a page grant.
        bool requestSectorResident(uint32_t lod, uint32_t sectorIndex);

        // Blocking utility for explicit authoring/load operations outside frame processing.
        bool ensureSectorResident(uint32_t lod, uint32_t sectorIndex);

        // Does this sector exist at all -- held in L2 now, or in the file waiting to be
        // read? A sector that exists in neither must never be queued for streaming: it
        // would be re-asked every tick forever, and each refusal would read as an I/O
        // failure rather than as "the bake never wrote anything here".
        bool sectorAvailable(uint32_t lod, uint32_t sectorIndex) const {
            if (sectorIndex == kInvalidSector) return false;
            if (m_store.hasSector(lod, sectorIndex)) return true;
            return m_file.isOpen() && m_file.occupancyOf(lod, sectorIndex) != 0;
        }

        uint32_t sectorOfChunk(uint32_t macroIdx) const {
            return m_space.isValid() ? m_space.sectorOf(macroIdx) : kInvalidSector;
        }

        void collectTopology(std::vector<VoxelLayerSectorRef>& out) const;

        const CascadeSectorSpace& cascades() const { return m_cascades; }

        uint32_t cascadeMask() const;

        bool isFileBacked() const { return m_file.isOpen(); }

        // Keep a private bake alive while a worker copies its immutable file.
        auto retainBake() const { return m_ownedBake; }
        const std::string& filePath() const { return m_file.path(); }

        // Read-only, for the streamer. It wants the sector INDEX -- offsets and occupancies
        // -- so it can issue its own parallel reads; it deliberately does not go through
        // ensureSectorResident(), which is the inline path this replaces.
        const VoxelLayerFile& file() const { return m_file; }

        void authoredGrid(uint32_t& x, uint32_t& y, uint32_t& z) const {
            x = m_grid[0]; y = m_grid[1]; z = m_grid[2];
        }

        bool covers(int32_t cx, int32_t cy, int32_t cz) const { return m_desc.covers(cx, cy, cz); }

        // The conservative test for a whole coarse group, anchored at its corner chunk
        // and spanning `span` fine chunks on each axis.
        bool coversGroup(int32_t anchorCx, int32_t anchorCy, int32_t anchorCz,
                         uint32_t span) const {
            const int32_t reach = span > 0 ? (int32_t)span - 1 : 0;
            return m_desc.overlapsChunkRange(anchorCx, anchorCy, anchorCz,
                                            anchorCx + reach, anchorCy + reach,
                                            anchorCz + reach);
        }

        WorldBounds worldBounds(const SvoWorldConfig& config) const {
            return layerFootprintBounds(m_desc, config);
        }

        VoxelLayerStats stats() const;

        size_t hostBytes() const { return m_pool.totalBytes(); }

    private:
        bool bringUp(CudaManager* cuda, const VoxelLayerDesc& desc,
                     uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                     const BitstreamArenaConfig& poolConfig,
                     const VoxelLayerCacheConfig& cacheConfig);

        BitstreamClass storageClass() const {
            return m_file.isOpen() ? BitstreamClass::Warm : BitstreamClass::Voxelized;
        }

        CudaManager* m_cuda = nullptr;

        friend class VoxelLayerRegistry;
        uint64_t m_publication = 0;
        VoxelLayerDesc m_desc;

        uint32_t m_grid[3] = { 0, 0, 0 };

        VoxelLayerFile m_file;
        std::shared_ptr<const std::string> m_ownedBake;
        class LayerReads;
        std::unique_ptr<LayerReads> m_reads;

        std::vector<uint8_t> m_faultBytes;

        mutable VoxelLayerStats m_counters;

        BitstreamArena m_pool;

        CascadeSectorSpace   m_cascades;
        SectorSpace          m_space;
        SectorBitstreamStore m_store;

        VoxelLayerCacheConfig m_cacheConfig;
        VoxelLayerCache m_cache;
    };

    class VoxelLayerRegistry {
    public:
        VoxelLayer* add(std::unique_ptr<VoxelLayer> layer);

        bool remove(uint64_t uuid);

        void clear() { m_layers.clear(); m_hidden.clear(); ++m_generation; }
        bool configure(uint64_t uuid,bool visible,int32_t order);
        const auto& hidden() const { return m_hidden; }

        VoxelLayer* find(uint64_t uuid);
        const VoxelLayer* find(uint64_t uuid) const;

        const std::vector<std::unique_ptr<VoxelLayer>>& layers() const { return m_layers; }

        bool empty() const { return m_layers.empty(); }
        size_t size() const { return m_layers.size(); }

        // Bumped by every add() and remove(). A bake changes what the world holds without
        // touching the CSG tree -- voxelizing DESTROYS the primitives it baked -- so a
        // cache keyed on CsgTree::version() alone goes stale exactly when a layer lands.
        uint64_t generation() const { return m_generation; }

        // Forwarded to every layer's unpack cache, and remembered so a layer added later
        // gets it too. The decode dispatch is the one thing in here with a GPU cost worth
        // its own lane.
        void setGpuProfiler(CudaGpuProfiler* profiler);

        bool requestLayersFor(int32_t cx, int32_t cy, int32_t cz, uint32_t macroIdx) const;

        bool anyCovers(int32_t cx, int32_t cy, int32_t cz) const;

        // COVERED BY A LAYER THE STREAMER ACTUALLY SERVES. This is the predicate the
        // composer's authority test wants, and anyCovers() is not it: a chunk covered only
        // by a RAW layer is on path B, so the window will never fill it and a miss there
        // has to fall through to the composer rather than wait. See
        // VoxelLayer::streamsCompressed().
        bool anyStreamedCovers(int32_t cx, int32_t cy, int32_t cz) const;

        WorldBounds worldBounds(const SvoWorldConfig& config) const;

        size_t hostBytes() const;

    private:
        void sortByOrder();

        std::vector<std::unique_ptr<VoxelLayer>> m_layers;
        // Keep ownership, immutable files and decoder state for Save and Show.
        // Only active layers participate in demand, staging and composition.
        std::vector<std::unique_ptr<VoxelLayer>> m_hidden;

        uint64_t m_generation = 0;

        CudaGpuProfiler* m_gpuProfiler = nullptr;
    };

}
