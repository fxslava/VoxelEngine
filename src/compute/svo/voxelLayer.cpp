#include "compute/svo/voxelLayer.h"

#include "compute/svo/csgBounds.h"
#include "compute/streaming/packetIoThread.h"
#include "core/logger.h"

#include <algorithm>
#include <filesystem>

namespace compute::svo {
    // Demand faults outside the compressed camera window (including raw layers).
    // Only the render owner touches L2. The worker has a single immutable file source.
    class VoxelLayer::LayerReads final : public streaming::IPacketStore {
    public:
        explicit LayerReads(const VoxelLayerFile& file) : source(file) {
            io.setBlobFormat(streaming::BlobFormat::Raw);
            io.start(this, 1);
        }
        ~LayerReads() override { io.stop(); }

        bool read(uint32_t key, std::vector<uint8_t>& bytes) override {
            bool ok = source.readSector(sectorKeyLod(key), sectorKeyIndex(key), bytes);
            if (ok) { ++reads; transferred += bytes.size(); }
            return ok;
        }
        bool exists(uint32_t key) override {
            return source.occupancyOf(sectorKeyLod(key), sectorKeyIndex(key)) != 0;
        }
        bool write(uint32_t, const uint8_t*, size_t) override { return false; }
        bool erase(uint32_t) override { return false; }
        uint64_t bytesRead() const override { return transferred.load(); }
        uint64_t bytesWritten() const override { return 0; }
        uint64_t readCount() const override { return reads.load(); }
        uint64_t writeCount() const override { return 0; }

        const VoxelLayerFile& source;
        std::atomic<uint64_t> transferred{0}, reads{0};
        streaming::PacketIoThreadPool io;
        std::vector<streaming::IoCompletion> completed;
        std::unordered_set<uint32_t> pending;
    };

    VoxelLayer::VoxelLayer() = default;
    VoxelLayer::~VoxelLayer() { destroy(); }

    bool VoxelLayer::requestSectorResident(uint32_t lod, uint32_t sectorIndex) {
        if (!m_store.isReady() || sectorIndex == kInvalidSector) return false;
        if (m_store.hasSector(lod, sectorIndex)) return true;
        if (!m_file.isOpen() || !m_file.occupancyOf(lod, sectorIndex)) return false;
        if (!m_reads) m_reads = std::make_unique<LayerReads>(m_file);
        auto& queue = *m_reads;
        queue.io.drainCompletions(queue.completed);
        for (auto& answer : queue.completed) {
            const uint32_t key = answer.packetIndex;
            queue.pending.erase(key);
            if (answer.ok && !answer.payload.empty()
                && m_store.putSector(sectorKeyLod(key), sectorKeyIndex(key), answer.payload.data(),
                                     answer.payload.size(), BitstreamClass::Warm))
                ++m_counters.sectorFaults;
            else
                ++m_counters.sectorMisses;
        }
        queue.completed.clear();
        if (m_store.hasSector(lod, sectorIndex)) return true;

        constexpr size_t maxPendingSectors = 4;
        const uint32_t key = makeSectorKey(lod, sectorIndex);
        if (queue.pending.size() < maxPendingSectors && !queue.pending.count(key)
            && queue.io.submitRead(key, 0) != streaming::kNoTicket) queue.pending.insert(key);
        return false;
    }

    bool VoxelLayerRegistry::requestLayersFor(int32_t cx, int32_t cy, int32_t cz,
                                               uint32_t macroIdx) const {
        bool ready = true;
        for (const auto& layer : m_layers) {
            if (!layer || !layer->covers(cx, cy, cz) || !layer->holds(macroIdx)) continue;
            if (!layer->requestSectorResident(0, layer->sectorOfChunk(macroIdx))
                || !layer->prepareDecode()) ready = false;
        }
        return ready;
    }

    bool VoxelLayer::prepareDecode() {
        if (m_cache.isReady()) return true;
        if (!isReady() || !m_cache.initialize(m_cuda, &m_store, &m_space, m_cacheConfig))
            return false;
        m_cache.setSectorFaultHandler([this](uint32_t lod, uint32_t sectorIndex) {
            return requestSectorResident(lod, sectorIndex);
        });
        return true;
    }

    bool VoxelLayer::bringUp(CudaManager* cuda, const VoxelLayerDesc& desc,
                             uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                             const BitstreamArenaConfig& poolConfig,
                             const VoxelLayerCacheConfig& cacheConfig) {
        m_cuda = cuda;
        m_desc = desc;
        m_grid[0] = gridX; m_grid[1] = gridY; m_grid[2] = gridZ;

        m_pool.initialize(poolConfig);

        if (!m_cascades.initialize(gridX, gridY, gridZ)) {
            LOG_ERROR("[VoxelLayer] '{}' could not address a {}x{}x{} grid.",
                      desc.name, gridX, gridY, gridZ);
            destroy();
            return false;
        }

        const SectorSpace* fine = m_cascades.cascade(0);
        if (!fine) { destroy(); return false; }
        m_space = *fine;

        if (!m_store.initialize(&m_pool, &m_cascades)) {
            LOG_ERROR("[VoxelLayer] '{}' could not bring up its sector store.", desc.name);
            destroy();
            return false;
        }

        m_store.setStorageMode(m_desc.storage);

        SectorBitstreamStore* store = &m_store;
        m_pool.setEvictionCallback([store](uint32_t key) { store->notePoolEvicted(key); });

        // A registered layer describes durable content. Allocating a GPU unpack pool
        // belongs to the first render demand, even for an in-memory layer.
        m_cacheConfig = cacheConfig;
        return true;
    }

    bool VoxelLayer::initialize(CudaManager* cuda, const VoxelLayerDesc& desc,
                                uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                BitstreamArenaConfig poolConfig,
                                const VoxelLayerCacheConfig& cacheConfig) {
        if (!cuda) return false;

        if (desc.footprintEmpty()) {
            LOG_WARN("[VoxelLayer] '{}' has an empty footprint; refusing to create it. A layer "
                     "that covers nothing would composite nothing and would still hold a pool.",
                     desc.name);
            return false;
        }

        if (!bringUp(cuda, desc, gridX, gridY, gridZ, poolConfig, cacheConfig)) return false;

        LOG_INFO("[VoxelLayer] '{}' (uuid {:016x}) created: footprint {} chunk(s) "
                 "[{},{},{}]..[{},{},{}], blend {}, order {}.",
                 m_desc.name, m_desc.uuid, m_desc.chunkCount(),
                 m_desc.minCx, m_desc.minCy, m_desc.minCz,
                 m_desc.maxCx, m_desc.maxCy, m_desc.maxCz,
                 core::kVoxelBlendModeNames[static_cast<size_t>(m_desc.blend)],
                 m_desc.order);
        return true;
    }

    bool VoxelLayer::openFile(CudaManager* cuda, const std::string& path,
                              uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                              BitstreamArenaConfig poolConfig,
                              const VoxelLayerCacheConfig& cacheConfig) {
        if (!cuda) return false;

        VoxelLayerFile probe;
        if (!probe.open(path)) return false;

        const VoxelLayerFileHeader& header = probe.header();

        if (header.gridX != gridX || header.gridY != gridY || header.gridZ != gridZ) {
            LOG_ERROR("[VoxelLayer] '{}' was authored against a {}x{}x{} grid and this world is "
                      "{}x{}x{}. Refusing to open it -- every sector index in the file means a "
                      "different cell of this world.",
                      path, header.gridX, header.gridY, header.gridZ, gridX, gridY, gridZ);
            return false;
        }

        VoxelLayerDesc desc;
        desc.uuid        = header.uuid;
        desc.name        = header.name;
        desc.blend       = header.blend;
        desc.blendRadius = header.blendRadius;
        desc.order       = header.order;
        desc.storage     = header.storage;
        desc.minCx = header.minCx; desc.minCy = header.minCy; desc.minCz = header.minCz;
        desc.maxCx = header.maxCx; desc.maxCy = header.maxCy; desc.maxCz = header.maxCz;

        if (desc.footprintEmpty()) {
            LOG_WARN("[VoxelLayer] '{}' carries an empty footprint; refusing to open it.", path);
            return false;
        }

        if (!bringUp(cuda, desc, gridX, gridY, gridZ, poolConfig, cacheConfig)) return false;

        if (!m_file.open(path)) { destroy(); return false; }

        LOG_INFO("[VoxelLayer] '{}' (uuid {:016x}) opened from '{}': {} sector(s) on disk, "
                 "{:.2f} MiB of {} containers, footprint {} chunk(s), blend {}, order {}. "
                 "Nothing is resident yet -- the streamer faults sectors in by radius.",
                 m_desc.name, m_desc.uuid, path, m_file.entries().size(),
                 m_file.payloadBytes() / (1024.0 * 1024.0), toString(m_desc.storage),
                 m_desc.chunkCount(),
                 core::kVoxelBlendModeNames[static_cast<size_t>(m_desc.blend)], m_desc.order);
        return true;
    }

    bool VoxelLayer::adoptBake(const std::string& path) {
        if (!isReady() || publication() || m_file.isOpen() || m_pool.totalBytes()) return false;
        if (!m_file.open(path)) return false;
        const auto& h = m_file.header();
        if (h.uuid != uuid() || h.gridX != m_grid[0] || h.gridY != m_grid[1]
            || h.gridZ != m_grid[2] || h.storage != storageMode()) {
            m_file.close();
            return false;
        }
        m_ownedBake.reset(new std::string(path), [](const std::string* name) {
            std::error_code ec;
            std::filesystem::remove(*name, ec);
            delete name;
        });
        return true;
    }

    bool VoxelLayer::saveTo(const std::string& path) {
        if (!isReady()) return false;

        if (m_file.isOpen()) {
            std::error_code error;
            const std::filesystem::path from(m_file.path());
            const std::filesystem::path to(path);

            if (std::filesystem::equivalent(from, to, error) && !error) return true;

            if (to.has_parent_path()) std::filesystem::create_directories(to.parent_path(), error);


            // Save As takes a snapshot. Existing faults keep using the immutable source.
            const auto temp = std::filesystem::path(path + ".saving");
            std::filesystem::copy_file(from, temp,
                                       std::filesystem::copy_options::overwrite_existing, error);
            if (!error) std::filesystem::rename(temp, to, error);
            if (error) {
                LOG_ERROR("[VoxelLayer] Could not save {} to {}: {}", from.string(), path,
                          error.message());
                return false;
            }
            return true;
        }

        if (!VoxelLayerFile::write(*this, path)) return false;

        if (!m_file.open(path)) {
            LOG_ERROR("[VoxelLayer] Wrote '{}' and could not re-open it. The layer keeps every "
                      "sector pinned in L2 rather than trusting a backing it cannot read.", path);
            return false;
        }

        m_store.reclassify(BitstreamClass::Warm);

        LOG_INFO("[VoxelLayer] '{}' saved to '{}' and adopted it: {} sector(s) are now warm, "
                 "i.e. droppable and re-readable, which is what makes L2 a cache again.",
                 m_desc.name, path, m_file.entries().size());
        return true;
    }

    bool VoxelLayer::ensureSectorResident(uint32_t lod, uint32_t sectorIndex) {
        if (!m_store.isReady() || sectorIndex == kInvalidSector) return false;

        if (m_store.hasSector(lod, sectorIndex)) return true;
        if (!m_file.isOpen()) return false;

        const uint64_t occupancy = m_file.occupancyOf(lod, sectorIndex);
        if (occupancy == 0) return false;

        if (!m_file.readSector(lod, sectorIndex, m_faultBytes)) {
            ++m_counters.sectorMisses;
            return false;
        }

        if (!m_store.putSector(lod, sectorIndex, m_faultBytes.data(), m_faultBytes.size(),
                               BitstreamClass::Warm)) {
            ++m_counters.sectorMisses;
            return false;
        }

        ++m_counters.sectorFaults;
        return true;
    }

    void VoxelLayer::collectTopology(std::vector<VoxelLayerSectorRef>& out) const {
        out.clear();
        if (!m_cascades.isValid()) return;

        if (m_file.isOpen()) {
            const std::vector<VoxelLayerFileEntry>& entries = m_file.entries();
            out.reserve(entries.size());
            for (const VoxelLayerFileEntry& e : entries) {
                if (e.lod >= SVO_MAX_LODS || e.sectorIndex == kInvalidSector) continue;
                if (e.occupancy == 0) continue;
                out.push_back({ e.lod, e.sectorIndex, e.occupancy });
            }
            return;
        }

        std::vector<uint32_t> keys;
        m_store.collectSectors(keys);
        out.reserve(keys.size());
        for (const uint32_t key : keys) {
            if (!isSectorKey(key)) continue;
            const uint32_t lod = sectorKeyLod(key);
            const uint32_t sectorIndex = sectorKeyIndex(key);
            if (lod >= SVO_MAX_LODS) continue;

            const uint64_t occupancy = m_store.occupancyOf(lod, sectorIndex);
            if (occupancy == 0) continue;
            out.push_back({ lod, sectorIndex, occupancy });
        }
    }

    uint32_t VoxelLayer::cascadeMask() const {
        uint32_t mask = 0;

        if (m_file.isOpen()) {
            for (const VoxelLayerFileEntry& e : m_file.entries()) {
                if (e.lod < SVO_MAX_LODS && e.occupancy != 0) mask |= (1u << e.lod);
            }
            return mask;
        }

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (m_store.cascadeHasAny(lod)) mask |= (1u << lod);
        }
        return mask;
    }

    bool VoxelLayer::holds(uint32_t macroIdx) const {
        if (m_store.hasPage(0, macroIdx)) return true;

        if (!m_file.isOpen() || !m_space.isValid()) return false;

        const uint32_t sector = m_space.sectorOf(macroIdx);
        const uint32_t slot   = m_space.slotOf(macroIdx);
        if (sector == kInvalidSector || slot >= kPagesPerSector) return false;

        return (m_file.occupancyOf(0, sector) & (1ull << slot)) != 0;
    }

    void VoxelLayer::destroy() {
        m_reads.reset();
        m_cache.setSectorFaultHandler(nullptr);
        m_cache.destroy();

        m_pool.setEvictionCallback(nullptr);
        m_store.shutdown();
        m_pool.shutdown();
        m_file.close();
        m_ownedBake.reset();
        m_faultBytes.clear();
        m_faultBytes.shrink_to_fit();
        m_grid[0] = m_grid[1] = m_grid[2] = 0;
        m_cuda = nullptr;
    }

    VoxelLayerStats VoxelLayer::stats() const {
        VoxelLayerStats out = m_counters;
        const SectorStoreStats& s = m_store.stats();
        out.storedChunks = s.pages[0];
        out.sectors      = s.sectors[0];

        out.totalChunks = 0;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) out.totalChunks += s.pages[lod];
        out.storedBytes  = m_pool.totalBytes();
        out.fileSectors  = static_cast<uint32_t>(m_file.entries().size());
        out.fileBytes    = m_file.payloadBytes();
        // These two counters form the compression ratio. A cold layer must report
        // the size of its authoritative file even when none of it has faulted in.
        if (m_file.isOpen()) {
            out.storedBytes = out.fileBytes;
            out.totalChunks = m_file.chunks();
        }
        return out;
    }

    WorldBounds layerFootprintBounds(const VoxelLayerDesc& desc, const SvoWorldConfig& config) {
        PageBox box;
        box.empty = desc.footprintEmpty();
        box.minX = desc.minCx; box.minY = desc.minCy; box.minZ = desc.minCz;
        box.maxX = desc.maxCx; box.maxY = desc.maxCy; box.maxZ = desc.maxCz;
        return pageBoxWorldBounds(config, 0, box);
    }

    bool worldMayHoldGeometry(const WorldBounds& astReach, const WorldBounds& bakedReach,
                              const WorldBounds& box) {
        if (!astReach.isEmpty() && boundsOverlap(astReach, box)) return true;
        if (!bakedReach.isEmpty() && boundsOverlap(bakedReach, box)) return true;
        return false;
    }

    VoxelLayer* VoxelLayerRegistry::add(std::unique_ptr<VoxelLayer> layer) {
        if (!layer || !layer->isReady()) return nullptr;

        remove(layer->uuid());

        VoxelLayer* raw = layer.get();
        raw->cache().setGpuProfiler(m_gpuProfiler);
        m_layers.push_back(std::move(layer));
        sortByOrder();
        raw->m_publication = ++m_generation;
        return raw;
    }

    bool VoxelLayerRegistry::configure(uint64_t uuid,bool visible,int32_t order) {
        auto* layer=find(uuid);
        if (!layer) return false;
        auto& from=visible ? m_hidden : m_layers;
        auto& to=visible ? m_layers : m_hidden;
        const auto it=std::find_if(from.begin(),from.end(),[&](const auto& l){return l.get()==layer;});
        if(it==from.end() && layer->desc().order==order) return false;
        if(it!=from.end()) {
            to.push_back(std::move(*it));
            from.erase(it);
        }
        layer->desc().order=order;
        layer->m_publication=++m_generation;
        sortByOrder();
        return true;
    }

    bool VoxelLayerRegistry::remove(uint64_t uuid) {
        for(auto it=m_hidden.begin();it!=m_hidden.end();++it) if((*it)->uuid()==uuid) {
            m_hidden.erase(it);
            ++m_generation;
            return true;
        }
        const auto it = std::find_if(m_layers.begin(), m_layers.end(),
                                     [uuid](const std::unique_ptr<VoxelLayer>& l) {
                                         return l && l->uuid() == uuid;
                                     });
        if (it == m_layers.end()) return false;
        m_layers.erase(it);
        ++m_generation;
        return true;
    }

    VoxelLayer* VoxelLayerRegistry::find(uint64_t uuid) {
        for (const auto& layer:m_hidden) if (layer->uuid()==uuid) return layer.get();
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer && layer->uuid() == uuid) return layer.get();
        }
        return nullptr;
    }

    const VoxelLayer* VoxelLayerRegistry::find(uint64_t uuid) const {
        return const_cast<VoxelLayerRegistry*>(this)->find(uuid);
    }

    bool VoxelLayerRegistry::anyCovers(int32_t cx, int32_t cy, int32_t cz) const {
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer && layer->covers(cx, cy, cz)) return true;
        }
        return false;
    }

    bool VoxelLayerRegistry::anyStreamedCovers(int32_t cx, int32_t cy, int32_t cz) const {
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer && layer->streamsCompressed() && layer->covers(cx, cy, cz)) return true;
        }
        return false;
    }

    WorldBounds VoxelLayerRegistry::worldBounds(const SvoWorldConfig& config) const {
        WorldBounds hull;
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (!layer) continue;
            const WorldBounds box = layer->worldBounds(config);
            if (box.isEmpty()) continue;
            hull = hull.isEmpty() ? box : boundsHull(hull, box);
        }
        return hull;
    }

    void VoxelLayerRegistry::setGpuProfiler(CudaGpuProfiler* profiler) {
        m_gpuProfiler = profiler;
        for (const auto& layer:m_hidden) layer->cache().setGpuProfiler(profiler);
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer) layer->cache().setGpuProfiler(profiler);
        }
    }

    size_t VoxelLayerRegistry::hostBytes() const {
        size_t total = 0;
        for (const auto& layer:m_hidden) total+=layer->hostBytes();
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers) {
            if (layer) total += layer->hostBytes();
        }
        return total;
    }

    void VoxelLayerRegistry::sortByOrder() {
        std::stable_sort(m_layers.begin(), m_layers.end(),
                         [](const std::unique_ptr<VoxelLayer>& a,
                            const std::unique_ptr<VoxelLayer>& b) {
                             if (a->desc().order != b->desc().order) {
                                 return a->desc().order < b->desc().order;
                             }
                             return a->uuid() < b->uuid();
                         });
    }

}
