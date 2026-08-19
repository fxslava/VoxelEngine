#include "compute/svo/voxelLayer.h"

#include "core/logger.h"

#include <algorithm>

namespace compute::svo {

    bool VoxelLayer::initialize(CudaManager* cuda, const VoxelLayerDesc& desc,
                                uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                                size_t budgetBytes,
                                const VoxelLayerCacheConfig& cacheConfig) {
        if (!cuda) return false;

        if (desc.footprintEmpty()) {
            LOG_WARN("[VoxelLayer] '{}' has an empty footprint; refusing to create it. A layer "
                     "that covers nothing would composite nothing and would still hold a pool.",
                     desc.name);
            return false;
        }

        m_cuda = cuda;
        m_desc = desc;

        BitstreamArenaConfig poolConfig;
        poolConfig.budgetBytes = budgetBytes;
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

        if (!m_cache.initialize(cuda, &m_store, &m_space, cacheConfig)) {
            LOG_ERROR("[VoxelLayer] '{}' could not bring up its unpack cache; it would hold "
                      "bytes it could never composite.", desc.name);
            destroy();
            return false;
        }

        LOG_INFO("[VoxelLayer] '{}' (uuid {:016x}) created: footprint {} chunk(s) "
                 "[{},{},{}]..[{},{},{}], blend {}, order {}.",
                 m_desc.name, m_desc.uuid, m_desc.chunkCount(),
                 m_desc.minCx, m_desc.minCy, m_desc.minCz,
                 m_desc.maxCx, m_desc.maxCy, m_desc.maxCz,
                 core::kVoxelBlendModeNames[static_cast<size_t>(m_desc.blend)],
                 m_desc.order);
        return true;
    }

    void VoxelLayer::destroy() {
        // The cache first: it holds device memory and a decoder, and its store
        // pointer is about to stop being valid.
        m_cache.destroy();
        m_store.shutdown();
        m_pool.shutdown();
        m_cuda = nullptr;
    }

    VoxelLayerStats VoxelLayer::stats() const {
        VoxelLayerStats out;
        const SectorStoreStats& s = m_store.stats();
        out.storedChunks = s.pages[0];
        out.sectors      = s.sectors[0];
        out.storedBytes  = m_pool.totalBytes();
        return out;
    }

    // ── The registry ────────────────────────────────────────────────────────

    VoxelLayer* VoxelLayerRegistry::add(std::unique_ptr<VoxelLayer> layer) {
        if (!layer || !layer->isReady()) return nullptr;

        // Replacing rather than duplicating. A re-voxelize of the same scene
        // entity produces the same uuid, and two layers under one uuid would
        // composite the region twice -- which for a Union is invisible and for a
        // Subtract removes what it should have kept.
        remove(layer->uuid());

        VoxelLayer* raw = layer.get();
        m_layers.push_back(std::move(layer));
        sortByOrder();
        return raw;
    }

    bool VoxelLayerRegistry::remove(uint64_t uuid) {
        const auto it = std::find_if(m_layers.begin(), m_layers.end(),
                                     [uuid](const std::unique_ptr<VoxelLayer>& l) {
                                         return l && l->uuid() == uuid;
                                     });
        if (it == m_layers.end()) return false;
        m_layers.erase(it);
        return true;
    }

    VoxelLayer* VoxelLayerRegistry::find(uint64_t uuid) {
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

    size_t VoxelLayerRegistry::hostBytes() const {
        size_t total = 0;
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

} // namespace compute::svo
