#pragma once
/**
 * @file voxelLayer.h
 * @brief A voxelized layer, as an ASSET that owns its own density.
 *
 * ============================================================================
 * THE THING THIS REPLACES, AND WHY IT WAS THE ARCHITECTURE AND NOT A BUG
 * ============================================================================
 *
 * "Voxelize Procedural Layer" (§0.13.6) migrated a layer's density into the
 * GLOBAL streaming caches and then destroyed its primitives. Nothing owned the
 * result. The bytes lived in L2 under global macro indices, the pages lived in
 * the global arena, and the layer existed only as an absence -- a region of the
 * world that no expression described any more.
 *
 * Everything that went wrong in shift 22 follows from that one fact:
 *
 *   * the global arena held density nothing could rebuild, so eviction needed a
 *     special case and every repaint path needed a guard;
 *   * the streamer's coverage filter could not see the layer, because coverage
 *     was derived from the scene and the layer was not in it;
 *   * deleting the primitives was CORRECT invalidation, and the engine treated
 *     it as data loss -- because it was, but only because the data had nowhere
 *     else to live.
 *
 * A `VoxelLayer` is where it lives. It owns its bitstreams, its unpack cache and
 * its blend op, it appears in the scene graph as an entity, and it is an INPUT
 * to the compositor exactly as a procedural layer is. The global arena goes back
 * to being output.
 *
 * ============================================================================
 * ⚠️ GRID-ALIGNED, AND SESSION-LIFETIME. BOTH ARE THIS LANDING'S SCOPE.
 * ============================================================================
 *
 *   * ALIGNED: a layer's chunk k is the global grid's chunk k. Sampling is a page
 *     lookup and a blend, with no resampling and no filtering error. The layer
 *     is therefore not yet MOVABLE -- moving one means sampling through an
 *     inverse affine with trilinear filtering, which changes
 *     `composite_layer_kernel` and nothing else about the pipeline. The
 *     ownership model here is what that needs; the sampling is what it adds.
 *
 *   * IN MEMORY: the layer owns its bytes for the session and they are lost on
 *     reload. `VoxelLayerDesc` carries the fields a serializer would write and
 *     `store()` hands out the containers it would write them from, so the asset
 *     path is designed for. Nothing writes a file yet.
 *
 * Both are stated here rather than discovered, because each is a place where the
 * next shift adds code and neither is a place where it rewrites this one.
 */

#include "compute/cudaManager.h"
#include "compute/svo/bitstreamArena.h"
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/voxelLayerCache.h"
#include "scene/sceneComponents.h"   // core::VoxelBlendMode

#include <cstdint>
#include <memory>
#include <vector>

namespace compute::svo {

    /**
     * @brief Everything about a layer that is DATA rather than storage.
     *
     * Exactly the fields a `.vxl` header would carry, which is why they are a
     * struct and not scattered members: the serializer this shift does not write
     * writes this, plus the containers.
     */
    struct VoxelLayerDesc {
        /// The scene entity's UUID. The layer is addressed by it from the
        /// registry and would be resolved by it from an asset reference.
        uint64_t uuid = 0;

        /// A name for the outliner and the logs. Not load-bearing.
        std::string name;

        /// How this layer composites onto whatever is beneath it -- the SAME
        /// mode and radius its procedural ancestor carried, because voxelizing a
        /// layer must not change the picture (§0.13.7).
        core::VoxelBlendMode blend = core::VoxelBlendMode::Union;
        float blendRadius = 0.0f;

        /// Position in the layer stack. Lower composites first.
        int32_t order = 0;

        /// The layer's footprint in GLOBAL macro-chunks, inclusive. This is the
        /// streamer's coverage source -- the thing that replaces shift 22's
        /// page-table check, and a better one, because it says where the layer IS
        /// rather than where density happens to be resident.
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

        /// Chunks the footprint spans. For the estimate and for the logs.
        uint64_t chunkCount() const {
            if (footprintEmpty()) return 0;
            return (uint64_t)(maxCx - minCx + 1) * (maxCy - minCy + 1) * (maxCz - minCz + 1);
        }
    };

    struct VoxelLayerStats {
        /// Chunks the layer actually stores, which is <= the footprint: a sector
        /// straddling the edge stores only the chunks inside it.
        uint32_t storedChunks = 0;
        uint64_t storedBytes  = 0;
        uint32_t sectors      = 0;
    };

    /**
     * @brief One voxelized layer: its bytes, its unpack cache, and its blend.
     *
     * Owned by `VoxelLayerRegistry` and referenced by the compositor. Move-only
     * in spirit -- it holds device memory -- so it is handed around by pointer.
     */
    class VoxelLayer {
    public:
        VoxelLayer() = default;
        ~VoxelLayer() { destroy(); }

        VoxelLayer(const VoxelLayer&) = delete;
        VoxelLayer& operator=(const VoxelLayer&) = delete;

        /**
         * @brief Brings up the layer's own storage over the global chunk grid.
         *
         * ⚠️ THE SECTOR SPACE IS THE LAYER'S OWN, over the same dimensions as the
         * global one. Sharing the engine's would be smaller and would tie the
         * layer's addressing to a grid it does not own -- and the first thing a
         * movable layer needs is a space of its own size and origin. One
         * `SectorSpace` is a handful of integers, so the copy costs nothing and
         * the coupling would cost the next shift.
         */
        bool initialize(CudaManager* cuda, const VoxelLayerDesc& desc,
                        uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                        size_t budgetBytes = 64ull * 1024 * 1024,
                        const VoxelLayerCacheConfig& cacheConfig = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        const VoxelLayerDesc& desc() const { return m_desc; }
        VoxelLayerDesc& desc() { return m_desc; }

        uint64_t uuid() const { return m_desc.uuid; }

        /// Where the layer's encoded bytes go and come from. THE OWNERSHIP: this
        /// store belongs to this layer, is keyed in this layer's own space, and
        /// is destroyed with it -- as against shift 22, where the bytes went into
        /// the engine's one global L2 under global keys and outlived nothing.
        SectorBitstreamStore& store() { return m_store; }
        const SectorBitstreamStore& store() const { return m_store; }

        const SectorSpace& space() const { return m_space; }

        VoxelLayerCache& cache() { return m_cache; }
        const VoxelLayerCache& cache() const { return m_cache; }

        /// True when the layer holds density for this chunk. The footprint is a
        /// conservative box; this is the exact answer.
        bool holds(uint32_t macroIdx) const { return m_store.hasPage(0, macroIdx); }

        /// The footprint test, which is cheaper and is what the streamer's
        /// coverage filter wants -- it has to answer for chunks the layer has
        /// not been asked about yet.
        bool covers(int32_t cx, int32_t cy, int32_t cz) const { return m_desc.covers(cx, cy, cz); }

        VoxelLayerStats stats() const;

        /// Bytes of host RAM the layer's bitstreams occupy.
        size_t hostBytes() const { return m_pool.totalBytes(); }

    private:
        CudaManager* m_cuda = nullptr;

        VoxelLayerDesc m_desc;

        /// THE LAYER'S OWN POOL. Not the engine's -- see the class comment. Its
        /// budget bounds this layer alone, so one enormous layer cannot evict
        /// another's only copy, which is precisely what a shared global L2 did.
        BitstreamArena m_pool;

        /// One cascade for now: LOD0. The coarse cascades of a voxelized layer
        /// are still served by the global CoarsePager out of the global sector
        /// tier, which is the one piece of shift 22's storage this landing does
        /// not move -- see densityCompositor.h.
        CascadeSectorSpace   m_cascades;
        SectorSpace          m_space;
        SectorBitstreamStore m_store;

        VoxelLayerCache m_cache;
    };

    /**
     * @brief Every VoxelLayer in the world, in composite order.
     *
     * The compositor walks this; the streamer asks it for coverage; the editor
     * adds to it when a voxelize finishes and removes from it on undo. Held by
     * SimulationEngine, which is the one object that outlives a scene load.
     */
    class VoxelLayerRegistry {
    public:
        /// Takes ownership. Returns the layer, or null if it would not come up.
        VoxelLayer* add(std::unique_ptr<VoxelLayer> layer);

        /// @return true if a layer with that uuid was removed.
        bool remove(uint64_t uuid);

        void clear() { m_layers.clear(); }

        VoxelLayer* find(uint64_t uuid);
        const VoxelLayer* find(uint64_t uuid) const;

        /// In ascending composite order -- see sortByOrder(). The compositor
        /// depends on this being sorted, so `add()` re-sorts rather than leaving
        /// it to the caller.
        const std::vector<std::unique_ptr<VoxelLayer>>& layers() const { return m_layers; }

        bool empty() const { return m_layers.empty(); }
        size_t size() const { return m_layers.size(); }

        /// True when ANY layer's footprint reaches this chunk. The streamer's
        /// coverage question, and the reason a voxelized layer is streamable at
        /// all once its primitives are gone.
        bool anyCovers(int32_t cx, int32_t cy, int32_t cz) const;

        /// Total host RAM across every layer, for the budget readout.
        size_t hostBytes() const;

    private:
        void sortByOrder();

        /// ⚠️ SORTED BY (order, uuid) AND NOT BY INSERTION. CSG is
        /// order-dependent, and insertion order here is whatever order the editor
        /// happened to voxelize things in -- which changes between a session and
        /// the same scene reloaded. The uuid breaks ties the same way every time,
        /// exactly as RockModifierSystem::stampPlacementsInto() sorts its stack
        /// and for exactly the same reason.
        std::vector<std::unique_ptr<VoxelLayer>> m_layers;
    };

} // namespace compute::svo
