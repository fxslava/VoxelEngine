#include "compute/svo/densityCompositor.h"

#include "core/logger.h"

namespace compute::svo {

    namespace {
        /// The band every quantised density in this engine is expressed in. The
        /// composite kernel dequantises with it and requantises with it, so it
        /// must be the same figure csg_eval and the stamp kernels use -- see
        /// kDensityBandVoxels in rockContracts.h.
        float bandFor(const SvoWorldConfig& config) {
            return kDensityBandVoxels * config.getVoxelSizeX();
        }
    }

    bool DensityCompositor::initialize(CudaManager* cuda, SvoManager* svo,
                                       RockModifierSystem* rocks, VoxelLayerRegistry* layers) {
        if (!cuda || !svo) return false;

        m_cuda   = cuda;
        m_svo    = svo;
        m_rocks  = rocks;
        m_layers = layers;
        m_stats  = DensityCompositorStats{};

        // One chunk's worth, allocated once. This runs inside every fault-in and
        // a cuMemAlloc here would be a synchronising operation on the residency
        // path -- the same argument regenerateChunk() makes for its own scratch.
        if (cuMemAlloc(&m_dMipChunk, sizeof(RockChunkParams)) != CUDA_SUCCESS) {
            LOG_ERROR("[DensityCompositor] Out of VRAM allocating the mip chunk slot.");
            m_dMipChunk = 0;
            m_cuda = nullptr;
            return false;
        }

        LOG_INFO("[DensityCompositor] Ready. The global density arena is now composited "
                 "output: substrate, then the CSG stack, then {} voxel layer(s).",
                 m_layers ? m_layers->size() : 0);
        return true;
    }

    void DensityCompositor::destroy() {
        if (m_dMipChunk) {
            CUDA_CHECK(cuMemFree(m_dMipChunk));
            m_dMipChunk = 0;
        }
        m_pinned.clear();
        m_layers = nullptr;
        m_rocks  = nullptr;
        m_svo    = nullptr;
        m_cuda   = nullptr;
    }

    void DensityCompositor::tick() {
        if (!m_layers) return;
        for (const std::unique_ptr<VoxelLayer>& layer : m_layers->layers()) {
            if (layer) layer->cache().tick();
        }
    }

    bool DensityCompositor::anyLayerCovers(int32_t cx, int32_t cy, int32_t cz) const {
        return m_layers && m_layers->anyCovers(cx, cy, cz);
    }

    // =======================================================================
    // THE PASS
    // =======================================================================
    bool DensityCompositor::regenerate(int32_t cx, int32_t cy, int32_t cz,
                                       uint32_t pageIndex, CUstream stream) {
        if (!isReady() || pageIndex == UINT32_MAX) return false;

        const SvoWorldConfig config = m_svo->getWorldConfig();
        if (cx < 0 || cy < 0 || cz < 0 ||
            cx >= (int32_t)config.gridX || cy >= (int32_t)config.gridY ||
            cz >= (int32_t)config.gridZ) {
            return false;
        }

        const uint32_t macroIdx = static_cast<uint32_t>(
            (size_t)cy * config.gridX * config.gridZ + (size_t)cz * config.gridX + cx);

        // ── 1. The substrate and the CSG stack ───────────────────────────────
        //
        // WITHOUT MIPS. The layers below still have to land in LOD0, and LOD1/2
        // must be a downsample of the finished field -- see regenerateChunk()'s
        // `withMips`. This is the only caller that passes false.
        bool wroteAnything = false;

        if (m_rocks && m_rocks->isReady()) {
            if (m_rocks->regenerateChunk(cx, cy, cz, pageIndex, stream, /*withMips*/ false)) {
                ++m_stats.csgEvaluations;
                wroteAnything = true;
            }
        }

        // ── 2. Every layer that reaches this chunk, in composite order ───────
        //
        // The registry is sorted by (order, uuid), so this loop IS the layer
        // stack. Blending in registry order rather than sorting here is what
        // keeps a composite reproducible between one session and the next --
        // see VoxelLayerRegistry::sortByOrder().
        uint32_t blended = 0;

        if (m_layers) {
            m_pinned.clear();

            for (const std::unique_ptr<VoxelLayer>& layer : m_layers->layers()) {
                if (!layer || !layer->covers(cx, cy, cz)) continue;
                if (blendLayer(*layer, macroIdx, pageIndex, stream)) ++blended;
            }

            // ⚠️ RELEASED AFTER THE LAUNCHES ARE ISSUED, NOT AFTER THEY COMPLETE.
            // Everything above went on `stream`, and a later fault-in's decode
            // into one of these slots is ordered behind the blend that reads it
            // -- a stream serialises. Waiting for completion would put a
            // cuStreamSynchronize inside DensityPager::makeResident(), which is
            // on the edit path and on the bake's job-building loop.
            for (const auto& [layer, macro] : m_pinned) layer->cache().unpin(macro);
            m_pinned.clear();
        }

        if (blended > 0) {
            m_stats.layerBlends += blended;
            if (!wroteAnything) ++m_stats.layerOnlyChunks;
            wroteAnything = true;
        }

        // ── 3. The mips, over the finished field ─────────────────────────────
        //
        // Unconditional, even when nothing wrote: the page arrived zeroed and its
        // LOD1/LOD2 hold whatever the slot's previous occupant left there. The
        // decoder has the same rule and states it -- a chunk correct at LOD0 and
        // stale at distance reads as an LOD bug rather than as a missing memset.
        regenerateMips(cx, cy, cz, pageIndex, stream);

        ++m_stats.chunksComposited;

        // TRUE EVEN FOR AIR. The pager reads false as "nothing could rebuild
        // this" and would keep the page out of circulation; a chunk that no
        // source reaches is legitimately empty, and saying so is the correct
        // answer rather than a failure.
        (void)wroteAnything;
        return true;
    }

    void DensityCompositor::compositeLayers(const std::vector<ChunkRef>& chunks,
                                            const std::vector<RockChunkParams>& params,
                                            CUstream stream) {
        if (!isReady() || !m_layers || m_layers->empty()) return;

        // Refused rather than truncated, exactly as stampPlacementsInto() refuses
        // a mismatch: compositing the shorter of the two would blend real density
        // into the wrong pages, which reads as geometry from somewhere else
        // appearing in a chunk nothing was authored in.
        if (chunks.size() != params.size()) {
            LOG_ERROR("[DensityCompositor] composite refused: {} chunk refs against {} params.",
                      static_cast<uint32_t>(chunks.size()), static_cast<uint32_t>(params.size()));
            return;
        }

        m_pinned.clear();

        for (size_t i = 0; i < chunks.size(); ++i) {
            const ChunkRef& ref = chunks[i];

            for (const std::unique_ptr<VoxelLayer>& layer : m_layers->layers()) {
                if (!layer || !layer->covers(ref.cx, ref.cy, ref.cz)) continue;
                if (blendLayer(*layer, ref.macroIdx, params[i].pageIndex, stream)) {
                    ++m_stats.layerBlends;
                }
            }
        }

        for (const auto& [layer, macro] : m_pinned) layer->cache().unpin(macro);
        m_pinned.clear();
    }

    bool DensityCompositor::blendLayer(VoxelLayer& layer, uint32_t macroIdx,
                                       uint32_t pageIndex, CUstream stream) {
        // The footprint is a conservative box and this is the exact question. A
        // sector straddling the layer's edge stores only the chunks inside it, so
        // "covered" and "held" genuinely differ at the boundary.
        if (!layer.holds(macroIdx)) {
            ++m_stats.layerMisses;
            return false;
        }

        const CUdeviceptr srcPage = layer.cache().acquire(macroIdx, stream);
        if (srcPage == 0) {
            // Either the layer's cache is entirely pinned, or the decode failed.
            // Both are "this layer contributes nothing to this chunk THIS TIME" --
            // and because the composite is a pure function of inputs that have
            // not changed, the next fault-in of this chunk produces the full
            // result. A refusal is a stale picture, never a lost one.
            ++m_stats.layerRefusals;
            return false;
        }

        // Held across the launch below. The cache may evict on the next acquire
        // -- which the very next layer in this loop can trigger -- and evicting
        // a page a queued kernel names would decode another chunk's density into
        // it before this launch ran.
        if (layer.cache().pin(macroIdx)) m_pinned.emplace_back(&layer, macroIdx);

        const SvoWorldConfig config = m_svo->getWorldConfig();
        const VoxelLayerDesc& desc = layer.desc();

        m_cuda->launchKernel("shaders/composite.ptx|composite_layer_kernel",
            1, 1, 1,
            SVO_PAGE_DIM, SVO_PAGE_DIM, 1,
            stream,
            m_svo->getVoxelPool(0), pageIndex,
            srcPage,
            SVO_PAGE_DIM,
            static_cast<uint32_t>(desc.blend),
            desc.blendRadius,
            bandFor(config)
        );
        return true;
    }

    void DensityCompositor::regenerateMips(int32_t cx, int32_t cy, int32_t cz,
                                           uint32_t pageIndex, CUstream stream) {
        if (!m_rocks || !m_dMipChunk) return;

        // THE MEMBER, NOT A LOCAL. The upload below is asynchronous, so a stack
        // local would be gone while the DMA still named it.
        m_mipParams.cx        = static_cast<uint16_t>(cx);
        m_mipParams.cy        = static_cast<uint16_t>(cy);
        m_mipParams.cz        = static_cast<uint16_t>(cz);
        m_mipParams._pad      = 0;
        m_mipParams.pageIndex = pageIndex;
        m_mipParams._pad2     = 0;

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dMipChunk, &m_mipParams, sizeof(m_mipParams), stream));
        m_rocks->regenerateMipsFor(m_dMipChunk, 1, stream);
    }

} // namespace compute::svo
