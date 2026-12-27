#include "compute/svo/densityCompositor.h"
#include "compute/svo/cudaTransferTrace.h"
#include "core/profiler.h"

#include "core/logger.h"

namespace compute::svo {
    namespace {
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

    bool DensityCompositor::blendChunk(const ChunkRef& ref, uint32_t pageIndex,
                                        CUstream stream, uint32_t& blended) {
        blended = 0;
        if (!isReady() || pageIndex == UINT32_MAX) return false;
        if (!m_layers) return true;
        bool complete = true;

        m_pinned.clear();

        for (const std::unique_ptr<VoxelLayer>& layer : m_layers->layers()) {
            if (!layer || !layer->covers(ref.cx, ref.cy, ref.cz)) continue;
            if (!layer->holds(ref.macroIdx)) { ++m_stats.layerMisses; continue; }
            if (!blendLayer(*layer, ref.macroIdx, pageIndex, stream)) {
                complete = false;
                break;
            }
            ++blended;
        }

        for (const auto& [layer, macro] : m_pinned) layer->cache().unpin(macro);
        m_pinned.clear();

        if (!complete) return false;
        if (blended > 0) m_stats.layerBlends += blended;

        ++m_stats.chunksComposited;
        return true;
    }

    void DensityCompositor::compositeLayers(const std::vector<ChunkRef>& chunks,
                                            const std::vector<RockChunkParams>& params,
                                            CUstream stream) {
        if (!isReady() || !m_layers || m_layers->empty()) return;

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
        if (!layer.holds(macroIdx)) {
            ++m_stats.layerMisses;
            return false;
        }

        CUdeviceptr srcPage = 0;
        {
            PROFILE_CPU("blend: cache acquire");
            // Standalone composition can bypass the production pager preflight.
            if (layer.prepareDecode()) srcPage = layer.cache().acquire(macroIdx, stream);
        }
        if (srcPage == 0) {
            ++m_stats.layerRefusals;
            return false;
        }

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

    void DensityCompositor::regenerateMipsFor(int32_t cx, int32_t cy, int32_t cz,
                                              uint32_t pageIndex, CUstream stream) {
        if (!m_rocks || !m_dMipChunk) return;

        m_mipParams.cx        = static_cast<uint16_t>(cx);
        m_mipParams.cy        = static_cast<uint16_t>(cy);
        m_mipParams.cz        = static_cast<uint16_t>(cz);
        m_mipParams._pad      = 0;
        m_mipParams.pageIndex = pageIndex;
        m_mipParams._pad2     = 0;

        CUDA_CHECK(traffic::h2d(traffic::Density, 901, m_dMipChunk, &m_mipParams, sizeof(m_mipParams), stream));
        m_rocks->regenerateMipsFor(m_dMipChunk, 1, stream);
    }

}
