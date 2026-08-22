#include "compute/svo/coarsePager.h"

#include "compute/svo/voxelLayer.h"
#include "core/logger.h"

namespace compute::svo {
    const char* toString(CoarseResidency status) {
        switch (status) {
        case CoarseResidency::AlreadyResident: return "AlreadyResident";
        case CoarseResidency::Filled:          return "Filled";
        case CoarseResidency::Refilled:        return "Refilled";
        case CoarseResidency::ArenaFull:       return "ArenaFull";
        case CoarseResidency::Invalid:         return "Invalid";
        }
        return "?";
    }

    bool CoarsePager::initialize(CudaManager* cuda, SvoManager* svo,
                                 const CoarsePagerConfig& config) {
        if (!cuda || !svo) return false;

        m_cuda   = cuda;
        m_svo    = svo;
        m_config = config;
        m_stats  = CoarsePagerStats{};
        m_fillGeneration = 1;
        m_treeVersion    = 0;

        if (!m_csg.initialize(cuda, svo)) {
            LOG_ERROR("[CoarsePager] The fill evaluator would not initialise; coarse cascades stay dormant.");
            return false;
        }

        if (!m_decoder.initialize(cuda)) {
            LOG_ERROR("[CoarsePager] The sector decoder would not initialise; a voxelized "
                      "layer's coarse pages could not be streamed and would come back as air.");
            return false;
        }

        if (cuMemAlloc(&m_dLayerScratch, kCoarsePageBytes) != CUDA_SUCCESS) {
            LOG_WARN("[CoarsePager] Could not take a {} B blend scratch page; a voxelized "
                     "layer's coarse cascades will fall back to the CSG stack, which for a "
                     "layer whose primitives are gone means air in the far field.",
                     kCoarsePageBytes);
            m_dLayerScratch = 0;
        }

        m_fillParams.resize(1);
        m_fillRefs.resize(1);

        CUstream stream = m_cuda->getAsyncStream();

        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            const uint32_t requested = m_config.pagesPerCascade[lod];
            if (requested == 0) continue;

            if (!m_svo->initializeCoarseCascade(lod, requested)) {
                LOG_ERROR("[CoarsePager] Cascade {} could not be brought up; it stays dormant.", lod);
                m_config.pagesPerCascade[lod] = 0;
                continue;
            }

            const uint32_t pages = m_svo->getCoarsePageCount(lod);

            DensityArenaConfig arenaConfig;
            arenaConfig.slotCount = pages;

            arenaConfig.workingSetLockTicks = 0;

            m_arena[lod].initialize(arenaConfig);

            m_slotPages[lod].assign(pages, UINT32_MAX);
            m_slotFillGen[lod].assign(pages, 0);

            uint32_t taken = 0;
            for (uint32_t slot = 0; slot < pages; ++slot) {
                const uint32_t page = m_svo->reserveCoarsePageIndex(lod, stream);
                if (page == UINT32_MAX) break;
                m_slotPages[lod][slot] = page;
                ++taken;
            }

            if (taken != pages) {
                LOG_ERROR("[CoarsePager] Cascade {}: reserved {} of {} pages. The cascade is "
                          "disabled rather than run short -- a slot with no page fills nowhere.",
                          lod, taken, pages);
                m_config.pagesPerCascade[lod] = 0;
                m_arena[lod].reset();
                m_slotPages[lod].clear();
                m_slotFillGen[lod].clear();
                continue;
            }

            LOG_INFO("[CoarsePager] Cascade {} paging {} groups through {} slots "
                     "({:.1f} MB), {} chunks per page.",
                     lod,
                     (size_t)m_svo->getCoarseGridX(lod) * m_svo->getCoarseGridY(lod)
                                                        * m_svo->getCoarseGridZ(lod),
                     pages, (pages * (double)kCoarsePageBytes) / (1024.0 * 1024.0),
                     coarseGroupChunks(lod));
        }

        return true;
    }

    void CoarsePager::destroy() {
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_arena[lod].reset();
            m_slotPages[lod].clear();
            m_slotFillGen[lod].clear();
        }
        m_csg.destroy();
        m_decoder.destroy();
        m_decodeScratch.clear();
        m_decodeScratch.shrink_to_fit();
        m_sectorStore = nullptr;
        m_layers = nullptr;
        if (m_dLayerScratch) { cuMemFree(m_dLayerScratch); m_dLayerScratch = 0; }
        m_sectorSpace = nullptr;
        m_fillParams.clear();
        m_fillRefs.clear();
        m_cuda = nullptr;
        m_svo  = nullptr;
    }

    void CoarsePager::setCsgTree(const entt::registry& registry, const CsgTreeContext& context) {
        if (!isReady()) return;

        m_csg.setTree(registry, context);

        const uint64_t version = m_csg.tree().version();
        if (version != m_treeVersion) {
            m_treeVersion = version;
            invalidateFills();
        }
    }

    void CoarsePager::invalidateFills() {
        ++m_fillGeneration;
    }

    void CoarsePager::resetResidency() {
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (!handles(lod)) continue;
            m_arena[lod].reset();

            std::fill(m_slotFillGen[lod].begin(), m_slotFillGen[lod].end(), 0ull);
        }
    }

    void CoarsePager::tick() {
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (handles(lod)) m_arena[lod].tick();
        }
    }

    bool CoarsePager::pin(uint32_t lod, uint32_t groupIndex) {
        if (!handles(lod)) return false;
        return m_arena[lod].pin(groupIndex);
    }

    bool CoarsePager::unpin(uint32_t lod, uint32_t groupIndex) {
        if (!handles(lod)) return false;
        return m_arena[lod].unpin(groupIndex);
    }

    CoarseResidency CoarsePager::makeResident(uint32_t lod, uint32_t groupIndex,
                                              uint32_t& outPageIndex, CUstream stream) {
        outPageIndex = UINT32_MAX;
        if (!isReady() || !handles(lod)) return CoarseResidency::Invalid;

        const size_t cells = (size_t)m_svo->getCoarseGridX(lod)
                           * m_svo->getCoarseGridY(lod)
                           * m_svo->getCoarseGridZ(lod);
        if (groupIndex >= cells) return CoarseResidency::Invalid;

        uint32_t slot         = kInvalidSlot;
        uint32_t evictedGroup = UINT32_MAX;

        const AcquireStatus status = m_arena[lod].acquire(groupIndex, slot, evictedGroup);

        if (status == AcquireStatus::Full) {
            ++m_stats.arenaFull[lod];
            return CoarseResidency::ArenaFull;
        }

        if (slot >= m_slotPages[lod].size()) return CoarseResidency::Invalid;
        const uint32_t page = m_slotPages[lod][slot];
        if (page == UINT32_MAX) return CoarseResidency::Invalid;
        outPageIndex = page;

        if (status == AcquireStatus::AlreadyResident) {
            if (m_slotFillGen[lod][slot] == m_fillGeneration) {
                ++m_stats.hits[lod];
                return CoarseResidency::AlreadyResident;
            }

            m_svo->clearCoarsePage(lod, page, stream);

            if (decodeGroup(lod, groupIndex, page, stream)) {
                m_slotFillGen[lod][slot] = kVoxelizedFillGen;
                ++m_stats.decodes[lod];
            } else {
                fillGroup(lod, groupIndex, page, stream);
                blendLayersInto(lod, groupIndex, page, stream);
                m_slotFillGen[lod][slot] = m_fillGeneration;
            }
            ++m_stats.refills[lod];

            return CoarseResidency::Refilled;
        }

        if (evictedGroup != UINT32_MAX) {
            m_svo->markCoarsePageCompressed(lod, evictedGroup);
            ++m_stats.evictions[lod];
        }

        m_svo->clearCoarsePage(lod, page, stream);

        if (decodeGroup(lod, groupIndex, page, stream)) {
            m_slotFillGen[lod][slot] = kVoxelizedFillGen;
            ++m_stats.decodes[lod];
        } else {
            fillGroup(lod, groupIndex, page, stream);
            blendLayersInto(lod, groupIndex, page, stream);

            m_slotFillGen[lod][slot] = m_fillGeneration;
        }

        m_svo->setCoarsePageIndex(lod, groupIndex, page);
        m_svo->flushCoarseTableToGPU(lod, stream);

        ++m_stats.fills[lod];
        return CoarseResidency::Filled;
    }

    bool CoarsePager::decodeGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex,
                                  CUstream stream) {
        if (!m_sectorStore || !m_decoder.isReady()) return false;
        if (!m_sectorStore->hasPage(lod, groupIndex)) return false;

        if (!m_sectorStore->extractPage(lod, groupIndex, m_decodeScratch)) return false;

        return m_decoder.decode(m_decodeScratch.data(), m_decodeScratch.size(),
                                m_svo->getCoarsePool(lod), &pageIndex, 1, stream);
    }

    uint32_t CoarsePager::blendLayersInto(uint32_t lod, uint32_t groupIndex,
                                          uint32_t pageIndex, CUstream stream) {
        if (!m_layers || m_layers->empty() || !m_decoder.isReady()) return 0;
        if (!m_dLayerScratch) return 0;

        const GroupAnchor anchor = coarseGroupAnchor(groupIndex, lod,
                                                     m_svo->getGridX(), m_svo->getGridY(),
                                                     m_svo->getGridZ());
        if (!anchor.valid) return 0;

        const SvoWorldConfig& config = m_svo->getWorldConfig();

        const float voxelStep  = coarseWorldStep(config.getVoxelSizeX(), lod);
        const float bandMetres = kDensityBandVoxels * voxelStep;

        uint32_t blended = 0;

        for (const std::unique_ptr<VoxelLayer>& owned : m_layers->layers()) {
            VoxelLayer* layer = owned.get();

            if (!layer || !layer->covers(anchor.cx, anchor.cy, anchor.cz)) continue;

            const SectorSpace* space = layer->cascades().cascade(lod);
            if (!space || !space->isValid()) continue;

            const uint32_t sector = space->sectorOf(groupIndex);
            if (sector == kInvalidSector) continue;

            if (!layer->store().hasSector(lod, sector) &&
                !layer->ensureSectorResident(lod, sector)) {
                continue;
            }

            if (!layer->store().hasPage(lod, groupIndex)) continue;
            if (!layer->store().extractPage(lod, groupIndex, m_decodeScratch)) continue;

            uint32_t scratchPage = 0;
            if (!m_decoder.decode(m_decodeScratch.data(), m_decodeScratch.size(),
                                  m_dLayerScratch, &scratchPage, 1, stream)) {
                continue;
            }

            const VoxelLayerDesc& desc = layer->desc();

            m_cuda->launchKernel("shaders/composite.ptx|composite_layer_kernel",
                1, 1, 1,
                kCoarsePageDim, kCoarsePageDim, 1,
                stream,
                m_svo->getCoarsePool(lod), pageIndex,
                m_dLayerScratch,
                kCoarsePageDim,
                static_cast<uint32_t>(desc.blend),
                desc.blendRadius,
                bandMetres
            );
            ++blended;
        }

        if (blended > 0) ++m_stats.layerBlends[lod];
        return blended;
    }

    bool CoarsePager::fillGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex,
                                CUstream stream) {
        if (!m_csg.isReady() || !m_csg.hasWork()) return false;

        const SvoWorldConfig& config = m_svo->getWorldConfig();
        const CoarseFillLaunch fill  = coarseFillFor(groupIndex, lod,
                                                     m_svo->getGridX(), m_svo->getGridY(),
                                                     m_svo->getGridZ(), config.getVoxelSizeX());
        if (!fill.valid) return false;

        RockChunkParams& params = m_fillParams[0];
        params.cx = static_cast<uint16_t>(fill.gx);
        params.cy = static_cast<uint16_t>(fill.gy);
        params.cz = static_cast<uint16_t>(fill.gz);
        params._pad = 0;
        params.pageIndex = pageIndex;
        params._pad2 = 0;

        ChunkRef& ref = m_fillRefs[0];
        ref.cx = fill.gx;
        ref.cy = fill.gy;
        ref.cz = fill.gz;
        ref.macroIdx = groupIndex;

        CsgEvaluator::CsgFillTarget target;
        target.pool      = m_svo->getCoarsePool(lod);
        target.pageDim   = fill.pageDim;
        target.voxelStep = fill.voxelStep;
        target.lod       = lod;

        const float bandMetres = kDensityBandVoxels * fill.voxelStep;

        m_csg.evaluateInto(m_fillParams, m_fillRefs, bandMetres, stream, target);
        return true;
    }

}
