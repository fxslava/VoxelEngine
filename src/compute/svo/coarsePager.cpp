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

        (void)stream;

        m_pageFillGen.assign(m_svo->mipCapacityPages(), 0ull);

        const uint32_t liveCascades = std::min<uint32_t>(m_config.cascadeCount, SVO_MAX_LODS);
        m_config.cascadeCount = liveCascades;

        for (uint32_t lod = 1; lod < liveCascades; ++lod) {
            if (!m_svo->initializeCoarseCascade(lod)) {
                LOG_ERROR("[CoarsePager] Cascade {} could not be brought up; every cascade above "
                          "it is dormant too, or the pyramid would have a hole in the middle.",
                          lod);
                m_config.cascadeCount = lod;
                break;
            }

            const uint32_t addressable = m_svo->getCoarsePageCount(lod);

            if (!m_pages->registerCascade(lod, nullptr, nullptr)) {
                LOG_ERROR("[CoarsePager] Cascade {} could not take ownership of its page table; "
                          "every cascade above it is dormant too rather than paging with no way "
                          "to stamp a revoke.", lod);
                m_config.cascadeCount = lod;
                break;
            }

            m_pages->setEvictionStateResolver(lod, [this, lod](PageKey key) {
                CascadePageOwner* owner = m_pages->owner(lod);
                const uint32_t group = owner ? owner->unitIndexOf(key) : UINT32_MAX;
                const bool inL2 = m_sectorStore && group != UINT32_MAX
                               && m_sectorStore->hasPage(lod, group);
                return inL2 ? SVO_PAGE_L2_AVAILABLE : SVO_PAGE_COMPRESSED;
            });

            LOG_INFO("[CoarsePager] Cascade {} paging {} groups under no ceiling of its own "
                     "({:.1f} MB if every group of it were resident at once), {} chunks per "
                     "page. It competes for the one pool on the queue's terms, not a quota's.",
                     lod,
                     (size_t)m_svo->getCoarseGridX(lod) * m_svo->getCoarseGridY(lod)
                                                        * m_svo->getCoarseGridZ(lod),
                     (addressable * (double)kCoarsePageBytes) / (1024.0 * 1024.0),
                     coarseGroupChunks(lod));
        }

        return true;
    }

    void CoarsePager::destroy() {
        m_pageFillGen.clear();
        m_residentScratch.clear();
        m_pages = nullptr;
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

    bool CoarsePager::invalidateGroupFill(uint32_t lod, uint32_t groupIndex) {
        if (!m_pages || !handles(lod)) return false;

        const PageKey key = keyOfGroup(lod, groupIndex);
        if (key == kInvalidPageKey || !m_pages->isResident(key)) return false;

        const uint32_t page = m_pages->pageOf(key);
        if (page == memory::kInvalidPage || page >= m_pageFillGen.size()) return false;

        // Zero is never a live generation -- m_fillGeneration starts at 1 -- so this makes
        // the next makeResident take the refill branch without disturbing any other page.
        if (m_pageFillGen[page] == 0ull) return false;
        m_pageFillGen[page] = 0ull;
        return true;
    }

    void CoarsePager::resetResidency() {
        if (!m_pages) return;

        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            if (!handles(lod)) continue;

            m_pages->coordinatorView().collectResident(lod, m_residentScratch);
            for (const PageKey key : m_residentScratch) {
                const uint32_t page = m_pages->pageOf(key);
                if (page < m_pageFillGen.size()) m_pageFillGen[page] = 0ull;
                m_pages->releasePage(key);
            }
        }
    }

    uint32_t CoarsePager::residentPages(uint32_t lod) const {
        if (!m_pages || lod == 0 || lod >= SVO_MAX_LODS) return 0;
        return m_pages->coordinatorView().residentPages(lod);
    }

    uint32_t CoarsePager::addressableGroups(uint32_t lod) const {
        if (!m_svo || lod == 0 || lod >= SVO_MAX_LODS) return 0;
        return m_svo->getCoarsePageCount(lod);
    }

    uint32_t CoarsePager::pinnedPages(uint32_t lod) const {
        if (!m_pages || lod == 0 || lod >= SVO_MAX_LODS) return 0;
        return m_pages->pinnedPages(lod);
    }

    PageKey CoarsePager::keyOfGroup(uint32_t lod, uint32_t groupIndex) const {
        CascadePageOwner* owner = m_pages ? m_pages->owner(lod) : nullptr;
        return owner ? owner->keyOfUnit(groupIndex) : kInvalidPageKey;
    }

    bool CoarsePager::pin(uint32_t lod, uint32_t groupIndex) {
        if (!handles(lod)) return false;
        const PageKey key = keyOfGroup(lod, groupIndex);
        return key != kInvalidPageKey && m_pages->pin(key);
    }

    bool CoarsePager::unpin(uint32_t lod, uint32_t groupIndex) {
        if (!handles(lod)) return false;
        const PageKey key = keyOfGroup(lod, groupIndex);
        return key != kInvalidPageKey && m_pages->unpin(key);
    }

    void CoarsePager::collectSlots(uint32_t lod, std::vector<DensityArena::SlotView>& out) const {
        out.clear();
        if (!m_pages || !handles(lod)) return;

        CascadePageOwner* owner = m_pages->owner(lod);
        if (!owner) return;

        const CascadeBudgetCoordinator& budget = m_pages->coordinatorView();

        budget.collectResident(lod, m_residentScratch);

        out.reserve(m_residentScratch.size());

        for (const PageKey key : m_residentScratch) {
            DensityArena::SlotView v;
            v.macroIdx     = owner->unitIndexOf(key);
            v.state        = SlotState::Resident;
            v.pins         = m_pages->pinCount(key);
            v.lastSeenTick = budget.lastVisibleFrame(key);

            out.push_back(v);
        }
    }

    CoarseResidency CoarsePager::makeResident(uint32_t lod, uint32_t groupIndex,
                                              uint32_t& outPageIndex, CUstream stream) {
        outPageIndex = UINT32_MAX;
        if (!isReady() || !handles(lod)) return CoarseResidency::Invalid;

        const size_t cells = (size_t)m_svo->getCoarseGridX(lod)
                           * m_svo->getCoarseGridY(lod)
                           * m_svo->getCoarseGridZ(lod);
        if (groupIndex >= cells) return CoarseResidency::Invalid;

        const PageKey key = keyOfGroup(lod, groupIndex);
        if (key == kInvalidPageKey) return CoarseResidency::Invalid;

        const bool wasResident = m_pages->isResident(key);

        const uint32_t page = m_pages->pageOf(key);
        if (page == memory::kInvalidPage) {
            ++m_stats.arenaFull[lod];
            return CoarseResidency::ArenaFull;
        }

        if (page >= m_pageFillGen.size()) return CoarseResidency::Invalid;
        outPageIndex = page;

        if (wasResident) {
            if (m_pageFillGen[page] == m_fillGeneration) {
                ++m_stats.hits[lod];
                return CoarseResidency::AlreadyResident;
            }

            m_svo->clearCoarsePage(lod, page, stream);

            if (decodeGroup(lod, groupIndex, page, stream)) {
                m_pageFillGen[page] = kVoxelizedFillGen;
                ++m_stats.decodes[lod];
            } else {
                bool waiting = false;
                fillGroup(lod, groupIndex, page, stream);
                blendLayersInto(lod, groupIndex, page, stream, waiting);

                // Zero is never a live generation, so an incomplete fill is redone next
                // time rather than being taken for the finished article.
                m_pageFillGen[page] = waiting ? 0ull : m_fillGeneration;
            }
            ++m_stats.refills[lod];

            m_svo->setCoarsePageIndex(lod, groupIndex, page);
            m_svo->flushCoarseTableToGPU(lod, stream);

            return CoarseResidency::Refilled;
        }

        m_svo->clearCoarsePage(lod, page, stream);

        if (decodeGroup(lod, groupIndex, page, stream)) {
            m_pageFillGen[page] = kVoxelizedFillGen;
            ++m_stats.decodes[lod];
        } else {
            bool waiting = false;
            fillGroup(lod, groupIndex, page, stream);
            blendLayersInto(lod, groupIndex, page, stream, waiting);

            m_pageFillGen[page] = waiting ? 0ull : m_fillGeneration;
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
                                          uint32_t pageIndex, CUstream stream,
                                          bool& outWaiting) {
        outWaiting = false;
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

            // The GROUP, not its corner. A group at this cascade spans coarseGroupSpan(lod)
            // fine chunks per axis, and strict octree inclusion says it holds matter if ANY
            // chunk under it does. covers(anchor) asked only about the corner child, so a
            // layer whose footprint starts mid-group contributed nothing to that group --
            // and since a group's anchor is gx * span, every cascade coarse enough for
            // span to exceed the footprint's offset lost the layer entirely. On
            // Untitled.scene ([57,0,57]..[71,11,71]) that was every group at L7 and above,
            // which is exactly the far field that showed holes when the camera pulled out.
            if (!layer || !layer->coversGroup(anchor.cx, anchor.cy, anchor.cz,
                                              coarseGroupSpan(lod))) {
                continue;
            }

            const SectorSpace* space = layer->cascades().cascade(lod);
            if (!space || !space->isValid()) continue;

            const uint32_t sector = space->sectorOf(groupIndex);
            if (sector == kInvalidSector) continue;

            if (!layer->store().hasSector(lod, sector)) {
                // Ask the queue rather than reading straight off the file. It answers
                // synchronously while the tick's demand allowance holds -- so the common
                // case is the read that used to happen here, now counted and prioritised
                // against the radial prefetch -- and past the allowance it queues the read
                // and says no, which is a wait rather than a stall.
                const bool ready = m_stream
                                 ? m_stream->requestDemand(layer->uuid(), lod, sector)
                                 : layer->ensureSectorResident(lod, sector);

                if (!ready) {
                    // Only a sector that EXISTS and could not be read this tick is a wait.
                    // One the bake never wrote is simply not there -- marking the page
                    // incomplete for that would refill the same air on every request for
                    // as long as the group stays resident.
                    if (layer->sectorAvailable(lod, sector)) {
                        ++m_stats.sectorWaits[lod];
                        outWaiting = true;
                    }
                    continue;
                }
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

        const CsgEvaluator::DispatchStats stats =
            m_csg.evaluateInto(m_fillParams, m_fillRefs, bandMetres, stream, target);

        m_stats.subdivided[lod] += stats.subdivided;
        m_stats.pieces[lod]     += stats.pieces;
        m_stats.truncated[lod]  += stats.truncated;
        return true;
    }

}
