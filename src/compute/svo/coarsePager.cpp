#include "compute/svo/coarsePager.h"

#include "compute/streaming/packetContainer.h"
#include "compute/streaming/voxelPacket.h"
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
        case CoarseResidency::Missing:         return "Missing";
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
        m_bitstreams = nullptr;
        m_toroidal = nullptr;
        m_layerTags.clear();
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

        // NO WINDOW, NO FAR FIELD. There is no CSG fallback here any more -- see the
        // dormancy note on fillGroup in the header for why the code for one still exists.
        if (!m_toroidal || !m_toroidal->isReady()) {
            ++m_stats.streamMisses[lod];
            return CoarseResidency::Missing;
        }

        const GroupAnchor anchor = coarseGroupAnchor(groupIndex, lod,
                                                     m_svo->getGridX(), m_svo->getGridY(),
                                                     m_svo->getGridZ());
        if (!anchor.valid) return CoarseResidency::Invalid;

        // THE CUBE IS INDEXED IN GROUP UNITS, not in chunks. The anchor is the group's
        // corner CHUNK, so dividing by the span is what turns it back into the coordinate
        // the cascade's own window is addressed by -- and mixing the two would read cascade
        // 7's window at cascade 0's scale, which lands 128 groups away from the truth.
        const int32_t span = (int32_t)coarseGroupSpan(lod);
        const int32_t gx = anchor.cx / span;
        const int32_t gy = anchor.cy / span;
        const int32_t gz = anchor.cz / span;

        // ONE READ, AND THE CLASSIFICATION COMES WITH IT. This used to be find() plus a
        // second lookup through cube()->covers() to recover which kind of miss it was --
        // the same three modulos twice, and a copy of the reasoning that DensityPager did
        // not have. Both are now ToroidalPageCache::findChunk's.
        CUdeviceptr source = 0;
        const ToroidalPageCache::WindowResidency found =
            m_toroidal->findChunk(lod, gx, gy, gz, source);

        if (found != ToroidalPageCache::WindowResidency::Page) {
            ++m_stats.streamMisses[lod];
            if (found == ToroidalPageCache::WindowResidency::Outside) {
                ++m_stats.streamOutside[lod];
            }
            return CoarseResidency::Missing;
        }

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

        // Nothing to redo. A group's content changes only when the window refills the cell
        // under it, and that is a different page in the cube rather than a new generation
        // of this one -- so a resident page whose fill is current is simply current.
        if (wasResident && m_pageFillGen[page] == kVoxelizedFillGen) {
            ++m_stats.hits[lod];
            return CoarseResidency::AlreadyResident;
        }

        // ONE PAGE COPIED, NO CLEAR FIRST. clearCoarsePage() existed because a CSG fill
        // writes only where it finds matter; a copy writes all 32 KiB.
        CUDA_CHECK(cuMemcpyDtoDAsync(m_svo->getCoarsePool(lod)
                                         + (size_t)page * kCoarsePageBytes,
                                     source, kCoarsePageBytes, stream));

        m_pageFillGen[page] = kVoxelizedFillGen;

        m_svo->setCoarsePageIndex(lod, groupIndex, page);
        m_svo->flushCoarseTableToGPU(lod, stream);

        ++m_stats.streamHits[lod];
        if (wasResident) { ++m_stats.refills[lod]; return CoarseResidency::Refilled; }

        ++m_stats.fills[lod];
        return CoarseResidency::Filled;
    }

    CoarsePager::BatchedCoarseResidency CoarsePager::makeResidentBatched(
            uint32_t lod, uint32_t groupIndex, uint32_t& outPageIndex,
            DeferredPageCopy& outCopy) {
        outPageIndex = UINT32_MAX;
        outCopy = DeferredPageCopy{};

        if (!isReady() || !handles(lod)) return BatchedCoarseResidency::Invalid;

        const size_t cells = (size_t)m_svo->getCoarseGridX(lod)
                           * m_svo->getCoarseGridY(lod)
                           * m_svo->getCoarseGridZ(lod);
        if (groupIndex >= cells) return BatchedCoarseResidency::Invalid;

        if (!m_toroidal || !m_toroidal->isReady()) {
            ++m_stats.streamMisses[lod];
            return BatchedCoarseResidency::Missing;
        }

        const GroupAnchor anchor = coarseGroupAnchor(groupIndex, lod,
                                                     m_svo->getGridX(), m_svo->getGridY(),
                                                     m_svo->getGridZ());
        if (!anchor.valid) return BatchedCoarseResidency::Invalid;

        // THE CUBE IS INDEXED IN GROUP UNITS, not in chunks -- see makeResident() for what
        // mixing the two costs.
        const int32_t span = (int32_t)coarseGroupSpan(lod);
        const int32_t gx = anchor.cx / span;
        const int32_t gy = anchor.cy / span;
        const int32_t gz = anchor.cz / span;

        CUdeviceptr source = 0;
        const ToroidalPageCache::WindowResidency found =
            m_toroidal->findChunk(lod, gx, gy, gz, source);

        if (found != ToroidalPageCache::WindowResidency::Page) {
            ++m_stats.streamMisses[lod];
            if (found == ToroidalPageCache::WindowResidency::Outside) {
                ++m_stats.streamOutside[lod];
            }
            return BatchedCoarseResidency::Missing;
        }

        const PageKey key = keyOfGroup(lod, groupIndex);
        if (key == kInvalidPageKey) return BatchedCoarseResidency::Invalid;

        const bool wasResident = m_pages->isResident(key);

        const uint32_t page = m_pages->pageOf(key);
        if (page == memory::kInvalidPage) {
            ++m_stats.arenaFull[lod];
            return BatchedCoarseResidency::ArenaFull;
        }
        if (page >= m_pageFillGen.size()) return BatchedCoarseResidency::Invalid;

        outPageIndex = page;

        // Nothing to redo, and nothing owed. A group's content changes only when the window
        // refills the cell under it, which is a different page in the cube.
        if (wasResident && m_pageFillGen[page] == kVoxelizedFillGen) {
            ++m_stats.hits[lod];
            return BatchedCoarseResidency::AlreadyResident;
        }

        outCopy.src = source;
        outCopy.dst = m_svo->getCoarsePool(lod) + (size_t)page * kCoarsePageBytes;

        m_pageFillGen[page] = kVoxelizedFillGen;

        // The host table is written now; the upload is the caller's, once per cascade
        // rather than once per group. That collapse is most of what this call is for.
        m_svo->setCoarsePageIndex(lod, groupIndex, page);

        ++m_stats.streamHits[lod];
        if (wasResident) ++m_stats.refills[lod];
        else             ++m_stats.fills[lod];

        return BatchedCoarseResidency::Deferred;
    }

    CoarsePager::ContainerSlice CoarsePager::sliceOf(const SectorBitstreamStore& store,
                                                     const CascadeSectorSpace& space,
                                                     uint32_t lod, uint32_t groupIndex,
                                                     uint32_t& outSectorIndex) {
        ContainerSlice out;
        outSectorIndex = kInvalidSector;

        const SectorSpace* cascade = space.cascade(lod);
        if (!cascade || !cascade->isValid()) return out;

        const uint32_t sectorIndex = cascade->sectorOf(groupIndex);
        const uint32_t slot        = cascade->slotOf(groupIndex);
        if (sectorIndex == kInvalidSector || slot >= kPagesPerSector) return out;

        const std::vector<uint8_t>* held = store.getSector(lod, sectorIndex);
        if (!held || held->empty()) return out;

        // THE CONTAINER'S OWN OCCUPANCY, not the store's index of it. The TOC is laid out
        // against the header these bytes carry; if the two ever disagreed, the chunk would
        // land in the wrong page rather than merely being missing.
        const uint64_t occupancy =
            compute::streaming::containerOccupancy(held->data(), held->size());
        if ((occupancy & (1ull << slot)) == 0) return out;

        // TOC INDEX, NOT SECTOR SLOT. The container packs its chunks densely in slot order,
        // so the chunk for slot s sits at TOC index popcount(occupancy below s). The kernel
        // ranks its own kept bit to find its destination, and with one bit kept that rank
        // is 0 -- which is why a single-entry pageIndices array is the whole request.
        const uint64_t below = (slot == 0) ? 0ull : (occupancy & ((1ull << slot) - 1ull));

        out.bytes           = held->data();
        out.byteCount       = held->size();
        out.chunkMask       = 1ull << compute::streaming::popcount64(below);
        out.containerChunks = compute::streaming::popcount64(occupancy);
        out.valid           = true;

        outSectorIndex = sectorIndex;
        return out;
    }

    bool CoarsePager::decodeGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex,
                                  CUstream stream) {
        if (!m_sectorStore || !m_sectorSpace || !m_decoder.isReady()) return false;
        if (!m_sectorStore->hasPage(lod, groupIndex)) return false;

        uint32_t sectorIndex = kInvalidSector;
        const ContainerSlice slice =
            sliceOf(*m_sectorStore, *m_sectorSpace, lod, groupIndex, sectorIndex);
        if (!slice.valid) return false;

        SectorDecodeRequest request;
        request.hostContainer   = slice.bytes;
        request.bytes           = slice.byteCount;
        // Names the sector in VRAM, so the next group faulted out of the same container
        // uploads nothing at all. The host pointer stays: it is the source for the first
        // upload, and it is what routes a RAW-format container down decodeRaw().
        request.cacheKey        = makeBitstreamCacheKey(kEngineSectorStoreTag,
                                                        makeSectorKey(lod, sectorIndex));
        request.chunkMask       = slice.chunkMask;
        request.poolBase        = m_svo->getCoarsePool(lod);
        request.pageIndices     = &pageIndex;
        request.count           = 1;
        request.containerChunks = slice.containerChunks;

        return m_decoder.decode(request, stream);
    }

    uint32_t CoarsePager::layerStoreTag(uint64_t uuid) {
        const auto it = m_layerTags.find(uuid);
        if (it != m_layerTags.end()) return it->second;

        // 0 is the engine's own sector store, so layers start at 1.
        const uint32_t tag = static_cast<uint32_t>(m_layerTags.size()) + 1u;
        m_layerTags.emplace(uuid, tag);
        return tag;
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
                // ⚠️ A BLOCKING FILE READ ON THE TICK THREAD. This is the bottleneck the
                // toroidal window replaced, and it is reachable only from this dormant
                // path -- SectorStreamQueue, which used to budget and prioritise it, is
                // gone. Anything that revives coarse CSG fill has to answer for this line.
                const bool ready = layer->ensureSectorResident(lod, sector);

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

            uint32_t packedIn = kInvalidSector;
            const ContainerSlice slice =
                sliceOf(layer->store(), layer->cascades(), lod, groupIndex, packedIn);
            if (!slice.valid) continue;

            // ONE PAGE OF SCRATCH, so the destination index is always 0 and the mask keeps
            // exactly the one chunk this group needs -- the other 63 in the container are
            // skipped on the GPU rather than lifted out on the CPU.
            uint32_t scratchPage = 0;

            SectorDecodeRequest request;
            request.hostContainer   = slice.bytes;
            request.bytes           = slice.byteCount;
            // A layer's sector keys are the same numbers as the engine store's, so the tag
            // in the high half is what stops one store answering the other's lookup.
            request.cacheKey        = makeBitstreamCacheKey(layerStoreTag(layer->uuid()),
                                                            makeSectorKey(lod, packedIn));
            request.chunkMask       = slice.chunkMask;
            request.poolBase        = m_dLayerScratch;
            request.pageIndices     = &scratchPage;
            request.count           = 1;
            request.containerChunks = slice.containerChunks;

            if (!m_decoder.decode(request, stream)) continue;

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
