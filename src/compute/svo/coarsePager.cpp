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

        // OWNED, per sectorCodec.h: this pager decodes on its own stream and the
        // fine one on the bake's, so a shared upload buffer would have one decode
        // overwrite a container the other had not launched against yet.
        if (!m_decoder.initialize(cuda)) {
            LOG_ERROR("[CoarsePager] The sector decoder would not initialise; a voxelized "
                      "layer's coarse pages could not be streamed and would come back as air.");
            return false;
        }

        // One coarse page of scratch for the layer blend, taken once. A fill
        // must not allocate: makeResident() is called from the bake's job
        // building loop and from the scout's service path, and a cuMemAlloc
        // there is a driver-wide serialisation point in the middle of both.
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

            // The cascade may have been clamped to the group count -- a small
            // world is fully resident for free. Size the arena by what the pool
            // ACTUALLY holds, never by what was asked for: an arena with more
            // slots than pages would hand out a slot whose pageForSlot() is
            // UINT32_MAX, and the fill would write nowhere.
            const uint32_t pages = m_svo->getCoarsePageCount(lod);

            DensityArenaConfig arenaConfig;
            arenaConfig.slotCount = pages;

            // ⚠️ THE WORKING SET LOCK IS OFF, AND THAT IS NOT AN OVERSIGHT.
            //
            // The lock exists so an arena smaller than the visible set refuses
            // rather than entering a bake-evict loop, and it is fed by
            // noteVisible() from the PageID readback. Nothing reports coarse
            // GROUPS visible -- the readback names chunks -- so every slot would
            // read as never-seen and the lock would be inert anyway. Setting it
            // to zero says that, instead of leaving a protection that looks
            // active and is not.
            //
            // It is also less needed here: a coarse page is re-evaluated rather
            // than decoded, so the loop it guards against costs a CSG launch
            // instead of a decode plus a bitstream fetch. The pins the bake
            // takes are what actually bound the churn.
            arenaConfig.workingSetLockTicks = 0;

            // Nothing here ever encodes, so the encode knobs are inert. Left at
            // their defaults rather than zeroed: collectEncodeCandidates() is
            // never called on these arenas at all.
            m_arena[lod].initialize(arenaConfig);

            m_slotPages[lod].assign(pages, UINT32_MAX);
            m_slotFillGen[lod].assign(pages, 0);

            // ── SLOTS TAKE THEIR PAGES ONCE, HERE, AND NEVER GIVE THEM BACK ──
            //
            // The same discipline DensityPager uses and for the same reason: a
            // page index handed back too early lands inside kernels launched two
            // frames ago (design.md R3). Pages that never move cannot be reused
            // early by construction, and the coarse pool is sized for the arena
            // rather than the world, so there is nothing to reclaim anyway.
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

        // The version moved, so every page filled at the old one is a picture of
        // a world that has since changed. Nothing is dropped -- see
        // invalidateFills() -- the pages merely stop being believed, and are
        // re-evaluated when somebody next asks for them.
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

            // Every slot's contents now describe a group index that means
            // nothing. Marking them never-filled is what stops a slot reacquired
            // by a different group being taken as already current.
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

        // ignoreWorkingSetLock is irrelevant here (the lock is configured off --
        // see initialize()), so the default is passed rather than a `true` that
        // would read as the edit path's exemption.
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
            // The page is here. Is what is IN it still true?
            if (m_slotFillGen[lod][slot] == m_fillGeneration) {
                ++m_stats.hits[lod];
                return CoarseResidency::AlreadyResident;
            }

            m_svo->clearCoarsePage(lod, page, stream);

            // ⚠️ L2 FIRST HERE TOO, AND THE SYMMETRY WITH THE ACQUIRE BRANCH IS
            // THE POINT. kVoxelizedFillGen keeps a page that was DECODED from
            // ever being re-filled -- its generation is one the counter cannot
            // reach, so the compare above always says "still true" -- and that
            // covers the page L2 served on the way in. It does not cover the
            // page the CSG filled BEFORE the layer was voxelized.
            //
            // That page carries an ordinary fill generation, and destroying the
            // primitives is itself what makes it stale: setCsgTree() sees the
            // tree version move and calls invalidateFills(). So the first time
            // anybody revisits such a group it lands exactly here, gets cleared,
            // and is re-filled by a fillGroup() that returns false because there
            // is no AST left -- leaving the page ZEROED. The far field of a
            // voxelized layer turned to air one group at a time, with the bytes
            // sitting in L2 the whole while and nothing asking for them.
            //
            // Asking L2 first makes the refill answer the same question the
            // acquire does: is this group's density in the cache, or is it the
            // CSG's to produce? Only the second half needs the tree.
            if (decodeGroup(lod, groupIndex, page, stream)) {
                m_slotFillGen[lod][slot] = kVoxelizedFillGen;
                ++m_stats.decodes[lod];
            } else {
                fillGroup(lod, groupIndex, page, stream);
                blendLayersInto(lod, groupIndex, page, stream);
                m_slotFillGen[lod][slot] = m_fillGeneration;
            }
            ++m_stats.refills[lod];

            // No table write and no flush: the entry already points at this
            // page and nothing about WHERE the group lives has changed. Writing
            // it anyway would dirty a span for a value that is already there.
            return CoarseResidency::Refilled;
        }

        // ── A slot was taken. Whoever was in it has to be told. ──────────────
        //
        // COMPRESSED, never EMPTY. EMPTY says "there was never anything here",
        // which for a coarse group is always a lie -- its density is the CSG
        // stack over that volume and can be produced whenever anybody wants it.
        // Marking it EMPTY would make the sampler answer air for a group that is
        // merely not resident, which is a hole in the far field that nothing
        // ever asks to have filled.
        if (evictedGroup != UINT32_MAX) {
            m_svo->markCoarsePageCompressed(lod, evictedGroup);
            ++m_stats.evictions[lod];
        }

        m_svo->clearCoarsePage(lod, page, stream);

        // ══ L2 FIRST, AND THIS IS OBJECTIVE 3 IN ONE BRANCH ══════════════════
        //
        // A voxelized layer's coarse pages were produced once, at THIS cascade's
        // own step, and banked in THIS cascade's own sectors. So the answer for one
        // is a decode of its own LOD packet -- never a fetch of LOD0 and a
        // downsample, which would fault in 64 fine chunks to build one coarse page
        // and would spend the far field's entire saving to do it.
        //
        // A live procedural layer falls through to the CSG evaluation, which
        // §0.12.10 measured as the cheaper answer and which is what this class was
        // built for. The two halves of the hybrid, one branch apart.
        if (decodeGroup(lod, groupIndex, page, stream)) {
            m_slotFillGen[lod][slot] = kVoxelizedFillGen;
            ++m_stats.decodes[lod];
        } else {
            fillGroup(lod, groupIndex, page, stream);
            blendLayersInto(lod, groupIndex, page, stream);

            // The generation, NOT kVoxelizedFillGen, even when a layer
            // contributed. A composited page has a CSG half as well, and that
            // half goes stale when the tree moves -- filing it as "never
            // re-fill" would freeze the live part of the world at whatever it
            // was when the far field was first looked at.
            m_slotFillGen[lod][slot] = m_fillGeneration;
        }

        m_svo->setCoarsePageIndex(lod, groupIndex, page);
        m_svo->flushCoarseTableToGPU(lod, stream);

        ++m_stats.fills[lod];
        return CoarseResidency::Filled;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // THE VOXELIZED HALF: ONE GROUP, OUT OF ITS CASCADE'S OWN SECTOR
    //
    // ⚠️ ONE GROUP AND NOT THE SECTOR'S 64, WHICH IS DELIBERATE AND IS AN
    // ASYMMETRY AGAINST THE FINE PAGER. DensityPager::faultInSector() unpacks all
    // 64 because a fine sector covers 128 m and a camera rotating in place will
    // want most of it within the second. A LOD2 sector covers 4x4x4 GROUPS =
    // 16x16x16 chunks = half a kilometre, so 64 pages is a commitment to a volume
    // the camera may never turn towards -- out of a pool a quarter the size of the
    // fine arena. Extracting one costs a host-side rebuild of one block and the
    // same single launch.
    //
    // If the far field is ever measured re-faulting the same sectors, this is the
    // one function that has to change and faultInSector() is the shape to copy.
    // ═══════════════════════════════════════════════════════════════════════
    bool CoarsePager::decodeGroup(uint32_t lod, uint32_t groupIndex, uint32_t pageIndex,
                                  CUstream stream) {
        if (!m_sectorStore || !m_decoder.isReady()) return false;
        if (!m_sectorStore->hasPage(lod, groupIndex)) return false;

        if (!m_sectorStore->extractPage(lod, groupIndex, m_decodeScratch)) return false;

        // The cascade's OWN pool as the base, and this group's page: a coarse page
        // is 32768 bytes exactly like a fine one (coarsePageSpace.h), which is what
        // lets the same decoder serve both without knowing which it is.
        return m_decoder.decode(m_decodeScratch.data(), m_decodeScratch.size(),
                                m_svo->getCoarsePool(lod), &pageIndex, 1, stream);
    }

    // ══════════════════ THE LAYER HALF OF A COARSE PAGE ══════════════════
    //
    // See setLayerRegistry() for what its absence cost. In one line: voxelizing
    // a layer destroys its primitives, so `fillGroup()` has nothing to evaluate
    // and publishes an empty page -- and an empty RESIDENT page is worse than a
    // missing one, because it stops every scout ray that reaches it and stops
    // the group being asked for again.
    //
    // ⚠️ ONE SCRATCH PAGE, REUSED, AND THAT IS SAFE FOR EXACTLY ONE REASON:
    // every decode and every composite below is issued on `stream`, and a stream
    // serialises. The composite of layer N is ordered ahead of the decode of
    // layer N+1 into the same scratch. Two streams here would need two scratches
    // and a fence, which is the shape CsgEvaluator's single-scratch hazard took
    // in shift 23.
    uint32_t CoarsePager::blendLayersInto(uint32_t lod, uint32_t groupIndex,
                                          uint32_t pageIndex, CUstream stream) {
        if (!m_layers || m_layers->empty() || !m_decoder.isReady()) return 0;
        if (!m_dLayerScratch) return 0;

        const GroupAnchor anchor = coarseGroupAnchor(groupIndex, lod,
                                                     m_svo->getGridX(), m_svo->getGridY(),
                                                     m_svo->getGridZ());
        if (!anchor.valid) return 0;

        const SvoWorldConfig& config = m_svo->getWorldConfig();

        // The cascade's own step, derived the same way fillGroup() derives it --
        // and the band has to match, because the stored bytes are quantised
        // distances and dequantising them against a different band is a surface
        // in the wrong place rather than a wrong shade.
        const float voxelStep  = coarseWorldStep(config.getVoxelSizeX(), lod);
        const float bandMetres = kDensityBandVoxels * voxelStep;

        uint32_t blended = 0;

        for (const std::unique_ptr<VoxelLayer>& owned : m_layers->layers()) {
            VoxelLayer* layer = owned.get();

            // ⚠️ THE ANCHOR'S COVERAGE STANDS FOR THE GROUP'S, and it is the
            // conservative direction only by accident of the footprint being a
            // box -- a group whose anchor is outside a layer's box cannot have
            // any part of the layer in it, because the box is convex and the
            // anchor is its minimum corner in every axis.
            if (!layer || !layer->covers(anchor.cx, anchor.cy, anchor.cz)) continue;

            const SectorSpace* space = layer->cascades().cascade(lod);
            if (!space || !space->isValid()) continue;

            const uint32_t sector = space->sectorOf(groupIndex);
            if (sector == kInvalidSector) continue;

            // Faults the sector off disk if L2 has dropped it. Cheap and
            // idempotent when it is already there, which is the common case
            // once the camera has settled.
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
        // No tree means no density: the page stays zeroed, which is AIR and is
        // the correct answer for a world with no CSG stack rather than an error.
        if (!m_csg.isReady() || !m_csg.hasWork()) return false;

        // ⚠️ THE GROUP'S COORDINATES, NOT ITS ANCHOR CHUNK'S. coarseFillFor()
        // exists to make that a named field rather than something each caller
        // works out: csg_eval_chunk_kernel multiplies c{x,y,z} by pageDim, so
        // passing the anchor -- which is group * span, and is what every other
        // function in coarsePageSpace hands out -- would place the page `span`
        // times too far from the origin. At LOD2 group 0 is right, group 1 is
        // three pages out, and the error grows with distance, which reads
        // exactly like a broken LOD transition.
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

        // The ref carries the same group coordinates the params do, because the
        // compiler prunes against the box they name and the kernel evaluates
        // over the volume they name. They are two readings of one number and a
        // disagreement is geometry standing where nothing was authored --
        // see CsgFillTarget::lod.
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

        // The band is in world metres and must be the value the tree was built
        // with, so it is derived from the cascade's own step exactly as the fine
        // path derives it from the world's: a coarse page quantises over a band
        // proportional to the voxel it is sampling at, or the surface it
        // reconstructs is sharper than its own sampling rate can carry.
        const float bandMetres = kDensityBandVoxels * fill.voxelStep;

        m_csg.evaluateInto(m_fillParams, m_fillRefs, bandMetres, stream, target);
        return true;
    }

} // namespace compute::svo
