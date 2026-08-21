#include "compute/simulationEngine.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizer.h"
#include "compute/svo/voxelRenderManager.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/voxelStreamer.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/densityCompositor.h"  // and voxelLayer.h, which it includes
#include "compute/svo/tieredBitstreamStore.h"   // and bitstreamArena.h, which it includes
#include "compute/svo/coarsePager.h"          // and coarsePageSpace.h, for the cascade schedule
#include "core/debugVariable.h"
#include "core/engineConfig.h"                 // VoxelMemoryBudget::kCascades, pinned below
#include "core/logger.h"
#include "scene/components.h"

core::DebugVariable g_voxelRendererEnabled("r_voxExt", true, "Enable Voxel renderer");

namespace compute {

    // ── CudaParticlePool ───────────────────────────────────────────────────────

    bool CudaParticlePool::initialize(CudaManager* /*cuda*/, uint32_t maxTotalParticles) {
        // 72 bytes/particle (4×float4 ping-pong + 2×uint32 scratch) + CUB overhead per slice
        m_capacity = (size_t)maxTotalParticles * 72 + CUB_TEMP_RESERVE * 16;
        CUresult res = cuMemAlloc(&m_pool, m_capacity);
        if (res != CUDA_SUCCESS) {
            LOG_CRITICAL("CudaParticlePool: cuMemAlloc failed ({} bytes)", m_capacity);
            return false;
        }
        cuMemsetD8(m_pool, 0, m_capacity);
        return true;
    }

    ParticleSlice CudaParticlePool::alloc(uint32_t count) {
        ParticleSlice slice{};
        slice.count = count;
        slice.frame = 0;

        size_t pos_sz    = alignUp((size_t)count * 16); // float4
        size_t vel_sz    = alignUp((size_t)count * 16);
        size_t mask_sz   = alignUp((size_t)count *  4); // uint32
        size_t prefix_sz = alignUp((size_t)count *  4);
        size_t cnt_sz    = alignUp(4);                  // compactedCount (uint32)
        size_t cub_sz    = alignUp(CUB_TEMP_RESERVE);

        // 2 ping-pong × (pos + vel) + mask + prefix + compactedCount + cubTemp
        size_t total = pos_sz * 2 + vel_sz * 2 + mask_sz + prefix_sz + cnt_sz + cub_sz;

        if (m_head + total > m_capacity) {
            LOG_ERROR("CudaParticlePool: out of memory for {} particles", count);
            return slice; // slice.positions[0] == 0 signals failure
        }

        CUdeviceptr base = m_pool + m_head;
        size_t off = 0;

        slice.positions[0]   = base + off; off += pos_sz;
        slice.positions[1]   = base + off; off += pos_sz;
        slice.velocities[0]  = base + off; off += vel_sz;
        slice.velocities[1]  = base + off; off += vel_sz;
        slice.aliveMask      = base + off; off += mask_sz;
        slice.prefixSums     = base + off; off += prefix_sz;
        slice.compactedCount = base + off; off += cnt_sz;
        slice.cubTemp        = base + off;
        slice.cubTempBytes   = CUB_TEMP_RESERVE;

        m_head += total;
        return slice;
    }

    void CudaParticlePool::destroy() {
        if (m_pool) { cuMemFree(m_pool); m_pool = 0; }
        m_head = 0;
    }

    // ── SimulationEngine ───────────────────────────────────────────────────────

    bool SimulationEngine::initialize(CudaManager* cudaManager, uint32_t maxTotalParticles) {
        m_cuda = cudaManager;
        if (!m_cuda || !m_cuda->isAvailable()) return false;
        if (!m_particlePool.initialize(m_cuda, maxTotalParticles)) return false;

        if (cuEventCreate(&m_extractDoneEvent, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            LOG_ERROR("SimulationEngine: cuEventCreate failed — extraction sync event unavailable");
            m_extractDoneEvent = nullptr;
        }
        if (cuEventCreate(&m_simDoneEvent, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            LOG_ERROR("SimulationEngine: cuEventCreate failed — sim sync event unavailable");
            m_simDoneEvent = nullptr;
        }
        return true;
    }

    // Out of line: this is the only translation unit where every unique_ptr
    // member's type is complete. See the declaration for why that matters.
    SimulationEngine::SimulationEngine()  = default;
    SimulationEngine::~SimulationEngine() = default;

    bool SimulationEngine::initializeSvo(const svo::SvoWorldConfig& config,
                                         uint32_t maxPages,
                                         uint32_t maxChunks,
                                         uint32_t densityArenaSlots,
                                         const uint32_t* coarsePages,
                                         uint32_t cascadeCount) {
        if (!m_cuda || !m_cuda->isAvailable()) return false;

        // The engine config's cascade count and the SVO's are two spellings of
        // one number, and this is the only translation unit that can see both.
        // They drift the moment somebody deepens the chain and forgets the
        // budget struct, and the symptom is the deepest cascades coming up with
        // a zero page count -- a far field that never appears, with nothing
        // reporting a refusal.
        static_assert(core::VoxelMemoryBudget::kCascades == svo::SVO_MAX_LODS,
                      "core::VoxelMemoryBudget::coarsePages must have one entry per cascade");

        // The caller's schedule, clamped to what this build addresses.
        uint32_t pagesPerCascade[svo::SVO_MAX_LODS] = {};
        bool anyCoarse = false;
        if (coarsePages) {
            const uint32_t n = std::min<uint32_t>(cascadeCount, svo::SVO_MAX_LODS);
            for (uint32_t lod = 1; lod < n; ++lod) {
                pagesPerCascade[lod] = coarsePages[lod];
                if (pagesPerCascade[lod] > 0) anyCoarse = true;
            }
        }

        // ==================================================================
        // THE POOL IS SIZED BY THE ARENA, AND THAT IS THE WHOLE PAYOFF.
        //
        // Every shift since the second built mechanism for this line. With an
        // arena, a page belongs to a SLOT for life and chunks move through
        // slots, so the pool needs exactly as many pages as there are slots --
        // 2048 at the shipping default, against 32,768. At 32 KiB of LOD0 plus
        // its two mips that is roughly 76 MiB where it used to be 1.19 GiB.
        //
        // Without one, nothing pages and the pool has to hold the world, which
        // is what maxPages is for and what every build before this did.
        // ==================================================================
        const bool paging = densityArenaSlots > 0;
        const uint32_t poolPages = paging ? densityArenaSlots : maxPages;

        m_svoManager = std::make_unique<svo::SvoManager>();
        if (!m_svoManager->initialize(m_cuda, poolPages, config)) {
            m_svoManager.reset();
            LOG_ERROR("SimulationEngine: SvoManager init failed");
            return false;
        }

        m_voxelizer = std::make_unique<svo::Voxelizer>();
        if (!m_voxelizer->initialize(m_cuda, m_svoManager.get(), maxChunks)) {
            m_voxelizer.reset();
            m_svoManager.reset();
            LOG_ERROR("SimulationEngine: Voxelizer init failed");
            return false;
        }

        // Voxel-field modifiers. Depends on the voxeliser rather than the
        // renderer, because what it needs is the terrain source to restore
        // against -- not anything about how the result is drawn.
        m_rockSystem = std::make_unique<svo::RockModifierSystem>();
        if (!m_rockSystem->initialize(m_cuda, m_svoManager.get(), m_voxelizer.get())) {
            // Non-fatal: the world still renders, it just cannot be edited.
            LOG_WARN("SimulationEngine: RockModifierSystem init failed; voxel editing disabled");
            m_rockSystem.reset();
        }

        // Keeps a window of the world resident around the camera. Depends on the
        // modifier system rather than on the renderer, because what it needs is
        // something that can fill a chunk -- not anything about how the result
        // is drawn. Non-fatal: without it the world simply does not stream, and
        // a scene that fits in the page pool never notices.
        if (m_rockSystem) {
            m_streamer = std::make_unique<svo::VoxelStreamer>();
            if (!m_streamer->initialize(m_cuda, m_svoManager.get(), m_rockSystem.get())) {
                LOG_WARN("SimulationEngine: VoxelStreamer init failed; the world will not stream");
                m_streamer.reset();
            }
        }

        // ==================================================================
        // THE PAGER, AND EVERY CONSUMER OF THE PAGE POOL, IN ONE PLACE.
        //
        // ⚠️ ALL OF THIS LANDS TOGETHER OR NONE OF IT DOES. Two allocators over
        // one pool is the failure mode the whole shift was about: allocPage()
        // hands out an index an arena slot already owns for life, two chunks
        // write the same 32 KiB, and what you see is one chunk's geometry
        // standing somewhere else in the world minutes later. SvoManager
        // refuses allocPage() once a page has been reserved (see
        // isPoolArenaOwned()), so a consumer missed here fails loudly rather
        // than silently -- but the point is not to miss one.
        //
        // The bake pipeline's setDensityPager() is NOT here: the render manager
        // that owns it does not exist until initializeSvoRenderer(), which does
        // it there.
        // ==================================================================
        if (paging) {
            svo::DensityArenaConfig arena;
            arena.slotCount = densityArenaSlots;

            // ══ L2 IS NOW THE VOXELIZED HALF OF A HYBRID, NOT A WARM CACHE ════
            //
            // Shift 21 turned `bankProceduralBitstreams` on here and §0.12.10
            // measured it: 7 decodes out of 7,669 recoveries, a 2.8x dearer victim
            // search, and an encode spent on every entry. The flag is gone (see
            // DensityArenaConfig) and the tier serves the population that has no
            // alternative instead:
            //
            //   live CSG    evaporates on eviction, one kernel to get back.
            //   voxelized   4x4x4 sectors in L2, at every cascade, or nothing.
            //
            // The pool is the same BitstreamArena, which keeps its budget, its size
            // classes and its eviction path -- all still proved by their own tests,
            // and all still what BOUNDS the tier if anything ever banks a derivable
            // byte again.
            m_densityWarmCache = std::make_unique<svo::BitstreamArena>();
            m_densityWarmCache->initialize();

            auto pager = std::make_unique<svo::DensityPager>();
            if (!pager->initialize(m_cuda, m_svoManager.get(), arena)) {
                // Fatal for the WORLD, not merely for paging: the pool has
                // already been sized for an arena that does not exist, so
                // carrying on means a page pool far too small for a resident
                // world and a scene that silently loses most of itself.
                LOG_ERROR("SimulationEngine: DensityPager init failed with a pool sized for its "
                          "arena ({} slots). Refusing to continue with a pool too small to hold "
                          "the world unpaged.", densityArenaSlots);
                m_streamer.reset();
                m_rockSystem.reset();
                m_voxelizer.reset();
                m_svoManager.reset();
                return false;
            }
            m_densityPager = std::move(pager);

            // ══ THE ROUTING, BEFORE ANYTHING CAN ENCODE THROUGH IT ═════════════
            //
            // Captured first, and it is the pager's own HostBitstreamStore: the
            // durable tier's fallback for whenever the waterfall is absent or
            // detached. It keeps everything, which is the correct behaviour for
            // save-format bytes and the wrong one for cache bytes -- which is
            // exactly why the two are now separated rather than sharing a store.
            m_pagerOwnedStore = m_densityPager->store();

            m_densityStore = std::make_unique<svo::TieredBitstreamStore>();
            m_densityStore->initialize(m_pagerOwnedStore, m_densityWarmCache.get());
            m_densityPager->setStore(m_densityStore.get());

            // ══ AND THE SECTOR TIER OVER THE SAME POOL ════════════════════════
            //
            // The addressing every cascade's sectors are keyed by, built from the
            // MACRO-CHUNK grid alone -- the coarse group grids are derived inside
            // it, so there is one place that knows which cascade is indexed in
            // which grid (sectorSpace.h).
            //
            // ⚠️ THE SPACE IS A MEMBER AND NOT A LOCAL. Both pagers hold a pointer
            // to it for the life of the world, and it is rebuilt only where the
            // grid is -- a stack copy here would be a dangling read on the first
            // fault-in, which would surface as a voxelized chunk decoding into a
            // page chosen by whatever was on the stack.
            m_sectorSpace = std::make_unique<svo::CascadeSectorSpace>();
            if (!m_sectorSpace->initialize(m_svoManager->getGridX(),
                                           m_svoManager->getGridY(),
                                           m_svoManager->getGridZ())) {
                LOG_ERROR("SimulationEngine: the sector space refused a {}x{}x{} grid; the "
                          "voxelized half of the hybrid is OFF for this world.",
                          m_svoManager->getGridX(), m_svoManager->getGridY(),
                          m_svoManager->getGridZ());
                m_sectorSpace.reset();
            } else {
                m_sectorStore = std::make_unique<svo::SectorBitstreamStore>();
                if (m_sectorStore->initialize(m_densityWarmCache.get(), m_sectorSpace.get())) {
                    m_densityPager->setSectorStore(m_sectorStore.get(), m_sectorSpace.get());
                } else {
                    m_sectorStore.reset();
                }
            }

            if (m_rockSystem) {
                m_rockSystem->setDensityPager(m_densityPager.get());

                // ══ THE REGENERATOR IS NOW THE COMPOSITOR ═══════════════════
                //
                // It used to be a direct call into RockModifierSystem, which made
                // the CSG stack the only producer a global page could have. That
                // was true until "Voxelize Procedural Layer" shipped a way to
                // destroy the stack while keeping its density, at which point the
                // arena started holding pages nothing could rebuild -- and an
                // arena holding irreproducible data needs a guard on every path
                // that might repaint it.
                //
                // DensityCompositor puts a layer of indirection exactly where the
                // extra producer belongs: substrate, CSG stack, then every
                // VoxelLayer that reaches the chunk. Every input outlives the
                // primitives, so the output is reproducible again -- and this
                // call is still what grants permission to discard, because
                // allowsDiscard() is defined as "a regenerator is installed".
                //
                // The capture order matters and is not asserted by anything: the
                // compositor holds the rock system and the registry, both of
                // which this object owns, and destroy() drops the pager first so
                // no fault-in can run against a half-torn-down compositor.
                m_voxelLayers = std::make_unique<svo::VoxelLayerRegistry>();
                m_compositor  = std::make_unique<svo::DensityCompositor>();

                if (m_compositor->initialize(m_cuda, m_svoManager.get(),
                                             m_rockSystem.get(), m_voxelLayers.get())) {
                    svo::DensityCompositor* compositor = m_compositor.get();

                    // The edit path's half. applyCsgEdits() repaints resident
                    // chunks in place and never reaches the pager, so without
                    // this a deleted layer's chunks go air until something
                    // evicts them -- see DensityCompositor::compositeLayers().
                    m_rockSystem->setCompositor(compositor);

                    m_densityPager->setRegenerator(
                        [compositor](int32_t cx, int32_t cy, int32_t cz,
                                     uint32_t pageIndex, CUstream stream) {
                            return compositor->regenerate(cx, cy, cz, pageIndex, stream);
                        });
                } else {
                    // The compositor is the only thing that can rebuild a
                    // voxelized layer, so falling back means voxelizing must be
                    // refused rather than allowed to lose data -- which is what
                    // an absent registry expresses to the editor.
                    LOG_ERROR("SimulationEngine: the density compositor would not initialise. "
                              "Falling back to CSG-only regeneration; layers cannot be "
                              "voxelized in this session.");
                    m_compositor.reset();
                    m_voxelLayers.reset();

                    svo::RockModifierSystem* rocks = m_rockSystem.get();
                    m_densityPager->setRegenerator(
                        [rocks](int32_t cx, int32_t cy, int32_t cz,
                                uint32_t pageIndex, CUstream stream) {
                            return rocks->regenerateChunk(cx, cy, cz, pageIndex, stream);
                        });
                }
            }

            // The streamer stops owning pages and becomes a prefetcher -- and
            // stops evicting by distance, which is the behaviour change rather
            // than the plumbing. See voxelStreamer.h's table.
            if (m_streamer) {
                m_streamer->setDensityPager(m_densityPager.get());

                // ...and its radius stops aiming at L1. The registry is what
                // gives it something to fault: a layer's sectors, out of that
                // layer's own .voxel, into that layer's own bitstream cache.
                // Null (no compositor, see above) leaves the L2 target a no-op,
                // which is the correct answer for a world with no compressed
                // density in it -- see voxelStreamer.h.
                m_streamer->setLayerRegistry(m_voxelLayers.get());

                // ══ THE SCOUT, AND WHY IT COMES UP HERE AND NOT IN THE EDITOR ══
                //
                // Gated on `paging` with everything else in this block, because
                // it exists to fill an ARENA: with the pool fully resident there
                // is nothing to fault in and nothing for a request to mean. That
                // is the same gate the coarse cascades are behind and for the
                // same reason.
                //
                // ⚠️ AND IT IS THE THING THAT REPLACED THE BOOTSTRAP SHELL, so a
                // failure here is not cosmetic: without it nothing can ask for a
                // page that is not already being drawn, and a cold start has no
                // way to begin (voxelStreamer.h's empty-world fixed point). Not
                // fatal, because a build that cannot bring it up should still
                // open a scene and say why -- bringUpScout() logs it.
                //
                // The VIEW is not set here. This layer has no camera; the frame
                // that knows where it is looking calls setScoutView() before its
                // streaming tick, and a scout that has never been given one
                // simply does not dispatch.
                m_streamer->bringUpScout();
            }

            LOG_INFO("SimulationEngine: density paging ON -- {} arena slots ({:.1f} MiB of LOD0), "
                     "page pool sized to match instead of {} pages.",
                     densityArenaSlots,
                     m_densityPager->arena().arenaBytes() / (1024.0 * 1024.0), maxPages);
            LOG_INFO("SimulationEngine: HYBRID density -- live CSG is discarded and re-evaluated, "
                     "voxelized/edited density is banked in 4x4x4 sectors into a {:.0f} MiB L2 "
                     "budget. Sector tier {}. Watch `sectorChunks / sectorEncodes`: 1.0 is shift "
                     "21's per-chunk banking and 64 is the batch working.",
                     m_densityWarmCache->config().budgetBytes / (1024.0 * 1024.0),
                     m_sectorStore ? "attached" : "ABSENT -- nothing can be voxelized");
        }

        // ==================================================================
        // THE COARSE CASCADES -- THE UNIFORM-PAGE MIGRATION'S RESIDENCY HALF
        //
        // Gated on `paging` and not merely on the page counts. The coarse
        // cascades page GROUPS against a world whose fine cascade is itself
        // paged; bringing them up over a fully-resident pool would leave the
        // page table half migrated -- coarse geometry keyed by group, fine
        // geometry keyed by chunk, and nothing holding the two conventions
        // together -- which §0.8.5 names as the one state nothing else can
        // proceed from. Refusing is the safe direction: the cascades stay
        // dormant and samplingFor() keeps answering with the legacy layout.
        // ==================================================================
        if (paging && anyCoarse) {
            svo::CoarsePagerConfig coarse;
            for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
                coarse.pagesPerCascade[lod] = pagesPerCascade[lod];
            }

            auto pager = std::make_unique<svo::CoarsePager>();
            if (pager->initialize(m_cuda, m_svoManager.get(), coarse)) {
                m_coarsePager = std::move(pager);

                // Objective 3: a coarse request for a VOXELIZED layer is served by
                // decoding that cascade's own 4x4x4 packet, never by downsampling
                // LOD0. The same store and the same addressing the fine pager uses
                // -- the cascade is in the key, which is what keeps one tier able
                // to serve all three.
                if (m_sectorStore && m_sectorSpace) {
                    m_coarsePager->setSectorStore(m_sectorStore.get(), m_sectorSpace.get());
                }

                // ⚠️ ...AND THE LAYERS, WHICH IS WHERE A BAKED LAYER'S COARSE
                // PAGES ACTUALLY LIVE SINCE SHIFT 23. The line above is shift
                // 22's GLOBAL tier and has never heard of them, so without this
                // every coarse group of a voxelized scene falls through to a CSG
                // evaluation whose primitives the voxelize destroyed -- a fully
                // resident cascade chain made of air, with every counter normal.
                // See CoarsePager::setLayerRegistry().
                m_coarsePager->setLayerRegistry(m_voxelLayers.get());

                // The PageID entries for cascades 1 and 2 now carry GROUP
                // indices, which are not the fine arena's to consume. See
                // DensityPager::notePageVisibility().
                m_densityPager->setCoarseKeyed(true);

                // Per cascade rather than two named ones: with eleven of them a
                // hard-coded pair is how a cascade comes up empty and nothing
                // says so. The count reported is what SvoManager actually
                // ALLOCATED, which is the asked-for count clamped to the
                // cascade's group count -- so a deep cascade over a small world
                // legitimately reads as one page, and that is the clamp working
                // rather than a refusal.
                size_t coarseBytes = 0;
                std::string chain;
                for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
                    const uint32_t pages = m_svoManager->getCoarsePageCount(lod);
                    if (pages == 0) continue;
                    coarseBytes += static_cast<size_t>(pages) * svo::kCoarsePageBytes;
                    chain += "  LOD" + std::to_string(lod) + ": " + std::to_string(pages)
                           + " pages, " + std::to_string(svo::coarseGroupSpan(lod))
                           + "^3 chunks each\n";
                }
                LOG_INFO("SimulationEngine: coarse cascades ON, {:.1f} MiB over {} cascades:\n{}",
                         coarseBytes / (1024.0 * 1024.0), svo::SVO_MAX_LODS - 1, chain);
            } else {
                // Not fatal, and deliberately so: a failed coarse bring-up leaves
                // every cascade dormant, and dormant is the pre-migration engine
                // rather than a broken one.
                LOG_ERROR("SimulationEngine: coarse cascade bring-up failed; staying on the "
                          "per-chunk mip pools.");
            }
        } else if (anyCoarse) {
            LOG_WARN("SimulationEngine: coarse cascades were asked for without a density arena. "
                     "Refused -- see initializeSvo().");
        }

        // Create the object up front so getVoxelRenderer() returns a valid pointer
        // before initializeSvoRenderer() is called — this lets us pass it into
        // renderer.initializePipelines() before the DX12 resources are actually initialized.
        m_voxelRenderer = std::make_unique<render::VoxelRenderManager>();

        return true;
    }

    // ===========================================================================
    // ONE PAGER TICK PER FRAME, AND NOT BEHIND ANY FEATURE FLAG
    //
    // This is what polls the encode in flight, advances the debounce and the
    // eviction clock, and starts the next encode. It used to live inside
    // VoxelBakePipeline::update(), which sits behind the geometry cache's enable
    // check -- so turning a diagnostic toggle off stopped every encode in the
    // world and froze the arena's heat. See the note there.
    //
    // On the ASYNC stream, not the main one. Encodes are background work by
    // definition: the readback is event-polled and never blocks, and putting
    // them on the stream an edit synchronises against would make a save the edit
    // path's problem.
    // ===========================================================================
    void SimulationEngine::tickDensityPaging() {
        if (!m_densityPager || !m_cuda || !m_cuda->isAvailable()) return;

        // The pressure signal comes from the bake, which is where an acquire is
        // actually refused. Consumed even when there is no pager work to do, so
        // it describes the tick that has just happened rather than accumulating.
        bool underPressure = false;
        if (m_voxelRenderer) {
            if (svo::VoxelBakePipeline* bake = m_voxelRenderer->bakePipeline()) {
                underPressure = bake->consumeArenaWasFull();
            }
        }

        m_densityPager->update(m_cuda->getAsyncStream(), underPressure);

        // ⚠️ AND NOTHING HERE FAULTS IN WHAT THE SCREEN ASKED FOR, WHICH IS
        // DELIBERATE AND WAS FOUND THE HARD WAY. The first wiring called
        // `serviceVisibilityRequests()` on this stream, and it produced a
        // CUDA_ERROR_ILLEGAL_ADDRESS on Big.scene: a regenerating fault-in
        // reaches CsgEvaluator, whose one program buffer and one chunk list are
        // safe only because "every copy and every launch is on `stream`, and a
        // stream serialises" -- an argument that is per stream and that a fourth
        // concurrent driver breaks. See DensityPager::takeVisibilityRequests(),
        // which is where the requests go instead: to the streamer, which already
        // owns a stream and already pins for the tick.

        // The coarse arenas' clocks. No update() of its own: there is no encode
        // to poll, no debounce to advance and no store to write -- which is the
        // whole of what makes the coarse path smaller than the fine one.
        if (m_coarsePager) m_coarsePager->tick();

        // ...and each layer's own unpack cache, for the same reason: its arena
        // ranks eviction by heat, and a clock that never advances gives every
        // slot identical heat and degenerates the ranking to insertion order.
        if (m_compositor) m_compositor->tick();
    }

    void SimulationEngine::flushDensityToStore() {
        if (!m_densityPager || !m_cuda || !m_cuda->isAvailable()) return;

        // BLOCKS, and is meant to. With the bitstream as the save format,
        // quitting or reloading with density only in the arena loses whatever
        // the user sculpted since the last encode. flushAllDirty() skips
        // procedural chunks, so what this actually costs is proportional to what
        // was made rather than to how far anybody flew.
        m_densityPager->flushAllDirty(m_cuda->getMainStream());
    }

    bool SimulationEngine::setDensityBitstreamStore(svo::IBitstreamStore* store) {
        if (!m_densityPager) return false;

        // An encode reads a page and writes into the store it started against.
        // Swapping mid-flight would file those bytes under the new store or drop
        // them entirely, and the chunk would come back as never-authored.
        if (m_densityPager->encodeInFlight()) {
            LOG_ERROR("SimulationEngine: refusing to swap the bitstream store with an encode in "
                      "flight; the chunk being written would be filed nowhere.");
            return false;
        }

        // ══ THE DURABLE HALF ONLY, AND THE WARM CACHE STAYS ATTACHED ═══════════
        //
        // The pager's slot holds the tiered store for the session (see
        // initializeSvo). Re-pointing the whole slot here would drop the L2 cache
        // on every grid change and, worse, on shutdownWaterfall()'s detach -- at
        // which point banking is still ON and the bytes would land in a store that
        // keeps them forever. Null means "back to the pager's own host store",
        // which is the fallback the caller wants and not an empty store.
        if (m_densityStore) {
            m_densityStore->setDurableTier(store ? store : m_pagerOwnedStore);
            return true;
        }

        m_densityPager->setStore(store);
        return true;
    }

    bool SimulationEngine::initializeSvoRenderer(rhi::graphicsDevice*           device,
                                                  renderer::renderTargetManager* rtManager,
                                                  uint32_t maxTiles,
                                                  uint32_t maxShellVoxels,
                                                  uint32_t maxMcCells,
                                                  uint32_t maxTotalSmoothVertices,
                                                  const core::VoxelMemoryBudget& cacheBudget,
                                                  core::VoxelRenderMode initialRenderMode) {
        if (!m_voxelRenderer || !m_svoManager) {
            LOG_ERROR("SimulationEngine: call initializeSvo() before initializeSvoRenderer()");
            return false;
        }

        // [NEW] 1. Initialize the global MeshBuilder first.
        // [FIX] This used to be `maxShellVoxels / 256`, which sized the MeshBuilder's
        // per-cell scratch arrays at 256 entries. generateMesh() then clamped its input
        // to that (meshBuilder.cpp), so the smooth mesh silently processed at most 256
        // cells per LOD. Introduced in 96a9375 ("[draft] MC works, but with holes") and
        // never revisited — the divisor was the cause of those holes. The MeshBuilder
        // must be sized by the same budget as the MC cell buffer it consumes.
        m_meshBuilder = std::make_unique<svo::MeshBuilder>();
        if (!m_meshBuilder->initialize(m_cuda, maxMcCells)) {
            LOG_ERROR("SimulationEngine: MeshBuilder init failed");
            return false;
        }

        // [NEW] 2. Pass the MeshBuilder pointer into VoxelRenderManager
        if (!m_voxelRenderer->initialize(device, m_cuda, m_svoManager.get(), m_meshBuilder.get(), rtManager, maxTiles, maxShellVoxels, maxMcCells, maxTotalSmoothVertices,
                                         cacheBudget, initialRenderMode)) {
            LOG_ERROR("SimulationEngine: VoxelRenderManager init failed");
            return false;
        }

        // ── THE SPIKE VIEW'S WIRE ────────────────────────────────────────────
        //
        // Attached HERE and not at bringUpScout(), because the two ends come up
        // in different phases: the scout with density paging, the
        // renderTargetManager with the renderer. A refused attach is not fatal
        // -- attachTileBuffer() logs it and the view draws as unavailable.
        if (m_streamer && m_streamer->attachScoutTileBuffer(rtManager)) {
            svo::VoxelStreamer* streamer = m_streamer.get();
            m_voxelRenderer->setScoutTileSource(
                streamer->scoutTileBuffer(),
                [streamer](uint32_t& x, uint32_t& y) {
                    x = streamer->scoutTilesX();
                    y = streamer->scoutTilesY();
                });
        }

        // ⚠️ LABELLING ONLY, and the debug view is its only reader. The draw
        // lists must not depend on the layer registry -- see
        // VoxelMeshCache::CoarseDrawGrid::layers -- so this decides which chunks
        // are COLOURED as a baked layer's and changes nothing about which are
        // drawn. Connected here for the same reason the callback below is: this
        // is the one object that owns both ends.
        m_voxelRenderer->setVoxelLayers(m_voxelLayers.get());

        // Edits invalidate cached geometry. Connected HERE, in the one place
        // that owns both ends, rather than either party finding the other:
        // the modifier has no business knowing a renderer exists, and the
        // renderer cannot subscribe to a system it is not given.
        //
        // Set unconditionally. The renderer drops the call when its cache is
        // off, which keeps the "is the cache on" test in one place instead of
        // duplicating the flag here.
        if (m_rockSystem) {
            render::VoxelRenderManager* renderer = m_voxelRenderer.get();
            m_rockSystem->setChunksChangedCallback(
                [renderer](const std::vector<svo::ChunkRef>& chunks) {
                    renderer->invalidateCachedChunks(chunks);
                });
        }

        // ==================================================================
        // THE LAST TWO CONSUMERS OF THE ARENA, BOTH OF WHICH NEEDED A RENDERER
        // TO EXIST FIRST.
        //
        // The bake reads density it does not own, so it has to go through the
        // pager or it meshes whatever happens to be in a page. And the pager
        // needs to know what is on screen, which only the render side can say --
        // both directions of the same wire, connected here because this is the
        // one object that holds both ends. See voxelRenderManager.h's relay.
        // ==================================================================
        if (m_densityPager) {
            if (svo::VoxelBakePipeline* bake = m_voxelRenderer->bakePipeline()) {
                bake->setDensityPager(m_densityPager.get());

                // The coarse half of the same wire. Null leaves the bake on the
                // per-chunk cascades, which is what a dormant coarse pager
                // means everywhere else too.
                bake->setCoarsePager(m_coarsePager.get());
            }

            svo::DensityPager* pager = m_densityPager.get();
            m_voxelRenderer->setPageVisibilitySink(
                [pager](const uint32_t* macroIds, uint32_t count) {
                    pager->notePageVisibility(macroIds, count);
                });
        }
        return true;
    }

    // ===========================================================================
    // THE NUKE
    //
    // Three pieces of state describe the voxel world, and a wipe that leaves any
    // one of them standing is the bug it was written to fix:
    //
    //   the density pools + page table    SvoManager::clearAll()
    //   what was extracted from them      VoxelRenderManager::clearAll()
    //   who the CPU thinks put it there   RockModifierSystem::forgetPlacements()
    //
    // Order matters only in that the registry must be dropped before anything
    // asks it to restamp; the two GPU wipes are independent.
    //
    // SYNCHRONISATION
    //
    // Everything below writes memory that is either in a CUDA stream's queue or
    // mapped into D3D12 and referenced by a command list that may still be
    // executing. waitForVoxelWorkIdle() below is what makes both false first,
    // and it is not optional: zeroing an instance buffer that a live
    // ExecuteIndirect is reading is a race whose good outcome is a flicker and
    // whose bad one is a device removal.
    // ===========================================================================

    void SimulationEngine::waitForVoxelWorkIdle() {
        if (!m_cuda || !m_cuda->isAvailable()) return;

        // The whole context, not just the two streams this engine drives. The
        // voxeliser runs on a detached worker with its own view of the async
        // stream, and a page-clearing memset issued by allocPage() is queued
        // from wherever the caller happened to be.
        CUDA_CHECK(cuCtxSynchronize());
    }

    void SimulationEngine::clearVoxelWorld() {
        if (!m_cuda || !m_cuda->isAvailable()) return;

        waitForVoxelWorkIdle();

        CUstream stream = m_cuda->getMainStream();

        // Registry first, and without restoring: see forgetPlacements(). The
        // pools it would restore into are zeroed two lines below.
        //
        // The streamer goes with it. Every macro index it holds as "resident"
        // describes a page that is about to stop existing, and a retired index
        // still waiting out its reuse delay would be handed back into a free
        // list the wipe has already emptied -- so it would be given out twice.
        if (m_streamer)      m_streamer->reset();
        if (m_rockSystem)    m_rockSystem->forgetPlacements();

        // The arena describes which chunk is in which slot, and clearAll() below
        // is about to make every one of those statements false. Dropping the
        // residency without touching device memory is exactly what reset() is
        // for -- the SLOTS and their pages survive, because those belong to the
        // pager for the session and are what the world is about to be rebuilt
        // into.
        //
        // Safe to reset without draining encodes only because waitForVoxelWorkIdle()
        // above is a full cuCtxSynchronize: reset()'s contract says the caller
        // must have drained anything reading the slots it is declaring free.
        if (m_densityPager) m_densityPager->resetResidency();

        // ══ AND THE L2 CACHE, FOR THE SAME REASON ONE LINE UP ═════════════════
        //
        // ⚠️ THE WARM ENTRIES ARE KEYED BY MACRO INDEX, WHICH HAS JUST STOPPED
        // MEANING ANYTHING. resetResidency() drops the arena's statements about
        // which chunk is where; these are statements about which chunk's density
        // is which BYTES, and a wipe falsifies them just as completely. Left in
        // place, chunk 4,102 of the new world faults in and is served the old
        // world's chunk 4,102 -- a valid container, decoded perfectly, into the
        // wrong cell. That is the failure packetDecodePlan.h calls the silent one:
        // real geometry in the wrong place, with nothing reporting an error.
        //
        // ⚠️ THE WARM TIER ONLY, AND NOT THE DURABLE ONE. Cache bytes can always
        // be re-derived, so dropping them costs a CSG evaluation. Durable bytes
        // are somebody's save file; clearing them here would destroy work that a
        // wipe of the VOXEL POOLS has no business touching, and their tier's
        // lifecycle belongs to whoever attached it (EditorVoxelWorld flushes it
        // through to disk on the way past).
        //
        // ⚠️ THE SECTOR MIRROR GOES FIRST, AND ORDER MATTERS. clear() on the arena
        // drops the bytes; the sector store's occupancy mirror is a separate map
        // that would survive, and a mirror saying "sector 12 of LOD2 is here" over
        // a pool that no longer holds it makes every fault-in in that sector report
        // a drift error and come back as air. Its own clear() erases its keys from
        // the pool as well, which is redundant with the line below and is what
        // makes either order safe -- but only this order leaves no window.
        if (m_sectorStore)      m_sectorStore->clear();
        if (m_densityWarmCache) m_densityWarmCache->clear();

        // Same statement for the coarse cascades, and it is needed for the same
        // reason: every group index the coarse arenas hold describes a page
        // clearAll() is about to zero. Their slots and pages survive the wipe --
        // clearAll() deliberately does not rewind the coarse bump allocator.
        if (m_coarsePager) m_coarsePager->resetResidency();

        if (m_svoManager)    m_svoManager->clearAll(stream);
        if (m_voxelRenderer) m_voxelRenderer->clearAll(stream);

        // The memsets above are async. Returning before they land would let the
        // caller's very next act -- re-dispatching the scene's modifiers, which
        // is exactly what the editor does -- queue writes that the clear then
        // lands on top of, erasing the geometry the wipe was supposed to be
        // making room for.
        CUDA_CHECK(cuStreamSynchronize(stream));

        LOG_INFO("[SimulationEngine] Voxel world cleared.");
    }

    bool SimulationEngine::reconfigureVoxelWorld(const svo::SvoWorldConfig& config) {
        if (!m_cuda || !m_cuda->isAvailable() || !m_svoManager) return false;

        waitForVoxelWorkIdle();

        const uint32_t maxPages = m_svoManager->getMaxPages();

        // Torn down and rebuilt IN PLACE. The object's address is what
        // VoxelRenderManager, Voxelizer and RockModifierSystem all hold, and
        // every one of them was handed that pointer at initialisation -- so a
        // fresh unique_ptr here would leave three systems pointing at freed
        // storage. Only the memory behind it changes.
        m_svoManager->destroy();
        if (!m_svoManager->initialize(m_cuda, maxPages, config)) {
            LOG_ERROR("[SimulationEngine] SVO re-initialisation failed at grid {}x{}x{}; "
                      "the voxel world is now unusable.", config.gridX, config.gridY, config.gridZ);
            return false;
        }

        // Placements are footprints of macro indices into the grid that has just
        // been replaced, and the terrain was voxelised against its dimensions.
        // The streamer's resident set is the same kind of stale.
        if (m_streamer)   m_streamer->reset();
        if (m_rockSystem) m_rockSystem->forgetPlacements();
        if (m_voxelizer)  m_voxelizer->invalidateTerrainSource();

        // The render side survives a grid change -- its buffers are sized by the
        // instance and vertex budgets, not by the world -- but everything it has
        // extracted and everything it has cached about the table's topology
        // describes the old grid.
        if (m_voxelRenderer) {
            m_voxelRenderer->clearAll(m_cuda->getMainStream());
            CUDA_CHECK(cuStreamSynchronize(m_cuda->getMainStream()));
        }

        LOG_INFO("[SimulationEngine] Voxel world reconfigured to {}x{}x{} chunks over "
                 "[{}, {}] x [{}, {}] x [{}, {}] m.",
                 config.gridX, config.gridY, config.gridZ,
                 config.worldMin.x, config.worldMax.x,
                 config.worldMin.y, config.worldMax.y,
                 config.worldMin.z, config.worldMax.z);
        return true;
    }

    bool SimulationEngine::registerSyncFence(HANDLE fenceSharedHandle) {
        if (!m_cuda) return false;
        m_sharedFence = m_cuda->importDx12Fence(fenceSharedHandle);
        return m_sharedFence != nullptr;
    }

    void SimulationEngine::destroy() {
        // ==================================================================
        // NOTHING IS DESTROYED UNTIL THE DEVICE IS IDLE.
        //
        // Every object below frees memory that queued work may still be reading
        // or writing: the streamer's chunk list is the source of a stamp issued
        // last frame on its own low-priority stream, the pager's staging buffers
        // are the destination of an encode readback, and the SVO's pools are
        // what all of it points into. Freeing any of them early is an access
        // violation inside the driver with no stack and nothing pointing here.
        //
        // This used to be implicit -- the editor's shutdown happened to drain
        // the device on the way past -- and it stopped being true the moment the
        // pager started issuing work every frame from its own tick.
        // ==================================================================
        waitForVoxelWorkIdle();

        // ==================================================================
        // ⚠️ THE PAGER IS DESTROYED LAST OF THE FOUR, NOT FIRST.
        //
        // It reads as though it should go first: it holds pages out of the SVO
        // and captures the modifier system in its regenerator, so "drop the
        // thing with the most references" is the instinct. It is wrong, and the
        // stack it produces says so plainly:
        //
        //     VoxelRenderManager::destroy -> tearDownGeometryCache
        //       -> VoxelBakePipeline::destroy -> drain -> finish
        //         -> releaseResidency -> DensityPager::unpin
        //           -> DensityArena::slotOf -> ACCESS VIOLATION
        //
        // The bake's teardown DRAINS its in-flight jobs, and finishing a job
        // releases the residency pins it took -- through the pager. So the pager
        // has to outlive every one of its consumers, exactly like the SvoManager
        // it borrows pages from.
        //
        // The instinct was not baseless, though: the regenerator really does
        // capture m_rockSystem. That is dealt with directly by clearing it here
        // rather than by reordering around it, which also states the dependency
        // instead of leaving it implied by the order of four lines.
        //
        // ⚠️ AND IT ONLY SHOWED UP WITHOUT A DEBUGGER. Under cdb the shutdown
        // completed every time, because the debug heap does not immediately
        // recycle the arena's freed hash-map buckets. `cdb -hd` is what caught
        // it; a "crashes only in release, never under the debugger" teardown
        // bug should be assumed to be this shape.
        // ==================================================================
        if (m_densityPager) m_densityPager->setRegenerator(nullptr);

        // ...and the compositor goes with it, for the same reason and in the
        // same breath: the regenerator captured it, so it is unreachable the
        // instant the line above runs, and it holds the rock system that the
        // line below destroys. The layer registry outlives the compositor by
        // one statement because the compositor reads it while ticking.
        if (m_rockSystem) m_rockSystem->setCompositor(nullptr);
        if (m_compositor) { m_compositor->destroy(); m_compositor.reset(); }

        // ⚠️ THE RENDERER'S BORROWED POINTER GOES FIRST. It is destroyed two
        // statements below, and between here and there it would be holding a
        // registry that no longer exists -- which is only safe as long as
        // nothing in its teardown builds a draw list. That is true today and is
        // not a property worth depending on.
        if (m_voxelRenderer) m_voxelRenderer->setVoxelLayers(nullptr);
        m_voxelLayers.reset();

        // ...AND THE SPIKE VIEW'S WIRE GOES WITH IT, FOR A STRONGER REASON THAN
        // THE LINE ABOVE.
        //
        // The renderer borrows the scout's tile buffer as a raw pointer AND a
        // closure over the streamer. This teardown frees the streamer four
        // statements below, but ~SimulationEngine() is `= default`, so on any
        // path that never reaches shutdown() the members go in reverse
        // declaration order -- m_streamer (declared after m_voxelRenderer) goes
        // FIRST, and SvoScout::destroy() releases the persistent buffer while
        // the renderer is still holding its address.
        //
        // ⚠️ A NULL CHECK ON THE READ SIDE CANNOT CATCH THAT. The pointer is not
        // null after the release, it is dangling, and `if (!buffer)` reads a
        // freed allocation as a live one. Clearing the borrow at the source is
        // the only guard that works, which is why it is here and not in
        // DebugViewPass.
        if (m_voxelRenderer) m_voxelRenderer->setScoutTileSource(nullptr, nullptr);

        if (m_voxelRenderer) { m_voxelRenderer->destroy(); m_voxelRenderer.reset(); }

        // Before the voxeliser and the SVO: it holds a device buffer of its own
        // and borrows both of theirs.
        if (m_streamer)      { m_streamer->destroy();      m_streamer.reset(); }
        if (m_rockSystem)    { m_rockSystem->destroy();    m_rockSystem.reset(); }

        // ...and now, with nothing left that can call into it.
        //
        // The coarse pager goes here for exactly the reason the fine one does:
        // VoxelBakePipeline::drain() releases a coarse job's group pins through
        // it, so it has to outlive the render manager that owns the bake.
        if (m_coarsePager)   { m_coarsePager->destroy();   m_coarsePager.reset(); }
        if (m_densityPager)  { m_densityPager->destroy();  m_densityPager.reset(); }

        // AFTER the pager, and that ordering is load-bearing rather than tidy.
        // DensityPager::destroy() drives the in-flight encode to completion so its
        // bytes are not abandoned -- which means it WRITES THROUGH THIS STORE
        // during teardown. Freeing the store first is a use-after-free inside
        // pollEncode(), at shutdown, only when there was work in flight, which at
        // a normal shutdown there always is.
        //
        // The durable tier is not ours and has already been detached by whoever
        // owns it (EditorVoxelWorld::shutdownWaterfall), so this drops pointers
        // and a RAM budget and nothing else.
        // The sector store between the two, for the same reason: the pager writes
        // voxelized sectors through it during teardown, and it points at the pool
        // the line below releases.
        if (m_sectorStore)      { m_sectorStore->shutdown();      m_sectorStore.reset(); }
        if (m_densityStore)     { m_densityStore->shutdown();     m_densityStore.reset(); }
        if (m_densityWarmCache) { m_densityWarmCache->shutdown(); m_densityWarmCache.reset(); }
        m_sectorSpace.reset();
        m_pagerOwnedStore = nullptr;

        if (m_voxelizer)     { m_voxelizer->destroy();     m_voxelizer.reset(); }
        if (m_svoManager)    { m_svoManager->destroy();    m_svoManager.reset(); }

        if (m_sharedFence) {
            cuDestroyExternalSemaphore(m_sharedFence);
            m_sharedFence = nullptr;
        }
        if (m_extractDoneEvent) {
            cuEventDestroy(m_extractDoneEvent);
            m_extractDoneEvent = nullptr;
        }
        if (m_simDoneEvent) {
            cuEventDestroy(m_simDoneEvent);
            m_simDoneEvent = nullptr;
        }
        m_activeGraphs.clear();
        m_particlePool.destroy();
    }

    // ── Fence primitives ───────────────────────────────────────────────────────

    void SimulationEngine::waitOnSyncFence(uint64_t value, CUstream stream) {
        if (!m_sharedFence || value == 0) return;

        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waitParams = {};
        waitParams.params.fence.value = value;
        cuWaitExternalSemaphoresAsync(&m_sharedFence, &waitParams, 1, stream);
    }

    void SimulationEngine::signalSyncFence(uint64_t value, CUstream stream) {
        if (!m_sharedFence || value == 0) return;

        CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sigParams = {};
        sigParams.params.fence.value = value;
        cuSignalExternalSemaphoresAsync(&m_sharedFence, &sigParams, 1, stream);
    }

    void SimulationEngine::bridgeExtractionToMainStream() {
        if (!m_extractDoneEvent || !m_cuda) return;

        cuEventRecord(m_extractDoneEvent, m_cuda->getAsyncStream());
        cuStreamWaitEvent(m_cuda->getMainStream(), m_extractDoneEvent, 0);
    }

    // ── Voxel modifiers ────────────────────────────────────────────────────────

    // Every edit below orders itself after the streamer first.
    //
    // Both write the same pages, on different streams. An edit is synchronous
    // within its own frame, but a streaming tick issued LAST frame was never
    // waited on by anybody and can still be running when this one dispatches --
    // and the two interleaving inside one page is a chunk half stamped by the
    // gizmo and half by the streamer. The fence is device-side, so it costs
    // nothing when the streamer is idle, which is most of the time.
    void SimulationEngine::orderEditAfterStreaming(CUstream stream) {
        if (m_streamer) m_streamer->fenceAgainst(stream);
    }

    bool SimulationEngine::applyRockModifier(uint64_t key,
                                             const core::VoxelRockComponent& rock,
                                             const core::transform& xf) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        orderEditAfterStreaming(stream);
        if (!m_rockSystem->apply(key, rock, xf, stream)) return false;

        // The extraction pass reads these pools later in the same frame and does
        // not wait on anything this call queued, so the edit has to be complete
        // before we return. Interactive-rate work on a handful of chunks -- the
        // stall is the point, not a cost to be avoided.
        CUDA_CHECK(cuStreamSynchronize(stream));
        return true;
    }

    bool SimulationEngine::applySphereModifier(uint64_t key,
                                               const core::VoxelSphereComponent& sphere,
                                               const core::transform& xf) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        orderEditAfterStreaming(stream);
        if (!m_rockSystem->apply(key, sphere, xf, stream)) return false;

        // Synchronous for the same reason applyRockModifier() is -- see there.
        CUDA_CHECK(cuStreamSynchronize(stream));
        return true;
    }

    bool SimulationEngine::applyCaveModifier(uint64_t key,
                                             const core::VoxelCaveComponent& cave,
                                             const core::transform& xf) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        orderEditAfterStreaming(stream);
        if (!m_rockSystem->apply(key, cave, xf, stream)) return false;

        // Synchronous for the same reason applyRockModifier() is -- see there.
        // It matters slightly more here: a cave's apply() may have allocated
        // pages for chunks that had none, and the extraction pass later in this
        // frame reads the page table those allocations rewrote.
        CUDA_CHECK(cuStreamSynchronize(stream));
        return true;
    }

    bool SimulationEngine::removeRockModifier(uint64_t key) {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        orderEditAfterStreaming(stream);
        if (!m_rockSystem->remove(key, stream)) return false;

        CUDA_CHECK(cuStreamSynchronize(stream));
        return true;
    }

    bool SimulationEngine::clearAllRockModifiers() {
        if (!m_rockSystem || !m_cuda || !m_cuda->isAvailable()) return false;

        CUstream stream = m_cuda->getMainStream();
        orderEditAfterStreaming(stream);
        if (!m_rockSystem->clearAll(stream)) return false;

        CUDA_CHECK(cuStreamSynchronize(stream));
        return true;
    }

    bool SimulationEngine::applyRockModifier(const core::VoxelRockComponent& rock,
                                             const core::transform& xf) {
        return applyRockModifier(svo::kSingletonRockKey, rock, xf);
    }

    bool SimulationEngine::clearRockModifier() {
        return removeRockModifier(svo::kSingletonRockKey);
    }

    // ── Particle Graphs ────────────────────────────────────────────────────────

    ParticleSlice SimulationEngine::allocParticleSlice(uint32_t count) {
        return m_particlePool.alloc(count);
    }

    uint32_t SimulationEngine::createGraph(SimDataBundle bundle, const std::string& name) {
        uint32_t id;
        if (!m_freeGraphIds.empty()) {
            id = m_freeGraphIds.back();
            m_freeGraphIds.pop_back();
            m_activeGraphs[id] = std::make_unique<SimGraph>(name);
        } else {
            id = static_cast<uint32_t>(m_activeGraphs.size());
            m_activeGraphs.push_back(std::make_unique<SimGraph>(name));
        }
        m_activeGraphs[id]->initialize(m_cuda, bundle);
        return id;
    }

    SimGraph* SimulationEngine::getGraph(uint32_t id) {
        if (id < m_activeGraphs.size()) return m_activeGraphs[id].get();
        return nullptr;
    }

    void SimulationEngine::destroyGraph(uint32_t id) {
        if (id < m_activeGraphs.size() && m_activeGraphs[id]) {
            m_activeGraphs[id]->destroy();
            m_activeGraphs[id].reset();
            m_freeGraphIds.push_back(id);
            // The caller returns the slice via particlePool.free(simComp.data.particles)
        }
    }

    // ── Per-frame ──────────────────────────────────────────────────────────────

    void SimulationEngine::update(entt::registry& registry, float dt,
                                  uint64_t waitValue, uint64_t signalValue) {
        if (!m_cuda || !m_cuda->isAvailable()) return;


        core::CameraComponent mainCamera;
        bool hasMainCamera = false;
        auto camView = registry.view<core::CameraComponent>();
        for (auto entity : camView) {
            auto& camComp = camView.get<core::CameraComponent>(entity);
            if (camComp.isMain) {
                mainCamera = camComp;
                hasMainCamera = true;
                break;
            }
        }

        CUstream stream = m_cuda->getMainStream();

        // 1. Wait until DX12 releases the buffers (asynchronously on the GPU)
        if (m_sharedFence && waitValue > 0) {
            CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS waitParams = {};
            waitParams.params.fence.value = waitValue;
            cuWaitExternalSemaphoresAsync(&m_sharedFence, &waitParams, 1, stream);
            // Extraction writes into DX12-shared buffers on the async stream — it must wait for DX12 too.
            cuWaitExternalSemaphoresAsync(&m_sharedFence, &waitParams, 1, m_cuda->getAsyncStream());
        }

        // 2. Iterate over all particle systems (ECS)
        auto view = registry.view<scene::LagrangianSimulationComponent>();
        for (auto entity : view) {
            auto& simComp = view.get<scene::LagrangianSimulationComponent>(entity);
            if (simComp.graphId == 0xFFFFFFFF) continue;

            SimGraph* graph = getGraph(simComp.graphId);
            if (!graph) continue;

            if (!simComp.isGraphBaked) {
                graph->bake(dt);
                simComp.isGraphBaked = true;
            } else {
                // Hot parameter update (no re-baking)
                graph->updateRuntimeParams(dt);
            }

            graph->launch(stream);
        }

        // LOD selection strictly from the active main camera: extraction with a default
        // camera (position 0,0,0) would cull geometry against wrong distances.
        // No camera — keep the previous frame's data, overwrite nothing.
        if (g_voxelRendererEnabled.asBool() && m_voxelRenderer && hasMainCamera) {
            CUstream extractStream = m_cuda->getAsyncStream();

            // Bridge main → async: the sim graphs above write the voxel pools on the main stream,
            // extraction reads them on the async stream — order the read after the write.
            if (m_simDoneEvent) {
                cuEventRecord(m_simDoneEvent, stream);
                cuStreamWaitEvent(extractStream, m_simDoneEvent, 0);
            }

            m_voxelRenderer->extractRenderData(mainCamera.cam, extractStream);

            // Bridge async → main: the DX12 fence signal (below, on the main stream) must not
            // fire before extraction finishes writing the DX12-shared buffers.
            if (m_extractDoneEvent) {
                cuEventRecord(m_extractDoneEvent, extractStream);
                cuStreamWaitEvent(stream, m_extractDoneEvent, 0);
            }
        }

        // 3. Signal DX12 that the buffers are free
        if (m_sharedFence && signalValue > 0) {
            CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sigParams = {};
            sigParams.params.fence.value = signalValue;
            cuSignalExternalSemaphoresAsync(&m_sharedFence, &sigParams, 1, stream);
        }
    }

} // namespace compute
