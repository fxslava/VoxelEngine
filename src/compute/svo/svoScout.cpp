#include "compute/svo/svoScout.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoLayerTopology.h"

#include "compute/svo/coarsePageSpace.h"
#include "core/logger.h"
#include "core/pageIdFeedback.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace compute::svo {

    namespace {

        // ⚠️ MIRRORED FROM src/kernels/svo_scout.cu, FIELD FOR FIELD AND IN
        // ORDER. The kernel is compiled by nvcc and this file by cl.exe, so
        // there is no shared declaration to be had -- the same situation
        // svo_page_state.cuh is in. A field inserted on one side and not the
        // other does not fail to compile: it shifts every field after it, and
        // the symptom is a ray march reading a grid dimension as a pointer.
        //
        // The layout below is what nvcc gives the struct in the .cu: pointers on
        // 8-byte boundaries, then the uint32s, then the floats. Written here in
        // the same order rather than "tidied", because tidying it is exactly the
        // edit that breaks it silently.
        struct ScoutCascadeGpu {
            CUdeviceptr pageTable;
            CUdeviceptr pool;
            uint32_t    gridX, gridY, gridZ;
            uint32_t    pageDim;
            float       voxelX, voxelY, voxelZ;
            float       voxelMin;
        };

        struct ScoutParamsGpu {
            float ox, oy, oz;
            float fx, fy, fz;
            float rx, ry, rz;
            float ux, uy, uz;
            uint32_t tilesX, tilesY;
            float coneSlope;
            float tMin, tMax;
            float worldMinX, worldMinY, worldMinZ;
            float worldMaxX, worldMaxY, worldMaxZ;
            uint32_t cascadeCount;
            uint32_t maxSteps;
            uint32_t solidThreshold;
            uint32_t maxHolesPerRay;
        };

        // Arrays rather than pointers: KernelID's constructor takes
        // `const char (&)[N]` so that the path is hashed at compile time, and a
        // `const char*` does not bind to it.
        /// The persistent buffer's name, and the one the debug pass imports by.
        constexpr const char* kTileBufferName = "SvoScoutSpikeTiles";

        constexpr char kMarchKernel[] = "shaders/svo_scout.ptx|svo_scout_kernel";
        constexpr char kClearKernel[] = "shaders/svo_scout.ptx|svo_scout_clear_kernel";

        DirectX::XMFLOAT3 normalise(const DirectX::XMFLOAT3& v) {
            const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
            if (!(len > 1e-8f)) return { 0.0f, 0.0f, 1.0f };
            return { v.x / len, v.y / len, v.z / len };
        }

    } // namespace

    bool SvoScout::initialize(CudaManager* cuda, SvoManager* svo, const SvoScoutConfig& config) {
        if (!cuda || !svo) return false;

        m_cuda   = cuda;
        m_svo    = svo;
        m_config = config;
        m_stats  = SvoScoutStats{};
        m_slot   = 0;

        // Ahead of the first dispatch, so the JIT does not land inside the first
        // streaming tick -- which is the one tick where the world has nothing in
        // it and every millisecond of it is visible as a black frame.
        m_cuda->warmupCache({ kMarchKernel, kClearKernel });

        CUDA_CHECK(cuMemAlloc(&m_dCascades, sizeof(ScoutCascadeGpu) * SVO_MAX_LODS));
        CUDA_CHECK(cuMemsetD8(m_dCascades, 0, sizeof(ScoutCascadeGpu) * SVO_MAX_LODS));

        for (uint32_t slot = 0; slot < kSlots; ++slot) {
            CUDA_CHECK(cuMemAlloc(&m_dHashTable[slot], (size_t)kHashSlots * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&m_dOutList[slot],   (size_t)kOutListUints * sizeof(uint32_t)));

            CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_hostOutList[slot]),
                                      (size_t)kOutListUints * sizeof(uint32_t)));
            m_hostOutList[slot][0] = 0;

            // DISABLE_TIMING: nothing here reads an elapsed time, and a timing
            // event costs a synchronisation the driver would otherwise not need.
            CUDA_CHECK(cuEventCreate(&m_copyDone[slot], CU_EVENT_DISABLE_TIMING));
            m_slotInFlight[slot] = false;
        }

        LOG_INFO("[SvoScout] Ready: {} ray rows (one per 8x8 pixels at 1080p), up to {} steps "
                 "each, {} cascades, {} unique requests a tick.",
                 m_config.rayRows, m_config.maxSteps, SVO_MAX_LODS, kMaxUnique);
        return true;
    }

    // =======================================================================
    // THE SPIKE VIEW'S TILE BUFFER
    //
    // The same interop PingPongMeshCache uses for its vertex pool: a D3D12
    // structured buffer, its shared handle imported into CUDA, written by a
    // kernel and read by a pixel shader with no copy in either direction.
    //
    // Separate from initialize() because the two ends come up in different
    // phases -- the scout during density paging, the renderTargetManager with
    // the renderer -- which is the same reason setPageVisibilitySink() is wired
    // where it is rather than at construction.
    // =======================================================================
    bool SvoScout::attachTileBuffer(renderer::renderTargetManager* rtManager) {
        if (!m_cuda || !rtManager) return false;
        if (m_dTiles) return true;                    // idempotent

        const uint32_t rows = std::max(1u, m_config.rayRows);
        const uint32_t cols = static_cast<uint32_t>(
            std::lround(static_cast<double>(rows) * static_cast<double>(kMaxTileAspect)));

        m_tileCapacity = rows * cols;

        renderer::bufferDesc desc =
            renderer::bufferDesc::structured(m_tileCapacity, sizeof(uint32_t), true, true);

        m_dxTiles = rtManager->getPersistentBuffer(desc, kTileBufferName);
        if (!m_dxTiles) {
            LOG_WARN("[SvoScout] The Spike view's tile buffer ({} KiB) was refused; the march "
                     "runs unchanged and the view draws as unavailable.",
                     (m_tileCapacity * sizeof(uint32_t)) / 1024);
            m_tileCapacity = 0;
            return false;
        }

        m_dTiles = m_cuda->importDx12Buffer(m_dxTiles->getSharedHandle(),
                                            static_cast<size_t>(m_tileCapacity) * sizeof(uint32_t),
                                            &m_tilesExtMem);
        if (!m_dTiles) {
            LOG_WARN("[SvoScout] CUDA declined the Spike tile buffer; the march runs unchanged.");
            rtManager->releasePersistentBuffer(kTileBufferName);
            m_dxTiles = nullptr;
            m_tileCapacity = 0;
            return false;
        }

        m_rtManager = rtManager;

        LOG_INFO("[SvoScout] Spike tile buffer attached: {} tiles ({:.0f} KiB), shared with D3D12 "
                 "-- the march now records what every ray found.",
                 m_tileCapacity, (m_tileCapacity * sizeof(uint32_t)) / 1024.0);
        return true;
    }

    bool SvoScout::readbackTiles(std::vector<uint32_t>& out,
                                 uint32_t& outTilesX, uint32_t& outTilesY) const {
        out.clear();
        outTilesX = outTilesY = 0;

        if (!m_dTiles || m_tilesX == 0 || m_tilesY == 0) return false;

        const size_t count = static_cast<size_t>(m_tilesX) * m_tilesY;
        if (count > m_tileCapacity) return false;

        // Synchronous on purpose: the caller is a diagnostic dump and wants the
        // completed march, not whatever is half-written on the streaming stream.
        if (cuCtxSynchronize() != CUDA_SUCCESS) return false;

        out.resize(count);
        if (cuMemcpyDtoH(out.data(), m_dTiles, count * sizeof(uint32_t)) != CUDA_SUCCESS) {
            out.clear();
            return false;
        }

        outTilesX = m_tilesX;
        outTilesY = m_tilesY;
        return true;
    }

    void SvoScout::destroy() {
        if (m_tilesExtMem) { cuDestroyExternalMemory(m_tilesExtMem); m_tilesExtMem = nullptr; }
        m_dTiles = 0;
        if (m_dxTiles && m_rtManager) m_rtManager->releasePersistentBuffer(kTileBufferName);
        m_dxTiles = nullptr;
        m_rtManager = nullptr;
        m_tileCapacity = 0;
        m_tilesX = m_tilesY = 0;

        for (uint32_t slot = 0; slot < kSlots; ++slot) {
            if (m_copyDone[slot])    { cuEventDestroy(m_copyDone[slot]);    m_copyDone[slot] = nullptr; }
            if (m_hostOutList[slot]) { cuMemFreeHost(m_hostOutList[slot]);  m_hostOutList[slot] = nullptr; }
            if (m_dOutList[slot])    { cuMemFree(m_dOutList[slot]);         m_dOutList[slot] = 0; }
            if (m_dHashTable[slot])  { cuMemFree(m_dHashTable[slot]);       m_dHashTable[slot] = 0; }
            m_slotInFlight[slot] = false;
        }
        if (m_dCascades) { cuMemFree(m_dCascades); m_dCascades = 0; }

        m_fine.clear();
        m_coarse.clear();
        m_cuda = nullptr;
        m_svo  = nullptr;
    }

    // =======================================================================
    // ONE TICK: HARVEST THE OLD SLOT, THEN MARCH INTO THE NEW ONE
    //
    // In that order, and it is not a preference. Harvesting first means the slot
    // this tick is about to overwrite is the one that was read LAST tick, so a
    // dispatch never lands in a buffer whose copy is still in flight -- with two
    // slots and one dispatch per tick, alternating is what makes that true
    // without a fence.
    // =======================================================================
    void SvoScout::update(const ScoutView& view, CUstream stream) {
        if (!isReady()) return;

        const uint32_t previous = (m_slot + kSlots - 1u) % kSlots;
        harvest(previous);

        if (!view.valid()) return;
        dispatch(view, m_slot, stream);

        m_slot = (m_slot + 1u) % kSlots;
    }

    void SvoScout::harvest(uint32_t slot) {
        if (!m_slotInFlight[slot]) return;

        // ⚠️ QUERY, NEVER SYNCHRONISE. The whole reason for the second slot is
        // that this tick must not wait on last tick's copy. A copy that has not
        // landed is simply left for the next tick, which is one more tick of
        // staleness on a request for a page that was missing two ticks ago and
        // is therefore still missing.
        if (cuEventQuery(m_copyDone[slot]) != CUDA_SUCCESS) return;

        m_slotInFlight[slot] = false;

        const uint32_t* list = m_hostOutList[slot];
        const uint32_t reported = list[0];
        const uint32_t taken = std::min(reported, kMaxUnique);

        if (reported > kMaxUnique) ++m_stats.overflowed;

        m_stats.lastFound = taken;
        m_stats.requestsFound += taken;
        for (uint32_t& n : m_stats.foundByLod) n = 0;

        // ⚠️ APPENDED, NOT ASSIGNED. A tick whose requests were not fully served
        // still holds the remainder (see takeFineRequests), and throwing that
        // away would make a saturated scout re-derive the same backlog every
        // tick and serve only the head of it. The queues are bounded by the
        // dedup below, which is what stops the append growing without limit.
        //
        // ⚠️ THE DEDUP IS A SET SCOPED TO THIS HARVEST, and both halves of
        // that matter. A SET because rule 3 makes duplicates the common case
        // rather than the exception -- ancestors are shared, so the linear scan
        // this replaces would walk the whole list on almost every insert. SCOPED
        // TO THIS HARVEST because a page requested two ticks ago and evicted
        // since has to be requestable again; a set that remembered across ticks
        // would silently make that hole permanent.
        m_harvestSeen.clear();

        for (uint32_t i = 0; i < taken; ++i) {
            const uint32_t packed = list[1u + i];
            if (!core::pageIdIsValid(packed)) continue;

            const uint32_t lod   = core::pageIdLod(packed);
            const uint32_t index = core::pageIdChunk(packed);
            if (lod >= SVO_MAX_LODS) continue;

            ++m_stats.foundByLod[lod];

            if (!m_harvestSeen.insert(packed).second) continue;

            // ══ THE SPLIT, MADE ONCE AND HERE ═══════════════════════════════
            //
            // Cascade 0's index is a MACRO CHUNK and everything deeper is a
            // GROUP into that cascade's own table. See this file's header for
            // the table of what differs; the short version is that feeding one
            // to the machinery that expects the other holds an unrelated region
            // of the world resident, silently.
            if (lod == 0) m_fine.push_back(index);
            else          m_coarse.push_back({ lod, index });

            // ══════════════════ RULE 3 ══════════════════
            //
            // ...and the same request's PARENTS, at every cascade above it.
            //
            // ⚠️ HERE AND NOT AT THE CONSUMER, because the consumers are two
            // (the streamer serves cascade 0, the bake serves the rest) and the
            // guarantee has to hold across both. A parent queued by one and not
            // the other is a fallback chain with a gap exactly where the two
            // populations meet, which is the middle distance -- the part of the
            // screen with the most chunks in it.
            //
            // Placed after the push so the ancestor set is derived from a
            // request that was actually accepted; expanding a duplicate would
            // re-derive parents that are already in m_harvestSeen and cost the
            // walk for nothing.
            if (m_config.hierarchyGuarantee) addAncestors(lod, index);
        }

        // A carried-over queue plus a fresh readback can hold the same page
        // twice -- the device dedup only ever saw one dispatch. Bounding both
        // queues at the list size is what keeps that from compounding across
        // ticks: past it the oldest entries go, because the newest ones are the
        // ones the camera is looking at NOW.
        if (m_fine.size() > kMaxUnique) {
            m_fine.erase(m_fine.begin(), m_fine.end() - kMaxUnique);
        }
        if (m_coarse.size() > kMaxUnique) {
            m_coarse.erase(m_coarse.begin(), m_coarse.end() - kMaxUnique);
        }
    }

    void SvoScout::dispatch(const ScoutView& view, uint32_t slot, CUstream stream) {
        const SvoWorldConfig world = m_svo->getWorldConfig();

        const float baseX = world.getVoxelSizeX();
        const float baseY = world.getVoxelSizeY();
        const float baseZ = world.getVoxelSizeZ();
        if (!(baseX > 0.0f) || !(baseY > 0.0f) || !(baseZ > 0.0f)) return;

        // ── The cascade table, rebuilt every tick ────────────────────────────
        //
        // Unconditionally rather than when something moved: it is 11 entries of
        // 48 bytes, and the alternative is tracking every event that could
        // change a pool pointer -- a cascade brought up, a world cleared, a
        // pool reallocated by a settings change. A stale pointer here is a read
        // of freed device memory, which is not a class of bug worth saving 500
        // bytes of PCIe traffic a tick for.
        ScoutCascadeGpu cascades[SVO_MAX_LODS] = {};
        uint32_t live = 0;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const SvoManager::LodSampling s = m_svo->samplingFor(lod);
            if (s.pageTable == 0 || s.pool == 0 || s.dim == 0) continue;

            // ══ ⚠️ A DORMANT COARSE CASCADE IS NOT A CASCADE THIS MAY MARCH ══
            //
            // samplingFor() answers for cascades 1 and 2 even when no coarse
            // pool was brought up: it hands back the LEGACY per-chunk mip
            // layout, which is a 16^3 or 8^3 page indexed by THE SAME SHARED
            // CHUNK TABLE cascade 0 uses. That is a second VIEW of cascade 0,
            // not a cascade of its own -- there is nothing separately pageable
            // behind it and nothing a request for it could mean.
            //
            // Marching it is actively wrong, and the way it is wrong is silent.
            // The cone widens monotonically, so once a ray reaches the distance
            // at which a legacy cascade is the ideal LOD it reads THAT table
            // from then on -- and that table reports the FINE chunk's state.
            // With coarse cascade 1 up and cascade 2 dormant, a ray would cross
            // from "cascade 1 says COMPRESSED, ask for it" to "cascade 2's view
            // of the chunk table says EMPTY, skip" at a fixed distance, and
            // everything past that distance would silently stop being requested.
            //
            // Measured: with a compressed band 512 m out and the camera at
            // 300 m, every ray flipped to cascade 2 at t=256 and the band was
            // never reported at all -- while the same band WAS reported from
            // 400 m, where the ray reached it before the flip. A residency
            // horizon that moves with the camera and has no counter attached
            // to it.
            //
            // `coarse` is exactly the question "does this cascade have a page
            // table of its own", which is exactly the question that matters.
            if (lod > 0 && !s.coarse) continue;

            ScoutCascadeGpu& c = cascades[lod];
            c.pageTable = s.pageTable;
            c.pool      = s.pool;
            c.gridX     = s.gridX;
            c.gridY     = s.gridY;
            c.gridZ     = s.gridZ;
            c.pageDim   = s.dim;

            // A cascade's voxel is 2^lod base voxels across, at EVERY cascade
            // and in both layouts -- a legacy LOD1 mip page is 16^3 over the
            // same 32-voxel chunk, and a coarse LOD1 page is 32^3 over a 2x2x2
            // group. The two spellings agree, which is what
            // coarsePageSpace.h's "the global voxel grid does not change"
            // paragraph is about, and it is why one line covers both.
            const float span = static_cast<float>(coarseGroupSpan(lod));
            c.voxelX = baseX * span;
            c.voxelY = baseY * span;
            c.voxelZ = baseZ * span;
            c.voxelMin = std::min(c.voxelX, std::min(c.voxelY, c.voxelZ));

            live = lod + 1;   // the highest live cascade, so the march can stop there
        }

        static_assert(sizeof(ScoutCascadeGpu) == 48, "device ScoutCascade in svo_scout.cu must agree");
        static_assert(sizeof(ScoutParamsGpu) == 108, "device ScoutParams in svo_scout.cu must agree");

        if (live == 0) return;   // nothing brought up; nothing to scout

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dCascades, cascades,
                                     sizeof(ScoutCascadeGpu) * live, stream));

        // ── The rays ─────────────────────────────────────────────────────────
        //
        // A fixed grid whose aspect follows the camera's, so a wide view casts
        // wide rather than casting the same square and squashing it -- see
        // SvoScoutConfig::rayRows for why the COUNT does not follow the window.
        const uint32_t tilesY = std::max(1u, m_config.rayRows);

        // ⚠️ THE ASPECT IS CLAMPED, AND IT IS NOT DEFENSIVE PADDING. A docked
        // viewport is a real window whose ratio the user can drag to anything:
        // measured on `Big.scene` headless, the editor's scene target settled at
        // an aspect of ~0.06, which turned a 240x135 ray grid into 8x135 -- the
        // scout quietly went from 32,400 rays to 1,080 and its coverage of the
        // world went with it.
        //
        // That is a RESIDENCY POLICY collapsing because of a window shape, with
        // no counter that reads as an error: the rays it still casts all work,
        // there are simply far fewer of them, so the far field stops being asked
        // for and the picture degrades somewhere nobody is looking at the ray
        // count. The bounds are generous (a 4:1 letterbox either way) and exist
        // to stop the degenerate case, not to second-guess the caller.
        const double aspect = std::clamp(static_cast<double>(view.aspect), 0.25, 4.0);
        const uint32_t tilesX = std::max(1u, static_cast<uint32_t>(
            std::lround(static_cast<double>(tilesY) * aspect)));

        const DirectX::XMFLOAT3 fwd   = normalise(view.forward);
        const DirectX::XMFLOAT3 right = normalise(view.right);
        const DirectX::XMFLOAT3 up    = normalise(view.up);

        const float tanY = std::tan(view.fovY * 0.5f);
        const float tanX = tanY * view.aspect;

        ScoutParamsGpu p{};
        p.ox = view.eye.x; p.oy = view.eye.y; p.oz = view.eye.z;
        p.fx = fwd.x;   p.fy = fwd.y;   p.fz = fwd.z;
        p.rx = right.x * tanX; p.ry = right.y * tanX; p.rz = right.z * tanX;
        p.ux = up.x    * tanY; p.uy = up.y    * tanY; p.uz = up.z    * tanY;

        p.tilesX = tilesX;
        p.tilesY = tilesY;

        // ══ THE CONE'S GROWTH RATE, WHICH IS WHAT PICKS THE CASCADE ══════════
        //
        // One TILE subtends 2*tan(fovY/2) / tilesY radians vertically, so its
        // footprint at distance t is that times t. Derived from the tile count
        // rather than from the pixel count on purpose: the ray stands for the
        // whole tile, so asking for detail finer than a tile is asking for
        // residency no ray will ever look at.
        p.coneSlope = (2.0f * tanY) / static_cast<float>(tilesY);

        p.tMin = std::max(view.nearZ, 0.0f);

        // Zero means "the world's diagonal", which is the honest default: the
        // deep cascades exist so that the far corner of the world can be asked
        // for, and a caller who has not thought about the distance should get
        // the whole of it rather than the camera's far plane.
        const float dx = world.getSizeX(), dy = world.getSizeY(), dz = world.getSizeZ();
        const float diagonal = std::sqrt(dx * dx + dy * dy + dz * dz);
        p.tMax = (view.scoutDistance > 0.0f) ? view.scoutDistance : diagonal;
        if (p.tMax <= p.tMin) return;

        p.worldMinX = world.worldMin.x; p.worldMinY = world.worldMin.y; p.worldMinZ = world.worldMin.z;
        p.worldMaxX = world.worldMax.x; p.worldMaxY = world.worldMax.y; p.worldMaxZ = world.worldMax.z;

        p.cascadeCount   = live;
        p.maxSteps       = std::max(1u, m_config.maxSteps);
        p.solidThreshold = m_config.solidThreshold;
        p.maxHolesPerRay = std::max(1u, m_config.maxHolesPerRay);

        // Clear, march, copy, record -- all on one stream, so the copy cannot
        // read a list the march has not finished writing and the event cannot
        // fire before the copy.
        m_cuda->launchKernel(kClearKernel,
                             (kHashSlots + 63u) / 64u, 1, 1, 64, 1, 1, stream,
                             m_dHashTable[slot], m_dOutList[slot]);

        // Null when nothing attached a buffer, and null again if a grid somehow
        // outgrew the allocation -- the march then skips the record entirely
        // rather than writing past the end of a buffer D3D12 is about to read.
        // The clamp above bounds tilesX at 4 * tilesY, which is what
        // kMaxTileAspect sized this for, so the second case is unreachable
        // rather than merely unlikely; it is checked because "unreachable" is
        // one aspect-clamp edit away from being false.
        const CUdeviceptr tiles =
            (m_dTiles && tilesX * tilesY <= m_tileCapacity) ? m_dTiles : 0;

        m_cuda->launchKernel(kMarchKernel,
                             (tilesX + 7u) / 8u, (tilesY + 7u) / 8u, 1, 8, 8, 1, stream,
                             p, m_dCascades, m_dHashTable[slot], m_dOutList[slot], tiles);

        // The grid the view has to index by. Published only when the march
        // actually recorded into it, so a refused attach leaves these zero and
        // the shader reads that as "the pass did not run".
        m_tilesX = tiles ? tilesX : 0;
        m_tilesY = tiles ? tilesY : 0;

        CUDA_CHECK(cuMemcpyDtoHAsync(m_hostOutList[slot], m_dOutList[slot],
                                     (size_t)kOutListUints * sizeof(uint32_t), stream));
        CUDA_CHECK(cuEventRecord(m_copyDone[slot], stream));

        m_slotInFlight[slot] = true;
        ++m_stats.dispatches;
        m_stats.rays = tilesX * tilesY;
    }

    // ══════════════════ RULE 3: THE HIERARCHY GUARANTEE ══════════════════
    //
    // One request in, every ancestor of it out. See SvoScoutConfig::
    // hierarchyGuarantee for why rule 4's fallback is a hole without this, and
    // svoLayerTopology.h for why the walk itself lives over there -- the
    // renderer walks the SAME chain UPWARD looking for a parent to draw, and if
    // the two disagreed about which group a chunk belongs to it would look for
    // a parent nobody was ever asked to produce.
    void SvoScout::addAncestors(uint32_t lod, uint32_t index) {
        const uint32_t gridX = m_svo->getGridX();
        const uint32_t gridY = m_svo->getGridY();
        const uint32_t gridZ = m_svo->getGridZ();
        if (gridX == 0 || gridY == 0 || gridZ == 0) return;

        // ⚠️ THE ANCHOR CHUNK, WHICH IS THE ONLY THING THE TWO CASES SHARE.
        // A cascade-0 request already names a chunk. A coarse one names a GROUP,
        // and a group index means nothing to the cascade above it -- LOD2 group
        // 5 is not LOD3 group 5. Converting through the anchor puts both cases
        // in chunk space, which is the one space every cascade can be derived
        // from, and is exactly the conversion coarsePageSpace.h exists to keep
        // in one place.
        int32_t cx = 0, cy = 0, cz = 0;

        if (lod == 0) {
            const uint32_t layer = gridX * gridZ;
            if (layer == 0 || index >= layer * gridY) return;
            cy = static_cast<int32_t>(index / layer);
            const uint32_t rem = index % layer;
            cz = static_cast<int32_t>(rem / gridX);
            cx = static_cast<int32_t>(rem % gridX);
        } else {
            const GroupAnchor anchor = coarseGroupAnchor(index, lod, gridX, gridY, gridZ);
            if (!anchor.valid) return;
            cx = anchor.cx; cy = anchor.cy; cz = anchor.cz;
        }

        m_ancestors.clear();
        expandAncestors(cx, cy, cz, lod, SVO_MAX_LODS, gridX, gridY, gridZ, m_ancestors);

        for (const AncestorRequest& parent : m_ancestors) {
            // ⚠️ A DORMANT CASCADE IS NOT AN ANCESTOR. expandAncestors() is pure
            // arithmetic over the grid and answers for every cascade the world
            // COULD have; a build with three cascades up has no table behind the
            // rest, so queueing one is a request nothing can serve -- and an
            // unservable request is not merely wasted, it is permanent, because
            // the next march derives it again from the same geometry.
            if (!m_svo->coarseCascadeReady(parent.lod)) continue;

            const uint32_t packed = core::packPageId(parent.groupIndex, parent.lod);
            if (!m_harvestSeen.insert(packed).second) continue;

            m_coarse.push_back({ parent.lod, parent.groupIndex });
            ++m_stats.ancestorsAdded;
        }
    }

    uint32_t SvoScout::takeFineRequests(std::vector<uint32_t>& out) {
        out.clear();
        if (m_fine.empty() || m_config.maxFineRequestsPerTick == 0) return 0;

        const uint32_t take = std::min<uint32_t>(m_config.maxFineRequestsPerTick,
                                                 static_cast<uint32_t>(m_fine.size()));
        out.assign(m_fine.begin(), m_fine.begin() + take);
        m_fine.erase(m_fine.begin(), m_fine.begin() + take);

        m_stats.fineServed += take;
        return take;
    }

    uint32_t SvoScout::takeCoarseRequests(std::vector<CoarseRequest>& out) {
        out.clear();
        if (m_coarse.empty() || m_config.maxCoarseRequestsPerTick == 0) return 0;

        const uint32_t take = std::min<uint32_t>(m_config.maxCoarseRequestsPerTick,
                                                 static_cast<uint32_t>(m_coarse.size()));
        out.assign(m_coarse.begin(), m_coarse.begin() + take);
        m_coarse.erase(m_coarse.begin(), m_coarse.begin() + take);

        m_stats.coarseServed += take;
        return take;
    }

} // namespace compute::svo
