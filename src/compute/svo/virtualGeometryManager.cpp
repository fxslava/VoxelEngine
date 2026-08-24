#include "compute/svo/virtualGeometryManager.h"

#include "compute/cuda/cudaAlgorithm.h"
#include "compute/svo/mcContracts.h"
#include "core/logger.h"
#include "core/pageIdFeedback.h"

#include <algorithm>
#include <chrono>

namespace compute::svo {
    namespace {
        constexpr uint32_t kCellArgsWords = 4;

        constexpr uint32_t kSeedVerticesPerMesh = 4096;

        constexpr uint32_t kFreeSlotHeadroomPercent = 90;
    }

    bool VirtualGeometryManager::meshEnabled() const {
        return m_ping != nullptr && m_ping->isReady();
    }

    void VirtualGeometryManager::allocateBatchBuffers() {
        const uint32_t entries = std::max(1u, m_config.maxChunksPerBatch);

        CUDA_CHECK(cuEventCreate(&m_estimateDone, CU_EVENT_DISABLE_TIMING));
        CUDA_CHECK(cuEventCreate(&m_frameDone,    CU_EVENT_DISABLE_TIMING));

        if (!meshEnabled()) return;

        CUDA_CHECK(cuMemAlloc(&m_dRequests, (size_t)entries * sizeof(McChunkRequest)));
        CUDA_CHECK(cuMemAlloc(&m_dCells,    (size_t)entries * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dVertices, (size_t)entries * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dCellArgs, (size_t)entries * kCellArgsWords * sizeof(uint32_t)));
        CUDA_CHECK(cuMemAlloc(&m_dCellList, (size_t)m_config.maxCellsPerChunk * sizeof(uint64_t)));

        m_hostCells.assign(entries, 0u);
        m_hostVertices.assign(entries, 0u);
    }

    void VirtualGeometryManager::freeBatchBuffers() {
        for (CUdeviceptr* p : { &m_dRequests, &m_dCells, &m_dVertices, &m_dCellArgs, &m_dCellList }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }
        if (m_estimateDone) { cuEventDestroy(m_estimateDone); m_estimateDone = nullptr; }
        if (m_frameDone)    { cuEventDestroy(m_frameDone);    m_frameDone    = nullptr; }
    }

    void VirtualGeometryManager::fenceInto(CUstream consumer) {
        if (!m_stream || !m_frameDone || !consumer || consumer == m_stream) return;

        CUDA_CHECK(cuEventRecord(m_frameDone, m_stream));
        CUDA_CHECK(cuStreamWaitEvent(consumer, m_frameDone, 0));
    }

    void VirtualGeometryManager::warnIfArenaCannotFeedTheBatch() const {
        if (!m_pager) return;

        const uint32_t perChunk = 11u;
        const uint32_t worst    = m_config.maxChunksPerBatch * perChunk;
        const uint32_t slots    = m_pager->arena().config().slotCount;

        if (slots < worst) {
            LOG_WARN("[VirtualGeometry] A {}-chunk batch can read {} density chunks ({} per chunk) "
                     "against {} arena slots. Additions past the arena's capacity are DEFERRED to "
                     "the next frame, not lost -- but raising maxChunksPerBatch buys no throughput "
                     "until densityArenaSlots rises with it.",
                     m_config.maxChunksPerBatch, worst, perChunk, slots);
        }
    }

    bool VirtualGeometryManager::initialize(CudaManager* cuda, SvoManager* svo,
                                            render::PingPongMeshCache* cache,
                                            render::MeshResolution* resolution,
                                            const VirtualGeometryConfig& config) {
        if (!cuda || !svo || !cache || !resolution) return false;

        m_cuda       = cuda;
        m_svo        = svo;
        m_ping       = cache;
        m_resolution = resolution;
        m_config     = config;

        m_gridX = svo->getGridX();
        m_gridY = svo->getGridY();
        m_gridZ = svo->getGridZ();

        m_residencyScratch.reserve(11);

        VistaConfig vistaConfig;
        vistaConfig.halfExtentUnits = kVistaHalfExtentUnits;
        vistaConfig.lodMask     = m_liveLodMask;
        m_vista.initialize(svo->getWorldConfig(), vistaConfig);

        m_vistaRender.configure(m_gridX, m_gridY, m_gridZ);

        // The same set the two pulls filter against. A unit in it has been meshed and
        // measured empty, which is a covered unit rather than a missing one -- without
        // this the traversal asks for air on every frame and never stops.
        m_vistaRender.setKnownEmpty([this](uint32_t lod, uint32_t unitIdx) {
            const GroupAnchor anchor = coarseGroupAnchor(unitIdx, lod, m_gridX, m_gridY, m_gridZ);
            if (!anchor.valid) return false;

            return m_emptyPairs.count(makePageKey(anchor.cx, anchor.cy, anchor.cz, lod)) != 0;
        });

        refreshSampling();

        if (!meshEnabled()) {
            LOG_ERROR("[VirtualGeometry] The store has no capacity; there is nothing to mesh into.");
            return false;
        }

        if (!m_mesher.initialize(cuda, m_config.maxCellsPerChunk)) {
            LOG_ERROR("[VirtualGeometry] MeshBuilder init failed");
            return false;
        }

        int lowest = 0, highest = 0;
        if (cuCtxGetStreamPriorityRange(&lowest, &highest) == CUDA_SUCCESS) {
            CUDA_CHECK(cuStreamCreateWithPriority(&m_stream, CU_STREAM_NON_BLOCKING, lowest));
        } else {
            CUDA_CHECK(cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING));
        }

        allocateBatchBuffers();

        m_cuda->warmupCache({
            "shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
            "shaders/render.ptx|extract_mc_cells_lod_kernel",
            "shaders/mc.ptx|mc_shell_count_kernel",
            "shaders/mc.ptx|mc_shell_generate_kernel"
        });

        LOG_INFO("[VirtualGeometry] Ready: one batch of up to {} chunk-LOD pairs per frame, "
                 "{} vertices per buffer, LOD mask wanted 0x{:X}, live 0x{:X}",
                 m_config.maxChunksPerBatch, m_ping->capacityVertices(),
                 m_config.lodMask, m_liveLodMask);

        warnIfArenaCannotFeedTheBatch();
        return true;
    }

    void VirtualGeometryManager::destroy() {
        if (!m_cuda) return;

        if (m_stream) cuStreamSynchronize(m_stream);
        freeBatchBuffers();

        if (m_stream) { cuStreamDestroy(m_stream); m_stream = nullptr; }
        m_mesher.destroy();

        m_emptyPairs.clear();
        m_needed.clear();
        m_batch.clear();
        m_frame.reset();

        m_pager = nullptr;
        m_cuda  = nullptr;
    }

    void VirtualGeometryManager::refreshSampling() {
        m_liveLodMask = 0;

        if (m_svo) m_svo->refreshParentChains(m_stream);

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_sampling[lod] = m_svo ? m_svo->samplingFor(lod) : SvoManager::LodSampling{};

            if ((m_config.lodMask & (1u << lod)) == 0) continue;
            if (m_sampling[lod].pool == 0 || m_sampling[lod].dim == 0) continue;

            m_liveLodMask |= (1u << lod);
        }

        m_vista.setLiveLodMask(m_liveLodMask);
        if (m_hasViewer) m_vista.update(m_viewerX, m_viewerY, m_viewerZ);
    }

    float VirtualGeometryManager::distSqTo(uint32_t cx, uint32_t cy, uint32_t cz) const {
        if (!m_hasViewer || !m_svo) return 0.0f;

        const SvoWorldConfig config = m_svo->getWorldConfig();
        const float sizeX = config.getVoxelSizeX() * SVO_PAGE_DIM;
        const float sizeY = config.getVoxelSizeY() * SVO_PAGE_DIM;
        const float sizeZ = config.getVoxelSizeZ() * SVO_PAGE_DIM;

        const float dx = config.worldMin.x + (cx + 0.5f) * sizeX - m_viewerX;
        const float dy = config.worldMin.y + (cy + 0.5f) * sizeY - m_viewerY;
        const float dz = config.worldMin.z + (cz + 0.5f) * sizeZ - m_viewerZ;
        return dx * dx + dy * dy + dz * dz;
    }

    void VirtualGeometryManager::submitVisible(const uint32_t* packedPageIds, uint32_t count) {
        m_visibleScratch.clear();
        if (!packedPageIds || !m_svo) return;

        m_visibleScratch.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t packed = packedPageIds[i];
            if (!core::pageIdIsValid(packed)) continue;

            const uint32_t lod   = core::pageIdLod(packed);
            const uint32_t index = core::pageIdChunk(packed);
            if (lod >= SVO_MAX_LODS) continue;

            uint32_t macroIdx = index;
            if (lod != 0 && m_sampling[lod].coarse) {
                const GroupAnchor anchor = coarseGroupAnchor(index, lod, m_gridX, m_gridY, m_gridZ);
                if (!anchor.valid) continue;
                macroIdx = macroIndex(anchor.cx, anchor.cy, anchor.cz);
            }

            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (macroIdx >= cells) continue;

            m_visibleScratch.push_back({ macroIdx, lod });
        }
    }

    void VirtualGeometryManager::forgetEmptyPairs(uint32_t macroIdx) {
        if (m_emptyPairs.empty()) return;

        uint32_t x = 0, y = 0, z = 0;
        chunkOf(macroIdx, x, y, z);
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            m_emptyPairs.erase(makePageKey((int32_t)x, (int32_t)y, (int32_t)z, lod));
        }
    }

    void VirtualGeometryManager::expandHalo(int32_t cx, int32_t cy, int32_t cz) {
        for (int32_t dz = -1; dz <= 0; ++dz) {
            for (int32_t dy = -1; dy <= 0; ++dy) {
                for (int32_t dx = -1; dx <= 0; ++dx) {
                    const int32_t nx = cx + dx, ny = cy + dy, nz = cz + dz;
                    if (!inGrid(nx, ny, nz)) continue;

                    const uint32_t macroIdx = macroIndex(nx, ny, nz);

                    if (dx || dy || dz) ++m_stats.haloChunks;

                    forgetEmptyPairs(macroIdx);
                    m_resolution->markStale(macroIdx);
                }
            }
        }

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (!bakeableAt(lod) || !coarseAt(lod)) continue;

            const GroupRef home = coarseGroupOf(cx, cy, cz, lod, m_gridX, m_gridY, m_gridZ);
            if (!home.valid) continue;

            for (int32_t dz = -1; dz <= 0; ++dz) {
                for (int32_t dy = -1; dy <= 0; ++dy) {
                    for (int32_t dx = -1; dx <= 0; ++dx) {
                        const int32_t gx = (int32_t)home.gx + dx;
                        const int32_t gy = (int32_t)home.gy + dy;
                        const int32_t gz = (int32_t)home.gz + dz;
                        if (!inUnitGrid(lod, gx, gy, gz)) continue;

                        const uint32_t groupIndex = unitIndex(lod, gx, gy, gz);
                        const GroupAnchor anchor  = coarseGroupAnchor(groupIndex, lod,
                                                                     m_gridX, m_gridY, m_gridZ);
                        if (!anchor.valid) continue;

                        const uint32_t anchorIdx = macroIndex(anchor.cx, anchor.cy, anchor.cz);
                        ++m_stats.haloChunks;

                        forgetEmptyPairs(anchorIdx);
                        m_resolution->markStale(anchorIdx);
                    }
                }
            }
        }
    }

    void VirtualGeometryManager::invalidate(const std::vector<ChunkRef>& footprint) {
        for (const ChunkRef& chunk : footprint) expandHalo(chunk.cx, chunk.cy, chunk.cz);
    }

    void VirtualGeometryManager::invalidateChunk(int32_t cx, int32_t cy, int32_t cz) {
        expandHalo(cx, cy, cz);
    }

    void VirtualGeometryManager::invalidateAll() {
        if (m_liveLodMask == 0) return;

        m_emptyPairs.clear();

        const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
        for (size_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
            m_resolution->markStale(static_cast<uint32_t>(macroIdx));
        }
    }

    bool VirtualGeometryManager::isResident(PageKey key) const {
        const uint32_t lod = pageKeyLod(key);
        if (lod >= SVO_MAX_LODS) return false;

        const int32_t cx = pageKeyX(key), cy = pageKeyY(key), cz = pageKeyZ(key);
        if (!inGrid(cx, cy, cz)) return false;

        const render::ResolutionRecord* record = m_resolution->find(macroIndex(cx, cy, cz));
        if (!record) return false;
        if (record->state != render::ChunkMeshState::Resident) return false;

        return record->lod[lod].valid();
    }

    void VirtualGeometryManager::collectResidentPages(std::vector<ResidentPageView>& out) const {
        out.clear();

        const auto& records = m_resolution->records();
        out.reserve(records.size());

        for (const auto& [macroIdx, record] : records) {
            if (record.state != render::ChunkMeshState::Resident) continue;

            for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
                if (!record.lod[lod].valid()) continue;

                ResidentPageView view;
                view.key              = makePageKey((int32_t)record.cx, (int32_t)record.cy,
                                                    (int32_t)record.cz, lod);
                view.slot             = macroIdx;
                view.lastVisibleFrame = 0;
                view.residentChildren = (lod > 0 && record.lod[lod - 1].valid()) ? 1u : 0u;

                out.push_back(view);
            }
        }
    }

    void VirtualGeometryManager::setVistaOccupancy(VistaManager::OccupancyFn fn) {
        m_vista.setOccupancy(fn);

        if (!fn) { m_vistaRender.setOccupancy(nullptr); return; }

        // The same oracle, asked about the same boxes. The render manager works in unit
        // indices and the vista works in unit coordinates, so this is a change of address
        // and not a second answer -- two oracles that could disagree is exactly how a
        // cascade ends up culling what the one below it drew.
        const VistaManager* vista = &m_vista;
        const uint32_t gridX = m_gridX, gridY = m_gridY, gridZ = m_gridZ;

        m_vistaRender.setOccupancy([fn, vista, gridX, gridY, gridZ](uint32_t lod,
                                                                    uint32_t unitIdx) {
            const GroupAnchor anchor = coarseGroupAnchor(unitIdx, lod, gridX, gridY, gridZ);
            if (!anchor.valid) return true;

            const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));
            return fn(vista->unitBounds(lod, anchor.cx / span, anchor.cy / span,
                                        anchor.cz / span));
        });
    }

    void VirtualGeometryManager::buildVistaRenderList(float camVoxX, float camVoxY, float camVoxZ,
                                                      const float* lodMinDist,
                                                      const float* lodMaxDist) {
        if (!m_resolution || !m_vistaRender.isReady()) return;

        render::VistaRenderManager::View view;
        view.camVoxX    = camVoxX;
        view.camVoxY    = camVoxY;
        view.camVoxZ    = camVoxZ;
        view.lodMinDist = lodMinDist;
        view.lodMaxDist = lodMaxDist;

        m_vistaRender.build(m_vista.needed(), *m_resolution, view);
    }

    void VirtualGeometryManager::buildNeeded() {
        m_needed.clear();
        m_neededSeen.clear();

        const uint32_t finest = finestBakeableLod();
        if (finest >= SVO_MAX_LODS) return;

        // There are exactly two ways in. Both go through here, both are deduplicated, and
        // a key that meshed to nothing is not asked for again by either of them.
        const auto want = [this](PageKey key, float distSq, bool guaranteed) {
            if (m_emptyPairs.count(key) != 0) return false;

            // Deduplicated, but a key the vista also names is promoted rather than
            // dropped: whichever asked first, the guarantee is a property of the chunk.
            if (!m_neededSeen.insert(key).second) {
                if (guaranteed) {
                    for (NeededChunk& already : m_needed) {
                        if (already.key == key) { already.guaranteed = true; break; }
                    }
                }
                return false;
            }

            m_needed.push_back({ key, distSq, guaranteed });
            return true;
        };

        // Turning this off is what isolates the vista: with no feedback the cache holds
        // only the spherical shells, so what they do and do not cover is on screen.
        m_stats.feedbackChunks = 0;
        if (m_feedbackEnabled) {
            for (const VisibleUnit& unit : m_visibleScratch) {
                if (!bakeableAt(unit.lod)) continue;

                uint32_t cx = 0, cy = 0, cz = 0;
                chunkOf(unit.macroIdx, cx, cy, cz);

                const PageKey key = makePageKey((int32_t)cx, (int32_t)cy, (int32_t)cz, unit.lod);
                if (want(key, distSqTo(cx, cy, cz), false)) ++m_stats.feedbackChunks;
            }
        }

        m_stats.vistaChunks = 0;
        if (m_vistaEnabled) {
            for (const NeededChunk& chunk : m_vista.needed()) {
                if (!bakeableAt(pageKeyLod(chunk.key))) continue;
                if (want(chunk.key, chunk.distSq, chunk.guaranteed)) ++m_stats.vistaChunks;
            }
        }

        // The third way in, and it exists only in Mode A. The render list found a unit the
        // screen wanted and the cache did not hold; asking for it here is what turns a
        // counted hole into one that closes. Mode B produces none by construction.
        m_stats.plugChunks = 0;
        for (const render::VistaPlugRequest& plug : m_vistaRender.plugs()) {
            if (plug.key == kInvalidPageKey) continue;
            if (!bakeableAt(plug.lod)) continue;

            uint32_t cx = 0, cy = 0, cz = 0;
            chunkOf(plug.macroIdx, cx, cy, cz);
            if (want(plug.key, distSqTo(cx, cy, cz), false)) ++m_stats.plugChunks;
        }

        m_stats.requestedChunks = static_cast<uint32_t>(m_needed.size());
    }

    void VirtualGeometryManager::buildDensityNeeded() {
        m_densityNeeded.clear();
        m_densitySeen.clear();
        m_stats.densityNeeded   = 0;
        m_stats.densityResident = 0;

        if (!m_pages) return;

        const std::vector<AdditionCandidate>& additions = m_frame.additions();

        const size_t horizon = std::min<size_t>(additions.size(), m_config.maxChunksPerBatch);

        for (size_t i = 0; i < horizon; ++i) {
            const PageKey key = additions[i].key;

            const uint32_t lod = pageKeyLod(key);
            const int32_t  cx  = pageKeyX(key), cy = pageKeyY(key), cz = pageKeyZ(key);
            if (lod >= SVO_MAX_LODS || !inGrid(cx, cy, cz)) continue;

            BatchChunk chunk;
            chunk.lod = lod;
            chunk.cx  = (uint32_t)cx; chunk.cy = (uint32_t)cy; chunk.cz = (uint32_t)cz;
            chunk.macroIdx = macroIndex(cx, cy, cz);
            resolveUnit(chunk);

            gatherResidencyNeighbourhood(chunk, m_residencyScratch);

            for (const auto& n : m_residencyScratch) {
                if (!inUnitGrid(lod, n[0], n[1], n[2])) continue;

                const PageKey pageKey = makePageKey(n[0], n[1], n[2], lod);
                if (!m_densitySeen.insert(pageKey).second) continue;

                m_densityNeeded.push_back(pageKey);
            }
        }

        m_stats.densityNeeded = static_cast<uint32_t>(m_densityNeeded.size());
    }

    void VirtualGeometryManager::collectFreeSlots() {
        m_freeSlots.clear();
        if (!meshEnabled()) return;

        const render::PingPongMeshCacheStats& vtx = m_ping->stats();

        const uint64_t ceiling =
            ((uint64_t)vtx.capacityVertices * kFreeSlotHeadroomPercent) / 100ull;
        if (vtx.activeHead >= ceiling) return;

        const uint64_t headroom = ceiling - vtx.activeHead;

        const uint32_t perMesh = (vtx.liveMeshes != 0 && vtx.liveVertices != 0)
                                     ? std::max(1u, vtx.liveVertices / vtx.liveMeshes)
                                     : kSeedVerticesPerMesh;

        const uint64_t slots = std::min<uint64_t>(headroom / perMesh, m_config.maxChunksPerBatch);

        m_freeSlots.reserve((size_t)slots);
        for (uint64_t i = 0; i < slots; ++i) m_freeSlots.push_back(m_nextSlotId++);
    }

    void VirtualGeometryManager::resolveUnit(BatchChunk& chunk) const {
        if (!coarseAt(chunk.lod)) {
            chunk.unitIdx = chunk.macroIdx;
            chunk.ux = chunk.cx; chunk.uy = chunk.cy; chunk.uz = chunk.cz;
            return;
        }

        const GroupRef group = coarseGroupOf((int32_t)chunk.cx, (int32_t)chunk.cy, (int32_t)chunk.cz,
                                             chunk.lod, m_gridX, m_gridY, m_gridZ);
        if (!group.valid) {
            chunk.unitIdx = chunk.macroIdx;
            chunk.ux = chunk.cx; chunk.uy = chunk.cy; chunk.uz = chunk.cz;
            return;
        }

        chunk.unitIdx = group.index;
        chunk.ux = group.gx; chunk.uy = group.gy; chunk.uz = group.gz;
    }

    bool VirtualGeometryManager::unitDensityReadable(const BatchChunk& chunk) const {
        if (!m_svo) return true;

        if (!m_sampling[chunk.lod].coarse) {
            const uint32_t* table = m_svo->getHostPageTable();
            if (!table) return true;

            const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
            if (chunk.macroIdx >= cells) return true;
            return svoPageIsResident(table[chunk.macroIdx]);
        }

        return svoPageIsResident(m_svo->coarsePageState(chunk.lod, chunk.unitIdx));
    }

    void VirtualGeometryManager::gatherResidencyNeighbourhood(
            const BatchChunk& chunk, std::vector<std::array<int32_t, 3>>& out) const {
        out.clear();

        for (int32_t dz = 0; dz <= 1; ++dz) {
            for (int32_t dy = 0; dy <= 1; ++dy) {
                for (int32_t dx = 0; dx <= 1; ++dx) {
                    out.push_back({ (int32_t)chunk.ux + dx, (int32_t)chunk.uy + dy,
                                    (int32_t)chunk.uz + dz });
                }
            }
        }

        out.push_back({ (int32_t)chunk.ux - 1, (int32_t)chunk.uy,     (int32_t)chunk.uz     });
        out.push_back({ (int32_t)chunk.ux,     (int32_t)chunk.uy - 1, (int32_t)chunk.uz     });
        out.push_back({ (int32_t)chunk.ux,     (int32_t)chunk.uy,     (int32_t)chunk.uz - 1 });
    }

    bool VirtualGeometryManager::fillResidency(const BatchChunk& chunk) {
        const uint32_t lod    = chunk.lod;
        const bool     coarse = coarseAt(lod);

        if (!m_pages) return true;
        if (!m_pager && !coarse) return true;

        gatherResidencyNeighbourhood(chunk, m_residencyScratch);

        for (const auto& n : m_residencyScratch) {
            if (!inUnitGrid(lod, n[0], n[1], n[2])) continue;

            const uint32_t unitIdx = unitIndex(lod, n[0], n[1], n[2]);
            ++m_stats.residencyRequests;

            if (!m_densityFilled.insert(makePageKey(n[0], n[1], n[2], lod)).second) continue;

            uint32_t page = UINT32_MAX;
            bool refused = false;

            if (coarse) {
                const CoarseResidency st = m_coarsePager->makeResident(lod, unitIdx, page, m_stream);
                refused = (st == CoarseResidency::ArenaFull || st == CoarseResidency::Invalid);
            } else {
                const ResidencyStatus st = m_pager->makeResident(
                    n[0], n[1], n[2], page, m_stream,
                    DensityPager::ResidencyMode::NonBlocking,
                    DensityPager::ResidencyPurpose::BoundarySample);
                refused = (st == ResidencyStatus::ArenaFull || st == ResidencyStatus::Invalid);
            }

            if (refused) {
                ++m_stats.residencyRefusals;
                return false;
            }

            ++m_stats.residencyAcquires;
        }
        return true;
    }

    void VirtualGeometryManager::evictOne(const GeometryOperation& op) {
        const uint32_t lod = pageKeyLod(op.evictKey);
        const int32_t  cx  = pageKeyX(op.evictKey);
        const int32_t  cy  = pageKeyY(op.evictKey);
        const int32_t  cz  = pageKeyZ(op.evictKey);
        if (lod >= SVO_MAX_LODS || !inGrid(cx, cy, cz)) return;

        const uint32_t macroIdx = macroIndex(cx, cy, cz);

        render::PendingResolution vacated;
        vacated.macroIdx = macroIdx;
        vacated.cx = (uint32_t)cx; vacated.cy = (uint32_t)cy; vacated.cz = (uint32_t)cz;
        vacated.lodMask = static_cast<uint16_t>(1u << lod);

        m_released.clear();
        m_resolution->publish(vacated, m_released);

        // Unlink FIRST, and by identity. The record's run for this (chunk, cascade) is
        // already gone -- publish() above cleared it -- and releaseRun refuses to touch a
        // slot that has moved on, so an eviction can neither leave a dangling reference
        // behind it nor take a live mesh down on the way out.
        for (const render::ReleasedRun& stale : m_released) {
            m_ping->releaseRun(stale.macroIdx, stale.lod, stale.run.storageTag);
        }

        ++m_stats.chunksEvicted;
    }

    void VirtualGeometryManager::applyOperations(const std::vector<GeometryOperation>& ops) {
        m_batch.clear();
        m_committed.clear();
        if (ops.empty()) return;

        m_densityFilled.clear();

        if (m_pages && !m_densityNeeded.empty()) {
            m_pages->planResidency(m_densityNeeded,
                                   static_cast<uint32_t>(m_densityNeeded.size()), m_densityOps);

            // What matters is not how many the plan newly granted -- a page already held is
            // just as good -- but how many of the pages Phase 1 named are actually there for
            // Phase 4 to read. Anything short of all of them is a chunk that will not mesh.
            uint32_t resident = 0;
            for (const PageKey key : m_densityNeeded) {
                if (m_pages->isResident(key)) ++resident;
            }
            m_stats.densityResident = resident;
        }

        // An operation is a PAIR. Deciding the addition first is what makes the eviction
        // conditional on it: a victim surrendered for an addition that then refuses is a net
        // loss of residency, and under sustained pressure the same pair comes back every
        // frame and loses another one -- a live-lock, not a stall. Every reason an addition
        // can fail is checked here, before anything is unlinked.
        m_committed.reserve(ops.size());
        m_batch.reserve(ops.size());

        const size_t capacity = m_hostCells.size();

        const auto withhold = [this](const GeometryOperation& op) {
            if (op.evicts()) ++m_stats.evictionsWithheld;
        };

        for (const GeometryOperation& op : ops) {
            if (m_batch.size() >= capacity) { withhold(op); continue; }

            const uint32_t lod = pageKeyLod(op.addKey);
            const int32_t  cx  = pageKeyX(op.addKey);
            const int32_t  cy  = pageKeyY(op.addKey);
            const int32_t  cz  = pageKeyZ(op.addKey);
            if (lod >= SVO_MAX_LODS || !inGrid(cx, cy, cz)) { withhold(op); continue; }

            BatchChunk chunk;
            chunk.key      = op.addKey;
            chunk.lod      = lod;
            chunk.cx       = (uint32_t)cx;
            chunk.cy       = (uint32_t)cy;
            chunk.cz       = (uint32_t)cz;
            chunk.macroIdx = macroIndex(cx, cy, cz);

            resolveUnit(chunk);

            if (!fillResidency(chunk)) { withhold(op); continue; }

            m_batch.push_back(chunk);
            m_committed.push_back(op);
        }

        // Unlink every committed victim BEFORE Phase 4 hands any of the additions a mesh
        // slot. The slot a victim gives up cannot be reissued while a record still names it.
        for (const GeometryOperation& op : m_committed) {
            if (op.evicts()) evictOne(op);
        }

        std::stable_sort(m_batch.begin(), m_batch.end(),
                         [](const BatchChunk& a, const BatchChunk& b) { return a.lod > b.lod; });

        m_stats.batchedChunks += m_batch.size();
        if (!m_batch.empty()) m_stats.schedulingLod = m_batch.front().lod;
    }

    void VirtualGeometryManager::flipTables() {
        if (meshEnabled()) m_ping->publishTable(m_stream);
        if (m_svo) m_svo->flipPageTables(m_stream);
    }

    void VirtualGeometryManager::dispatchEstimate() {
        const uint32_t entries = static_cast<uint32_t>(m_batch.size());
        if (entries == 0) return;

        std::vector<McChunkRequest> requests(entries);
        for (uint32_t i = 0; i < entries; ++i) {
            const BatchChunk& chunk = m_batch[i];
            requests[i] = {
                static_cast<uint16_t>(chunk.ux), static_cast<uint16_t>(chunk.uy),
                static_cast<uint16_t>(chunk.uz), static_cast<uint16_t>(chunk.lod)
            };
        }

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dRequests, requests.data(),
                                     entries * sizeof(McChunkRequest), m_stream));
        CUDA_CHECK(cuMemsetD32Async(m_dCells,    0, entries, m_stream));
        CUDA_CHECK(cuMemsetD32Async(m_dVertices, 0, entries, m_stream));

        uint32_t runStart = 0;
        while (runStart < entries) {
            const uint32_t lod = m_batch[runStart].lod;
            uint32_t runEnd = runStart;
            while (runEnd < entries && m_batch[runEnd].lod == lod) ++runEnd;

            const SvoManager::LodSampling& s = m_sampling[lod];
            const uint32_t block = (s.dim < 16) ? s.dim : 16;

            m_cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
                runEnd - runStart, 1, 1,  block, block, 1,  m_stream,
                m_dRequests, runStart, runEnd - runStart,
                s.pageTable, s.pool,
                s.gridX, s.gridY, s.gridZ, static_cast<int>(s.dim),
                m_dCells, m_dVertices,
                s.parents, s.parentCount);

            runStart = runEnd;
        }

        CUDA_CHECK(cuMemcpyDtoHAsync(m_hostCells.data(),    m_dCells,
                                     entries * sizeof(uint32_t), m_stream));
        CUDA_CHECK(cuMemcpyDtoHAsync(m_hostVertices.data(), m_dVertices,
                                     entries * sizeof(uint32_t), m_stream));
        CUDA_CHECK(cuEventRecord(m_estimateDone, m_stream));
    }

    void VirtualGeometryManager::waitForEstimate() {
        if (m_batch.empty()) return;

        const auto start = std::chrono::steady_clock::now();
        CUDA_CHECK(cuEventSynchronize(m_estimateDone));
        m_stats.estimateWaitMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count());
    }

    void VirtualGeometryManager::meshOperations(const std::vector<GeometryOperation>&) {
        if (m_batch.empty()) return;

        dispatchEstimate();
        waitForEstimate();

        const uint32_t entries = static_cast<uint32_t>(m_batch.size());

        for (uint32_t i = 0; i < entries; ++i) {
            BatchChunk& chunk = m_batch[i];
            chunk.cells    = std::min(m_hostCells[i], m_config.maxCellsPerChunk);
            chunk.vertices = m_hostVertices[i];

            if (chunk.vertices == 0) continue;

            chunk.pending = m_ping->appendMesh(chunk.macroIdx, chunk.lod, chunk.vertices);
            if (!chunk.pending.valid()) ++m_stats.allocFailures;
        }

        for (uint32_t i = 0; i < entries; ++i) {
            BatchChunk& chunk = m_batch[i];
            if (chunk.cells == 0) continue;

            const CUdeviceptr writeAddress  = chunk.pending.writeAddress;
            const uint32_t    writeCapacity = chunk.pending.vertexCount;
            if (writeAddress == 0 || writeCapacity == 0) continue;

            const SvoManager::LodSampling& s = m_sampling[chunk.lod];
            const uint32_t block = (s.dim < 16) ? s.dim : 16;

            const CUdeviceptr args = m_dCellArgs + (size_t)i * kCellArgsWords * sizeof(uint32_t);
            CUDA_CHECK(cuMemsetD32Async(args, 0, kCellArgsWords, m_stream));

            if (!unitDensityReadable(chunk)) chunk.plugged = true;

            m_cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
                1, 1, 1,  block, block, 1,  m_stream,
                s.pageTable, s.pool,
                s.gridX, s.gridY, s.gridZ, static_cast<int>(s.dim),
                m_dRequests, i, 1u,
                args, m_dCellList, m_config.maxCellsPerChunk,
                s.parents, s.parentCount);

            m_mesher.generateMeshAsync(m_dCellList, chunk.cells,
                                       writeAddress, writeCapacity, s, m_stream);
        }

        ++m_stats.meshingDispatches;

        const render::PromoteResult promoted = m_ping->promoteScratch(m_stream);
        m_stats.allocFailures += promoted.meshesRefused;

        // Read LAST frame's compaction timing before starting this one's -- the events
        // this call is about to re-record have certainly landed by now, whereas the ones it
        // records will not have, and querying them here would only ever miss.
        m_ping->sampleCompactTiming();

        // Every frame, with no threshold. The surviving geometry is compacted into the
        // buffer this batch just meshed into the head of, and the pair swaps.
        m_ping->compactAndSwap(m_stream);

        publishBatch();

        m_ping->publishTable(m_stream);
    }

    void VirtualGeometryManager::publishBatch() {
        m_publishOrder.clear();
        m_publishing.clear();

        for (const BatchChunk& chunk : m_batch) {
            auto [it, fresh] = m_publishing.try_emplace(chunk.macroIdx);
            if (fresh) {
                it->second.macroIdx = chunk.macroIdx;
                it->second.cx       = chunk.cx;
                it->second.cy       = chunk.cy;
                it->second.cz       = chunk.cz;
                it->second.lodMask  = 0;
                m_publishOrder.push_back(chunk.macroIdx);
            }

            const uint16_t bit = static_cast<uint16_t>(1u << chunk.lod);

            const render::MeshRun published =
                m_ping->publishedRun(chunk.pending, chunk.macroIdx, chunk.lod);

            // "Nothing here" and "no room for it" are different answers, and only the
            // first one is permanent. The estimate is what measures emptiness; a run that
            // is invalid because the mesh pool refused the allocation must stay askable,
            // or one allocation failure becomes a hole no cascade above it will fill.
            if (chunk.vertices == 0) m_emptyPairs.insert(chunk.key);

            // ...and a refusal must not be PUBLISHED either. Naming this cascade in the
            // mask releases whatever run the record already held, so a chunk that failed to
            // re-bake would lose the mesh it was still drawing -- an allocation failure
            // turned into a hole. Leave the record alone and let the next frame ask again.
            if (!published.valid() && chunk.vertices != 0) {
                ++m_stats.publishesWithheld;
                continue;
            }

            it->second.lodMask |= bit;
            it->second.lod[chunk.lod] = published;
            if (chunk.plugged) it->second.fallbackMask |= bit;

            ++m_stats.bakedAtLod[chunk.lod];
        }

        for (const uint32_t macroIdx : m_publishOrder) {
            // Every cascade of this chunk was withheld, so there is nothing to say about it.
            // Publishing an empty mask would still stamp the record Resident and, with no
            // geometry on it, memo the chunk as known-empty -- which is the refusal being
            // mistaken for an answer one level up.
            if (m_publishing[macroIdx].lodMask == 0) continue;

            m_released.clear();
            m_resolution->publish(m_publishing[macroIdx], m_released);

            for (const render::ReleasedRun& stale : m_released) {
                if (m_ping->handleOf(stale.macroIdx, stale.lod) == stale.run.storageTag) continue;
                m_ping->releaseRun(stale.macroIdx, stale.lod, stale.run.storageTag);
            }

            if (m_resolution->find(macroIdx)) ++m_stats.chunksBaked;
            else                              ++m_stats.chunksEmpty;
        }
    }

    void VirtualGeometryManager::update() {
        if (!isReady()) return;
        ++m_stats.updateTicks;

        const auto tickStart = std::chrono::steady_clock::now();

        m_ping->beginFrame();

        const auto phase1Start = std::chrono::steady_clock::now();
        buildNeeded();
        m_frame.phase1(m_needed, *this);
        buildDensityNeeded();
        m_stats.phase1CpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase1Start).count());

        const auto phase2Start = std::chrono::steady_clock::now();
        collectFreeSlots();
        m_frame.phase2(m_freeSlots, m_config.maxChunksPerBatch);
        m_stats.phase2CpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase2Start).count());

        const auto phase3Start = std::chrono::steady_clock::now();
        m_frame.phase3(*this);
        m_stats.phase3CpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase3Start).count());

        const auto phase4Start = std::chrono::steady_clock::now();
        m_frame.phase4(*this);
        m_stats.phase4CpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - phase4Start).count());

        const VirtualGeometryFrameStats& frame = m_frame.stats();
        m_stats.neededChunks = frame.neededChunks;
        m_stats.additions    = frame.additions;
        m_stats.evictions    = frame.evictions;
        m_stats.matched      = frame.matched;
        m_stats.bound        = frame.bound;

        m_stats.updateCpuMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - tickStart).count());
        m_stats.updateCpuMicrosPeak = std::max(m_stats.updateCpuMicrosPeak, m_stats.updateCpuMicros);
    }

    void VirtualGeometryManager::drain() {
        if (!m_cuda || !m_stream) return;

        for (uint32_t guard = 0; guard < 4096; ++guard) {
            update();
            if (m_stats.matched == 0) break;
        }

        cuStreamSynchronize(m_stream);
    }

}
