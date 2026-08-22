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

        constexpr const char* kTileBufferName = "SvoScoutSpikeTiles";

        constexpr char kMarchKernel[] = "shaders/svo_scout.ptx|svo_scout_kernel";
        constexpr char kClearKernel[] = "shaders/svo_scout.ptx|svo_scout_clear_kernel";

        DirectX::XMFLOAT3 normalise(const DirectX::XMFLOAT3& v) {
            const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
            if (!(len > 1e-8f)) return { 0.0f, 0.0f, 1.0f };
            return { v.x / len, v.y / len, v.z / len };
        }

    }

    bool SvoScout::initialize(CudaManager* cuda, SvoManager* svo, const SvoScoutConfig& config) {
        if (!cuda || !svo) return false;

        m_cuda   = cuda;
        m_svo    = svo;
        m_config = config;
        m_stats  = SvoScoutStats{};
        m_slot   = 0;

        m_cuda->warmupCache({ kMarchKernel, kClearKernel });

        CUDA_CHECK(cuMemAlloc(&m_dCascades, sizeof(ScoutCascadeGpu) * SVO_MAX_LODS));
        CUDA_CHECK(cuMemsetD8(m_dCascades, 0, sizeof(ScoutCascadeGpu) * SVO_MAX_LODS));

        for (uint32_t slot = 0; slot < kSlots; ++slot) {
            CUDA_CHECK(cuMemAlloc(&m_dHashTable[slot], (size_t)kHashSlots * sizeof(uint32_t)));
            CUDA_CHECK(cuMemAlloc(&m_dOutList[slot],   (size_t)kOutListUints * sizeof(uint32_t)));

            CUDA_CHECK(cuMemAllocHost(reinterpret_cast<void**>(&m_hostOutList[slot]),
                                      (size_t)kOutListUints * sizeof(uint32_t)));
            m_hostOutList[slot][0] = 0;

            CUDA_CHECK(cuEventCreate(&m_copyDone[slot], CU_EVENT_DISABLE_TIMING));
            m_slotInFlight[slot] = false;
        }

        LOG_INFO("[SvoScout] Ready: {} ray rows (one per 8x8 pixels at 1080p), up to {} steps "
                 "each, {} cascades, {} unique requests a tick.",
                 m_config.rayRows, m_config.maxSteps, SVO_MAX_LODS, kMaxUnique);
        return true;
    }

    bool SvoScout::attachTileBuffer(renderer::renderTargetManager* rtManager) {
        if (!m_cuda || !rtManager) return false;
        if (m_dTiles) return true;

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

        if (cuEventQuery(m_copyDone[slot]) != CUDA_SUCCESS) return;

        m_slotInFlight[slot] = false;

        const uint32_t* list = m_hostOutList[slot];
        const uint32_t reported = list[0];
        const uint32_t taken = std::min(reported, kMaxUnique);

        if (reported > kMaxUnique) ++m_stats.overflowed;

        m_stats.lastFound = taken;
        m_stats.requestsFound += taken;
        for (uint32_t& n : m_stats.foundByLod) n = 0;

        m_harvestSeen.clear();

        for (uint32_t i = 0; i < taken; ++i) {
            const uint32_t packed = list[1u + i];
            if (!core::pageIdIsValid(packed)) continue;

            const uint32_t lod   = core::pageIdLod(packed);
            const uint32_t index = core::pageIdChunk(packed);
            if (lod >= SVO_MAX_LODS) continue;

            ++m_stats.foundByLod[lod];

            if (!m_harvestSeen.insert(packed).second) continue;

            if (lod == 0) m_fine.push_back(index);
            else          m_coarse.push_back({ lod, index });

            if (m_config.hierarchyGuarantee) addAncestors(lod, index);
        }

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

        ScoutCascadeGpu cascades[SVO_MAX_LODS] = {};
        uint32_t live = 0;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const SvoManager::LodSampling s = m_svo->samplingFor(lod);
            if (s.pageTable == 0 || s.pool == 0 || s.dim == 0) continue;

            if (lod > 0 && !s.coarse) continue;

            ScoutCascadeGpu& c = cascades[lod];
            c.pageTable = s.pageTable;
            c.pool      = s.pool;
            c.gridX     = s.gridX;
            c.gridY     = s.gridY;
            c.gridZ     = s.gridZ;
            c.pageDim   = s.dim;

            const float span = static_cast<float>(coarseGroupSpan(lod));
            c.voxelX = baseX * span;
            c.voxelY = baseY * span;
            c.voxelZ = baseZ * span;
            c.voxelMin = std::min(c.voxelX, std::min(c.voxelY, c.voxelZ));

            live = lod + 1;
        }

        static_assert(sizeof(ScoutCascadeGpu) == 48, "device ScoutCascade in svo_scout.cu must agree");
        static_assert(sizeof(ScoutParamsGpu) == 108, "device ScoutParams in svo_scout.cu must agree");

        if (live == 0) return;

        CUDA_CHECK(cuMemcpyHtoDAsync(m_dCascades, cascades,
                                     sizeof(ScoutCascadeGpu) * live, stream));

        const uint32_t tilesY = std::max(1u, m_config.rayRows);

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

        p.coneSlope = (2.0f * tanY) / static_cast<float>(tilesY);

        p.tMin = std::max(view.nearZ, 0.0f);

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

        m_cuda->launchKernel(kClearKernel,
                             (kHashSlots + 63u) / 64u, 1, 1, 64, 1, 1, stream,
                             m_dHashTable[slot], m_dOutList[slot]);

        const CUdeviceptr tiles =
            (m_dTiles && tilesX * tilesY <= m_tileCapacity) ? m_dTiles : 0;

        m_cuda->launchKernel(kMarchKernel,
                             (tilesX + 7u) / 8u, (tilesY + 7u) / 8u, 1, 8, 8, 1, stream,
                             p, m_dCascades, m_dHashTable[slot], m_dOutList[slot], tiles);

        m_tilesX = tiles ? tilesX : 0;
        m_tilesY = tiles ? tilesY : 0;

        CUDA_CHECK(cuMemcpyDtoHAsync(m_hostOutList[slot], m_dOutList[slot],
                                     (size_t)kOutListUints * sizeof(uint32_t), stream));
        CUDA_CHECK(cuEventRecord(m_copyDone[slot], stream));

        m_slotInFlight[slot] = true;
        ++m_stats.dispatches;
        m_stats.rays = tilesX * tilesY;
    }

    void SvoScout::addAncestors(uint32_t lod, uint32_t index) {
        const uint32_t gridX = m_svo->getGridX();
        const uint32_t gridY = m_svo->getGridY();
        const uint32_t gridZ = m_svo->getGridZ();
        if (gridX == 0 || gridY == 0 || gridZ == 0) return;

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

}
