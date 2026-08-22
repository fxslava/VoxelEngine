#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/svoLayerTopology.h"
#include "compute/svo/svoManager.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/resources/gpuResource.h"

#include <DirectXMath.h>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace compute::svo {
    struct ScoutView {
        DirectX::XMFLOAT3 eye{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 forward{ 0.0f, 0.0f, 1.0f };
        DirectX::XMFLOAT3 right{ 1.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 up{ 0.0f, 1.0f, 0.0f };

        float fovY   = 1.0f;
        float aspect = 16.0f / 9.0f;
        float nearZ  = 0.1f;

        float scoutDistance = 0.0f;

        bool valid() const {
            return fovY > 0.0f && aspect > 0.0f && nearZ >= 0.0f;
        }
    };

    struct SvoScoutConfig {
        uint32_t rayRows = 135;

        uint32_t maxSteps = 512;

        uint32_t solidThreshold = 128;

        uint32_t maxHolesPerRay = 4;

        uint32_t maxFineRequestsPerTick = 64;

        uint32_t maxCoarseRequestsPerTick = 128;

        bool hierarchyGuarantee = true;
    };

    struct SvoScoutStats {
        uint64_t dispatches = 0;
        uint64_t requestsFound = 0;
        uint64_t fineServed = 0;
        uint64_t coarseServed = 0;

        uint32_t rays = 0;
        uint32_t lastFound = 0;

        uint64_t overflowed = 0;

        uint32_t foundByLod[SVO_MAX_LODS] = {};

        uint64_t ancestorsAdded = 0;
    };

    class SvoScout {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, const SvoScoutConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr && m_dOutList[0] != 0; }

        void setConfig(const SvoScoutConfig& config) { m_config = config; }
        const SvoScoutConfig& config() const { return m_config; }

        void update(const ScoutView& view, CUstream stream);

        uint32_t takeFineRequests(std::vector<uint32_t>& out);

        struct CoarseRequest {
            uint32_t lod = 0;
            uint32_t groupIndex = 0;
        };

        uint32_t takeCoarseRequests(std::vector<CoarseRequest>& out);

        const SvoScoutStats& stats() const { return m_stats; }

        bool attachTileBuffer(renderer::renderTargetManager* rtManager);

        rhi::gpuBuffer* tileBuffer() const { return m_dxTiles; }

        uint32_t tilesX() const { return m_tilesX; }
        uint32_t tilesY() const { return m_tilesY; }

        bool readbackTiles(std::vector<uint32_t>& out,
                           uint32_t& outTilesX, uint32_t& outTilesY) const;

        static constexpr uint32_t kHashSlots = 8192u;
        static constexpr uint32_t kMaxUnique = 4096u;

        static constexpr uint32_t kOutListUints = kMaxUnique + 1u;

    private:
        static constexpr uint32_t kSlots = 2;

        void dispatch(const ScoutView& view, uint32_t slot, CUstream stream);
        void harvest(uint32_t slot);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;
        SvoScoutConfig m_config;
        SvoScoutStats  m_stats;

        static constexpr float kMaxTileAspect = 4.0f;

        rhi::gpuBuffer*  m_dxTiles = 0;
        CUexternalMemory m_tilesExtMem = nullptr;
        CUdeviceptr      m_dTiles = 0;
        uint32_t         m_tileCapacity = 0;
        uint32_t         m_tilesX = 0;
        uint32_t         m_tilesY = 0;

        renderer::renderTargetManager* m_rtManager = nullptr;

        CUdeviceptr m_dCascades = 0;
        CUdeviceptr m_dHashTable[kSlots] = { 0, 0 };
        CUdeviceptr m_dOutList[kSlots]   = { 0, 0 };

        uint32_t*   m_hostOutList[kSlots] = { nullptr, nullptr };
        CUevent     m_copyDone[kSlots]    = { nullptr, nullptr };
        bool        m_slotInFlight[kSlots] = { false, false };

        uint32_t m_slot = 0;

        void addAncestors(uint32_t lod, uint32_t index);

        std::vector<uint32_t>      m_fine;
        std::vector<CoarseRequest> m_coarse;

        std::vector<AncestorRequest> m_ancestors;

        std::unordered_set<uint32_t> m_harvestSeen;
    };

}
