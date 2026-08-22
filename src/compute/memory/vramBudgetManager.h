#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace compute::memory {
struct GeometryBudget {
    uint64_t maxTotalVertices  = 0;
    uint64_t maxTotalIndices   = 0;
    uint32_t vertexStrideBytes = 60;
    uint32_t indexStrideBytes  = 4;

    uint64_t totalBytes() const {
        return maxTotalVertices * vertexStrideBytes + maxTotalIndices * indexStrideBytes;
    }
};

struct ChunkBudgetRequest {
    uint32_t chunkIndex        = 0;
    uint32_t desiredLod        = 0;
    float    distance          = 0.0f;
    uint32_t estimatedVertices = 0;
};

struct ChunkBudgetGrant {
    uint32_t chunkIndex      = 0;
    uint32_t grantedLod      = 0;
    uint32_t grantedVertices = 0;
};

struct BudgetReport {
    static constexpr uint32_t kMaxLodLevels = 8;

    uint64_t requestedVertices = 0;
    uint64_t grantedVertices   = 0;
    uint32_t requestedChunks   = 0;
    uint32_t downgradedChunks  = 0;
    uint32_t culledChunks      = 0;
    uint32_t downgradeLevels   = 0;
    bool     overBudget        = false;

    std::array<uint64_t, kMaxLodLevels> grantedPerLod{};

    void reset() { *this = BudgetReport{}; }
};

class VramBudgetManager {
public:
    static constexpr uint32_t kCulledLod = 0xFFFFFFFFu;

    void configure(const GeometryBudget& budget, uint32_t coarsestLod);

    const GeometryBudget& budget() const { return m_budget; }
    uint32_t coarsestLod() const { return m_coarsestLod; }

    uint64_t effectiveVertexBudget() const;

    void setDowngradeFactor(float factor);
    float downgradeFactor() const { return m_downgradeFactor; }

    const BudgetReport& evaluateAndRedistribute(const std::vector<ChunkBudgetRequest>& requests,
                                                std::vector<ChunkBudgetGrant>& outGrants);

    const BudgetReport& lastReport() const { return m_report; }

    uint32_t predictCost(uint32_t vertices, uint32_t fromLod, uint32_t toLod) const;

private:
    uint32_t costOneLevelCoarser(uint32_t vertices) const;

    GeometryBudget m_budget{};
    uint32_t m_coarsestLod    = 0;
    float    m_downgradeFactor = 4.0f;
    BudgetReport m_report{};

    std::vector<uint32_t> m_order;
};

}
