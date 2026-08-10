#include "compute/memory/vramBudgetManager.h"

#include <algorithm>
#include <cmath>

namespace compute::memory {

void VramBudgetManager::configure(const GeometryBudget& budget, uint32_t coarsestLod) {
    m_budget = budget;
    m_coarsestLod = std::min(coarsestLod, BudgetReport::kMaxLodLevels - 1u);
}

uint64_t VramBudgetManager::effectiveVertexBudget() const {
    return std::min(m_budget.maxTotalVertices, m_budget.maxTotalIndices);
}

void VramBudgetManager::setDowngradeFactor(float factor) {
    // A factor of 1 or below would make a downgrade cost the same or more, and
    // the redistribution loop would never terminate.
    m_downgradeFactor = std::max(factor, 1.0001f);
}

uint32_t VramBudgetManager::costOneLevelCoarser(uint32_t vertices) const {
    if (vertices == 0) return 0;
    const uint32_t scaled = static_cast<uint32_t>(
        std::lround(static_cast<double>(vertices) / static_cast<double>(m_downgradeFactor)));
    // Rounding must never be allowed to hold the cost still: the loop below
    // relies on every downgrade making progress.
    return std::min(scaled, vertices - 1u);
}

uint32_t VramBudgetManager::predictCost(uint32_t vertices, uint32_t fromLod, uint32_t toLod) const {
    uint32_t cost = vertices;
    for (uint32_t lod = fromLod; lod < toLod; ++lod) {
        cost = costOneLevelCoarser(cost);
    }
    return cost;
}

const BudgetReport& VramBudgetManager::evaluateAndRedistribute(
    const std::vector<ChunkBudgetRequest>& requests,
    std::vector<ChunkBudgetGrant>& outGrants)
{
    m_report.reset();
    m_report.requestedChunks = static_cast<uint32_t>(requests.size());

    outGrants.clear();
    outGrants.reserve(requests.size());

    const uint64_t vertexBudget = effectiveVertexBudget();

    uint64_t total = 0;
    for (const ChunkBudgetRequest& req : requests) {
        ChunkBudgetGrant grant{};
        grant.chunkIndex = req.chunkIndex;
        grant.grantedLod = std::min(req.desiredLod, m_coarsestLod);
        // A request whose desired LOD is already past the coarsest level is
        // re-priced there rather than trusted at face value.
        grant.grantedVertices = predictCost(req.estimatedVertices, req.desiredLod, grant.grantedLod);
        total += grant.grantedVertices;
        outGrants.push_back(grant);
    }

    m_report.requestedVertices = total;

    if (total > vertexBudget) {
        m_report.overBudget = true;

        // Farthest-first, deterministic on ties.
        m_order.resize(requests.size());
        for (uint32_t i = 0; i < m_order.size(); ++i) m_order[i] = i;
        std::sort(m_order.begin(), m_order.end(), [&requests](uint32_t a, uint32_t b) {
            if (requests[a].distance != requests[b].distance) {
                return requests[a].distance > requests[b].distance;
            }
            return requests[a].chunkIndex < requests[b].chunkIndex;
        });

        std::vector<uint8_t> wasDowngraded(requests.size(), 0u);

        // --- Stage 1: coarsen, one level per sweep -------------------------
        // Farthest-first within a sweep, so a sweep that ends early has coarsened
        // a suffix of the distance order and nothing nearer. Chunks already at the
        // coarsest level are skipped -- they have no cheaper representation, and
        // dropping them is stage 2's job, not this one's.
        for (uint32_t sweep = 0; sweep < m_coarsestLod && total > vertexBudget; ++sweep) {
            for (uint32_t idx : m_order) {
                if (total <= vertexBudget) break;

                ChunkBudgetGrant& grant = outGrants[idx];
                if (grant.grantedLod >= m_coarsestLod) continue;

                const uint32_t coarser = costOneLevelCoarser(grant.grantedVertices);
                total -= (grant.grantedVertices - coarser);
                grant.grantedVertices = coarser;
                ++grant.grantedLod;
                ++m_report.downgradeLevels;

                if (!wasDowngraded[idx]) {
                    wasDowngraded[idx] = 1u;
                    ++m_report.downgradedChunks;
                }
            }
        }

        // --- Stage 2: cull what still does not fit -------------------------
        // Deliberately after all the coarsening rather than interleaved with it. A
        // chunk on the horizon sitting at the coarsest LOD cannot get any cheaper,
        // so an interleaved policy would drop it while a nearer chunk still had a
        // coarser level to fall back on -- trading blur, which the viewer may not
        // notice, for a hole in the world, which they certainly will. Culling is
        // the last lever, and it is what makes the budget a hard guarantee rather
        // than a hope.
        for (uint32_t idx : m_order) {
            if (total <= vertexBudget) break;

            ChunkBudgetGrant& grant = outGrants[idx];
            if (grant.grantedLod == kCulledLod) continue;

            total -= grant.grantedVertices;
            grant.grantedLod = kCulledLod;
            grant.grantedVertices = 0;
            ++m_report.culledChunks;
        }
    }

    for (const ChunkBudgetGrant& grant : outGrants) {
        if (grant.grantedLod == kCulledLod) continue;
        if (grant.grantedLod < BudgetReport::kMaxLodLevels) {
            m_report.grantedPerLod[grant.grantedLod] += grant.grantedVertices;
        }
    }
    m_report.grantedVertices = total;

    return m_report;
}

} // namespace compute::memory
