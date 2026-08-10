/**
 * @file vramBudgetManager.h
 * @brief Global VRAM governor for Marching Cubes geometry.
 *
 * The conservative alternative -- reserving the worst case (15 vertices per MC
 * cell) for every LOD independently -- scales with the number of LODs and with
 * the cell budget, not with what the scene actually contains. At the default
 * 65k cells that is already ~190 MiB of vertex/index buffers, and it grows
 * linearly with any attempt to raise the cell budget for the near field.
 *
 * This class replaces that with a single global geometry budget plus a
 * redistribution policy: the pipeline measures what each visible chunk would
 * actually cost (see mc_estimate_chunk_cost_kernel), asks the governor how much
 * it may spend, and the governor answers by coarsening the LOD of distant chunks
 * -- and, if that is still not enough, by dropping the farthest ones -- until the
 * total fits. The postcondition is unconditional:
 *
 *     report.grantedVertices <= effectiveVertexBudget()
 *
 * so the caller can size its buffers once and never risk an allocation failure
 * mid-extraction. Quality degrades, allocation never does.
 *
 * The class is deliberately free of CUDA and D3D12: it is pure arithmetic over a
 * request list, which keeps its policy unit-testable on a GPU-less machine.
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace compute::memory {

/**
 * @brief Hard ceiling on the geometry the smooth-mesh pipeline may hold at once.
 *
 * Expressed in elements rather than bytes so a change to the vertex layout does
 * not silently change the budget; strides are carried along only for reporting.
 */
struct GeometryBudget {
    uint64_t maxTotalVertices  = 0;  ///< Across all LODs, per frame.
    uint64_t maxTotalIndices   = 0;  ///< Across all LODs, per frame.
    uint32_t vertexStrideBytes = 60; ///< renderer::vertex / McVertex.
    uint32_t indexStrideBytes  = 4;  ///< uint32 indices.

    uint64_t totalBytes() const {
        return maxTotalVertices * vertexStrideBytes + maxTotalIndices * indexStrideBytes;
    }
};

/// One chunk asking the smooth-mesh pipeline for geometry this frame.
struct ChunkBudgetRequest {
    uint32_t chunkIndex        = 0; ///< Macro-chunk index in the SVO page table.
    uint32_t desiredLod        = 0; ///< LOD the distance bands would pick.
    float    distance          = 0.0f; ///< Chunk centre to camera, voxel units.
    uint32_t estimatedVertices = 0; ///< Measured cost at desiredLod (pre-pass).
};

/// What the governor is prepared to pay for.
struct ChunkBudgetGrant {
    uint32_t chunkIndex      = 0;
    uint32_t grantedLod      = 0; ///< >= desiredLod, or kCulledLod when dropped.
    uint32_t grantedVertices = 0; ///< Predicted cost at grantedLod.
};

/// Outcome of one evaluateAndRedistribute() call. Cheap to log every frame.
struct BudgetReport {
    static constexpr uint32_t kMaxLodLevels = 8;

    uint64_t requestedVertices = 0;   ///< Sum of the incoming estimates.
    uint64_t grantedVertices   = 0;   ///< Always <= effectiveVertexBudget().
    uint32_t requestedChunks   = 0;
    uint32_t downgradedChunks  = 0;   ///< Chunks coarsened by at least one level.
    uint32_t culledChunks      = 0;   ///< Chunks dropped entirely.
    uint32_t downgradeLevels   = 0;   ///< Total levels of coarsening applied.
    bool     overBudget        = false; ///< Did the raw request exceed the budget?

    /// Granted vertices per LOD -- the caller uses this to lay out sub-ranges.
    std::array<uint64_t, kMaxLodLevels> grantedPerLod{};

    void reset() { *this = BudgetReport{}; }
};

/**
 * @class VramBudgetManager
 * @brief Redistributes a fixed geometry budget over the visible chunk set.
 */
class VramBudgetManager {
public:
    /// grantedLod value marking a chunk that did not fit at any LOD.
    static constexpr uint32_t kCulledLod = 0xFFFFFFFFu;

    /**
     * @brief Sets the budget and the coarsest LOD the governor may fall back to.
     * @param budget       Global vertex/index ceiling.
     * @param coarsestLod  Highest LOD index available (SVO_MAX_LODS - 1).
     */
    void configure(const GeometryBudget& budget, uint32_t coarsestLod);

    const GeometryBudget& budget() const { return m_budget; }
    uint32_t coarsestLod() const { return m_coarsestLod; }

    /**
     * @brief Vertices the governor will hand out in total.
     *
     * The Marching Cubes mesher emits one index per vertex (mc.cu writes
     * out_indices[i] = i), so the two budgets are consumed in lockstep and the
     * binding one is simply the smaller.
     */
    uint64_t effectiveVertexBudget() const;

    /**
     * @brief Cost multiplier per LOD level of coarsening.
     *
     * One level coarser doubles the edge length of a cell, so a surface crossing
     * a chunk meets roughly a quarter as many cells. 4.0 is therefore the
     * geometric default; values <= 1 are rejected because the redistribution
     * loop relies on a downgrade strictly reducing cost to terminate.
     */
    void setDowngradeFactor(float factor);
    float downgradeFactor() const { return m_downgradeFactor; }

    /**
     * @brief Fits @p requests into the budget, coarsening distant chunks first.
     *
     * Order of operations:
     *   1. Grant every chunk its desired LOD. If the total fits, stop -- the
     *      common case costs one pass and no sort.
     *   2. Otherwise sort farthest-first and sweep, coarsening one LOD level at a
     *      time and re-checking the total after each chunk, until it fits or
     *      every chunk sits at coarsestLod. A level at a time (rather than
     *      straight to the coarsest) spreads the loss over distance instead of
     *      dumping it all on the horizon.
     *   3. If it still does not fit -- a budget too small to hold even the
     *      coarsest representation of the view -- cull farthest-first until it
     *      does.
     *
     * Two guarantees come out of that ordering, beyond staying inside the budget:
     * the granted LOD never gets finer with distance, and the culled chunks are
     * always the farthest ones. Ties on distance break on chunkIndex, so the
     * result is deterministic for a given request set regardless of the incoming
     * order.
     *
     * @param requests   Read-only request list (any order).
     * @param outGrants  Overwritten with one grant per request, same order.
     * @return The report for this evaluation (also available via lastReport()).
     */
    const BudgetReport& evaluateAndRedistribute(const std::vector<ChunkBudgetRequest>& requests,
                                                std::vector<ChunkBudgetGrant>& outGrants);

    const BudgetReport& lastReport() const { return m_report; }

    /**
     * @brief Predicted vertex cost of @p vertices measured at @p fromLod, if the
     *        chunk were meshed at @p toLod instead.
     *
     * Exposed because the renderer needs the same model to decide whether a
     * downgrade is worth re-extracting, and because the tests pin it down.
     */
    uint32_t predictCost(uint32_t vertices, uint32_t fromLod, uint32_t toLod) const;

private:
    /// Cost one level coarser. Guaranteed to strictly decrease a non-zero cost.
    uint32_t costOneLevelCoarser(uint32_t vertices) const;

    GeometryBudget m_budget{};
    uint32_t m_coarsestLod    = 0;
    float    m_downgradeFactor = 4.0f;
    BudgetReport m_report{};

    /// Request indices sorted farthest-first. Kept as a member so a per-frame
    /// evaluation does not allocate.
    std::vector<uint32_t> m_order;
};

} // namespace compute::memory
