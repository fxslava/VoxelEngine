#include "compute/svo/csgSpatialIndex.h"
#include "compute/svo/splineField.h"

#include "core/logger.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>

namespace compute::svo {
    void CsgSpatialIndex::clear() {
        m_leaves.clear();
        m_chunkOffset.clear();
        m_chunkLeaf.clear();
        for (auto& level : m_occupied) level.clear();
        m_worldIsCovered = false;
        m_built = false;
        m_stats = CsgSpatialIndexStats{};
    }

    bool CsgSpatialIndex::chunkRangeOf(const WorldBounds& box,
                                       int32_t& x0, int32_t& y0, int32_t& z0,
                                       int32_t& x1, int32_t& y1, int32_t& z1) const {
        if (box.isEmpty() || m_chunkSpan <= 0.0f) return false;

        const auto lo = [this](float v, float origin) {
            return static_cast<int32_t>(std::floor((v - origin) / m_chunkSpan));
        };

        x0 = lo(box.min.x, m_world.worldMin.x);
        y0 = lo(box.min.y, m_world.worldMin.y);
        z0 = lo(box.min.z, m_world.worldMin.z);
        x1 = lo(box.max.x, m_world.worldMin.x);
        y1 = lo(box.max.y, m_world.worldMin.y);
        z1 = lo(box.max.z, m_world.worldMin.z);

        // Clamped to the grid, because a chunk outside it has no index to be stored under
        // and no page to hold anything either.
        x0 = std::max(x0, 0); y0 = std::max(y0, 0); z0 = std::max(z0, 0);
        x1 = std::min<int32_t>(x1, static_cast<int32_t>(m_world.gridX) - 1);
        y1 = std::min<int32_t>(y1, static_cast<int32_t>(m_world.gridY) - 1);
        z1 = std::min<int32_t>(z1, static_cast<int32_t>(m_world.gridZ) - 1);

        return x0 <= x1 && y0 <= y1 && z0 <= z1;
    }

    void CsgSpatialIndex::aggregateUpward() {
        // A mip pyramid over occupancy. Every coarser cascade is derived from LOD0's
        // occupancy rather than from the primitives again, so this costs
        // |occupied chunks| x cascades. Conservative by construction: the chunks tile the
        // unit, so a box overlapping a unit overlaps at least one chunk within it.
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            const CoarseGrid grid = coarseGridFor(m_world.gridX, m_world.gridY, m_world.gridZ, lod);
            m_occupied[lod].assign(grid.cells(), 0u);
        }

        const uint32_t gridX = m_world.gridX;
        const uint32_t gridZ = m_world.gridZ;
        const size_t   cells = static_cast<size_t>(gridX) * m_world.gridY * gridZ;

        for (size_t macroIdx = 0; macroIdx < cells; ++macroIdx) {
            if (m_chunkOffset[macroIdx + 1] == m_chunkOffset[macroIdx]) continue;
            ++m_stats.occupiedChunks;

            const uint32_t cx = static_cast<uint32_t>(macroIdx % gridX);
            const uint32_t cz = static_cast<uint32_t>((macroIdx / gridX) % gridZ);
            const uint32_t cy = static_cast<uint32_t>(macroIdx / (static_cast<size_t>(gridX) * gridZ));

            for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
                const GroupRef unit = coarseGroupOf(static_cast<int32_t>(cx),
                                                    static_cast<int32_t>(cy),
                                                    static_cast<int32_t>(cz), lod,
                                                    m_world.gridX, m_world.gridY, m_world.gridZ);
                if (!unit.valid || unit.index >= m_occupied[lod].size()) continue;
                m_occupied[lod][unit.index] = 1u;
            }
        }

        m_stats.occupiedUnits[0] = m_stats.occupiedChunks;
        for (uint32_t lod = 1; lod < SVO_MAX_LODS; ++lod) {
            uint32_t count = 0;
            for (const uint8_t bit : m_occupied[lod]) count += bit;
            m_stats.occupiedUnits[lod] = count;
        }
    }

    void CsgSpatialIndex::build(const CsgTree& tree,
                                const SvoWorldConfig& world,
                                const std::vector<WorldBounds>& bakedFootprints,
                                uint64_t layerGeneration) {
        const auto began = std::chrono::steady_clock::now();

        clear();

        m_world     = world;
        m_chunkSpan = world.getVoxelSizeX() * static_cast<float>(SVO_PAGE_DIM);

        if (world.gridX == 0 || world.gridY == 0 || world.gridZ == 0 || m_chunkSpan <= 0.0f) {
            // No grid to index against. Answering "yes" to everything is the only safe
            // degradation -- the alternative culls a world nobody has measured.
            m_worldIsCovered = true;
            m_built = true;
            return;
        }

        const std::vector<CsgNode>& nodes = tree.nodes();
        const float band = tree.context().bandMetres;

        // Which nodes are LEAVES. An operator and a procedural layer both compose their
        // children, so their bounds are already covered by the children's -- indexing them
        // as well would put a root-sized box into every cell and defeat the whole index.
        std::vector<uint8_t> hasChild(nodes.size(), 0u);
        for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
            const CsgNode& node = nodes[i];
            for (const uint64_t child : { node.operandA, node.operandB, node.layerContent }) {
                if (child == 0) continue;
                if (tree.indexOf(child) >= nodes.size()) continue;

                // The flag belongs to the PARENT. Setting it on the child instead marks
                // every operand as "not a leaf" and leaves only the roots -- which indexes
                // one world-sized box and culls nothing.
                hasChild[i] = 1u;
            }
        }

        // The reach a leaf's matter can be pulled to, accumulated over every join between
        // it and the root. Memoised per node: the walk is short but every leaf makes it.
        std::vector<float> pathReach(nodes.size(), -1.0f);
        const std::function<float(uint32_t)> reachOf = [&](uint32_t index) -> float {
            if (index >= nodes.size()) return 0.0f;
            if (pathReach[index] >= 0.0f) return pathReach[index];

            const CsgNode& node = nodes[index];
            float own = csgInfluenceDilation(node.joinOp, band, node.joinBlendRadius);
            if (!std::isfinite(own) || own < 0.0f) own = 0.0f;

            float parent = 0.0f;
            if (node.parent != 0) {
                const uint32_t parentIdx = tree.indexOf(node.parent);
                if (parentIdx < nodes.size() && parentIdx != index) parent = reachOf(parentIdx);
            }

            pathReach[index] = own + parent;
            return pathReach[index];
        };

        // Keep one logical leaf per sweep. Chords often share cells, and a
        // small-radius turn must not exhaust the analytical refinement budget.
        std::vector<std::pair<uint32_t,const CsgNode*>> sweeps;
        // ---- collect the leaves -----------------------------------------------------
        for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
            const CsgNode& node = nodes[i];
            if (hasChild[i] || node.isGroup || node.profileOnly) continue;
            if (!node.effectiveEnabled) continue;

            const WorldBounds solid = tree.solidBounds(node.uuid);
            if (solid.isEmpty()) continue;

            Leaf leaf;
            leaf.reach = reachOf(i);
            leaf.box = boundsDilate(solid, leaf.reach);

            if (const ResolvedTransform* global = tree.globalTransform(node.uuid)) {
                leaf.shape = makeProceduralPrimitive(node, *global, solid, band);
            }

            if (leaf.shape) ++m_stats.primitives;
            else            ++m_stats.coverBoxes;

            if (node.sweep) sweeps.emplace_back(uint32_t(m_leaves.size()),&node);
            m_leaves.push_back(std::move(leaf));
            ++m_stats.leaves;
        }

        // A BAKED LAYER IS WORLD. Voxelizing destroys the primitives it baked, so a tree
        // that has been fully baked is EMPTY -- indexing only the AST would answer "air"
        // for the whole scene.
        for (const WorldBounds& footprint : bakedFootprints) {
            if (footprint.isEmpty()) continue;

            Leaf leaf;
            leaf.box = footprint;
            m_leaves.push_back(std::move(leaf));
            ++m_stats.coverBoxes;
            ++m_stats.leaves;
        }

        // ---- two counting passes into CSR --------------------------------------------
        const size_t cells = static_cast<size_t>(world.gridX) * world.gridY * world.gridZ;

        m_chunkOffset.assign(cells + 1, 0u);

        const auto forEachChunk = [this](const WorldBounds& box, auto&& fn) {
            int32_t x0, y0, z0, x1, y1, z1;
            if (!chunkRangeOf(box, x0, y0, z0, x1, y1, z1)) return;

            const uint32_t gridX = m_world.gridX;
            const uint32_t gridZ = m_world.gridZ;

            for (int32_t cy = y0; cy <= y1; ++cy) {
                for (int32_t cz = z0; cz <= z1; ++cz) {
                    const size_t row = static_cast<size_t>(cy) * gridX * gridZ
                                     + static_cast<size_t>(cz) * gridX;
                    for (int32_t cx = x0; cx <= x1; ++cx) fn(row + static_cast<size_t>(cx));
                }
            }
        };

        // Enumerate the transformed chord boxes instead of the sweep hull.
        // The local band already includes every smooth join along the path.
        // Remember each (leaf, cell) only once across overlapping chords.
        std::vector<std::vector<uint32_t>> sweepCells(sweeps.size());
        // The zeroed offset array is scratch until counting starts. Using it
        // here avoids a second full-grid allocation just for span overlap.
        for (size_t i=0; i<sweeps.size(); ++i) {
            const auto [leaf,node]=sweeps[i];
            const auto& transform=tree.globalTransform(node->uuid)->objectToWorld;
            for (const auto& segment : node->sweep->segments()) {
                const auto box=mapBox(transform,boundsDilate({segment.lo,segment.hi},node->sweepBand));
                forEachChunk(box,[&](size_t chunk) {
                    if (m_chunkOffset[chunk]==leaf+1) return;
                    m_chunkOffset[chunk]=leaf+1;
                    sweepCells[i].push_back(uint32_t(chunk));
                });
            }
        }
        for (const auto& chunks:sweepCells)
            for (auto chunk:chunks) m_chunkOffset[chunk]=0;
        const auto visitEntries=[&](auto&& visit) {
            size_t i=0;
            for (uint32_t leaf=0; leaf<m_leaves.size(); ++leaf) {
                if (i<sweeps.size() && sweeps[i].first==leaf) {
                    for (auto chunk:sweepCells[i]) visit(chunk,leaf);
                    ++i;
                } else {
                    forEachChunk(m_leaves[leaf].box,[&](size_t chunk) { visit(chunk,leaf); });
                }
            }
        };

        // Pass 1: how many leaves reach each chunk. Written one past the chunk so the
        // prefix sum below turns counts straight into start offsets.
        visitEntries([&](size_t chunk,uint32_t) { ++m_chunkOffset[chunk + 1]; });

        for (size_t i = 0; i < cells; ++i) m_chunkOffset[i + 1] += m_chunkOffset[i];

        m_stats.entries = m_chunkOffset[cells];
        m_chunkLeaf.resize(m_stats.entries);

        // Pass 2: place them. `cursor` walks each chunk's run as it fills.
        std::vector<uint32_t> cursor(m_chunkOffset.begin(), m_chunkOffset.end() - 1);
        visitEntries([&](size_t chunk,uint32_t leaf) { m_chunkLeaf[cursor[chunk]++] = leaf; });

        aggregateUpward();

        m_stats.treeVersion     = tree.version();
        m_stats.layerGeneration = layerGeneration;
        m_stats.buildMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - began).count());

        m_built = true;

        LOG_INFO("[CsgSpatialIndex] tree v{}, layers g{}: {} leaves ({} primitives, {} cover "
                 "boxes) -> {} chunks, {} entries, {} us.{}",
                 m_stats.treeVersion, m_stats.layerGeneration, m_stats.leaves,
                 m_stats.primitives, m_stats.coverBoxes, m_stats.occupiedChunks,
                 m_stats.entries, m_stats.buildMicros,
                 m_worldIsCovered ? " A leaf covers the world; every query answers yes." : "");
    }

    WorldBounds CsgSpatialIndex::unitBounds(uint32_t lod, uint32_t unitIdx) const {
        WorldBounds box;
        if (lod >= SVO_MAX_LODS) return box;

        const GroupAnchor anchor = coarseGroupAnchor(unitIdx, lod,
                                                     m_world.gridX, m_world.gridY, m_world.gridZ);
        if (!anchor.valid) return box;

        const int32_t span = static_cast<int32_t>(coarseGroupSpan(lod));

        box.min = { m_world.worldMin.x + anchor.cx * m_chunkSpan,
                    m_world.worldMin.y + anchor.cy * m_chunkSpan,
                    m_world.worldMin.z + anchor.cz * m_chunkSpan };
        box.max = { m_world.worldMin.x + (anchor.cx + span) * m_chunkSpan,
                    m_world.worldMin.y + (anchor.cy + span) * m_chunkSpan,
                    m_world.worldMin.z + (anchor.cz + span) * m_chunkSpan };
        return box;
    }

    CsgSpatialIndex::ChunkLeaves CsgSpatialIndex::primitivesInChunk(uint32_t macroIdx) const {
        if (macroIdx + 1 >= m_chunkOffset.size()) return ChunkLeaves{};

        const uint32_t first = m_chunkOffset[macroIdx];
        const uint32_t last  = m_chunkOffset[macroIdx + 1];
        return ChunkLeaves{ m_chunkLeaf.data() + first, last - first };
    }

    const IProceduralPrimitive* CsgSpatialIndex::primitive(uint32_t leafIndex) const {
        if (leafIndex >= m_leaves.size()) return nullptr;
        return m_leaves[leafIndex].shape.get();
    }

    bool CsgSpatialIndex::mayHoldGeometry(uint32_t lod, uint32_t unitIdx) const {
        // Not built, or a leaf so large that localising it was pointless. Both degrade to
        // the answer the old whole-tree hull gave, which is the safe one.
        if (!m_built || m_worldIsCovered) return true;
        if (lod >= SVO_MAX_LODS) return true;

        if (lod > 0) {
            return unitIdx < m_occupied[lod].size() && m_occupied[lod][unitIdx] != 0u;
        }

        const ChunkLeaves leaves = primitivesInChunk(unitIdx);
        if (leaves.empty()) return false;

        // THE ANALYTICAL REFINEMENT. The AABB test has already said these leaves' boxes
        // touch this chunk; a primitive that can bound its own field says whether its
        // SURFACE does. A sphere in the corner of a chunk it only clips answers exactly.
        if (leaves.count > kMaxAnalyticalPerChunk) return true;

        const WorldBounds box = unitBounds(0, unitIdx);
        if (box.isEmpty()) return true;

        for (const uint32_t leafIndex : leaves) {
            const Leaf& leaf = m_leaves[leafIndex];

            // A cover box has no field to ask about -- baked density is not a primitive.
            if (!leaf.shape) return true;

            // Refinement asks the bare primitive. Include the same smooth
            // reach used to admit it, or a bulge across a page face vanishes.
            if (!leaf.shape->evaluateAnalyticalLOD(0, boundsDilate(box, leaf.reach)).definitelyOutside())
                return true;
        }

        return false;
    }

    bool CsgSpatialIndex::mayHoldGeometry(const WorldBounds& box) const {
        if (!m_built || m_worldIsCovered) return true;
        if (!m_stats.entries) return false;

        int32_t x0, y0, z0, x1, y1, z1;
        if (!chunkRangeOf(box, x0, y0, z0, x1, y1, z1)) return false;

        const uint32_t gridX = m_world.gridX;
        const uint32_t gridZ = m_world.gridZ;

        for (int32_t cy = y0; cy <= y1; ++cy) {
            for (int32_t cz = z0; cz <= z1; ++cz) {
                const size_t row = static_cast<size_t>(cy) * gridX * gridZ
                                 + static_cast<size_t>(cz) * gridX;
                // Monotone CSR offsets test a contiguous X interval in O(1).
                const auto end=row+static_cast<size_t>(x1)+1;
                if (end < m_chunkOffset.size() && m_chunkOffset[end]!=m_chunkOffset[row+x0]) return true;
            }
        }
        return false;
    }
}
