#include "compute/svo/csgCompiler.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/splineField.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace DirectX;

namespace compute::svo {
namespace {
    constexpr uint32_t kNoNode = UINT32_MAX;

    struct LocalNode {
        bool     isLeaf = false;

        uint32_t leafIndex = 0;
        uint32_t pushOp    = CSG_OP_PUSH_EMPTY;

        core::VoxelBlendMode op = core::VoxelBlendMode::Union;
        float    k = 0.0f;
        uint32_t a = kNoNode;
        uint32_t b = kNoNode;

        uint8_t depth = 1;
    };

    uint32_t pushOpcodeFor(core::VoxelPrimitiveKind kind) {
        switch (kind) {
        case core::VoxelPrimitiveKind::Sphere:   return CSG_OP_PUSH_SPHERE;
        case core::VoxelPrimitiveKind::Rock:     return CSG_OP_PUSH_ROCK;
        case core::VoxelPrimitiveKind::Box:      return CSG_OP_PUSH_BOX;
        case core::VoxelPrimitiveKind::Cylinder: return CSG_OP_PUSH_CYLINDER;
        case core::VoxelPrimitiveKind::Capsule:  return CSG_OP_PUSH_CAPSULE;
        case core::VoxelPrimitiveKind::Cone:
        case core::VoxelPrimitiveKind::TruncatedCone: return CSG_OP_PUSH_CONE;
        case core::VoxelPrimitiveKind::Mesh: return CSG_OP_PUSH_MESH;
        case core::VoxelPrimitiveKind::Spline: return CSG_OP_PUSH_SPLINE;
        case core::VoxelPrimitiveKind::Torus: return CSG_OP_PUSH_TORUS;
        case core::VoxelPrimitiveKind::Count:
        default:                                 return CSG_OP_PUSH_EMPTY;
        }
    }

    bool isCommutative(core::VoxelBlendMode op) {
        return op == core::VoxelBlendMode::Union
            || op == core::VoxelBlendMode::SmoothUnion
            || op == core::VoxelBlendMode::Intersect;
    }

    inline void mixHash(uint32_t& hash, uint32_t value) {
        hash ^= value;
        hash *= 16777619u;
    }

    class Compiler {
    public:
        Compiler(const CsgTree& tree, const WorldBounds& query, uint64_t onlyLayer,
                 bool seedDensity)
            : m_tree(tree), m_query(query), m_onlyLayer(onlyLayer), m_seedDensity(seedDensity) {}

        CsgProgramBuild run();

    private:
        uint32_t compileNode(uint64_t uuid);

        uint32_t addLeaf(const CsgNode& node);

        bool fillLeafShape(const CsgNode& node, CsgLeaf& leaf) const;

        uint32_t makeOperator(core::VoxelBlendMode op, float k, uint32_t a, uint32_t b);

        void emit(uint32_t node);

        const CsgTree&    m_tree;
        const WorldBounds m_query;

        const uint64_t    m_onlyLayer = 0;
        const bool        m_seedDensity;

        std::vector<LocalNode> m_nodes;
        CsgProgramBuild        m_build;

        uint32_t m_opCount   = 0;
        uint32_t m_leafCount = 0;
        bool     m_overflow  = false;

        bool     m_usesCanvas = false;
    };

    uint32_t Compiler::addLeaf(const CsgNode& node) {
        if (m_leafCount >= kCsgMaxLeaves) { m_overflow = true; return kNoNode; }

        const ResolvedTransform* resolved = m_tree.globalTransform(node.uuid);
        if (!resolved || resolved->singular) return kNoNode;

        if (node.sweep && !node.sweep->intersects(mapBox(resolved->worldToObject,m_query),node.sweepBand))
            return kNoNode;
        CsgLeaf& leaf = m_build.program.leaves[m_leafCount];
        leaf = CsgLeaf{};

        std::memcpy(leaf.worldToLocal, resolved->worldToObject.m, sizeof(leaf.worldToLocal));
        leaf.lipschitz = resolved->lipschitz;

        const WorldBounds influence = m_tree.influenceBounds(node.uuid);
        if (influence.isEmpty()) return kNoNode;

        leaf.boxMin[0] = influence.min.x; leaf.boxMin[1] = influence.min.y; leaf.boxMin[2] = influence.min.z;
        leaf.boxMax[0] = influence.max.x; leaf.boxMax[1] = influence.max.y; leaf.boxMax[2] = influence.max.z;

        if (!fillLeafShape(node, leaf)) return kNoNode;

        leaf.shapeOp = pushOpcodeFor(node.kind);
        leaf._pad = m_tree.indexOf(node.uuid);
        return m_leafCount++;
    }

    bool Compiler::fillLeafShape(const CsgNode& node, CsgLeaf& leaf) const {
        const CsgShapeSnapshot& shape = node.shape;
        if (!shape.valid) return false;

        leaf.centre[0] = shape.centre[0];
        leaf.centre[1] = shape.centre[1];
        leaf.centre[2] = shape.centre[2];

        switch (node.kind) {
        case core::VoxelPrimitiveKind::Sphere:
            leaf.radius = std::fabs(shape.radius);
            return leaf.radius > 0.0f;

        case core::VoxelPrimitiveKind::Rock:
            leaf.radius         = std::fabs(shape.radius);
            leaf.ridgeAmplitude = shape.ridgeAmplitude;
            leaf.noiseFrequency = shape.noiseFrequency;
            leaf.warpStrength   = shape.warpStrength;
            leaf.octaves        = std::clamp<uint32_t>(shape.octaves, 1u, 8u);
            leaf.seed           = shape.seed;
            return leaf.radius > 0.0f;

        case core::VoxelPrimitiveKind::Box: {
            leaf.extents[0] = std::fabs(shape.extents[0]) * 0.5f;
            leaf.extents[1] = std::fabs(shape.extents[1]) * 0.5f;
            leaf.extents[2] = std::fabs(shape.extents[2]) * 0.5f;

            const float smallest = std::min({ leaf.extents[0], leaf.extents[1], leaf.extents[2] });
            leaf.cornerRadius = std::clamp(std::fabs(shape.cornerRadius), 0.0f, smallest);

            return leaf.extents[0] + leaf.extents[1] + leaf.extents[2] > 0.0f;
        }

        case core::VoxelPrimitiveKind::Cylinder:
            leaf.radius     = std::fabs(shape.radius);
            leaf.halfHeight = std::fabs(shape.height) * 0.5f;

            leaf.cornerRadius = std::clamp(std::fabs(shape.cornerRadius), 0.0f,
                                           std::min(leaf.radius, leaf.halfHeight));

            return leaf.radius > 0.0f && leaf.halfHeight > 0.0f;

        case core::VoxelPrimitiveKind::Cone:
        case core::VoxelPrimitiveKind::TruncatedCone:
            leaf.radius = shape.radius;
            leaf.secondaryRadius = shape.upperRadius;
            leaf.halfHeight = 0.5f * shape.height;
            return leaf.radius >= 0 && leaf.secondaryRadius >= 0
                && leaf.radius + leaf.secondaryRadius > 0 && leaf.halfHeight > 0;

        case core::VoxelPrimitiveKind::Mesh:
            return node.mesh != nullptr;
        case core::VoxelPrimitiveKind::Spline:
            leaf.radius = node.sweepBand;
            return node.sweep != nullptr;
        case core::VoxelPrimitiveKind::Torus:
            leaf.radius = shape.radius;
            leaf.secondaryRadius = shape.upperRadius;
            return leaf.radius > 0 && leaf.secondaryRadius > 0;

        case core::VoxelPrimitiveKind::Capsule:
            leaf.radius = std::fabs(shape.radius);

            leaf.halfHeight = std::fabs(shape.height) * 0.5f;

            return leaf.radius > 0.0f;

        case core::VoxelPrimitiveKind::Count:
        default:
            return false;
        }
    }

    uint32_t Compiler::makeOperator(core::VoxelBlendMode op, float k, uint32_t a, uint32_t b) {
        LocalNode node;
        node.op = op;
        node.k  = k;
        node.a  = a;
        node.b  = b;

        const uint8_t da = (a == kNoNode) ? 1u : m_nodes[a].depth;
        const uint8_t db = (b == kNoNode) ? 1u : m_nodes[b].depth;
        // emit() puts the deeper branch first only for commutative joins.
        // For subtraction A must stay live while the whole of B evaluates.
        node.depth = isCommutative(op) && db > da ? db
                    : std::max(da, static_cast<uint8_t>(db + 1u));

        m_nodes.push_back(node);
        return static_cast<uint32_t>(m_nodes.size() - 1);
    }

    uint32_t Compiler::compileNode(uint64_t uuid) {
        if (uuid == 0) return kNoNode;

        const CsgNode* node = m_tree.find(uuid);
        if (!node) return kNoNode;

        if (node->profileOnly || !node->effectiveEnabled) return kNoNode;

        if (node->isProceduralLayer) return compileNode(node->layerContent);

        if (!node->isOperator) {
            if (!boundsOverlap(m_tree.influenceBounds(uuid), m_query)) return kNoNode;

            if (node->isLayer) {
                if (!node->isCanvasLayer) return kNoNode;

                LocalNode canvas;
                canvas.isLeaf    = true;
                canvas.pushOp    = CSG_OP_PUSH_CANVAS;
                canvas.leafIndex = 0;
                canvas.depth     = 1;

                m_nodes.push_back(canvas);
                m_usesCanvas = true;
                return static_cast<uint32_t>(m_nodes.size() - 1);
            }

            if (!node->isPrimitive) return kNoNode;

            const uint32_t leafIndex = addLeaf(*node);
            if (leafIndex == kNoNode) return kNoNode;

            LocalNode local;
            local.isLeaf    = true;
            local.leafIndex = leafIndex;
            local.pushOp    = pushOpcodeFor(node->kind);
            local.depth     = 1;

            m_nodes.push_back(local);
            return static_cast<uint32_t>(m_nodes.size() - 1);
        }

        uint32_t a = compileNode(node->operandA);
        uint32_t b = compileNode(node->operandB);

        switch (node->op) {
        case core::VoxelBlendMode::Union:
        case core::VoxelBlendMode::SmoothUnion:
            if (a == kNoNode) return b;
            if (b == kNoNode) return a;
            break;

        case core::VoxelBlendMode::Subtract:
        case core::VoxelBlendMode::SmoothSubtract:
            if (a == kNoNode) return kNoNode;
            if (b == kNoNode) return a;
            break;

        case core::VoxelBlendMode::Intersect:
            if (a == kNoNode || b == kNoNode) return kNoNode;
            break;

        case core::VoxelBlendMode::Count:
        default:
            if (a == kNoNode) return b;
            if (b == kNoNode) return a;
            break;
        }

        return makeOperator(node->op, node->blendRadius, a, b);
    }

    void Compiler::emit(uint32_t index) {
        if (index == kNoNode || m_overflow) return;

        const LocalNode node = m_nodes[index];

        if (node.isLeaf) {
            if (m_opCount >= kCsgMaxOps) { m_overflow = true; return; }

            m_build.program.ops[m_opCount]    = csgEncodeOp(node.pushOp, node.leafIndex);
            m_build.program.kTable[m_opCount] = 0.0f;
            ++m_opCount;
            return;
        }

        uint32_t first  = node.a;
        uint32_t second = node.b;

        if (isCommutative(node.op)) {
            const uint8_t da = (node.a == kNoNode) ? 0u : m_nodes[node.a].depth;
            const uint8_t db = (node.b == kNoNode) ? 0u : m_nodes[node.b].depth;
            if (db > da) std::swap(first, second);
        }

        emit(first);
        emit(second);

        if (m_opCount >= kCsgMaxOps) { m_overflow = true; return; }

        m_build.program.ops[m_opCount]    = csgEncodeOp(csgBinaryOpcode(node.op), m_opCount);
        m_build.program.kTable[m_opCount] = core::voxelBlendModeIsSmooth(node.op)
                                          ? std::max(node.k, 0.0f) : 0.0f;
        ++m_opCount;
    }

    CsgProgramBuild Compiler::run() {
        m_build = CsgProgramBuild{};

        uint32_t accumulator = kNoNode;
        bool     touched     = false;

        if (m_onlyLayer != 0) {
            const CsgNode* layer = m_tree.find(m_onlyLayer);
            const uint32_t compiled = !layer                    ? kNoNode
                                    : layer->isProceduralLayer  ? compileNode(layer->layerContent)
                                                                : compileNode(m_onlyLayer);
            if (compiled == kNoNode) {
                m_build.isBaseOnly = true;

                // An overflow can drop every leaf on the way down and arrive here with
                // nothing compiled. Without this the build would claim the box is empty
                // when the truth is that too much of the tree reaches it.
                m_build.overflowed = m_overflow;
                m_build.isEmpty    = !m_overflow;
                return m_build;
            }
            accumulator = compiled;
            touched     = true;
        }

        // Seed the stack, never a grouped operand. A nested A-B still means
        // exactly A-B. A subtract-only *layer* now cuts the terrain even on
        // pages where every additive layer was culled. Single-object export
        // keeps its previous unseeded expression.
        if (m_seedDensity && !m_onlyLayer) {
            LocalNode density;
            density.isLeaf = true;
            density.pushOp = CSG_OP_PUSH_DENSITY;
            accumulator = static_cast<uint32_t>(m_nodes.size());
            m_nodes.push_back(density);
        }

        for (const uint64_t layerUuid : m_tree.layerStack()) {
            if (m_onlyLayer != 0) break;

            const CsgNode* layer = m_tree.find(layerUuid);
            if (!layer) continue;

            const uint32_t compiled = layer->isProceduralLayer
                                    ? compileNode(layer->layerContent)
                                    : compileNode(layerUuid);
            if (compiled == kNoNode) {
                // A spatially culled intersection operand contributes empty
                // space. Skipping it would restore A in every page outside B.
                if (layer->isProceduralLayer && layer->op == core::VoxelBlendMode::Intersect) {
                    const auto* content = m_tree.find(layer->layerContent);
                    if (content && content->usableMask()) {
                        accumulator = kNoNode;
                        if (m_seedDensity) {
                            // A seeded intersection with air must write air.
                            // Skipping the page would leave the input intact.
                            LocalNode empty;
                            empty.isLeaf = true;
                            accumulator = static_cast<uint32_t>(m_nodes.size());
                            m_nodes.push_back(empty);
                            touched = true;
                        }
                    }
                }
                continue;
            }

            const core::VoxelBlendMode stackOp =
                layer->isProceduralLayer ? layer->op : core::VoxelBlendMode::Union;
            const float stackRadius =
                layer->isProceduralLayer ? layer->blendRadius : 0.0f;

            touched = true;

            if (accumulator == kNoNode) {
                switch (stackOp) {
                case core::VoxelBlendMode::Subtract:
                case core::VoxelBlendMode::SmoothSubtract:
                case core::VoxelBlendMode::Intersect:
                    continue;

                case core::VoxelBlendMode::Union:
                case core::VoxelBlendMode::SmoothUnion:
                case core::VoxelBlendMode::Count:
                default:
                    accumulator = compiled;
                    continue;
                }
            }

            accumulator = makeOperator(stackOp, stackRadius, accumulator, compiled);
        }

        if (!touched || accumulator == kNoNode) {
            m_build.isBaseOnly = true;
            m_build.overflowed = m_overflow;
            m_build.isEmpty    = !m_overflow
                              && m_tree.layerStack().empty() && m_tree.nodeCount() == 0;
            return m_build;
        }

        emit(accumulator);

        const uint8_t depth = m_nodes[accumulator].depth;
        if (depth > kCsgMaxStack) m_overflow = true;

        if (m_overflow) {
            m_build = CsgProgramBuild{};
            m_build.isBaseOnly = true;
            m_build.overflowed = true;
            return m_build;
        }

        CsgProgramHeader& header = m_build.program.header;
        header.opCount       = static_cast<uint16_t>(m_opCount);
        header.leafCount     = static_cast<uint16_t>(m_leafCount);
        header.maxStackDepth = depth;
        header.form          = static_cast<uint8_t>(depth <= 2 ? CsgProgramForm::Accumulator
                                                               : CsgProgramForm::General);

        header.flags         = m_usesCanvas ? kCsgFlagReadsCanvas : 0u;
        if (m_seedDensity && !m_onlyLayer) header.flags |= kCsgFlagReadsDensity;
        header.programBytes  = csgProgramBytes(m_leafCount);

        // Preserve the full reach of smooth blends on the way to the final
        // quantiser, including later layers outside the immediate subtree.
        float smoothReach = 0;
        for (uint32_t i = 0; i < m_opCount; ++i) smoothReach += m_build.program.kTable[i];
        for (uint32_t i = 0; i < m_leafCount; ++i) {
            auto& leaf = m_build.program.leaves[i];
            if (leaf.shapeOp == CSG_OP_PUSH_MESH) leaf.radius = smoothReach;
        }
        uint32_t hash = 2166136261u;
        for (uint32_t i = 0; i < m_opCount; ++i) {
            mixHash(hash, m_build.program.ops[i]);

            uint32_t kBits = 0;
            std::memcpy(&kBits, &m_build.program.kTable[i], sizeof(kBits));
            mixHash(hash, kBits);
        }
        for (uint32_t i = 0; i < m_leafCount; ++i) {
            const auto* words = reinterpret_cast<const uint32_t*>(&m_build.program.leaves[i]);
            for (size_t w = 0; w < sizeof(CsgLeaf) / sizeof(uint32_t); ++w) mixHash(hash, words[w]);
        }
        header.hash = hash;

        return m_build;
    }

}

CsgProgramBuild compileCsgProgram(const CsgTree& tree, const WorldBounds& chunkQuery,
                                  uint64_t onlyLayerUuid, bool seedDensity) {
    Compiler compiler(tree, chunkQuery, onlyLayerUuid, seedDensity);
    return compiler.run();
}

namespace {
    // The world box of a page-local voxel range [lo, hi] inclusive, inflated by one step
    // on every side. The inflation is not decoration: it is the same margin
    // csgChunkQueryBounds and csgCoarseQueryBounds already add, so a whole-page range
    // reproduces those two byte for byte and a split changes nothing about the box the
    // undivided page would have asked about.
    WorldBounds subBoxBounds(const CsgPageQuery& page,
                             const uint32_t (&lo)[3], const uint32_t (&hi)[3]) {
        const float step = page.voxelStep;

        WorldBounds box;
        box.min = { page.originWorld[0] + (float)lo[0] * step - step,
                    page.originWorld[1] + (float)lo[1] * step - step,
                    page.originWorld[2] + (float)lo[2] * step - step };
        box.max = { page.originWorld[0] + (float)(hi[0] + 1u) * step + step,
                    page.originWorld[1] + (float)(hi[1] + 1u) * step + step,
                    page.originWorld[2] + (float)(hi[2] + 1u) * step + step };
        return box;
    }

    struct PieceSplitter {
        const CsgTree&                tree;
        const CsgPageQuery&           page;
        uint64_t                      onlyLayer;
        uint32_t                      maxPieces;
        std::vector<CsgProgramPiece>& out;
        bool                          seedDensity;

        void split(const uint32_t (&lo)[3], const uint32_t (&hi)[3]) {
            if (out.size() >= maxPieces) return;

            const CsgProgramBuild build =
                compileCsgProgram(tree, subBoxBounds(page, lo, hi), onlyLayer, seedDensity);

            if (!build.overflowed) {
                if (build.isBaseOnly) return;

                CsgProgramPiece& piece = out.emplace_back();
                piece.program = build.program;
                for (uint32_t a = 0; a < 3; ++a) { piece.min[a] = lo[a]; piece.max[a] = hi[a]; }
                return;
            }

            // Halve the longest axis rather than octree-splitting: one axis at a time
            // converges just as surely and costs half a compile per level, and a page that
            // is thin on one axis never pays for a subdivision it does not need.
            uint32_t axis  = 0;
            uint32_t width = hi[0] - lo[0];
            for (uint32_t a = 1; a < 3; ++a) {
                if (hi[a] - lo[a] > width) { width = hi[a] - lo[a]; axis = a; }
            }

            if (width == 0) {
                // A single voxel that still overflows: more than kCsgMaxLeaves primitives
                // reach one sample of this cascade, and there is nothing left to divide.
                // The piece is recorded so the count reaches a log, and it carries no
                // program -- an overflowed build is wiped, and handing the kernel a zeroed
                // header makes it read a garbage length and walk off the end of its shared
                // memory. The caller skips a piece with no ops.
                CsgProgramPiece& piece = out.emplace_back();
                piece.truncated = true;
                for (uint32_t a = 0; a < 3; ++a) { piece.min[a] = lo[a]; piece.max[a] = hi[a]; }
                return;
            }

            const uint32_t mid = lo[axis] + width / 2u;

            uint32_t aLo[3] = { lo[0], lo[1], lo[2] };
            uint32_t aHi[3] = { hi[0], hi[1], hi[2] };
            aHi[axis] = mid;

            uint32_t bLo[3] = { lo[0], lo[1], lo[2] };
            uint32_t bHi[3] = { hi[0], hi[1], hi[2] };
            bLo[axis] = mid + 1u;

            split(aLo, aHi);
            split(bLo, bHi);
        }
    };
}

uint32_t compileCsgPageProgram(const CsgTree& tree, const CsgPageQuery& page,
                               uint64_t onlyLayerUuid, uint32_t maxPieces,
                               std::vector<CsgProgramPiece>& out, bool seedDensity) {
    out.clear();
    if (page.dim == 0 || !(page.voxelStep > 0.0f) || maxPieces == 0) return 0;

    const uint32_t lo[3] = { 0u, 0u, 0u };
    const uint32_t hi[3] = { page.dim - 1u, page.dim - 1u, page.dim - 1u };

    PieceSplitter splitter{ tree, page, onlyLayerUuid, maxPieces, out, seedDensity };
    splitter.split(lo, hi);

    return static_cast<uint32_t>(out.size());
}

WorldBounds csgChunkQueryBounds(const SvoWorldConfig& config,
                                int32_t cx, int32_t cy, int32_t cz) {
    WorldBounds bounds;

    const float voxelSize = config.getVoxelSizeX();
    if (!(voxelSize > 0.0f)) return bounds;

    const float chunkExtent = voxelSize * static_cast<float>(SVO_PAGE_DIM);

    const float minX = config.worldMin.x + static_cast<float>(cx) * chunkExtent;
    const float minY = config.worldMin.y + static_cast<float>(cy) * chunkExtent;
    const float minZ = config.worldMin.z + static_cast<float>(cz) * chunkExtent;

    bounds.min = { minX - voxelSize, minY - voxelSize, minZ - voxelSize };
    bounds.max = { minX + chunkExtent + voxelSize,
                   minY + chunkExtent + voxelSize,
                   minZ + chunkExtent + voxelSize };
    return bounds;
}

WorldBounds csgCoarseQueryBounds(const SvoWorldConfig& config,
                                 int32_t gx, int32_t gy, int32_t gz, uint32_t lod) {
    WorldBounds bounds;

    const float baseVoxel = config.getVoxelSizeX();
    if (!(baseVoxel > 0.0f) || lod >= SVO_MAX_LODS) return bounds;

    const float step   = coarseWorldStep(baseVoxel, lod);
    const float extent = coarsePageWorldSpan(baseVoxel, lod);

    const float minX = coarsePageWorldOrigin(config.worldMin.x, gx, baseVoxel, lod);
    const float minY = coarsePageWorldOrigin(config.worldMin.y, gy, baseVoxel, lod);
    const float minZ = coarsePageWorldOrigin(config.worldMin.z, gz, baseVoxel, lod);

    bounds.min = { minX - step, minY - step, minZ - step };
    bounds.max = { minX + extent + step,
                   minY + extent + step,
                   minZ + extent + step };
    return bounds;
}

}
