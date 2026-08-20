#include "compute/svo/csgCompiler.h"
#include "compute/svo/coarsePageSpace.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace DirectX;

namespace compute::svo {

namespace {

    constexpr uint32_t kNoNode = UINT32_MAX;

    // ========================================================================
    // THE LOCAL IR
    //
    // One node per surviving piece of the expression, built bottom-up. Not the
    // bytecode: emission needs to reorder commutative operands (Sethi-Ullman)
    // and to know each subtree's stack depth, and both are far easier over a
    // tree than over an array that has already been flattened.
    //
    // EMPTY is the absence of a node -- kNoNode -- rather than a node with an
    // EMPTY opcode. That is what makes the folding rules below plain `if`s
    // instead of a constant-propagation pass.
    // ========================================================================
    struct LocalNode {
        bool     isLeaf = false;

        // Leaf
        uint32_t leafIndex = 0;
        uint32_t pushOp    = CSG_OP_PUSH_EMPTY;

        // Operator
        core::VoxelBlendMode op = core::VoxelBlendMode::Union;
        float    k = 0.0f;
        uint32_t a = kNoNode;
        uint32_t b = kNoNode;

        /// Ershov number: the stack depth evaluating this subtree needs.
        uint8_t depth = 1;
    };

    /// The push opcode for a primitive kind. A switch rather than a table so
    /// that adding a kind fails to compile here rather than silently emitting
    /// PUSH_EMPTY and producing a shape that is simply absent.
    uint32_t pushOpcodeFor(core::VoxelPrimitiveKind kind) {
        switch (kind) {
        case core::VoxelPrimitiveKind::Sphere:   return CSG_OP_PUSH_SPHERE;
        case core::VoxelPrimitiveKind::Rock:     return CSG_OP_PUSH_ROCK;
        case core::VoxelPrimitiveKind::Box:      return CSG_OP_PUSH_BOX;
        case core::VoxelPrimitiveKind::Cylinder: return CSG_OP_PUSH_CYLINDER;
        case core::VoxelPrimitiveKind::Capsule:  return CSG_OP_PUSH_CAPSULE;
        case core::VoxelPrimitiveKind::Count:
        default:                                 return CSG_OP_PUSH_EMPTY;
        }
    }

    /// True for the operators whose operands may be emitted in either order.
    /// Subtract is not one: max(dA, -dB) is not max(dB, -dA), and swapping them
    /// carves the wrong shape out of the wrong operand.
    bool isCommutative(core::VoxelBlendMode op) {
        return op == core::VoxelBlendMode::Union
            || op == core::VoxelBlendMode::SmoothUnion
            || op == core::VoxelBlendMode::Intersect;
    }

    inline void mixHash(uint32_t& hash, uint32_t value) {
        hash ^= value;
        hash *= 16777619u;   // FNV-1a
    }

    // ========================================================================
    // THE COMPILER
    // ========================================================================
    class Compiler {
    public:
        Compiler(const CsgTree& tree, const WorldBounds& query, uint64_t onlyLayer)
            : m_tree(tree), m_query(query), m_onlyLayer(onlyLayer) {}

        CsgProgramBuild run();

    private:
        /// One node of the authored tree against the chunk box. Returns an index
        /// into m_nodes, or kNoNode for EMPTY.
        uint32_t compileNode(uint64_t uuid);

        /// Adds a leaf's parameter block, or kNoNode if the table is full.
        uint32_t addLeaf(const CsgNode& node);

        /// Fills the shape-specific half of a leaf. THE ONLY PLACE authored full
        /// sizes become the half-sizes every closed-form SDF wants.
        bool fillLeafShape(const CsgNode& node, CsgLeaf& leaf) const;

        uint32_t makeOperator(core::VoxelBlendMode op, float k, uint32_t a, uint32_t b);

        /// Postfix emission, deepest-commutative-operand first.
        void emit(uint32_t node);

        const CsgTree&    m_tree;
        const WorldBounds m_query;

        /// 0 = the whole stack. Otherwise the one procedural layer this program
        /// is for -- see compileCsgProgram()'s `onlyLayerUuid`.
        const uint64_t    m_onlyLayer = 0;

        std::vector<LocalNode> m_nodes;
        CsgProgramBuild        m_build;

        uint32_t m_opCount   = 0;
        uint32_t m_leafCount = 0;
        bool     m_overflow  = false;

        /// Set when a canvas leaf is emitted, so the header can tell the
        /// dispatcher this program needs the heightfield texture.
        bool     m_usesCanvas = false;
    };

    uint32_t Compiler::addLeaf(const CsgNode& node) {
        if (m_leafCount >= kCsgMaxLeaves) { m_overflow = true; return kNoNode; }

        const ResolvedTransform* resolved = m_tree.globalTransform(node.uuid);
        if (!resolved || resolved->singular) return kNoNode;

        CsgLeaf& leaf = m_build.program.leaves[m_leafCount];
        leaf = CsgLeaf{};

        std::memcpy(leaf.worldToLocal, resolved->worldToObject.m, sizeof(leaf.worldToLocal));
        leaf.lipschitz = resolved->lipschitz;

        // The INFLUENCE box, not the solid one. Outside it the leaf's true
        // distance exceeds the parent's reach, so the operator above is the
        // identity there and kFarAway reproduces it exactly. Using the solid box
        // instead would truncate every smooth blend at the box edge -- the
        // fillet cut off precisely where it was widest.
        const WorldBounds influence = m_tree.influenceBounds(node.uuid);
        if (influence.isEmpty()) return kNoNode;

        leaf.boxMin[0] = influence.min.x; leaf.boxMin[1] = influence.min.y; leaf.boxMin[2] = influence.min.z;
        leaf.boxMax[0] = influence.max.x; leaf.boxMax[1] = influence.max.y; leaf.boxMax[2] = influence.max.z;

        if (!fillLeafShape(node, leaf)) return kNoNode;

        leaf.shapeOp = pushOpcodeFor(node.kind);
        return m_leafCount++;
    }

    bool Compiler::fillLeafShape(const CsgNode& node, CsgLeaf& leaf) const {
        // ⚠️ THE TREE, NOT THE REGISTRY. This function used to reach through
        // `m_tree.registry()` and `try_get<...>(entity)` for every leaf it
        // resolved, which made a compile only legal on the thread that owns the
        // scene. `CsgTree::rebuild()` now copies the scalars in (see
        // CsgShapeSnapshot), so a compile is a pure function of the tree and the
        // query box -- which is what lets the offline bake run on a worker while
        // the editor keeps editing.
        const CsgShapeSnapshot& shape = node.shape;
        if (!shape.valid) return false;

        // ====================================================================
        // FULL SIZES BECOME HALF SIZES HERE, AND NOWHERE ELSE.
        //
        // The components author what a user types -- a box IS `extents` wide, a
        // cylinder IS `height` tall. Every closed-form SDF is written about the
        // origin and wants half of that. Doing the conversion at each point of
        // use would put a `* 0.5f` in the bounds code, here and in the kernel,
        // and the copy that got left out would be a shape twice the size in
        // whichever field forgot it.
        //
        // The snapshot deliberately carries the AUTHORED numbers so that this
        // stays the one place -- see CsgShapeSnapshot.
        // ====================================================================
        leaf.centre[0] = shape.centre[0];
        leaf.centre[1] = shape.centre[1];
        leaf.centre[2] = shape.centre[2];

        switch (node.kind) {
        case core::VoxelPrimitiveKind::Sphere:
            // A cave carries the same fields under a different component, and
            // means a sphere under a Subtract -- which is what it always meant.
            // Both arrive here as one snapshot; the tree resolved which.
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

            // Clamped to half the SMALLEST extent. Past that, sdBox(p, half - r)
            // takes a negative half-extent and the box turns inside out -- a
            // shape that is solid everywhere except where it should be.
            const float smallest = std::min({ leaf.extents[0], leaf.extents[1], leaf.extents[2] });
            leaf.cornerRadius = std::clamp(std::fabs(shape.cornerRadius), 0.0f, smallest);

            return leaf.extents[0] + leaf.extents[1] + leaf.extents[2] > 0.0f;
        }

        case core::VoxelPrimitiveKind::Cylinder:
            leaf.radius     = std::fabs(shape.radius);
            leaf.halfHeight = std::fabs(shape.height) * 0.5f;

            // Same clamp, against the smaller of the two dimensions it rounds.
            leaf.cornerRadius = std::clamp(std::fabs(shape.cornerRadius), 0.0f,
                                           std::min(leaf.radius, leaf.halfHeight));

            return leaf.radius > 0.0f && leaf.halfHeight > 0.0f;

        case core::VoxelPrimitiveKind::Capsule:
            leaf.radius = std::fabs(shape.radius);

            // A height of 0 is legal and is exactly a sphere -- the segment
            // degenerates to a point and the caps become the whole shape.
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

        // ERSHOV NUMBER. depth(leaf) = 1; depth(op(a,b)) = da == db ? da+1 :
        // max(da,db). The +1 only when the two subtrees are equally deep is what
        // makes a left-deep chain of any length need a stack of two -- and a
        // left-deep chain is what every migrated scene and most authored ones
        // are, which is what keeps them on the accumulator fast path.
        const uint8_t da = (a == kNoNode) ? 1u : m_nodes[a].depth;
        const uint8_t db = (b == kNoNode) ? 1u : m_nodes[b].depth;
        node.depth = (da == db) ? static_cast<uint8_t>(da + 1u) : std::max(da, db);

        m_nodes.push_back(node);
        return static_cast<uint32_t>(m_nodes.size() - 1);
    }

    uint32_t Compiler::compileNode(uint64_t uuid) {
        if (uuid == 0) return kNoNode;

        const CsgNode* node = m_tree.find(uuid);
        if (!node) return kNoNode;

        // A muted node -- or one under a muted ancestor -- compiles to EMPTY,
        // which the operator folds below carry upward on their own.
        if (!node->effectiveEnabled) return kNoNode;

        // --- a procedural layer, met from inside the tree --------------------
        //
        // Reachable when a layer has been dropped into an operator's slot. It is
        // a pass-through: the layer's own blend mode says how it meets what is
        // beneath it in the STACK, and there is nothing beneath it here, so the
        // node contributes exactly its content.
        if (node->isProceduralLayer) return compileNode(node->layerContent);

        // --- leaves ---------------------------------------------------------
        if (!node->isOperator) {
            // THE PRUNE, applied to every leaf kind before any of them is
            // resolved. A node whose influence box misses this chunk cannot
            // change any voxel in it, so it is not in the program at all.
            if (!boundsOverlap(m_tree.influenceBounds(uuid), m_query)) return kNoNode;

            // The BASE SUBSTRATE. The canvas is a heightfield sampled directly
            // by the interpreter rather than a shape with a transform, so it
            // gets an opcode and no leaf record -- see CSG_OP_PUSH_CANVAS.
            //
            // A frozen layer has no opcode yet and folds to EMPTY, which is what
            // an unpopulated layer should compile to anyway.
            if (node->isLayer) {
                // The tree decided which kind of substrate this is at rebuild()
                // time; asking the registry here is what stopped a compile being
                // thread-safe. See CsgShapeSnapshot.
                if (!node->isCanvasLayer) return kNoNode;

                LocalNode canvas;
                canvas.isLeaf    = true;
                canvas.pushOp    = CSG_OP_PUSH_CANVAS;
                canvas.leafIndex = 0;      // unread: the canvas has no leaf record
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

        // --- operators ------------------------------------------------------
        uint32_t a = compileNode(node->operandA);
        uint32_t b = compileNode(node->operandB);

        // ====================================================================
        // THE SIMPLIFICATION LATTICE
        //
        //                  A = EMPTY   B = EMPTY   B outside influence
        //   Union          -> B        -> A        -> A
        //   SmoothUnion    -> B        -> A        -> A
        //   Subtract       -> EMPTY    -> A        -> A
        //   SmoothSubtract -> EMPTY    -> A        -> A
        //   Intersect      -> EMPTY    -> EMPTY    -> EMPTY
        //
        // Written out as one switch rather than folded into a generic min/max
        // constant propagation, because the Intersect row is the one that gets
        // pattern-matched into the shape of the other four -- and the result is
        // a world that is solid everywhere the intersection is not.
        // ====================================================================
        switch (node->op) {
        case core::VoxelBlendMode::Union:
        case core::VoxelBlendMode::SmoothUnion:
            if (a == kNoNode) return b;
            if (b == kNoNode) return a;
            break;

        case core::VoxelBlendMode::Subtract:
        case core::VoxelBlendMode::SmoothSubtract:
            // A disappearing kills the node: there is nothing left to carve.
            // B disappearing leaves A untouched: the carving is happening
            // somewhere this chunk cannot see. That asymmetry is §2.2's
            // monotonicity expressed as control flow.
            if (a == kNoNode) return kNoNode;
            if (b == kNoNode) return a;
            break;

        case core::VoxelBlendMode::Intersect:
            // NOT the identity rule. A chunk that misses either operand of an
            // intersection is AIR, not the other operand.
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

        // SETHI-ULLMAN: emit the deeper operand FIRST, so the shallower one is
        // evaluated while the stack is at its lowest. Free, and it reduces the
        // depth of a skewed tree by one slot per level.
        //
        // Only for the commutative operators. Subtract is emitted in slot order
        // however lopsided it is, because the stack order IS the operand order
        // and swapping them carves A out of B.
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

        // ====================================================================
        // THE LAYER FOLD. THERE IS NO IMPLICIT BASE.
        //
        // The old compiler seeded the accumulator with CSG_OP_PUSH_BASE -- the
        // chunk's existing density, dequantised -- and folded each root onto it.
        // That made every program a MODIFICATION of whatever happened to be in
        // the page, which is why a shape in empty space was clipped: with no
        // density there and no page allocated, there was nothing to modify.
        //
        // Now the stack IS the expression, absolutely:
        //
        //     world := substrate                 (canvas / frozen, or nothing)
        //     for each layer:  world := blend(world, eval(layer))
        //
        // A single Sphere layer compiles to exactly `Push Sphere`. The root of
        // the expression is the density; nothing is read back, and the chunk is
        // written from scratch whether or not it held anything before.
        //
        // The fold is left-deep by construction, so its Ershov number is 2 --
        // the interpreter's accumulator fast path -- however many layers there
        // are.
        // ====================================================================
        uint32_t accumulator = kNoNode;
        bool     touched     = false;

        // ══ ONE LAYER, ALONE, AGAINST AIR ═══════════════════════════════════
        //
        // The bake's path. No substrate, no other layer, and no stack join --
        // the layer's content IS the expression, and the blend mode travels on
        // the VoxelLayer for the compositor to apply later. See
        // compileCsgProgram()'s `onlyLayerUuid` on why the fold below cannot be
        // reused with a one-element stack: its first-layer rule folds a lone
        // Subtract to EMPTY, which for a bake discards the very volume being
        // asked for.
        if (m_onlyLayer != 0) {
            const CsgNode* layer = m_tree.find(m_onlyLayer);
            const uint32_t compiled = !layer                    ? kNoNode
                                    : layer->isProceduralLayer  ? compileNode(layer->layerContent)
                                                                : compileNode(m_onlyLayer);
            if (compiled == kNoNode) {
                m_build.isBaseOnly = true;

                // EMPTY rather than merely base-only: in isolation there is no
                // base, so "nothing compiled" is a PROOF the layer writes no
                // voxel in this box. The bake acts on that -- it is what keeps a
                // layer from storing air for every chunk of its bounding box.
                m_build.isEmpty = true;
                return m_build;
            }
            accumulator = compiled;
            touched     = true;
        }

        for (const uint64_t layerUuid : m_tree.layerStack()) {
            // The isolation branch above already IS the expression. Breaking
            // rather than guarding the whole fold keeps `layerStack()` bound by
            // reference -- a ternary over it would have to copy the vector, once
            // per chunk compiled, on the hottest path in the evaluator.
            if (m_onlyLayer != 0) break;

            const CsgNode* layer = m_tree.find(layerUuid);
            if (!layer) continue;

            // A procedural layer contributes its CONTENT; anything else -- a
            // substrate layer, or a bare node somebody unparented -- contributes
            // itself. compileNode() handles a layer met from inside the tree the
            // same way, so the two paths cannot disagree about what a layer is.
            const uint32_t compiled = layer->isProceduralLayer
                                    ? compileNode(layer->layerContent)
                                    : compileNode(layerUuid);
            if (compiled == kNoNode) continue;

            // ================================================================
            // HOW THIS LAYER MEETS THE STACK -- which is NOT node.op unless the
            // node is a procedural layer.
            //
            // On an operator, `op` is how its own two operands combine. A bare
            // Subtract operator sitting at the root subtracts B from A and then
            // joins the result to the world by UNION; reading its `op` as the
            // stack join instead would treat the whole tree as a carve and drop
            // it wholesale, which is a scene that compiles to nothing.
            //
            // The two are different edges. Conflating them is the same slip
            // joinOp exists to prevent one level down.
            // ================================================================
            const core::VoxelBlendMode stackOp =
                layer->isProceduralLayer ? layer->op : core::VoxelBlendMode::Union;
            const float stackRadius =
                layer->isProceduralLayer ? layer->blendRadius : 0.0f;

            touched = true;

            if (accumulator == kNoNode) {
                // ============================================================
                // THE FIRST SURVIVING LAYER SEEDS THE EXPRESSION.
                //
                // Not "is unioned onto an empty base" -- it simply IS the
                // expression so far. Which matters for the modes that are not
                // Union: a Subtract layer with nothing beneath it carves air out
                // of air, and an Intersect layer intersects with nothing. Both
                // are EMPTY, and both have to say so rather than falling through
                // to the layer's own content, which would turn a carve into an
                // additive blob the moment it was the only thing in the chunk.
                // ============================================================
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
            // ================================================================
            // NOTHING THE TREE PRODUCES REACHES THIS CHUNK.
            //
            // The chunk is AIR, and the caller has already written that: the
            // restore pass clears every chunk it is about to evaluate. So there
            // is nothing to launch -- which for a world built out of a handful
            // of layers is almost every chunk in the streaming radius, and is
            // where the per-chunk compile pays for itself.
            //
            // `isBaseOnly` keeps its name and loses its old meaning. It no
            // longer says "the base field is already correct"; it says "this
            // chunk needs no program", which under an absolute expression is the
            // same decision reached for a different reason.
            // ================================================================
            m_build.isBaseOnly = true;
            m_build.isEmpty    = m_tree.layerStack().empty() && m_tree.nodeCount() == 0;
            return m_build;
        }

        emit(accumulator);

        // A depth past the stack budget is refused rather than trusted. It
        // cannot be reached through the editor -- kMaxCsgDepth caps the tree at
        // 32 and the Ershov number of a 32-deep left-deep chain is 2 -- so this
        // is the defensive half of a bound the authoring side already holds.
        const uint8_t depth = m_nodes[accumulator].depth;
        if (depth > kCsgMaxStack) m_overflow = true;

        if (m_overflow) {
            // Conservative failure: the chunk keeps its base field rather than
            // running a truncated program, which would write a shape that is
            // authored but not the authored one.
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
        // NOT kCsgFlagReadsBase -- no program reads one any more. The flag now
        // reports whether the canvas heightfield is sampled, which is what
        // decides whether the launch needs the canvas texture bound.
        header.flags         = m_usesCanvas ? kCsgFlagReadsCanvas : 0u;
        header.programBytes  = csgProgramBytes(m_leafCount);

        // --------------------------------------------------------------------
        // THE DEDUPE KEY.
        //
        // Over the ops, the k table and the leaves -- everything the kernel
        // reads, and nothing it does not. Neighbouring chunks in open terrain
        // compile to identical programs, so this collapses the upload to the
        // number of DISTINCT programs and lets the dispatcher group chunks into
        // one launch per program rather than one per chunk.
        //
        // The header is excluded because programBytes and the hash itself live
        // in it; including them would make the hash depend on itself.
        // --------------------------------------------------------------------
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

} // namespace

CsgProgramBuild compileCsgProgram(const CsgTree& tree, const WorldBounds& chunkQuery,
                                  uint64_t onlyLayerUuid) {
    Compiler compiler(tree, chunkQuery, onlyLayerUuid);
    return compiler.run();
}

WorldBounds csgChunkQueryBounds(const SvoWorldConfig& config,
                                int32_t cx, int32_t cy, int32_t cz) {
    WorldBounds bounds;

    const float voxelSize = config.getVoxelSizeX();
    if (!(voxelSize > 0.0f)) return bounds;

    // The world layout is UNIFORM in the X-derived voxel size on all three axes,
    // because that is what actually places the geometry. Deriving a per-axis
    // span instead disagrees with where the voxels are drawn for any world that
    // is not isotropic -- and the shipping world is not.
    const float chunkExtent = voxelSize * static_cast<float>(SVO_PAGE_DIM);

    const float minX = config.worldMin.x + static_cast<float>(cx) * chunkExtent;
    const float minY = config.worldMin.y + static_cast<float>(cy) * chunkExtent;
    const float minZ = config.worldMin.z + static_cast<float>(cz) * chunkExtent;

    // ONE VOXEL OF DILATION, matching collectOverlappedChunks(). Not slack: a
    // Marching Cubes cell owns the eight corners at (x..x+1, y..y+1, z..z+1), so
    // a surface on this chunk's last voxel plane is reconstructed from densities
    // one voxel into the next chunk. Compiling against an undilated box prunes
    // the node that owns them and the shape seams exactly at the boundary.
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

    // The cascade's own voxel, and the cascade's own page extent. At LOD0 both
    // reduce to csgChunkQueryBounds()'s figures exactly -- coarseGroupSpan(0) is
    // 1 -- which is the property that stops this being a second, subtly
    // different derivation of the same box.
    const float step   = coarseWorldStep(baseVoxel, lod);
    const float extent = coarsePageWorldSpan(baseVoxel, lod);

    const float minX = coarsePageWorldOrigin(config.worldMin.x, gx, baseVoxel, lod);
    const float minY = coarsePageWorldOrigin(config.worldMin.y, gy, baseVoxel, lod);
    const float minZ = coarsePageWorldOrigin(config.worldMin.z, gz, baseVoxel, lod);

    // One voxel OF THIS CASCADE. See the header: a 4 m stencil dilated by 1 m
    // prunes the nodes the group's own seam is reconstructed from.
    bounds.min = { minX - step, minY - step, minZ - step };
    bounds.max = { minX + extent + step,
                   minY + extent + step,
                   minZ + extent + step };
    return bounds;
}

} // namespace compute::svo
